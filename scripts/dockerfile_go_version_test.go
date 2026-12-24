package scripts_test

import (
	"regexp"
	"strings"
	"testing"
)

// The Dockerfile does not state a Go version (X23). It takes the version as a required build
// argument, `ARG GO_VERSION`, and every caller passes the version that go.mod names. Go refuses
// to build a module whose `go` directive is newer than the toolchain, so a stale or missing
// version must fail the build rather than select an old image: v0.12.0 and v0.13.0 were tagged
// with a base image older than go.mod requires, and no image was published for them. Nothing in
// CI builds the image, so these checks are what catch the drift before a release tag is cut.

// goVersionArgRe matches the build argument declaration with no default value.
var goVersionArgRe = regexp.MustCompile(`(?m)^ARG\s+GO_VERSION\s*$`)

// golangBaseRe matches the builder base image and captures the version expression. An optional
// `--platform=...` flag may precede the image (the builder runs FROM --platform=$BUILDPLATFORM so
// Go cross-compiles per target; see TestDockerfileCrossCompilesForTheTargetPlatform).
var golangBaseRe = regexp.MustCompile(`(?m)^FROM\s+(?:--platform=\S+\s+)?golang:([^-\s]+)-alpine(?:\s|$)`)

// dockerfileTakesGoVersionArg reports whether dockerfile builds from golang:${GO_VERSION} with a
// GO_VERSION argument declared (before that FROM) and no default.
func dockerfileTakesGoVersionArg(dockerfile string) bool {
	m := golangBaseRe.FindStringSubmatchIndex(dockerfile)
	if m == nil {
		return false
	}
	if dockerfile[m[2]:m[3]] != "${GO_VERSION}" {
		return false
	}
	return goVersionArgRe.MatchString(dockerfile[:m[0]])
}

func TestDockerfileTakesTheGoVersionAsABuildArgument(t *testing.T) {
	t.Parallel()
	if !dockerfileTakesGoVersionArg(readRepoFile(t, "Dockerfile")) {
		t.Error("Dockerfile must declare `ARG GO_VERSION` (no default) and build `FROM golang:${GO_VERSION}-alpine`")
	}
}

// The release workflow is the one place CI builds the image. It must read the version from go.mod
// and pass it as the GO_VERSION build argument.
func TestReleaseWorkflowPassesTheGoModVersion(t *testing.T) {
	t.Parallel()
	wf := readRepoFile(t, ".github", "workflows", "release.yml")
	if !strings.Contains(wf, "s/^go //p' go.mod") {
		t.Error("release.yml must read the Go version from the go directive of go.mod")
	}
	if !strings.Contains(wf, "GO_VERSION=${{ steps.gomod.outputs.version }}") {
		t.Error("release.yml must pass GO_VERSION=<go.mod version> as a build-arg to the image build")
	}
}

// The release workflow builds a multi-arch image (platforms: linux/amd64,linux/arm64). For the
// binary inside each per-platform image to match that platform, the builder must cross-compile with
// Go's GOOS/GOARCH set from Buildx's injected TARGETOS/TARGETARCH. Two Dockerfile properties make
// that correct, and both have a silent failure mode:
//
//   - TARGETOS/TARGETARCH must be declared with NO default. A default such as `ARG TARGETARCH=amd64`
//     shadows the value Buildx injects per target platform, so every target cross-compiles to that
//     default and the linux/arm64 image ships an x86-64 binary — which fails with "exec format error"
//     on arm64 hosts while still passing a manifest/arch check (the image metadata says arm64). See #2949.
//   - The builder stage must be FROM --platform=$BUILDPLATFORM so it runs natively on the build host
//     and Go cross-compiles via GOOS/GOARCH, rather than running the target image under QEMU.
//
// Nothing in CI builds the multi-arch image, so — as with the Go-version checks above — these static
// checks are what catch the drift before a release tag is cut.

var (
	// buildPlatformRe matches a builder stage pinned to the build host's platform.
	buildPlatformRe = regexp.MustCompile(`(?m)^FROM\s+--platform=\$BUILDPLATFORM\s+golang:`)
	// targetOSArgRe / targetArchArgRe match the platform ARGs declared with no default value.
	targetOSArgRe   = regexp.MustCompile(`(?m)^ARG\s+TARGETOS\s*$`)
	targetArchArgRe = regexp.MustCompile(`(?m)^ARG\s+TARGETARCH\s*$`)
	// goCrossCompileRe matches a go build whose GOOS/GOARCH come from TARGETOS/TARGETARCH.
	goCrossCompileRe = regexp.MustCompile(`GOOS=\$\{?TARGETOS\}?\s+GOARCH=\$\{?TARGETARCH\}?`)
)

// dockerfileCrossCompilesPerTarget reports whether dockerfile cross-compiles the builder output for
// the target platform: builder FROM --platform=$BUILDPLATFORM, TARGETOS and TARGETARCH declared with
// no default, and go build driven by GOOS=${TARGETOS} GOARCH=${TARGETARCH}.
func dockerfileCrossCompilesPerTarget(dockerfile string) bool {
	return buildPlatformRe.MatchString(dockerfile) &&
		targetOSArgRe.MatchString(dockerfile) &&
		targetArchArgRe.MatchString(dockerfile) &&
		goCrossCompileRe.MatchString(dockerfile)
}

func TestDockerfileCrossCompilesForTheTargetPlatform(t *testing.T) {
	t.Parallel()
	df := readRepoFile(t, "Dockerfile")
	if !buildPlatformRe.MatchString(df) {
		t.Error("Dockerfile builder stage must be `FROM --platform=$BUILDPLATFORM golang:...` so Go cross-compiles instead of running the target image under QEMU")
	}
	if !targetOSArgRe.MatchString(df) {
		t.Error("Dockerfile must declare `ARG TARGETOS` with no default (a default shadows Buildx's per-target value)")
	}
	if !targetArchArgRe.MatchString(df) {
		t.Error("Dockerfile must declare `ARG TARGETARCH` with no default: `ARG TARGETARCH=amd64` makes the linux/arm64 image ship an x86-64 binary (exec format error on arm64, #2949)")
	}
	if !goCrossCompileRe.MatchString(df) {
		t.Error("Dockerfile must build with `GOOS=${TARGETOS} GOARCH=${TARGETARCH}` so the binary matches the target platform")
	}
}

func TestDockerfileCrossCompileParser(t *testing.T) {
	t.Parallel()
	const good = "ARG GO_VERSION\n" +
		"FROM --platform=$BUILDPLATFORM golang:${GO_VERSION}-alpine AS builder\n" +
		"ARG TARGETOS\nARG TARGETARCH\n" +
		"RUN CGO_ENABLED=0 GOOS=${TARGETOS} GOARCH=${TARGETARCH} go build -o /blis main.go\n"
	cases := map[string]bool{
		good: true,
		// A default on TARGETARCH shadows Buildx's injected value — the bug this guards.
		"FROM --platform=$BUILDPLATFORM golang:${GO_VERSION}-alpine AS builder\nARG TARGETOS\nARG TARGETARCH=amd64\nRUN GOOS=${TARGETOS} GOARCH=${TARGETARCH} go build\n": false,
		// No --platform: the builder runs under QEMU rather than cross-compiling.
		"FROM golang:${GO_VERSION}-alpine AS builder\nARG TARGETOS\nARG TARGETARCH\nRUN GOOS=${TARGETOS} GOARCH=${TARGETARCH} go build\n": false,
		// Hard-coded GOARCH ignores the target platform entirely.
		"FROM --platform=$BUILDPLATFORM golang:${GO_VERSION}-alpine AS builder\nARG TARGETOS\nARG TARGETARCH\nRUN GOOS=linux GOARCH=amd64 go build\n": false,
	}
	for in, want := range cases {
		if got := dockerfileCrossCompilesPerTarget(in); got != want {
			t.Errorf("dockerfileCrossCompilesPerTarget(%q) = %v, want %v", in, got, want)
		}
	}
}

func TestDockerfileGoVersionArgParser(t *testing.T) {
	t.Parallel()
	cases := map[string]bool{
		"# syntax=docker/dockerfile:1\nARG GO_VERSION\nFROM golang:${GO_VERSION}-alpine AS builder\nFROM alpine:3.19\n": true,
		"ARG GO_VERSION\nFROM --platform=$BUILDPLATFORM golang:${GO_VERSION}-alpine AS builder\n":                       true,  // platform flag does not hide the arg
		"ARG GO_VERSION=1.20\nFROM golang:${GO_VERSION}-alpine AS builder\n":                                            false, // default hides a missing argument
		"FROM golang:${GO_VERSION}-alpine AS builder\n":                                                                 false, // ARG not declared before FROM
		"ARG GO_VERSION\nFROM golang:1.20-alpine AS builder\n":                                                          false, // literal version
		"FROM alpine:3.19\n": false,
	}
	for in, want := range cases {
		if got := dockerfileTakesGoVersionArg(in); got != want {
			t.Errorf("dockerfileTakesGoVersionArg(%q) = %v, want %v", in, got, want)
		}
	}
}

// The binary refuses to start unless it carries module build information (cmd/blismain checkPins),
// and `go build` records none for a file list: `go build main.go` builds outside the module. The
// release image therefore builds the main package, `.`. The release images of v0.26.1 to v0.26.3
// were built from `main.go` and exited at start-up with "the binary carries no module build
// information" (#3074 added the check; nothing in CI ran the image's binary).

// goBuildRe captures the arguments of each `go build` command in a Dockerfile line.
var goBuildRe = regexp.MustCompile(`go build\b([^\n]*)`)

// dockerfileBuildsAPackage reports whether every `go build` in dockerfile ends with a package
// pattern (`.` or `./...`) rather than a .go file list.
func dockerfileBuildsAPackage(dockerfile string) bool {
	builds := goBuildRe.FindAllStringSubmatch(dockerfile, -1)
	if len(builds) == 0 {
		return false
	}
	for _, b := range builds {
		fields := strings.Fields(b[1])
		if len(fields) == 0 {
			return false
		}
		last := fields[len(fields)-1]
		if strings.HasSuffix(last, ".go") || !strings.HasPrefix(last, ".") {
			return false
		}
	}
	return true
}

func TestDockerfileBuildsThePackageNotAFileList(t *testing.T) {
	t.Parallel()
	if !dockerfileBuildsAPackage(readRepoFile(t, "Dockerfile")) {
		t.Error("Dockerfile must `go build ... -o /blis .` (the main package): a file such as main.go builds outside the module, and the binary then refuses to start for want of module build information")
	}
}

func TestDockerfileBuildsAPackageParser(t *testing.T) {
	t.Parallel()
	cases := map[string]bool{
		"RUN CGO_ENABLED=0 go build -trimpath -ldflags=\"-s -w\" -o /blis .\n": true,
		"RUN go build -o /blis ./...\n":                                        true,
		"RUN go build -o /blis main.go\n":                                      false, // a file list: no module build information
		"RUN go build -o /blis\n":                                              false, // output flag only, no pattern
		"FROM alpine\n":                                                        false, // no go build at all
	}
	for in, want := range cases {
		if got := dockerfileBuildsAPackage(in); got != want {
			t.Errorf("dockerfileBuildsAPackage(%q) = %v, want %v", in, got, want)
		}
	}
}
