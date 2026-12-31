# syntax=docker/dockerfile:1

# ── Build stage ────────────────────────────────────────────────────────────────
# The Go version is not written here: every caller passes the 'go' directive of go.mod,
# for example --build-arg GO_VERSION="$(sed -n 's/^go //p' go.mod)". There is no default,
# so a build that omits it fails instead of using a stale toolchain.
ARG GO_VERSION
# --platform=$BUILDPLATFORM pins the builder to the build host's native platform, so the toolchain
# runs natively (not the target image under QEMU) and Go cross-compiles via GOOS/GOARCH below.
FROM --platform=$BUILDPLATFORM golang:${GO_VERSION}-alpine AS builder

# TARGETOS/TARGETARCH are injected by Buildx for each target platform in a multi-arch build
# (e.g. linux/amd64, linux/arm64). They MUST be declared with no default: a default such as
# `=amd64` shadows Buildx's injected value, so every target would cross-compile to amd64 and the
# linux/arm64 image would ship an x86-64 binary (exec format error on arm64 hosts). See #2949.
ARG TARGETOS
ARG TARGETARCH

WORKDIR /src

# Cache dependencies separately from source so layer is reused on code-only changes.
COPY go.mod go.sum ./
RUN go mod download

COPY . .
# CGO_ENABLED=0: required for a fully static binary compatible with the musl-based
# Alpine runtime image. Without this, the binary links against glibc and crashes
# at startup inside the Alpine container.
# The build names the main package (`.`), never a file: a file list builds outside the module, so
# the binary carries no module build information and its start-up check (cmd/blismain checkPins)
# refuses to run it.
RUN CGO_ENABLED=0 GOOS=${TARGETOS} GOARCH=${TARGETARCH} go build -trimpath -ldflags="-s -w" -o /blis .

# ── Runtime stage ──────────────────────────────────────────────────────────────
FROM alpine:3.19

# ca-certificates: enables TLS verification for HTTPS calls made by blis at runtime.
# tzdata: enables timezone-aware time parsing (e.g. for workload scheduling windows).
RUN apk add --no-cache ca-certificates tzdata

# Run as a non-root user for container security best practice.
RUN adduser -D -u 10001 blis
USER blis

COPY --from=builder /blis /usr/local/bin/blis

ENTRYPOINT ["/usr/local/bin/blis"]
