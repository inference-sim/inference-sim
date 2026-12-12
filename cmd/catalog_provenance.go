package cmd

import (
	"runtime/debug"
	"strings"

	"github.com/sirupsen/logrus"

	sim "github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginrecord"
)

// kernelProvenance is each opened pool's kernel evidence (#1942), keyed by pool role: the
// colocated pool, or the prefill and decode pools of a disaggregated run; empty when no
// kernel was opened.
func kernelProvenance(colocated *engineModel, pd *kernelPools) map[string]sim.KernelPoolProvenance {
	if scenarioEngine.Kind == engineKindSGLang {
		return sglangProvenanceByRole()
	}
	out := map[string]sim.KernelPoolProvenance{}
	withAssumed := func(m *engineModel, index int) sim.KernelPoolProvenance {
		p := provenanceOf(m.Provenance())
		p.EngineAssumptions = assumptionsOfPool(index)
		return p
	}
	if pd != nil {
		indices, err := kernelPoolIndices()
		if err != nil {
			logrus.Fatalf("%v", err)
		}
		out[string(pd.prefill.Role())] = withAssumed(pd.prefill, indices[pd.prefill.Role()])
		out[string(pd.decode.Role())] = withAssumed(pd.decode, indices[pd.decode.Role()])
	} else if colocated != nil {
		out[string(colocated.Role())] = withAssumed(colocated, 0)
	}
	return out
}

// buildRevision is the commit a binary was built from, set with
//
//	go build -ldflags "-X github.com/inference-sim/inference-sim/cmd.buildRevision=$(git rev-parse HEAD)$(git diff --quiet HEAD || echo -dirty)"
//
// for a build the toolchain cannot stamp: Go stamps vcs.revision only when the repository's
// .git is a directory, so a git worktree (whose .git is a file) builds with no VCS settings.
// A stamped vcs.revision wins over it.
var buildRevision string

// versionsFrom extracts the build pins from build information. A local build's main module
// is "(devel)"; its VCS revision, when the toolchain stamped one, is appended so the file
// still names the commit. A version the build information does not carry (a test binary
// lists no dependencies) is "unknown", never guessed.
func versionsFrom(info *debug.BuildInfo) *sim.BuildVersions {
	v := &sim.BuildVersions{BLIS: "unknown", Kernel: "unknown", Schemas: "unknown"}
	if info == nil {
		return v
	}
	// In a binary whose main module is another, a plugin binary (#2888 H2, H3), BLIS is a
	// dependency: its version is its own module entry's, and the VCS settings and an -ldflags
	// revision are the main module's, never BLIS's.
	if info.Main.Path != "" {
		if blis, ok := pluginrecord.BLISModule(info); ok && blis.Path != info.Main.Path {
			v.BLIS = depVersion(&blis)
			if pluginrecord.LocalReplacement(blis) {
				v.BLIS = blis.Version + "+replace:local" // a host path is never a Result value
			}
			v.Kernel, v.Schemas = v.BLIS, v.BLIS
			return v
		}
	}
	if info.Main.Version != "" {
		v.BLIS = info.Main.Version // empty when built from a file list (go build main.go)
	}
	var revision, dirty string
	for _, s := range info.Settings {
		switch s.Key {
		case "vcs.revision":
			revision = s.Value
		case "vcs.modified":
			if s.Value == "true" {
				dirty = "-dirty"
			}
		}
	}
	// A package build's pseudo-version (under the pinned release in go.mod) already names the revision and the dirty tree,
	// v0.22.1-0.<time>-<rev12>+dirty, so the revision is appended only where it is not there.
	named := len(revision) >= 12 && strings.Contains(v.BLIS, revision[:12])
	switch {
	case revision != "" && !named:
		v.BLIS += "+" + revision + dirty
	case revision == "" && buildRevision != "":
		v.BLIS += "+" + buildRevision
	}
	// The cost model and the contracts are packages of this module (M3.2), so the kernel and
	// the schemas are built at the simulator's own version.
	v.Kernel, v.Schemas = v.BLIS, v.BLIS
	return v
}

// depVersion is the version a dependency was built at: its replacement's when replaced by
// another module version, "replace:<dir>" when replaced by a filesystem directory (which has
// no version), else its own.
func depVersion(dep *debug.Module) string {
	if r := dep.Replace; r != nil {
		if r.Version != "" {
			return r.Version
		}
		return "replace:" + r.Path
	}
	return dep.Version
}
