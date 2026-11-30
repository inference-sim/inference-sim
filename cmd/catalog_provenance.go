package cmd

import (
	"runtime/debug"

	"github.com/sirupsen/logrus"

	"github.com/inference-sim/inference-sim/engines/vllm/core/build"
	"github.com/inference-sim/inference-sim/engines/vllm/core/kernelmodel"
	sim "github.com/inference-sim/inference-sim/sim"
)

// kernelProvenance is each opened pool's kernel evidence (#1942), keyed by pool role: the
// colocated pool, or the prefill and decode pools of a disaggregated run; empty when no
// kernel was opened.
func kernelProvenance(colocated *engineModel, pd *kernelPools) map[string]sim.KernelPoolProvenance {
	if scenarioEngine.Kind == engineKindSGLang {
		out := sglangProvenanceByRole()
		for role, p := range out {
			p.EngineAssumptions = assumptionsOfPool(0)
			out[role] = p
		}
		return out
	}
	out := map[string]sim.KernelPoolProvenance{}
	withAssumed := func(m *engineModel, index int) sim.KernelPoolProvenance {
		p := provenanceOf(m.Provenance())
		p.EngineAssumptions = assumptionsOfPool(index)
		return p
	}
	if pd != nil {
		indices, err := build.PoolIndices(kernelScenario, kernelmodel.Repos{Scenarios: kernelScenarioDir, Data: mustRunData()})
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
	if revision != "" {
		v.BLIS += "+" + revision + dirty
	} else if buildRevision != "" {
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
