// Package version defines the document `blis version --json` writes: a build's identity,
// the engines it runs and the router it hosts (SUB-19).
//
// A client reads it to learn which upstream trees a binary carries and which deployment
// roles it can run, so its records are the same ones a Result states: an engine's `version`
// and `commit` are the pair stack.json records and every Result's engine record carries
// (LIF-6). The kernel-behaviour pair names the release whose engine behaviour the cost model
// runs; an engine whose rules encode its own release reports both pairs equal.
//
// Each yaml tag repeats its json tag: the document is written as JSON, and the schema
// generator (tools/schemagen) reads yaml tags.
package version

import "github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"

// Document is `blis version --json`'s document: the build's identity plus the engines it
// runs, the same facts the text form prints, addressed by name rather than by line.
type Document struct {
	InferenceSim string `json:"inference_sim" yaml:"inference_sim"`
	Substrate    string `json:"substrate" yaml:"substrate"`
	// Engines is one record per engine kind this build runs, sorted by kind.
	Engines []Engine `json:"engines" yaml:"engines"`
	// LLMD is the llm-d release the router fork is based on and the fork this build hosts.
	// Absent for a build with no compiled-in stack, which reports the simulator and
	// substrate alone.
	LLMD *LLMD `json:"llm_d,omitempty" yaml:"llm_d,omitempty"`
}

// Engine is one engine kind as a build runs it: the engine's own upstream release and
// commit, the release whose engine behaviour the cost model runs (the same pair when the
// engine's rules encode its own release), and the deployment roles the engine can run.
type Engine struct {
	Kind string `json:"kind" yaml:"kind"`
	// Version is the upstream release this build runs for Kind, and Commit the commit it
	// names: the pair stack.json records and every Result's engine record states. The
	// engine's rules were ported from this tree.
	Version string `json:"version" yaml:"version"`
	Commit  string `json:"commit" yaml:"commit"`
	// KernelBehaviourVersion is the release whose engine behaviour this build runs for Kind,
	// and KernelBehaviourCommit the commit it names. An engine whose rules encode its own
	// release reports the same pair as Version and Commit; one whose cost model runs a
	// different release names that release.
	KernelBehaviourVersion string `json:"kernel_behaviour_version" yaml:"kernel_behaviour_version"`
	KernelBehaviourCommit  string `json:"kernel_behaviour_commit" yaml:"kernel_behaviour_commit"`
	// Roles are the deployment roles this build can run the kind in: a colocated pool, or
	// one side of a prefill/decode deployment.
	Roles []deployment.Role `json:"roles" yaml:"roles"`
}

// LLMD is the llm-d release a build's router fork is based on.
type LLMD struct {
	// Version is the llm-d release the fork replaces, and Commit the upstream commit it
	// names.
	Version string `json:"version" yaml:"version"`
	Commit  string `json:"commit" yaml:"commit"`
	// RouterFork is the fork this build hosts, as a Go module version (a -blis.N tag) or a
	// replace: target. It is not a commit.
	RouterFork string `json:"router_fork" yaml:"router_fork"`
}
