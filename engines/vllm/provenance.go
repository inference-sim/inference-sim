// Original to blis-vllm.

// Package blisvllm is a Go model of the vLLM inference engine's scheduling, KV-cache,
// connector and metrics behaviour, for a discrete-event simulator to call through the
// engine-neutral contract in github.com/inference-sim/inference-sim/substrate/contracts/engine.
//
// One build of this module models one vLLM release, Upstream. Its behaviour is checked
// against that release's own code in CI (see oracle/README.md): the same inputs, fed to the
// real vLLM classes in Python and to this module in Go, must make the same decisions step by
// step.
//
// The simulator owns time. Nothing in this module reads a clock or starts a goroutine: every
// call carries the simulated instant as a value, and where a vLLM rule makes work wait until
// a later instant, the engine reports that instant through NextWake.
package blisvllm

import (
	"bytes"
	"compress/gzip"
	_ "embed"
	"fmt"
	"io"
	"runtime/debug"

	"github.com/inference-sim/inference-sim/substrate/contracts/harness"

	"github.com/inference-sim/inference-sim/engines/vllm/internal/upstream"
)

// Kind is the engine kind this module registers with the contracts' engine factory.
const Kind = "vllm"

// Upstream identifies the vLLM release this build models.
var Upstream = UpstreamRelease{
	Version: upstream.Version,
	Tag:     upstream.Tag,
	Commit:  upstream.Commit,
}

// UpstreamRelease is one vLLM release: blis-substrate's harness.Upstream, the record every engine
// repository uses (design §14.1).
type UpstreamRelease = harness.Upstream

// Provenance is what a run must record to be reproduced: the engine kind, the upstream
// release it models and this module's own revision. A simulator writes it into its results
// beside the kernel's provenance.
type Provenance struct {
	EngineKind      string `json:"engine_kind" yaml:"engine_kind"`
	UpstreamVersion string `json:"upstream_version" yaml:"upstream_version"`
	UpstreamCommit  string `json:"upstream_commit" yaml:"upstream_commit"`
	// Module is this module's version as the build recorded it: a release tag, or a
	// pseudo-version naming the commit; "(devel)" in a build of this repository itself.
	Module string `json:"module" yaml:"module"`
	// Behaviour names the behaviour the engine executes: "vllm-" followed by Upstream.Version, or a compatibility
	// behaviour a scenario selected (see Compat).
	Behaviour string `json:"behaviour" yaml:"behaviour"`
	// Backports are the vLLM commits, newer than UpstreamCommit, whose model code the build
	// carries (upstream.Backport); empty when it carries none.
	Backports []string `json:"backports,omitempty" yaml:"backports,omitempty"`
}

// ModulePath is the import path of the module this package is in: one module holds the substrate, both engines and the simulator, so a build records one revision for all.
const ModulePath = "github.com/inference-sim/inference-sim"

// moduleVersion reports this module's version from the running binary's build info.
func moduleVersion() string {
	bi, ok := debug.ReadBuildInfo()
	if !ok {
		return "unknown"
	}
	if bi.Main.Path == ModulePath {
		return bi.Main.Version
	}
	for _, d := range bi.Deps {
		if d.Path == ModulePath {
			if d.Replace != nil {
				return fmt.Sprintf("%s => %s %s", d.Version, d.Replace.Path, d.Replace.Version)
			}
			return d.Version
		}
	}
	return "unknown"
}

// ProvenanceFor returns the provenance of an engine executing behaviour.
func ProvenanceFor(behaviour string) Provenance {
	return provenanceFor(behaviour, upstream.Backports())
}

func provenanceFor(behaviour string, bs []upstream.Backport) Provenance {
	return Provenance{
		EngineKind:      Kind,
		UpstreamVersion: Upstream.Version,
		UpstreamCommit:  Upstream.Commit,
		Module:          moduleVersion(),
		Behaviour:       behaviour,
		Backports:       backportCommits(bs),
	}
}

// backportCommits are the commits of a list of backports, nil for none.
func backportCommits(bs []upstream.Backport) []string {
	var out []string
	for _, b := range bs {
		out = append(out, b.Commit)
	}
	return out
}

// FieldListJSON is fields.json, the field list this build publishes (VLM-3): every
// configuration field and environment variable the modelled vLLM release reads, with its
// status, evidence and estimation rule. Its type is blis-substrate's contracts/spec/fields;
// inference-sim's fields command prints it.
var FieldListJSON = mustGunzip(fieldListGz, "fields.json.gz")

// fieldListGz is fields.json committed gzip-compressed, so the module stays under 100 MB (SUB-13).
//
//go:embed fields.json.gz
var fieldListGz []byte

func mustGunzip(gz []byte, name string) []byte {
	z, err := gzip.NewReader(bytes.NewReader(gz))
	if err == nil {
		gz, err = io.ReadAll(z)
	}
	if err != nil {
		panic(fmt.Sprintf("blisvllm: %s: %v", name, err))
	}
	return gz
}
