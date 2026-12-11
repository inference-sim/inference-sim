// Package blismain is the blis command's entry point, importable so that a binary built in
// another module runs with exactly what stock blis compiles in (#2888, H3). The blis built from
// this repository calls Main, and a binary that adds a plugin is meant to be built from its own
// main that calls Main too (with a blank import of its plugin, once the plugin registration of
// #2888 H1 exists), so it carries the same shipped defaults.yaml and stack record (stack.json,
// LIF-6).
//
// Such a main must call Main, not cmd.Execute: cmd.Execute alone runs without a stack record
// (`blis version` and every Result name no llm-d commit) and, outside a checkout, without the
// shipped defaults.
//
// A file can be embedded only from its package's directory, and the repository root is package
// main, so the two files are copies of the root ones. TestBundledCopiesMatchTheRoot fails when
// a copy differs from its root file; go test ./cmd/blismain -run TestBundledCopiesMatchTheRoot
// -update-bundle rewrites both, and
// stackgen writes the stack record to both places.
package blismain

import (
	_ "embed"

	"github.com/inference-sim/inference-sim/cmd"
)

// defaultsYAML is the repository's defaults.yaml, compiled in so a run outside a checkout has
// the shipped defaults (cmd.SetBundledDefaults).
//
//go:embed defaults.yaml
var defaultsYAML []byte

// stackJSON is the repository's stack.json, compiled in: the upstream commits this build runs
// (LIF-6), which `blis version` prints and every Result records (cmd.SetBundledStack).
//
//go:embed stack.json
var stackJSON []byte

// Main installs the compiled-in defaults and stack record and runs the blis command. It is the
// whole of main for stock blis and for a binary that adds a plugin.
func Main() {
	cmd.SetBundledDefaults(defaultsYAML)
	cmd.SetBundledStack(stackJSON)
	cmd.Execute()
}
