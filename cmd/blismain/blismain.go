// Package blismain is the blis command's entry point, importable so that a binary built in
// another module runs with exactly what stock blis compiles in (#2888, H3). The blis built from
// this repository calls Main, and a binary that adds a plugin is built from its own main that
// calls Main too, with a blank import of each plugin's package, so it carries the same shipped
// defaults.yaml and stack record (stack.json, LIF-6). A control loop's main also blank-imports
// the seam's host and suite, as substrate/contracts/controlloop's package doc shows (#2826 H6).
//
// Such a main must call Main, not cmd.Execute: cmd.Execute alone runs without a stack record
// (`blis version` and every Result name no llm-d commit) and, outside a checkout, without the
// shipped defaults.
//
// Such a binary must also be built with what stack.json pins: BLIS's module at a version, with
// no replacement and not from a Go workspace, the toolchain it names, and its router fork,
// through a replace in the plugin's own go.mod that repeats BLIS's exactly (a dependent module
// does not inherit it). Main refuses one that differs at start-up, naming each difference.
// Replacing any other module, the plugin's own among them, is allowed. Stock blis, whose main
// module is BLIS's, is not checked, and its compiled-in stack.json is not read for the check.
//
// A file can be embedded only from its package's directory, and the repository root is package
// main, so the two files are copies of the root ones. TestBundledCopiesMatchTheRoot fails when
// a copy differs from its root file; go test ./cmd/blismain -run TestBundledCopiesMatchTheRoot
// -update-bundle rewrites both, and
// stackgen writes the stack record to both places.
package blismain

import (
	_ "embed"

	"github.com/sirupsen/logrus"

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
// whole of main for stock blis and for a binary that adds a plugin. Before any command runs, it
// refuses a plugin binary whose BLIS module, toolchain or router fork differs from the pins of
// the compiled-in stack.json, naming each difference (checkBinary); stock blis is not checked.
func Main() {
	if err := checkBinary(readBuildInfo(), stackJSON); err != nil {
		logrus.Fatalf("%v", err)
	}
	cmd.SetBundledDefaults(defaultsYAML)
	cmd.SetBundledStack(stackJSON)
	cmd.Execute()
}
