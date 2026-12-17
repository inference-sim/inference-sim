package blismain

import (
	"errors"
	"fmt"
	"runtime/debug"
	"strings"

	"github.com/inference-sim/inference-sim/internal/stack"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginrecord"
)

// readBuildInfo is the running binary's build information, or nil when it has none. Tests
// replace it to run Main as another build.
var readBuildInfo = func() *debug.BuildInfo {
	info, ok := debug.ReadBuildInfo()
	if !ok {
		return nil
	}
	return info
}

// checkBinary is the start-up check of the running binary, given its build information and its
// compiled-in stack.json, raw. Stock blis, whose main module is BLIS's, passes before raw is
// read, so a stack.json that does not parse is handled as it was before the check existed
// (cmd.SetBundledStack). A plugin binary whose raw is empty is refused as carrying no
// stack.json, one whose raw does not parse is refused naming the parse error, and any other is
// held to the pins (checkPins). A build with no module build information is refused by
// checkPins.
func checkBinary(info *debug.BuildInfo, raw []byte) error {
	if info == nil || info.Main.Path == "" || info.Main.Path == stack.SimulatorModule || len(raw) == 0 {
		// checkPins refuses the first two, passes stock blis, and refuses a plugin binary with
		// no stack record.
		return checkPins(info, nil)
	}
	s, err := stack.Parse(raw)
	if err != nil {
		return fmt.Errorf("blis: this plugin binary's compiled-in stack.json does not parse (%v), so its BLIS module, toolchain and router fork cannot be checked", err)
	}
	return checkPins(info, s)
}

// checkPins refuses a plugin binary built off the pins of the stack record s it carries
// (#2888 H3), naming each difference. A plugin binary is one whose main module is not BLIS's.
// Stock blis, whose main module is BLIS's, is not checked: its own go.mod is what stack.json
// records.
//
// It compares three things:
//   - BLIS's module: present, versioned, and not replaced, by a local directory or by another
//     module. A Go workspace links BLIS as an unreplaced (devel) dependency, which is refused
//     as an unversioned BLIS.
//     stack.json records no BLIS version, and a plugin binary is built against a tagged BLIS,
//     so the BLIS release it selects is not compared.
//   - The toolchain: the build's Go version equals the toolchain stack.json names.
//   - The router fork: llm-d's router module is replaced by exactly the fork module and
//     version stack.json names. A dependent module does not inherit BLIS's replace, so a
//     plugin module repeats it.
//
// Any other module, the plugin's own among them, may be replaced; pluginrecord then marks a
// local replacement not_reproducible (H2).
func checkPins(info *debug.BuildInfo, s *stack.Stack) error {
	if info == nil || info.Main.Path == "" {
		return errors.New("blis: the binary carries no module build information (it was built from a file list, or outside Go modules), so its BLIS module, toolchain and router fork cannot be checked against stack.json; build it as a Go module")
	}
	if info.Main.Path == stack.SimulatorModule {
		return nil
	}
	if s == nil {
		return errors.New("blis: this plugin binary carries no stack.json, so its BLIS module, toolchain and router fork cannot be checked; its main must call blismain.Main")
	}
	var diffs []string
	if d := blisDiff(info); d != "" {
		diffs = append(diffs, "BLIS module: "+d)
	}
	if info.GoVersion != s.Toolchain {
		diffs = append(diffs, fmt.Sprintf("toolchain: built with %s, stack.json pins %s (set GOTOOLCHAIN=%s or add `toolchain %s` to the plugin's go.mod)", info.GoVersion, s.Toolchain, s.Toolchain, s.Toolchain))
	}
	if d := routerDiff(info, s); d != "" {
		diffs = append(diffs, "router fork: "+d)
	}
	if len(diffs) == 0 {
		return nil
	}
	return fmt.Errorf("blis: this plugin binary is not built with the pins of its stack.json (#2888 H3), so it is refused: %s. Build it against a BLIS release, with the toolchain stack.json names, and repeat BLIS's router replace in the plugin's go.mod", strings.Join(diffs, "; "))
}

// blisDiff is how the build's BLIS module differs from an unreplaced BLIS release, or "".
func blisDiff(info *debug.BuildInfo) string {
	m, ok := pluginrecord.BLISModule(info)
	if !ok {
		return "the build information names no module holding BLIS's packages"
	}
	switch {
	case m.Replace == nil && (m.Version == "" || m.Version == "(devel)"):
		return fmt.Sprintf("built from a Go workspace or an unversioned %s (version %q, no replacement); a plugin binary is built against a BLIS release", m.Path, m.Version)
	case m.Replace == nil:
		return ""
	case pluginrecord.LocalReplacement(m):
		return fmt.Sprintf("built with a local directory in place of %s %s; a plugin binary is built against a BLIS release, with no replacement", m.Path, m.Version)
	default:
		return fmt.Sprintf("built with %s %s in place of %s %s; a plugin binary is built against a BLIS release, with no replacement", m.Replace.Path, m.Replace.Version, m.Path, m.Version)
	}
}

// routerDiff is how the build's router differs from the fork s pins, or "".
func routerDiff(info *debug.BuildInfo, s *stack.Stack) string {
	var pin *stack.Module
	for i := range s.Modules {
		if s.Modules[i].Replaces == stack.RouterModule {
			pin = &s.Modules[i]
		}
	}
	if pin == nil {
		return "stack.json pins no module replacing " + stack.RouterModule
	}
	want := fmt.Sprintf("stack.json pins %s %s replacing %s", pin.Path, pin.Version, stack.RouterModule)
	var got *debug.Module
	for _, m := range info.Deps {
		if m != nil && m.Path == stack.RouterModule {
			got = m
		}
	}
	switch {
	case got == nil:
		return fmt.Sprintf("built with no %s, %s", stack.RouterModule, want)
	case got.Replace == nil:
		return fmt.Sprintf("built with %s %s and no replacement, %s", got.Path, got.Version, want)
	case pluginrecord.LocalReplacement(*got):
		return fmt.Sprintf("built with a local directory replacing %s, %s", stack.RouterModule, want)
	case got.Replace.Path != pin.Path || got.Replace.Version != pin.Version:
		return fmt.Sprintf("built with %s %s replacing %s, %s", got.Replace.Path, got.Replace.Version, stack.RouterModule, want)
	}
	return ""
}
