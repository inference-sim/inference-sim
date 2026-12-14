package contracts

import (
	"os/exec"
	"strings"
	"testing"
)

// These tests guard the repository's structure rather than its contents. The two
// validation layers stay separate only if the dependency direction enforces it, and
// a dependency added in a hurry is exactly the kind of change a reviewer misses.

// TestSpecDoesNotDependOnRules is the layering invariant. If a schema package, or the
// validator over them, could import the kernel's engine seam (contracts/enginefacts), a field-level
// check could quietly become version-specific, and the separation this repository is
// organized around would exist only in the documentation. What a release accepts reaches
// validation only through contracts.EngineChecker, which the engine module implements.
func TestSpecDoesNotDependOnRules(t *testing.T) {
	const seam = "github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	for _, pkg := range []string{
		"./spec/model", "./spec/hardware", "./spec/coefficient",
		"./spec/scenario", "./spec/deployment", "./spec/workload",
		"./spec/evaluation", "./spec/acceptance", "./spec/routing", "./spec/measurement", "./spec/router",
		"./spec/connector", "./spec/routertable",
		"./spec/result", "./spec/frame", "./spec/homes", "./spec/trace", "./spec/pointrecord", "./metrics", "./spec/fields", "./spec/kernelimpls",
		"./vocab", "./check", "./units", "./engine/plan", "./engine/env", ".",
	} {
		out, err := exec.Command("go", "list", "-deps", pkg).Output()
		if err != nil {
			t.Fatalf("go list -deps %s: %v", pkg, err)
		}
		for _, dep := range strings.Split(string(out), "\n") {
			if strings.HasPrefix(dep, seam) {
				t.Errorf("%s depends on %s; field validation must not know about engine versions",
					pkg, dep)
			}
		}
	}
}

// TestKernelImportsOnlySpec checks the interface's DIRECT imports. It describes what
// a cost model computes, so it needs the document types and must not reach for a
// engine or the top-level validator. Transitive dependencies are not checked
// here: spec/ legitimately imports the problem list, and forbidding that
// transitively would forbid spec/ itself.
func TestKernelImportsOnlySpec(t *testing.T) {
	const mod = "github.com/inference-sim/inference-sim/substrate/contracts/"
	out, err := exec.Command("go", "list", "-f", "{{join .Imports \"\\n\"}}", "./kernel").Output()
	if err != nil {
		t.Fatalf("go list ./kernel: %v", err)
	}
	for _, dep := range strings.Split(string(out), "\n") {
		if !strings.HasPrefix(dep, mod) {
			continue
		}
		rel := strings.TrimPrefix(dep, mod)
		if !strings.HasPrefix(rel, "spec/") && !strings.HasPrefix(rel, "vocab") {
			t.Errorf("kernel imports %s directly; it should need only document types", rel)
		}
	}
}

// TestEngineIsEngineNeutral: the engine contract names no engine, so it imports nothing from
// this module beyond the one document type its Fields method returns. A document type or a
// engine reaching into it would make a second engine edit this module to plug in, which is
// what the contract exists to rule out.
//
// The exception is the field list (spec/fields) and the strict-decoding helpers it is built
// on (check). The list is a document about engines in general: it holds no engine's fields, and
// each engine repository states its own (design VLM-3, SGL-3). It is allowed because the
// design makes it a method of engine.Engine, and it is the only one: every other package under
// contracts/ stays out of engine's dependencies.
//
// Package units is the second exception. engine.Transfer carries the move as the cost model
// prices it (engine/plan.Transfer), and a plan's sizes are typed in units, which depends on
// nothing in this module (TestPlanPackagesStayInTheirLane).
func TestEngineIsEngineNeutral(t *testing.T) {
	const mod = "github.com/inference-sim/inference-sim/substrate/contracts/"
	allowed := map[string]bool{"spec/fields": true, "check": true, "units": true}
	for _, pkg := range []string{"./engine", "./conformance/enginetest"} {
		out, err := exec.Command("go", "list", "-deps", pkg).Output()
		if err != nil {
			t.Fatalf("go list -deps %s: %v", pkg, err)
		}
		for _, dep := range strings.Split(string(out), "\n") {
			rel, ok := strings.CutPrefix(dep, mod)
			if ok && !strings.HasPrefix(rel, "engine") && rel != "conformance/enginetest" && !allowed[rel] {
				t.Errorf("%s depends on %s; the engine contract must not know any document type or engine beyond spec/fields", pkg, rel)
			}
		}
	}
}

// X18 for the engine-neutrality rule: spec/fields does not itself reach a engine, a
// scenario, a model or any other document, so allowing it does not let those in behind it.
func TestTheFieldListImportsNoEngineKnowledge(t *testing.T) {
	const mod = "github.com/inference-sim/inference-sim/substrate/contracts/"
	out, err := exec.Command("go", "list", "-deps", "./spec/fields").Output()
	if err != nil {
		t.Fatal(err)
	}
	for _, dep := range strings.Split(string(out), "\n") {
		rel, ok := strings.CutPrefix(dep, mod)
		if ok && rel != "spec/fields" && rel != "check" {
			t.Errorf("spec/fields depends on %s; it may import only check, or the exception in TestEngineIsEngineNeutral would let it in", rel)
		}
	}
}

// TestInvariantsImportOnlyTheStandardLibraryAndYAML: every BLIS repository reads the
// invariant registry at the substrate version it pins, the engine repositories and the
// router fork included, so the package may import only what SUB-1 allows a contracts/
// package: the standard library and the YAML parser.
func TestInvariantsImportOnlyTheStandardLibraryAndYAML(t *testing.T) {
	out, err := exec.Command("go", "list", "-deps", "-f", "{{if not .Standard}}{{.ImportPath}}{{end}}", "./invariants").Output()
	if err != nil {
		t.Fatalf("go list -deps ./invariants: %v", err)
	}
	for _, dep := range strings.Fields(string(out)) {
		if dep == "github.com/inference-sim/inference-sim/substrate/contracts/invariants" || dep == "gopkg.in/yaml.v3" {
			continue
		}
		t.Errorf("contracts/invariants depends on %s; it may use only the standard library and gopkg.in/yaml.v3 (SUB-1)", dep)
	}
}

// The boundary types import only the units package, so a plan names no document type, no rules
// pack and no engine (X2, SUB-16); the Environment interface adds only the catalog and cost
// model types it returns, the engine package for DemandFor (which takes an engine.Transfer),
// and the reference implementation adds nothing else.
func TestPlanPackagesStayInTheirLane(t *testing.T) {
	const mod = "github.com/inference-sim/inference-sim/substrate/contracts/"
	for pkg, allowed := range map[string][]string{
		"./units":       {"units"},
		"./engine/plan": {"units", "engine/plan"},
		"./engine/env": {"units", "engine", "engine/plan", "engine/env", "kernel", "check", "vocab",
			"spec/deployment", "spec/model", "spec/hardware", "spec/acceptance", "spec/fields"},
	} {
		out, err := exec.Command("go", "list", "-deps", pkg).Output()
		if err != nil {
			t.Fatalf("go list -deps %s: %v", pkg, err)
		}
		ok := map[string]bool{}
		for _, a := range allowed {
			ok[a] = true
		}
		for _, dep := range strings.Split(string(out), "\n") {
			if rel, in := strings.CutPrefix(dep, mod); in && !ok[rel] {
				t.Errorf("%s depends on %s; it may import only %v", pkg, rel, allowed)
			}
		}
	}
}

// TestHarnessImportsOnlyTheStandardLibrary: every engine repository imports contracts/harness in
// its tests, and an engine repository imports nothing from another (design §5), so the harness
// may bring with it only what SUB-1 allows a contracts/ package. It needs only the standard
// library; SUB-1 would also allow golang.org/x/tools, which it does not use.
func TestHarnessImportsOnlyTheStandardLibrary(t *testing.T) {
	for _, pkg := range []string{"./harness", "./harness/cmd/harnessfiles"} {
		out, err := exec.Command("go", "list", "-deps", "-f", "{{if not .Standard}}{{.ImportPath}}{{end}}", pkg).Output()
		if err != nil {
			t.Fatalf("go list -deps %s: %v", pkg, err)
		}
		for _, dep := range strings.Fields(string(out)) {
			if dep == "github.com/inference-sim/inference-sim/substrate/contracts/harness" || dep == "github.com/inference-sim/inference-sim/substrate/contracts/harness/cmd/harnessfiles" {
				continue
			}
			t.Errorf("%s depends on %s; the engine harness uses the standard library only (SUB-1)", pkg, dep)
		}
	}
}

// TestPluginImportsOnlyTheStandardLibrary: every seam's registry and every out-of-tree plugin
// imports contracts/plugin, so it may bring with it nothing outside the standard library
// (inference-sim/inference-sim#2888, H1). In particular it never imports the simulator: the
// simulator implements plugin.Streams over its own named streams.
func TestPluginImportsOnlyTheStandardLibrary(t *testing.T) {
	const self = "github.com/inference-sim/inference-sim/substrate/contracts/plugin"
	out, err := exec.Command("go", "list", "-deps", "-f", "{{if not .Standard}}{{.ImportPath}}{{end}}", "./plugin").Output()
	if err != nil {
		t.Fatalf("go list -deps ./plugin: %v", err)
	}
	deps := strings.Fields(string(out))
	if len(deps) == 0 {
		t.Fatal("go list -deps ./plugin listed nothing; the check processes at least the package itself (X22)")
	}
	for _, dep := range deps {
		if dep != self {
			t.Errorf("contracts/plugin depends on %s; it uses the standard library only (#2888 H1)", dep)
		}
	}
}

// TestPluginChecksImportOnlyWhatSUB1Allows: every plugin module imports the base laws and runs
// the static check (inference-sim/inference-sim#2888 H5), so they bring with them only what
// SUB-1 allows a contracts/conformance package: the standard library, the registration contract
// and, for the analyzer, golang.org/x/tools (with the golang.org/x/mod and golang.org/x/sync
// packages it requires itself). The base laws do not import golang.org/x/tools.
func TestPluginChecksImportOnlyWhatSUB1Allows(t *testing.T) {
	const mod = "github.com/inference-sim/inference-sim/substrate/contracts/"
	for pkg, allowed := range map[string]func(dep string) bool{
		"./conformance/plugintest": func(dep string) bool {
			return dep == mod+"conformance/plugintest" || dep == mod+"plugin"
		},
		"./conformance/plugincheck/...": func(dep string) bool {
			return strings.HasPrefix(dep, mod+"conformance/plugincheck") || strings.HasPrefix(dep, "golang.org/x/tools/") ||
				strings.HasPrefix(dep, "golang.org/x/mod/") || strings.HasPrefix(dep, "golang.org/x/sync/")
		},
	} {
		out, err := exec.Command("go", "list", "-deps", "-f", "{{if not .Standard}}{{.ImportPath}}{{end}}", pkg).Output()
		if err != nil {
			t.Fatalf("go list -deps %s: %v", pkg, err)
		}
		deps := strings.Fields(string(out))
		if len(deps) == 0 {
			t.Fatalf("go list -deps %s listed nothing; the check processes at least the package itself (X22)", pkg)
		}
		for _, dep := range deps {
			if !allowed(dep) {
				t.Errorf("%s depends on %s; SUB-1 allows a contracts/conformance package only the standard library, other contracts and golang.org/x/tools (#2888 H5)", pkg, dep)
			}
		}
	}
}

// TestControlLoopImportsOnlyThePluginLayer: a control loop imports the control-loop contract and
// runs its conformance suite (inference-sim/inference-sim#2826 H1), so they bring with them only
// the standard library and the shared plugin layer they build on (#2888): the contract imports
// contracts/plugin, and the suite also the contract and the base laws. Neither imports the
// simulator.
func TestControlLoopImportsOnlyThePluginLayer(t *testing.T) {
	const mod = "github.com/inference-sim/inference-sim/substrate/contracts/"
	for pkg, allowed := range map[string][]string{
		"./controlloop":                 {"controlloop", "plugin"},
		"./conformance/controllooptest": {"conformance/controllooptest", "controlloop", "plugin", "conformance/plugintest"},
	} {
		out, err := exec.Command("go", "list", "-deps", "-f", "{{if not .Standard}}{{.ImportPath}}{{end}}", pkg).Output()
		if err != nil {
			t.Fatalf("go list -deps %s: %v", pkg, err)
		}
		deps := strings.Fields(string(out))
		if len(deps) == 0 {
			t.Fatalf("go list -deps %s listed nothing; the check processes at least the package itself (X22)", pkg)
		}
		for _, dep := range deps {
			ok := false
			for _, a := range allowed {
				ok = ok || dep == mod+a
			}
			if !ok {
				t.Errorf("%s depends on %s; it uses only the standard library and the plugin layer (#2826 H1)", pkg, dep)
			}
		}
	}
}

// TestControlLoopConfigDoesNotLinkTheContract: stock blis reads a deployment's control-loop list
// (inference-sim/inference-sim#2826 H5) through controlloopconfig, so the package does not
// import the control-loop contract, whose initializer declares its seam: a binary that only
// reads the list declares no seam it does not host. It imports no simulator package either.
func TestControlLoopConfigDoesNotLinkTheContract(t *testing.T) {
	const mod = "github.com/inference-sim/inference-sim/"
	out, err := exec.Command("go", "list", "-deps", "-f", "{{if not .Standard}}{{.ImportPath}}{{end}}", "./controlloop/controlloopconfig").Output()
	if err != nil {
		t.Fatalf("go list -deps ./controlloop/controlloopconfig: %v", err)
	}
	deps := strings.Fields(string(out))
	if len(deps) == 0 {
		t.Fatal("go list -deps listed nothing; the check processes at least the package itself (X22)")
	}
	for _, dep := range deps {
		if dep == mod+"substrate/contracts/controlloop" || strings.HasPrefix(dep, mod+"sim") || strings.HasPrefix(dep, mod+"cmd") {
			t.Errorf("controlloopconfig depends on %s; it reads the list without linking the contract or the simulator (#2826 H5)", dep)
		}
	}
}
