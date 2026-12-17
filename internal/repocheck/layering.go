// Package repocheck holds the checks on the shape of the repository itself: the import graph over
// directories (design Table 1, X2, X7), the path-reference lint of X7, and the module checks of
// SUB-13. They read the tree and `go list`, never the code's behaviour, and they pass trivially
// while a directory they police does not exist, so they can land before the directory does.
package repocheck

import (
	"bufio"
	"fmt"
	"go/build"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Package is the part of `go list -json` the import-graph lint reads.
type Package struct {
	ImportPath   string
	Imports      []string
	TestImports  []string
	XTestImports []string
	Error        *struct{ Err string }
}

// Violation is one finding; Rule says which row of the design it breaks.
type Violation struct {
	Where string
	What  string
	Rule  string
}

func (v Violation) String() string { return fmt.Sprintf("%s: %s (%s)", v.Where, v.What, v.Rule) }

// Component is one directory component of design Table 1: the directories it owns and the
// directories of the module its packages may import besides its own. A pattern ending in "/..."
// is that directory and everything below it; any other pattern is that one package directory.
// A package imports anything outside the module (the standard library, third-party modules, the
// router fork) without a rule here: those edges have their own checks (SUB-1, RTR-3).
type Component struct {
	Name string
	Dirs []string
	May  []string
}

// Table1 is the import column of design Table 1 for the directories that exist or are planned.
// The simulator (every directory outside substrate/ and engines/) may import the whole substrate
// and the engine modules, so it has no row. A directory under substrate/ or engines/ that no row
// owns is a finding: a new directory costs a row, the way a new path costs a class in
// scripts/ci-changes.sh. Tests count as imports, because a check that needs both sides of a
// boundary runs in the simulator's tests (X7).
var Table1 = []Component{
	{"contracts", []string{"substrate/contracts/..."}, nil},
	{"catalog", []string{"substrate/catalog/..."}, []string{"substrate/contracts/..."}},
	{"coefficient registry", []string{"substrate/registry/..."}, []string{"substrate/contracts/..."}},
	{"cost model", []string{"substrate/kernel/..."}, []string{"substrate/contracts/...", "substrate/load/...", "substrate/validate/dataset"}},
	{"validators and loader", []string{"substrate", "substrate/validate/...", "substrate/load/..."}, []string{"substrate/contracts/..."}},
	// The vLLM engine still prices through the cost model: core/kernelmodel and the kerneltests
	// harness import substrate/kernel, and core/vllm's RecordSelected imports substrate/load. The
	// exact package list is held in both directions by engines/vllm/imports_test.go
	// (declaredSubstrateExceptions); this row only keeps the edge from reaching any other component.
	{"engine module vllm", []string{"engines/vllm/..."}, []string{"substrate/contracts/...", "substrate/kernel", "substrate/load/..."}},
	{"engine module sglang", []string{"engines/sglang/..."}, []string{"substrate/contracts/..."}},
	// The ledger and the substrate's own tools are substrate code: they may read any substrate
	// package, and (by having no row for them) nothing of the simulator or an engine.
	{"ledger", []string{"substrate/ledger/..."}, []string{"substrate/contracts/...", "substrate/catalog/...", "substrate/load/...", "substrate/validate/..."}},
	// The calibration pre-registrations read the ledger and the contracts' check vocabulary and
	// nothing else; no other component may import them (their row is the only one naming them).
	{"pre-registrations", []string{"substrate/prereg/..."}, []string{"substrate/contracts/...", "substrate/ledger/..."}},
	// The decision stage reads a Result's contracts and nothing else; the simulator's command reads it.
	{"decision stage", []string{"substrate/decision/..."}, []string{"substrate/contracts/..."}},
	{"substrate tools", []string{"substrate/tools/..."}, []string{"substrate/..."}},
}

func matches(pattern, dir string) bool {
	if base, ok := strings.CutSuffix(pattern, "/..."); ok {
		return dir == base || strings.HasPrefix(dir, base+"/")
	}
	return dir == pattern
}

func matchesAny(patterns []string, dir string) bool {
	for _, p := range patterns {
		if matches(p, dir) {
			return true
		}
	}
	return false
}

func governed(dir string) bool {
	return matches("substrate/...", dir) || matches("engines/...", dir)
}

// ListPackages reads the module path from dir's go.mod and walks the tree below it for every
// package, the way `go list -e -json ./...` reported ImportPath, Imports, TestImports and
// XTestImports — without a subprocess, and so without needing the network or a populated
// module cache to resolve anything. It skips the directories go list itself never visits: a
// name starting with "." or "_", any directory named testdata, and vendor (go list excludes
// vendored packages).
//
// Unlike go list, build.ImportDir only parses each directory's own source for the import
// strings it names; it never resolves where an imported package lives. So a package that
// imports something unresolvable no longer fails here — go build and go vet already catch
// that elsewhere in CI. Package.Error, populated by the old go-list-backed implementation, is
// left unset: nothing outside this function ever read it.
func ListPackages(dir string) (string, []Package, error) {
	module, err := moduleOf(dir)
	if err != nil {
		return "", nil, err
	}
	var pkgs []Package
	walkErr := filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if !d.IsDir() {
			return nil
		}
		if name := d.Name(); path != dir && (strings.HasPrefix(name, ".") || strings.HasPrefix(name, "_") || name == "testdata" || name == "vendor") {
			return filepath.SkipDir
		}
		bp, err := build.ImportDir(path, 0)
		if err != nil {
			if _, ok := err.(*build.NoGoError); ok {
				return nil
			}
			return fmt.Errorf("%s: %w", path, err)
		}
		rel, err := filepath.Rel(dir, path)
		if err != nil {
			return err
		}
		importPath := module
		if rel != "." {
			importPath = module + "/" + filepath.ToSlash(rel)
		}
		pkgs = append(pkgs, Package{
			ImportPath:   importPath,
			Imports:      bp.Imports,
			TestImports:  bp.TestImports,
			XTestImports: bp.XTestImports,
		})
		return nil
	})
	if walkErr != nil {
		return "", nil, walkErr
	}
	return module, pkgs, nil
}

// moduleOf reads the module path from dir/go.mod's "module" line, the way `go list -m`
// reports it, without a subprocess.
func moduleOf(dir string) (string, error) {
	f, err := os.Open(filepath.Join(dir, "go.mod"))
	if err != nil {
		return "", fmt.Errorf("open go.mod: %w", err)
	}
	defer func() { _ = f.Close() }()
	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if rest, ok := strings.CutPrefix(line, "module "); ok {
			return strings.Trim(strings.TrimSpace(rest), `"`), nil
		}
	}
	if err := scanner.Err(); err != nil {
		return "", fmt.Errorf("read go.mod: %w", err)
	}
	return "", fmt.Errorf("%s: no module line", filepath.Join(dir, "go.mod"))
}

// CheckImports returns the packages of the module whose imports break table, sorted.
func CheckImports(module string, pkgs []Package, table []Component) []Violation {
	rel := func(path string) (string, bool) {
		if path == module {
			return ".", true
		}
		return strings.CutPrefix(path, module+"/")
	}
	var out []Violation
	for _, p := range pkgs {
		dir, ok := rel(p.ImportPath)
		if !ok {
			continue
		}
		var comp *Component
		for i := range table {
			if matchesAny(table[i].Dirs, dir) {
				comp = &table[i]
				break
			}
		}
		if comp == nil {
			if governed(dir) {
				out = append(out, Violation{dir, "is in no component of design Table 1; add a row to repocheck.Table1", "X7, Table 1"})
			}
			continue
		}
		seen := map[string]bool{}
		for _, imp := range append(append(append([]string{}, p.Imports...), p.TestImports...), p.XTestImports...) {
			to, ok := rel(imp)
			if !ok || seen[to] || matchesAny(comp.Dirs, to) || matchesAny(comp.May, to) {
				continue
			}
			seen[to] = true
			out = append(out, Violation{dir, fmt.Sprintf("imports %s, which the %s component may not (it may import its own directories and %s)",
				to, comp.Name, mayList(comp)), ruleOf(dir, to)})
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Where != out[j].Where {
			return out[i].Where < out[j].Where
		}
		return out[i].What < out[j].What
	})
	return out
}

func mayList(c *Component) string {
	if len(c.May) == 0 {
		return "nothing else of the module"
	}
	return strings.Join(c.May, ", ")
}

func ruleOf(from, to string) string {
	switch {
	case matches("substrate/...", from) && matches("engines/...", to):
		return "X2: the substrate knows no engine"
	case matches("engines/...", from) && matches("engines/...", to):
		return "Table 1: an engine module imports no other engine module"
	}
	return "X7, Table 1"
}

// HostPricerPackage is the package that holds the simulator's HostPricer (design §6.3). It is
// the simulator's alone: an engine states the identity of its host code in its plan and the
// simulator prices it, so no engine module may hold or import the interface.
const HostPricerPackage = "substrate/contracts/engine/host"

// CheckNoEngineImportsHostPricer returns the packages under engines/ that import HostPricerPackage,
// tests included, sorted.
func CheckNoEngineImportsHostPricer(module string, pkgs []Package) []Violation {
	var out []Violation
	for _, p := range pkgs {
		dir, ok := strings.CutPrefix(p.ImportPath, module+"/")
		if !ok || (dir != "engines" && !strings.HasPrefix(dir, "engines/")) {
			continue
		}
		for _, imp := range append(append(append([]string{}, p.Imports...), p.TestImports...), p.XTestImports...) {
			if to, ok := strings.CutPrefix(imp, module+"/"); ok && (to == HostPricerPackage || strings.HasPrefix(to, HostPricerPackage+"/")) {
				out = append(out, Violation{dir, "imports " + to + ", the simulator's HostPricer", "X30, SIM-21"})
				break
			}
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Where < out[j].Where })
	return out
}
