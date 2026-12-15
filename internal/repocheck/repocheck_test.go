package repocheck

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

const mod = "github.com/inference-sim/inference-sim"

func pkg(dir string, imports ...string) Package {
	p := Package{ImportPath: mod}
	if dir != "" {
		p.ImportPath = mod + "/" + dir
	}
	for _, i := range imports {
		if strings.Contains(i, ".") && !strings.HasPrefix(i, mod) || !strings.Contains(i, "/") {
			p.Imports = append(p.Imports, i)
		} else {
			p.Imports = append(p.Imports, mod+"/"+i)
		}
	}
	return p
}

func TestCheckImportsAcceptsTheAllowedEdges(t *testing.T) {
	pkgs := []Package{
		pkg("sim", "substrate/contracts/engine", "engines/vllm/core"),
		pkg("cmd", "substrate/kernel", "engines/sglang"),
		pkg("substrate/contracts/engine", "fmt"),
		pkg("substrate/catalog", "substrate/contracts/model"),
		pkg("substrate/registry", "substrate/contracts/model"),
		pkg("substrate/kernel", "substrate/contracts/model", "substrate/load"),
		pkg("substrate/load", "substrate/contracts/model"),
		pkg("substrate/validate", "substrate/contracts/model"),
		pkg("substrate", "substrate/contracts/model", "substrate/validate"),
		pkg("substrate/prereg", "substrate/contracts/check", "substrate/ledger"),
		pkg("substrate/prereg/cmd/prereg", "substrate/ledger", "substrate/prereg"),
		pkg("engines/vllm/core", "substrate/contracts/engine", "engines/vllm/internal/x"),
		pkg("engines/vllm/internal/x"),
		pkg("engines/sglang", "substrate/contracts/engine", "github.com/spf13/cobra"),
	}
	if got := CheckImports(mod, pkgs, Table1); len(got) != 0 {
		t.Fatalf("allowed edges reported: %v", got)
	}
}

func TestCheckImportsOnAnEmptyTreeIsClean(t *testing.T) {
	if got := CheckImports(mod, []Package{pkg("sim"), pkg("cmd", "sim")}, Table1); len(got) != 0 {
		t.Fatalf("a tree without substrate/ or engines/ reported: %v", got)
	}
}

func TestCheckImportsCatchesEachBrokenRule(t *testing.T) {
	for _, tc := range []struct {
		name string
		pkgs []Package
		rule string
		want string
	}{
		{"substrate imports an engine (X2)",
			[]Package{pkg("substrate/kernel", "engines/vllm/core")}, "X2", "substrate/kernel"},
		{"substrate root imports an engine (X2)",
			[]Package{pkg("substrate", "engines/sglang")}, "X2", "substrate"},
		{"contracts import a sibling component",
			[]Package{pkg("substrate/contracts/model", "substrate/kernel")}, "X7, Table 1", "substrate/contracts/model"},
		{"catalog imports the loader",
			[]Package{pkg("substrate/catalog", "substrate/load")}, "X7, Table 1", "substrate/catalog"},
		{"a vllm package imports sglang",
			[]Package{pkg("engines/vllm/core", "engines/sglang")}, "an engine module imports no other", "engines/vllm/core"},
		{"an sglang package imports vllm",
			[]Package{pkg("engines/sglang", "engines/vllm/core")}, "an engine module imports no other", "engines/sglang"},
		{"an engine imports a substrate component beyond contracts",
			[]Package{pkg("engines/vllm/core", "substrate/catalog")}, "X7, Table 1", "engines/vllm/core"},
		{"an engine imports the simulator",
			[]Package{pkg("engines/sglang", "sim/cluster")}, "X7, Table 1", "engines/sglang"},
		{"the substrate imports the simulator",
			[]Package{pkg("substrate/kernel", "sim/cluster")}, "X7, Table 1", "substrate/kernel"},
		{"the substrate tools import an engine",
			[]Package{pkg("substrate/tools/prcheck", "engines/vllm/core")}, "X2", "substrate/tools/prcheck"},
		{"the sglang engine imports the cost model",
			[]Package{pkg("engines/sglang", "substrate/kernel")}, "X7, Table 1", "engines/sglang"},
		{"the pre-registrations import the cost model",
			[]Package{pkg("substrate/prereg", "substrate/kernel")}, "X7, Table 1", "substrate/prereg"},
		{"the pre-registrations import an engine (X2)",
			[]Package{pkg("substrate/prereg", "engines/vllm/core")}, "X2", "substrate/prereg"},
		{"the ledger imports the pre-registrations",
			[]Package{pkg("substrate/ledger", "substrate/prereg")}, "X7, Table 1", "substrate/ledger"},
		{"a directory no row owns",
			[]Package{pkg("substrate/newthing")}, "X7, Table 1", "substrate/newthing"},
		{"an engine directory no row owns",
			[]Package{pkg("engines/foo/x")}, "X7, Table 1", "engines/foo/x"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := CheckImports(mod, tc.pkgs, Table1)
			if len(got) != 1 {
				t.Fatalf("want one violation, got %v", got)
			}
			if got[0].Where != tc.want || !strings.Contains(got[0].Rule, tc.rule) {
				t.Fatalf("want %s under %q, got %v", tc.want, tc.rule, got[0])
			}
		})
	}
}

func TestCheckImportsCountsTestImports(t *testing.T) {
	p := pkg("substrate/kernel")
	p.XTestImports = []string{mod + "/engines/vllm/core"}
	if got := CheckImports(mod, []Package{p}, Table1); len(got) != 1 {
		t.Fatalf("an engine import from an external test must be reported, got %v", got)
	}
	q := pkg("substrate/kernel")
	q.TestImports = []string{mod + "/engines/vllm/core"}
	if got := CheckImports(mod, []Package{q}, Table1); len(got) != 1 {
		t.Fatalf("an engine import from an in-package test must be reported, got %v", got)
	}
}

func write(t *testing.T, root, rel, body string) {
	t.Helper()
	path := filepath.Join(root, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestPathReferencesFixtures(t *testing.T) {
	t.Run("no substrate directory is clean", func(t *testing.T) {
		got, err := PathReferences(t.TempDir())
		if err != nil || len(got) != 0 {
			t.Fatalf("got %v, %v", got, err)
		}
	})
	t.Run("a clean substrate is clean", func(t *testing.T) {
		root := t.TempDir()
		write(t, root, "substrate/kernel/k.go", "package kernel\n// the engine contract lives in contracts/engine/\n")
		write(t, root, "substrate/registry/inputs/a.json", `{"engine":"vllm","source":"registry/inputs/x"}`)
		write(t, root, "engines/vllm/x.go", "package vllm\n// substrate/contracts\n")
		got, err := PathReferences(root)
		if err != nil || len(got) != 0 {
			t.Fatalf("got %v, %v", got, err)
		}
	})
	for _, tc := range []struct{ name, rel, body string }{
		{"a go string", "substrate/kernel/k.go", "package kernel\nvar p = \"engines/vllm/core\"\n"},
		{"a yaml value", "substrate/catalog/c.yaml", "path: ../engines/sglang/golden\n"},
		{"a markdown link", "substrate/README.md", "see [x](engines/vllm/README.md)\n"},
		{"a python open", "substrate/tools/t.py", "open('engines/sglang/data.json')\n"},
		{"a line start", "substrate/x.txt", "ok\nengines/vllm\n"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			root := t.TempDir()
			write(t, root, tc.rel, tc.body)
			got, err := PathReferences(root)
			if err != nil || len(got) != 1 || !strings.HasPrefix(got[0].Where, tc.rel+":") || got[0].Rule != "X7" {
				t.Fatalf("got %v, %v", got, err)
			}
		})
	}
	t.Run("a binary file is not read as text", func(t *testing.T) {
		root := t.TempDir()
		write(t, root, "substrate/b.bin", "\x00engines/vllm/x")
		if got, _ := PathReferences(root); len(got) != 0 {
			t.Fatalf("got %v", got)
		}
	})
}

func TestNestedModulesFixture(t *testing.T) {
	root := t.TempDir()
	write(t, root, "go.mod", "module x\n")
	write(t, root, "a/b.go", "package a\n")
	if got, err := NestedModules(root); err != nil || len(got) != 0 {
		t.Fatalf("got %v, %v", got, err)
	}
	write(t, root, "engines/vllm/go.mod", "module y\n")
	got, err := NestedModules(root)
	if err != nil || len(got) != 1 || got[0] != "engines/vllm/go.mod" {
		t.Fatalf("got %v, %v", got, err)
	}
}

func TestModuleZipSizeSumsUncompressedBytes(t *testing.T) {
	root := t.TempDir()
	write(t, root, "go.mod", "module example.com/m\n\ngo 1.21\n")
	write(t, root, "a.go", "package m\n")
	write(t, root, "d/big.txt", strings.Repeat("x", 1<<20))
	got, err := ModuleZipSize(root, "example.com/m")
	if err != nil {
		t.Fatal(err)
	}
	want := int64(len("module example.com/m\n\ngo 1.21\n") + len("package m\n") + 1<<20)
	if got != want {
		t.Fatalf("size %d, want %d", got, want)
	}
}

func TestModuleZipSizeCountsOnlyTrackedModuleFiles(t *testing.T) {
	for _, layout := range []string{"checkout", "separate git directory"} {
		t.Run(layout, func(t *testing.T) {
			root := t.TempDir()
			git := func(args ...string) {
				t.Helper()
				cmd := exec.Command("git", args...)
				cmd.Dir = root
				cmd.Env = []string{"GIT_CONFIG_NOSYSTEM=1", "GIT_CONFIG_GLOBAL=" + os.DevNull}
				if out, err := cmd.CombinedOutput(); err != nil {
					t.Fatalf("git %v: %v\n%s", args, err, out)
				}
			}
			if layout == "checkout" {
				git("init", "-q")
			} else {
				git("init", "-q", "--separate-git-dir", filepath.Join(t.TempDir(), "git"))
			}
			const (
				manifest = "module example.com/m\n\ngo 1.21\n"
				ignore   = "*.pyc\n"
				edited   = "tracked working tree contents"
			)
			write(t, root, "go.mod", manifest)
			write(t, root, ".gitignore", ignore)
			write(t, root, "d/with space.pyc", "initial")
			write(t, root, "vendor/example.com/p/p.go", "package p\n")
			git("add", "-f", ".")

			// Even a tracked file matching an ignore pattern counts, at its current size.
			// An untracked go.mod must not hide it as part of a nested module.
			write(t, root, "d/with space.pyc", edited)
			write(t, root, "d/go.mod", "module example.com/local\n")
			write(t, root, "scripts/__pycache__/local.pyc", "ignored")
			write(t, root, "scratch", "untracked")
			got, err := ModuleZipSize(root, "example.com/m")
			if err != nil {
				t.Fatal(err)
			}
			if want := int64(len(manifest + ignore + edited)); got != want {
				t.Fatalf("size %d, want %d", got, want)
			}
		})
	}
}

func TestModuleZipSizeReportsBrokenCheckout(t *testing.T) {
	root := t.TempDir()
	write(t, root, ".git", "gitdir: missing\n")
	if _, err := ModuleZipSize(root, "example.com/m"); err == nil {
		t.Fatal("a broken Git checkout was measured as an exported directory")
	}
}

func repoRoot(t *testing.T) string {
	t.Helper()
	root, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	return root
}

// TestListPackagesMatchesGoListShape builds a tiny synthetic module and checks the shape
// ListPackages reports: the module path, an in-package test's import counted as TestImports,
// an external test's import of the package under test counted as XTestImports, and the
// directories go list itself never visits (testdata, a dot-prefixed, a "_"-prefixed
// directory, and vendor) left out entirely.
func TestListPackagesMatchesGoListShape(t *testing.T) {
	root := t.TempDir()
	write(t, root, "go.mod", "module example.com/synth\n\ngo 1.21\n")
	write(t, root, "a/a.go", "package a\n\nimport (\n\t\"fmt\"\n\n\t\"example.com/synth/b\"\n)\n\nvar _ = fmt.Sprint\nvar _ = b.B\n")
	write(t, root, "a/a_test.go", "package a\n\nimport \"testing\"\n\nfunc TestA(t *testing.T) {}\n")
	write(t, root, "b/b.go", "package b\n\nconst B = 1\n")
	write(t, root, "b/b_external_test.go", "package b_test\n\nimport (\n\t\"testing\"\n\n\t\"example.com/synth/b\"\n)\n\nfunc TestB(t *testing.T) { _ = b.B }\n")
	write(t, root, "testdata/ignored.go", "package ignored\n")
	write(t, root, ".hidden/ignored.go", "package ignored\n")
	write(t, root, "_private/ignored.go", "package ignored\n")
	write(t, root, "vendor/example.com/forbidden/x.go", "package forbidden\n")

	module, pkgs, err := ListPackages(root)
	if err != nil {
		t.Fatal(err)
	}
	if module != "example.com/synth" {
		t.Fatalf("module = %q, want example.com/synth", module)
	}
	byPath := map[string]Package{}
	for _, p := range pkgs {
		byPath[p.ImportPath] = p
	}
	if len(byPath) != 2 {
		t.Fatalf("got %d packages, want 2 (a, b): %v", len(byPath), pkgs)
	}
	a, ok := byPath["example.com/synth/a"]
	if !ok {
		t.Fatal("no package example.com/synth/a")
	}
	if !containsString(a.Imports, "fmt") || !containsString(a.Imports, "example.com/synth/b") {
		t.Errorf("a.Imports = %v, want fmt and example.com/synth/b", a.Imports)
	}
	if !containsString(a.TestImports, "testing") {
		t.Errorf("a.TestImports = %v, want testing", a.TestImports)
	}
	b, ok := byPath["example.com/synth/b"]
	if !ok {
		t.Fatal("no package example.com/synth/b")
	}
	if !containsString(b.XTestImports, "testing") || !containsString(b.XTestImports, "example.com/synth/b") {
		t.Errorf("b.XTestImports = %v, want testing and example.com/synth/b", b.XTestImports)
	}
}

func containsString(ss []string, s string) bool {
	for _, v := range ss {
		if v == s {
			return true
		}
	}
	return false
}

func TestImportGraphFollowsTable1(t *testing.T) {
	module, pkgs, err := ListPackages(repoRoot(t))
	if err != nil {
		t.Fatal(err)
	}
	if module != mod {
		t.Fatalf("module %q, the fixtures and Table1 assume %q", module, mod)
	}
	for _, v := range CheckImports(module, pkgs, Table1) {
		t.Error(v)
	}
}

func TestNoPathUnderEnginesIsNamedBySubstrate(t *testing.T) {
	got, err := PathReferences(repoRoot(t))
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range got {
		t.Error(v)
	}
}

func TestNoNestedModule(t *testing.T) {
	got, err := NestedModules(repoRoot(t))
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 0 {
		t.Fatalf("SUB-13: one Go module, no nested go.mod; found %v", got)
	}
}

func TestEngineImportSitesFixtures(t *testing.T) {
	const imp = "package x\nimport _ \"" + mod + "/engines/vllm/core\"\n"
	root := t.TempDir()
	if got, err := EngineImportSites(root, mod, EngineSites); err != nil || len(got) != 0 {
		t.Fatalf("a tree without sim/ and cmd/: %v, %v", got, err)
	}
	write(t, root, "cmd/engine_build.go", imp)
	write(t, root, "cmd/sglang_engine.go", strings.ReplaceAll(imp, "vllm/core", "sglang"))
	write(t, root, "cmd/x_test.go", imp)
	write(t, root, "sim/cluster/x_test.go", imp)
	write(t, root, "sim/y.go", "package sim\nimport _ \"fmt\"\nimport _ \""+mod+"/substrate/contracts/engine\"\n")
	if got, err := EngineImportSites(root, mod, EngineSites); err != nil || len(got) != 0 {
		t.Fatalf("the two build sites, tests, and substrate imports are allowed: %v, %v", got, err)
	}
	for _, rel := range []string{"cmd/other.go", "sim/cluster/z.go", "sim/z.go"} {
		r := t.TempDir()
		write(t, r, rel, imp)
		got, err := EngineImportSites(r, mod, EngineSites)
		if err != nil || len(got) != 1 || got[0].Where != rel {
			t.Errorf("%s: got %v, %v", rel, got, err)
		}
	}
	// With the sites list emptied the real build sites are caught: the check does bite.
	if got, _ := EngineImportSites(root, mod, nil); len(got) != 2 {
		t.Errorf("without the allowed sites both build files are findings, got %v", got)
	}
}

func TestEnginesAreImportedOnlyAtTheirBuildSites(t *testing.T) {
	got, err := EngineImportSites(repoRoot(t), mod, EngineSites)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range got {
		t.Error(v)
	}
}

func TestModuleZipIsUnder100MB(t *testing.T) {
	if testing.Short() {
		t.Skip("builds the module zip")
	}
	size, err := ModuleZipSize(repoRoot(t), mod)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("module zip uncompressed: %d bytes (limit %d)", size, ModuleZipLimit)
	if size >= ModuleZipLimit {
		t.Fatalf("SUB-13: module zip is %d bytes uncompressed, limit %d", size, ModuleZipLimit)
	}
}

func TestAnEngineThatImportsTheHostPricerIsFound(t *testing.T) {
	got := CheckNoEngineImportsHostPricer(mod, []Package{
		pkg("engines/sglang/sglangengine", "substrate/contracts/engine/host"),
		pkg("engines/vllm/core", "substrate/contracts/engine"),
		pkg("sim/cluster", "substrate/contracts/engine/host"),
	})
	if len(got) != 1 || got[0].Where != "engines/sglang/sglangengine" {
		t.Fatalf("want exactly the sglang engine package, got %v", got)
	}
}

func TestNoEngineModuleImportsTheHostPricer(t *testing.T) {
	module, pkgs, err := ListPackages(repoRoot(t))
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range CheckNoEngineImportsHostPricer(module, pkgs) {
		t.Error(v)
	}
}
