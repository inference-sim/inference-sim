package plugincheck_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"golang.org/x/tools/go/analysis/analysistest"
	// The stub module of TestADependencyIsJudgedFunctionByFunction imports these; importing
	// them here makes go test put them in the module cache, which the stub reads with
	// GOPROXY=off.
	_ "gonum.org/v1/gonum/mat"
	_ "gonum.org/v1/gonum/stat"

	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/plugincheck"
)

// Each known-bad fixture under testdata/src/example.com breaks one rule, and each of its uses is
// found at the line its want comment names, and nothing else is (analysistest fails on a
// finding no comment expects): clock, goroutine, randomness, fileio and initwork. viahelper's
// findings are in the packages it imports, two levels down, and are reported at its import.
// good keeps every rule while it imports packages of this repository and of the router fork
// that break them, which the boundary does not scan; unregistered breaks them but registers
// nothing, so nothing reaches it. reflected converts values whose fields, elements, keys and
// pointees have a dependency's methods that fmt and encoding/json call through reflection
// (#3101); reflectedeach does so once for each such method; reflectgen's own such methods gain
// their effects during the fixpoint, after its conversion is first judged; and reflectgood
// converts values whose such methods reach nothing refused, are reached only through an
// unexported field or a channel, or share only a name with one.
func TestEachRuleHasAKnownBadFixture(t *testing.T) {
	analysistest.Run(t, analysistest.TestData(), plugincheck.Analyzer,
		"example.com/good", "example.com/clock", "example.com/goroutine", "example.com/random",
		"example.com/fileio", "example.com/initwork", "example.com/viahelper", "example.com/iface", "example.com/hostenv", "example.com/unchecked",
		"example.com/inithelper", "example.com/initvia", "example.com/convert", "example.com/reflected",
		"example.com/reflectgood", "example.com/reflectedeach", "example.com/reflectgen")
}

func TestTheBoundaryStopsAtTheStandardLibraryThisRepositoryAndTheRouterFork(t *testing.T) {
	for _, c := range []struct {
		path, module string
		want         bool
	}{
		{"time", "", true},
		{"net/http", "", true},
		{"github.com/inference-sim/inference-sim/sim/cluster", "github.com/inference-sim/inference-sim", true},
		{"github.com/inference-sim/inference-sim/sim/cluster", "", true},
		{"github.com/llm-d/llm-d-router/pkg/epp", "github.com/llm-d/llm-d-router", true},
		{"github.com/inference-sim/inference-sim-plugins/loop", "github.com/inference-sim/inference-sim-plugins", false},
		{"github.com/llm-d/llm-d-router-extras", "", false},
		{"example.com/plugin", "", false},
		{"gonum.org/v1/gonum/stat", "gonum.org/v1/gonum", false},
		// A plugin module whose path has no dot is checked when the driver names its module.
		{"myplugin/loop", "myplugin", false},
		{"myplugin", "myplugin", false},
	} {
		if got := plugincheck.Stops(c.path, c.module); got != c.want {
			t.Errorf("Stops(%q, %q) = %v, want %v", c.path, c.module, got, c.want)
		}
	}
}

// TestADependencyIsJudgedFunctionByFunction runs the check in module mode over a module that uses
// gonum, BLIS's own statistics dependency, at the version this repository requires: stat.Mean
// reaches nothing refused, although other gonum packages stat imports start goroutines and
// print, so a plugin may call it; (*mat.Dense).Mul reaches blas/gonum's parallel Dgemm, which
// reads GOMAXPROCS and starts goroutines, through the package variable blas64 holds the
// implementation in, and the first of those uses is named. It runs
// for the host and for linux/amd64, where gonum's vector kernels are assembly (checked to make no
// system call or outside call).
func TestADependencyIsJudgedFunctionByFunction(t *testing.T) {
	// The module requires only the gonum this repository requires, at the same go version, so
	// it needs no module the substrate's own build has not put in the module cache: the test
	// runs with GOPROXY=off, and a job that tests only ./substrate/... downloads only what the
	// substrate imports (the repository's other requirements, such as the router fork's, are
	// not there).
	root := filepath.Join("..", "..", "..", "..")
	mod, err := os.ReadFile(filepath.Join(root, "go.mod"))
	if err != nil {
		t.Fatal(err)
	}
	sum, err := os.ReadFile(filepath.Join(root, "go.sum"))
	if err != nil {
		t.Fatal(err)
	}
	var goLine, gonum string
	for _, line := range strings.Split(string(mod), "\n") {
		fields := strings.Fields(line)
		switch {
		case len(fields) == 2 && fields[0] == "go":
			goLine = line
		case len(fields) >= 2 && fields[0] == "gonum.org/v1/gonum":
			gonum = fields[1]
		case len(fields) >= 3 && fields[0] == "require" && fields[1] == "gonum.org/v1/gonum":
			gonum = fields[2]
		}
	}
	if !strings.HasPrefix(string(mod), "module github.com/inference-sim/inference-sim\n") || goLine == "" || gonum == "" {
		t.Fatalf("go.mod is not this module's, or names no go version or no gonum: go %q, gonum %q", goLine, gonum)
	}
	dir := t.TempDir()
	files := map[string]string{
		"go.mod": "module example.com/statplugin\n\n" + goLine + "\n\nrequire gonum.org/v1/gonum " + gonum + "\n",
		"go.sum": string(sum),
		"mean/mean.go": `package mean // want package:"[)] checked[}]"

import "gonum.org/v1/gonum/stat"

func Mean(x []float64) float64 { return stat.Mean(x, nil) }
`,
		"mul/mul.go": `package mul // want package:"[)] checked[}]"

import "gonum.org/v1/gonum/mat"

func Mul(a, b *mat.Dense) *mat.Dense { // want Mul:"reaches gonum.org/v1/gonum/blas/gonum/dgemm.go:[0-9]+:[0-9]+: host environment: runtime.GOMAXPROCS"
	var c mat.Dense
	c.Mul(a, b) // want ` + "`" + `dependency: \(\*gonum.org/v1/gonum/mat.Dense\).Mul reaches gonum.org/v1/gonum/blas/gonum/dgemm.go:[0-9]+:[0-9]+: host environment: runtime.GOMAXPROCS.*gonum/blas/blas64.blas64` + "` `" + `dependency: converting \*gonum.org/v1/gonum/mat.Dense to an interface` + "`" + `
	return &c
}
`,
	}
	for name, body := range files {
		if err := os.MkdirAll(filepath.Join(dir, filepath.Dir(name)), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("GOFLAGS", "-mod=mod")
	for _, goarch := range []string{"", "amd64"} {
		t.Run("GOARCH="+goarch, func(t *testing.T) {
			if goarch != "" {
				t.Setenv("GOOS", "linux")
				t.Setenv("GOARCH", goarch)
				t.Setenv("CGO_ENABLED", "0")
			}
			analysistest.Run(t, dir, plugincheck.Analyzer, "example.com/statplugin/...")
		})
	}
}
