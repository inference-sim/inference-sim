package latencykernel

import (
	"go/ast"
	"go/parser"
	"go/token"
	"io/fs"
	"path/filepath"
	"strings"
	"testing"
)

// X2, X3, SUB-6: an engine's rule for where its MoE dispatches does not live in the cost model.
// Whether expert parallelism is on decides which ranks the MoE spans and whether its dispatch
// runs only inside an engine's lowering, which states the answer in Plan.Collectives. The kernel
// reads the plan. This test reads every non-test source file under substrate/kernel and fails
// where one reads the pool's expert-parallel switch, so the rule cannot come back into shared
// code under another name.
func TestTheCostModelDoesNotReadTheExpertParallelSwitch(t *testing.T) {
	fset := token.NewFileSet()
	var found []string
	err := filepath.WalkDir(".", func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
			return err
		}
		f, err := parser.ParseFile(fset, path, nil, 0)
		if err != nil {
			return err
		}
		ast.Inspect(f, func(n ast.Node) bool {
			if s, ok := n.(*ast.SelectorExpr); ok && s.Sel.Name == "EnableExpertParallel" {
				found = append(found, fset.Position(s.Pos()).String())
			}
			return true
		})
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, at := range found {
		t.Errorf("%s reads EnableExpertParallel: which ranks an MoE spans and whether it dispatches "+
			"are the engine's to state (Plan.Collectives), never the cost model's to derive", at)
	}
}

// SUB-6, X3: how many pages a request holds in a window ring and how an engine packs KV cache
// layers into groups are its KV manager's rules. The kernel reads the pages the plan states
// (Plan.Cache.WindowHolds) and the engine's answers to its requests to group layers
// (Inputs.KVGrouping), and calls neither rule. The one place it names the grouping rule is the
// wrapper that forwards the interface (rulespanic.go, GroupWith).
func TestTheCostModelCallsNoKVManagerRule(t *testing.T) {
	allowed := map[string]map[string]bool{
		"WindowPagesPerRequest": {"rulespanic.go": true},
		"KVCacheGroups":         {"rulespanic.go": true},
	}
	fset := token.NewFileSet()
	err := filepath.WalkDir(".", func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
			return err
		}
		f, err := parser.ParseFile(fset, path, nil, 0)
		if err != nil {
			return err
		}
		ast.Inspect(f, func(n ast.Node) bool {
			if s, ok := n.(*ast.SelectorExpr); ok {
				if files, rule := allowed[s.Sel.Name]; rule && !files[filepath.Base(path)] {
					t.Errorf("%s calls %s: the engine's KV manager rule is the engine's to apply "+
						"(Plan.Cache.WindowHolds, Inputs.KVGrouping), never the cost model's", fset.Position(s.Pos()), s.Sel.Name)
				}
			}
			return true
		})
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

// SUB-6: the engine's rules reach the cost model as the plan and as answers to its requests, never
// as a value it calls. Inputs.Rules is the engine adapter's, carried through the kernel's inputs;
// only the loader that assembles them (open.go) names it.
func TestTheCostModelReadsNoRulesFromItsInputs(t *testing.T) {
	fset := token.NewFileSet()
	err := filepath.WalkDir(".", func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") ||
			filepath.Base(path) == "open.go" {
			return err
		}
		f, err := parser.ParseFile(fset, path, nil, 0)
		if err != nil {
			return err
		}
		ast.Inspect(f, func(n ast.Node) bool {
			if s, ok := n.(*ast.SelectorExpr); ok && s.Sel.Name == "Rules" {
				t.Errorf("%s reads %s: the engine's rules are the adapter's to apply, and reach the "+
					"cost model as plan fields and as KVGrouping answers", fset.Position(s.Pos()), s.Sel.Name)
			}
			return true
		})
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
}
