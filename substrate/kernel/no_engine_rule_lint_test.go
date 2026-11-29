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
