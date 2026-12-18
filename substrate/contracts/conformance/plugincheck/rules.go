package plugincheck

import (
	"go/ast"
	"go/token"
	"go/types"

	"golang.org/x/tools/go/analysis"
)

func set(names ...string) map[string]bool {
	m := make(map[string]bool, len(names))
	for _, n := range names {
		m[n] = true
	}
	return m
}

// initFindings holds a plugin package's initializers to registering (#2888 H1). work are the
// findings of initializers that do work, which a package of the same module that imports this
// one also reports (pkgFact.NotStatic).
func initFindings(pass *analysis.Pass, files []*ast.File) (out, work []finding) {
	for _, f := range files {
		allowed := map[*ast.CallExpr]bool{} // the Register calls that are statements of an init function
		for _, d := range f.Decls {
			switch d := d.(type) {
			case *ast.FuncDecl:
				if d.Recv != nil || d.Name.Name != "init" || d.Body == nil {
					continue
				}
				for _, st := range d.Body.List {
					if es, ok := st.(*ast.ExprStmt); ok {
						if c, ok := es.X.(*ast.CallExpr); ok && isRegister(pass, c) {
							allowed[c] = true
						}
					}
					if !onlyRegisters(pass, st) {
						f := finding{st.Pos(), "init: an init function of a plugin package does nothing but call Seam.Register with static arguments (#2888 H1)"}
						out, work = append(out, f), append(work, f)
					}
				}
			case *ast.GenDecl:
				if d.Tok != token.VAR {
					continue
				}
				for _, s := range d.Specs {
					for _, v := range s.(*ast.ValueSpec).Values {
						if !static(pass, v) {
							f := finding{v.Pos(), "init: a package-level variable of a plugin package is initialized with work; its initializer is static (#2888 H1)"}
							out, work = append(out, f), append(work, f)
						}
					}
				}
			}
		}
		called := map[*ast.SelectorExpr]bool{}
		ast.Inspect(f, func(n ast.Node) bool {
			c, ok := n.(*ast.CallExpr)
			if !ok || !isRegister(pass, c) {
				return true
			}
			called[ast.Unparen(c.Fun).(*ast.SelectorExpr)] = true
			if !allowed[c] {
				out = append(out, finding{c.Pos(), "init: Seam.Register is called only as a statement of an init function, at program start (#2888 H1)"})
			}
			return true
		})
		ast.Inspect(f, func(n ast.Node) bool {
			if sel, ok := n.(*ast.SelectorExpr); ok && !called[sel] && isRegisterSel(pass, sel) {
				out = append(out, finding{sel.Pos(), "init: Seam.Register is taken as a value; it is called only as a statement of an init function (#2888 H1)"})
			}
			return true
		})
	}
	return out, work
}

// onlyRegisters reports whether st is a call of Seam.Register with static arguments.
func onlyRegisters(pass *analysis.Pass, st ast.Stmt) bool {
	es, ok := st.(*ast.ExprStmt)
	if !ok {
		return false
	}
	c, ok := es.X.(*ast.CallExpr)
	if !ok || !isRegister(pass, c) {
		return false
	}
	sel := ast.Unparen(c.Fun).(*ast.SelectorExpr)
	if !static(pass, sel.X) {
		return false
	}
	for _, a := range c.Args {
		if !static(pass, a) {
			return false
		}
	}
	return true
}

// pureBuiltins are the builtins a static expression may call.
var pureBuiltins = set("len", "cap", "min", "max", "complex", "real", "imag", "new", "make")

// static reports whether evaluating e does no work beyond building a value (package doc).
func static(pass *analysis.Pass, e ast.Expr) bool {
	switch e := e.(type) {
	case nil:
		return true
	case *ast.BasicLit, *ast.Ident, *ast.FuncLit:
		return true
	case *ast.ParenExpr:
		return static(pass, e.X)
	case *ast.SelectorExpr:
		if id, ok := e.X.(*ast.Ident); ok {
			if _, pkg := pass.TypesInfo.Uses[id].(*types.PkgName); pkg {
				return true
			}
		}
		return static(pass, e.X)
	case *ast.StarExpr:
		return static(pass, e.X)
	case *ast.UnaryExpr:
		return e.Op != token.ARROW && static(pass, e.X)
	case *ast.BinaryExpr:
		return static(pass, e.X) && static(pass, e.Y)
	case *ast.IndexExpr:
		return static(pass, e.X) && static(pass, e.Index)
	case *ast.IndexListExpr:
		return static(pass, e.X)
	case *ast.SliceExpr:
		return static(pass, e.X) && static(pass, e.Low) && static(pass, e.High) && static(pass, e.Max)
	case *ast.TypeAssertExpr:
		return static(pass, e.X)
	case *ast.CompositeLit:
		for _, el := range e.Elts {
			if kv, ok := el.(*ast.KeyValueExpr); ok {
				if _, field := kv.Key.(*ast.Ident); !field && !static(pass, kv.Key) {
					return false
				}
				el = kv.Value
			}
			if !static(pass, el) {
				return false
			}
		}
		return true
	case *ast.CallExpr:
		if tv, ok := pass.TypesInfo.Types[e.Fun]; ok && tv.IsType() {
			return allStatic(pass, e.Args) // a conversion
		}
		fun := ast.Unparen(e.Fun)
		var id *ast.Ident
		switch f := fun.(type) {
		case *ast.Ident:
			id = f
		case *ast.SelectorExpr:
			id = f.Sel
		}
		if id == nil {
			return false
		}
		switch o := pass.TypesInfo.Uses[id].(type) {
		case *types.Builtin:
			return pureBuiltins[o.Name()] && allStatic(pass, e.Args)
		case *types.Func:
			return o.Pkg() != nil && o.Pkg().Path() == "errors" && o.Name() == "New" && allStatic(pass, e.Args)
		}
		return false
	}
	return false
}

func allStatic(pass *analysis.Pass, es []ast.Expr) bool {
	for _, e := range es {
		if !static(pass, e) {
			return false
		}
	}
	return true
}
