// Package plugincheck is the static check a plugin module runs over its own packages
// (inference-sim/inference-sim#2888, hole H5), as the router fork's hosting lint and BLIS's own
// unnamed-randomness check (DEV-6) do for code BLIS builds. Analyzer is a go/analysis analyzer;
// cmd/plugincheck runs it:
//
//	go run github.com/inference-sim/inference-sim/substrate/contracts/conformance/plugincheck/cmd/plugincheck ./...
//
// EXPERIMENTAL. This package is not yet stable API. Under #2888 H6 it is outside the
// API-compatibility check of the contracts/ packages against the last substrate tag (SUB-1,
// substrate/tools/prcheck) until a maintainer graduates it with the first seam built on it.
//
// # Boundary
//
// Every package the check is run on is within the plugin: run it over the plugin module's own
// packages (./...), or over those that go into the plugin binary. It does not look for the
// packages that register plugins first, since what registers cannot be decided statically: a
// Seam held in an interface, or reached through reflection, registers as well as one named
// directly. Their dependencies are judged function by function, through facts, and the check
// stops at packages of this repository (github.com/inference-sim/inference-sim) and of the
// router fork (github.com/llm-d/llm-d-router), which it trusts, and at the standard library,
// which it judges by a table (see Stops). Test files, and a test binary's generated main
// package, are not checked: they are not linked into a plugin binary.
//
// A function, method or package-level variable of a dependency carries a fact when it reaches
// a refused use: written in it, or in a function it calls or refers to, statically, at any
// depth. A use of one from a checked package is reported there, naming the first refused use
// and the chain to it, so a plugin may call gonum's stat.Mean although other functions of gonum
// start goroutines. Calls the check cannot resolve statically are judged where their target
// becomes reachable. A function value is judged where it is taken (a function's name, a method
// value, a closure), and a variable holding one carries the fact of every value stored in it. An
// interface method call is judged where the value is converted to an interface: a value whose
// type has a method that reaches a refused use is refused when converted, as when it is a type
// argument, since what holds it can call that method. So no call is followed by name alone.
// What reflect would call is refused at reflect itself, but for the methods the standard
// library's reflection calls on the values within a converted value
// (inference-sim/inference-sim#3101). A value is refused too when a type its exported fields,
// array and slice elements, map keys and values and pointees lead to, at any depth, has a method
// that reaches a refused use among those of the interfaces these reflectors test values for,
// matched by name and signature: fmt's Stringer, GoStringer, Formatter and error; encoding's
// text and binary marshalers and unmarshalers and its TextAppender; encoding/json's Marshaler
// and Unmarshaler, and IsZero, which it calls for an omitzero field; encoding/xml's marshalers
// and unmarshalers of elements and attributes; encoding/gob's GobEncoder and GobDecoder; and,
// under GOEXPERIMENT=jsonv2, encoding/json/v2's MarshalerTo and UnmarshalerFrom. Those methods
// are judged on the pointer method set of each type within the value, as a reflector can call
// them on a value it addresses or makes (encoding/json's decoder does): for a field of a value
// that is not addressable, on which fmt and encoding/json's encoder call only value methods, this
// is an over-approximation. The converted value's own pointer methods are judged when it is a
// pointer (to any depth, or of a named pointer type) and when it is a type argument, whose
// address generic code can take. An unexported field is not followed (reflection can neither
// call a method on a value read through one nor convert it to an interface), but for an embedded
// unexported struct, whose exported fields reflection reaches as the outer value's. Nor are a
// channel's elements, which none of these reflectors receives, nor the dynamic values of
// interfaces and functions, judged where they are made. The methods text/template and
// html/template call by a template's name for them are not judged.
//
// # Rules
//
// In every package within the boundary, the check refuses a use (a call or a function value) of:
//
//   - clock: a read of the wall clock or a wait on it: time.Now, Since, Until, Sleep, After,
//     AfterFunc, Tick, NewTimer and NewTicker; context.WithTimeout, WithDeadline and their Cause
//     forms; log and log/slog, which stamp each line with it.
//   - goroutine: a go statement; (*sync.WaitGroup).Go, context.AfterFunc, runtime.SetFinalizer
//     and runtime.AddCleanup, which run a function on another goroutine.
//   - randomness: randomness not drawn from the streams BLIS hands the plugin (plugin.Streams):
//     every function and variable of math/rand and math/rand/v2 but NewZipf (which wraps a stream
//     it is passed), as DEV-6's check does, all of crypto/rand, hash/maphash (a zero Hash seeds
//     itself at random) and uuid. The methods of a *rand.Rand are allowed: a stream is one.
//   - file or network access: the functions of net, net/http and net/textproto but their pure
//     helpers (net.ParseIP, ParseCIDR, SplitHostPort, JoinHostPort, http.StatusText, ...), and
//     all of the other net packages but net/url and net/netip, of os/exec, os/user, syscall,
//     crypto/tls, crypto/x509 (the host's certificates), log/syslog and mime (the host's tables);
//     in os, everything but os.Stderr (diagnostics; standard output carries the Result, INV-6),
//     its error values and predicates and the methods of a *File; io/ioutil's and path/filepath's
//     file functions; the ParseFiles and ParseGlob of text/template and html/template;
//     archive/zip.OpenReader; the Open functions of debug/elf, macho, pe and plan9obj, and
//     debug/buildinfo.ReadFile; fmt.Print, Printf, Println, Scan, Scanf and Scanln.
//   - host environment: the environment, the host's name, the process's IDs and arguments,
//     os.Exit, and the runtime's view of the host (runtime.GOMAXPROCS, NumCPU, ...), all
//     inputs a run would then depend on (INV-6); and the host's local time zone, read from its
//     zone files: time.LoadLocation, time.Local, (time.Time).Local, time.Unix, UnixMilli and
//     UnixMicro (a time in the local zone) and time.Parse (which can resolve a zone abbreviation
//     against it).
//   - unchecked code: a //go:linkname directive, a function declared without a body and a
//     file that is not Go source (assembly, C), which the check cannot see; and the methods of
//     reflect that call a method chosen at run time (Value.Call, CallSlice, Method,
//     MethodByName, and Type.Method and MethodByName). In a dependency, assembly is taken to
//     compute only when no instruction of it makes a system call or a call the check cannot
//     follow (gonum's vector kernels); a //go:linkname binding never is.
//   - standard library: any function, method or variable of a standard-library package the
//     table does not list (stdlib.go). The table lists the packages that are allowed whole, those
//     allowed but for the members above, and those refused but for listed members: a package it
//     has not reviewed, such as one a later Go release adds, is refused until it has been.
//
// Types and constants are always allowed: naming one does nothing.
//
// The check also holds every package within the boundary to its initializers registering and
// nothing else (#2888 H1: a plugin's package initializers do nothing but register):
//
//   - init: every statement of an init function is a call of Seam.Register whose receiver and
//     arguments are static; Seam.Register is called there and nowhere else (not in another
//     function, a function literal or a variable's initializer), and is never taken as a value;
//     a Seam is never converted to an interface, through which it could register elsewhere.
//   - init: every package-level variable's initializer is static.
//   - init: an import of a package whose initializers, or those of what it imports, reach a
//     refused use (run at program start, whatever the plugin later does); and an import of a
//     package of the same module whose initializers do work, which is reported at the import
//     when that package itself is not checked.
//
// A dependency of another module may do work in its initializers (gonum builds tables); only a
// refused use they reach is refused. A dependency of another module that registers a plugin of
// its own is reported at its import when that plugin reaches a refused use.
//
// An expression is static when evaluating it does no work beyond building a value: a literal; a
// name of a constant, variable, function or type; a function literal (its body runs later and is
// checked by the other rules); a composite literal, an operator, an index, a slice, a field or a
// conversion over static operands; a call of the builtins len, cap, min, max, complex, real,
// imag, new and make; or errors.New. Any other call, and a receive, is work.
package plugincheck

import (
	"go/ast"
	"go/token"
	"go/types"
	"path/filepath"
	"sort"
	"strings"

	"golang.org/x/tools/go/analysis"
	"golang.org/x/tools/go/ssa"
)

// pluginPkg is the registration contract whose Seam the init rules read.
const pluginPkg = "github.com/inference-sim/inference-sim/substrate/contracts/plugin"

// stopAt are the module paths at which the boundary stops, besides the standard library.
var stopAt = []string{"github.com/inference-sim/inference-sim", "github.com/llm-d/llm-d-router"}

// Analyzer is the static check.
var Analyzer = &analysis.Analyzer{
	Name:      "plugincheck",
	Doc:       "refuse a wall-clock read, a goroutine, unnamed randomness, file or network access, host input, unchecked code, and initializers that do more than register, in plugin packages and the dependency functions they reach (inference-sim#2888 H5)",
	URL:       "https://github.com/inference-sim/inference-sim/issues/2888",
	Run:       run,
	FactTypes: []analysis.Fact{new(effect), new(pkgFact)},
}

// Stops reports whether the boundary stops at the package path of the module module: this
// repository, the router fork or the standard library. module is the package's module path,
// "" when the package belongs to none: the standard library under the go command, which a
// package outside any module is also taken to be when its path's first element has no dot (a
// driver in GOPATH mode, such as analysistest's, names no module). So a plugin module whose own
// path has no dot, such as "myplugin", is checked when the driver names its module, as the go
// command's does.
func Stops(path, module string) bool {
	if module == "" {
		first, _, _ := strings.Cut(path, "/")
		if !strings.Contains(first, ".") {
			return true
		}
		module = path
	}
	for _, p := range stopAt {
		if module == p || strings.HasPrefix(module, p+"/") {
			return true
		}
	}
	return false
}

type finding struct {
	pos token.Pos
	msg string
}

// class is how the check treats a package's objects.
type class int

const (
	self     class = iota + 1 // the package being checked
	checked                   // another checked package: judged by its facts
	trusted                   // a package of this repository or the router fork: not judged
	standard                  // the standard library: judged by the table (stdlib.go)
)

type checker struct {
	pass    *analysis.Pass
	files   []*ast.File // the package's files but its tests
	module  string
	classes map[*types.Package]class
}

// class classes pkg. A package that exported a pkgFact was checked; one that did not is of a
// module the boundary stops at or of the standard library, told apart by its path.
func (c *checker) class(pkg *types.Package) class {
	if pkg == c.pass.Pkg {
		return self
	}
	if cl, ok := c.classes[pkg]; ok {
		return cl
	}
	cl := standard
	var f pkgFact
	switch {
	case c.pass.ImportPackageFact(pkg, &f):
		cl = checked
	case inStopModule(pkg.Path()):
		cl = trusted
	}
	c.classes[pkg] = cl
	return cl
}

func inStopModule(path string) bool {
	for _, p := range stopAt {
		if path == p || strings.HasPrefix(path, p+"/") {
			return true
		}
	}
	return false
}

func run(pass *analysis.Pass) (any, error) {
	module := ""
	if pass.Module != nil {
		module = pass.Module.Path
	}
	if Stops(pass.Pkg.Path(), module) || strings.HasSuffix(pass.Pkg.Path(), ".test") {
		return nil, nil // a test binary's generated main package is not linked into a plugin binary
	}
	c := &checker{pass: pass, module: module, classes: map[*types.Package]class{}}
	for _, f := range pass.Files {
		if !strings.HasSuffix(pass.Fset.File(f.Pos()).Name(), "_test.go") {
			c.files = append(c.files, f)
		}
	}
	eff := newEffects(c)
	eff.export()

	var out []finding
	out = append(out, c.direct()...)
	initOut, work := initFindings(pass, c.files)
	out = append(out, initOut...)
	out = append(out, c.conversions(eff)...)

	fact := &pkgFact{Module: module}
	if ie := eff.initEffect(); ie != nil {
		fact.Init = ie.describe()
	}
	if eff.registers != nil {
		fact.Registers = eff.registers.describe()
	}
	if len(work) > 0 {
		fact.NotStatic = c.site(work[0].pos, work[0].msg)
	}
	imports := map[string]*types.Package{}
	for _, p := range pass.Pkg.Imports() {
		imports[p.Path()] = p
	}
	for _, file := range c.files {
		for _, spec := range file.Imports {
			path := strings.Trim(spec.Path.Value, `"`)
			p := imports[path]
			var f pkgFact
			if p == nil || !pass.ImportPackageFact(p, &f) {
				continue
			}
			if f.Init != "" {
				out = append(out, finding{spec.Pos(), "init: importing " + path + " runs initializers at program start that reach " + f.Init + "; a plugin's initializers, and those of what it imports, do nothing but register (#2888 H1)"})
				if fact.Init == "" {
					fact.Init = f.Init + " (through the import of " + path + ")"
				}
			}
			if f.Registers != "" && f.Module != module {
				out = append(out, finding{spec.Pos(), "dependency: " + path + ", of another module, registers a plugin that reaches " + f.Registers + "; check that module too (#2888 H5)"})
			}
			if f.NotStatic != "" && f.Module == module {
				out = append(out, finding{spec.Pos(), "init: " + path + ", a package of this module, has an initializer that does work: " + f.NotStatic})
			}
		}
	}
	pass.ExportPackageFact(fact)

	sort.SliceStable(out, func(i, j int) bool { return out[i].pos < out[j].pos })
	seen := map[finding]bool{}
	for _, f := range out {
		if !seen[f] {
			seen[f] = true
			pass.Reportf(f.pos, "%s", f.msg)
		}
	}
	return nil, nil
}

// direct are the refused uses written in the package itself.
func (c *checker) direct() []finding {
	pass := c.pass
	var out []finding
	for _, f := range c.files {
		ast.Inspect(f, func(n ast.Node) bool {
			switch n := n.(type) {
			case *ast.GoStmt:
				out = append(out, finding{n.Pos(), "goroutine: a go statement; a plugin runs at a simulated instant on the event loop's one goroutine (#2888 H5)"})
			case *ast.FuncDecl:
				if n.Body == nil {
					out = append(out, finding{n.Pos(), "unchecked code: " + n.Name.Name + " is declared without a body, so it is assembly or bound by //go:linkname, which the check cannot see; a plugin is Go source (#2888 H5)"})
				}
			case *ast.Ident:
				if msg := c.use(pass.TypesInfo.Uses[n]); msg != "" {
					out = append(out, finding{n.Pos(), msg})
				}
			}
			return true
		})
		for _, cg := range f.Comments {
			for _, cm := range cg.List {
				if strings.HasPrefix(cm.Text, "//go:linkname") {
					out = append(out, finding{cm.Pos(), "unchecked code: a //go:linkname directive binds a function the check cannot see; a plugin calls only what it imports (#2888 H5)"})
				}
			}
		}
	}
	if len(c.files) > 0 {
		for _, name := range pass.OtherFiles {
			out = append(out, finding{c.files[0].Package, "unchecked code: " + filepath.Base(name) + " is not Go source (assembly, C or another language), which the check cannot see; a plugin is Go source (#2888 H5)"})
		}
	}
	return out
}

// use is the finding for a use of obj, an object of another package, or "".
func (c *checker) use(obj types.Object) string {
	if obj == nil || obj.Pkg() == nil {
		return ""
	}
	switch c.class(obj.Pkg()) {
	case standard:
		return stdMessage(obj)
	case checked:
		if fn, ok := obj.(*types.Func); ok {
			obj = fn.Origin()
		}
		var eff effect
		if c.pass.ImportObjectFact(obj, &eff) {
			return "dependency: " + fullName(obj) + " reaches " + eff.describe()
		}
	}
	return ""
}

// conversions are the findings of the package's conversions to an interface and its type
// arguments: a value of a type whose methods reach a refused use, converted to an interface or
// handed to generic code, can have those methods called through it, by whatever holds it; and
// reflection can call the methods of the values within it (typ). Only methods declared in other
// packages count, as the package's own are checked where written. A contracts/plugin Seam
// converted to an interface could register outside an init function.
func (c *checker) conversions(eff *effects) []finding {
	var out []finding
	for _, f := range eff.funcs {
		if f.Pkg != eff.pkg {
			continue
		}
		for _, b := range f.Blocks {
			for _, in := range b.Instrs {
				mi, ok := in.(*ssa.MakeInterface)
				if !ok {
					continue
				}
				pos := instrPos(f, mi)
				t := mi.X.Type()
				if isSeam(t) {
					out = append(out, finding{pos, "init: a contracts/plugin Seam is converted to an interface, through which it could register outside an init function; call Register on the Seam itself (#2888 H1)"})
					continue
				}
				if e, where := eff.typ(t, true); e != nil {
					how := "lets its methods be called through it"
					if where != "" {
						how = "lets reflection call the methods of " + where
					}
					out = append(out, finding{pos, "dependency: converting " + t.String() + " to an interface " + how + ", and " + e.describe()})
				}
			}
		}
	}
	for id, inst := range c.pass.TypesInfo.Instances {
		if !c.inFiles(id.Pos()) {
			continue
		}
		for i := range inst.TypeArgs.Len() {
			t := inst.TypeArgs.At(i)
			if e, where := eff.typeArg(t, true); e != nil {
				how := "lets generic code call its methods"
				if where != "" {
					how = "lets generic code call the methods of " + where + ", through reflection"
				}
				out = append(out, finding{id.Pos(), "dependency: the type argument " + t.String() + " " + how + ", and " + e.describe()})
			}
		}
	}
	return out
}

func (c *checker) inFiles(pos token.Pos) bool {
	for _, f := range c.files {
		if f.Pos() <= pos && pos <= f.End() {
			return true
		}
	}
	return false
}

// instrPos is where an instruction is written: its own position, else its first user's, else
// its function's.
func instrPos(f *ssa.Function, v ssa.Instruction) token.Pos {
	if p := v.Pos(); p.IsValid() {
		return p
	}
	if val, ok := v.(ssa.Value); ok {
		if refs := val.Referrers(); refs != nil {
			for _, r := range *refs {
				if p := r.Pos(); p.IsValid() {
					return p
				}
			}
		}
	}
	// An implicit conversion has no position of its own: take the nearest instruction after it
	// in its block that has one.
	if b := v.Block(); b != nil {
		after := false
		for _, in := range b.Instrs {
			if in == v {
				after = true
			} else if p := in.Pos(); after && p.IsValid() {
				return p
			}
		}
	}
	return f.Pos()
}

// isSeam reports whether t is a contracts/plugin Seam or a pointer to one.
func isSeam(t types.Type) bool {
	if p, ok := t.(*types.Pointer); ok {
		t = p.Elem()
	}
	n, ok := t.(*types.Named)
	return ok && n.Obj().Pkg() != nil && n.Obj().Pkg().Path() == pluginPkg && n.Origin().Obj().Name() == "Seam"
}

// isRegister reports whether c calls the Register method of a contracts/plugin Seam.
func isRegister(pass *analysis.Pass, c *ast.CallExpr) bool {
	sel, ok := ast.Unparen(c.Fun).(*ast.SelectorExpr)
	return ok && isRegisterSel(pass, sel)
}

// isRegisterSel reports whether sel names the Register method of a contracts/plugin Seam.
func isRegisterSel(pass *analysis.Pass, sel *ast.SelectorExpr) bool {
	fn, ok := pass.TypesInfo.Uses[sel.Sel].(*types.Func)
	if !ok {
		return false
	}
	fn = fn.Origin()
	if fn.Name() != "Register" || fn.Pkg() == nil || fn.Pkg().Path() != pluginPkg {
		return false
	}
	recv := fn.Type().(*types.Signature).Recv()
	return recv != nil && isSeam(recv.Type())
}
