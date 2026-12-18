package plugincheck

import (
	"fmt"
	"go/ast"
	"go/token"
	"go/types"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"golang.org/x/tools/go/analysis"
	"golang.org/x/tools/go/ssa"
	"golang.org/x/tools/go/types/typeutil"
)

// effect is an object fact: a function, method or package-level variable that reaches a
// refused use (a refused standard-library member, a go statement, unchecked code). A variable
// reaches one when a value stored in it does: a function, a closure or an interface value whose
// methods do.
type effect struct {
	Site string   // the first refused use reached: "path/file.go:line:col: message"
	Via  []string // the functions and variables between the object and the site, outermost first
}

func (*effect) AFact() {}

func (e *effect) String() string { return "reaches " + e.Site }

// maxVia bounds the chain an effect records.
const maxVia = 6

// through is e reached through name.
func (e *effect) through(name string) *effect {
	via := append([]string{name}, e.Via...)
	if len(via) > maxVia {
		via = append(via[:maxVia-1:maxVia-1], "...")
	}
	return &effect{Site: e.Site, Via: via}
}

// describe is e as a diagnostic names it.
func (e *effect) describe() string {
	if len(e.Via) == 0 {
		return e.Site
	}
	return e.Site + " (through " + strings.Join(e.Via, " -> ") + ")"
}

// pkgFact is every checked package's fact. Its presence marks the package as checked: a
// package with no fact is of the standard library or one the boundary stops at.
type pkgFact struct {
	Module    string // the package's module path, as the driver names it ("" for none)
	Init      string // the first refused use its initializers, or those of a package it imports, run
	NotStatic string // the first initializer of the package itself that does work (H1)
	Registers string // the first refused use a plugin the package registers reaches
}

func (*pkgFact) AFact() {}

func (f *pkgFact) String() string {
	if f.Init != "" {
		return "checked; its initializers reach " + f.Init
	}
	return "checked"
}

// effects computes, by fixpoint over the package's SSA form, the effect of each of its
// functions and package-level variables, and the effect its initializers run.
type effects struct {
	c      *checker
	prog   *ssa.Program
	pkg    *ssa.Package
	funcs  []*ssa.Function // every function with a body: source functions, literals, wrappers
	seen   map[*ssa.Function]bool
	fn     map[*ssa.Function]*effect
	global map[*ssa.Global]*effect
	stores map[*ssa.Global][]*ssa.Store // the stores in each of the package's variables
	exempt map[ssa.Instruction]bool     // stores in a package variable, and values used only by them
	nobody map[*types.Func]*effect      // functions declared without a body
	// registers is the first effect of a plugin the package registers: Seam.Register keeps
	// the factory for BLIS to call during a run, so its effect is not one of the initializer
	// that registers it.
	registers *effect
	globals   []*ssa.Global
	// gen counts the effects the package's functions and variables have gained so far. A
	// cached finding that a type reaches nothing (reached) holds only while gen is unchanged:
	// the fixpoint can still give one of the type's methods an effect.
	gen      int
	reachMap [2]typeutil.Map // by foreign: each type's reachEffect
	methMap  [2]typeutil.Map // by foreign: each reached type's methods' reachEffect
}

func newEffects(c *checker) *effects {
	pass := c.pass
	prog := ssa.NewProgram(pass.Fset, ssa.GlobalDebug) // DebugRefs place implicit conversions
	created := map[*types.Package]bool{}
	var create func(p *types.Package)
	create = func(p *types.Package) {
		if created[p] {
			return
		}
		created[p] = true
		for _, q := range p.Imports() {
			create(q)
		}
		prog.CreatePackage(p, nil, nil, true)
	}
	for _, p := range pass.Pkg.Imports() {
		create(p)
	}
	pkg := prog.CreatePackage(pass.Pkg, c.files, pass.TypesInfo, false)
	pkg.Build()
	e := &effects{c: c, prog: prog, pkg: pkg, seen: map[*ssa.Function]bool{}, fn: map[*ssa.Function]*effect{},
		global: map[*ssa.Global]*effect{}, stores: map[*ssa.Global][]*ssa.Store{}, exempt: map[ssa.Instruction]bool{},
		nobody: map[*types.Func]*effect{}}
	e.bodyless()
	var roots []*ssa.Function
	if f := pkg.Func("init"); f != nil {
		roots = append(roots, f)
	}
	for _, file := range c.files {
		for _, d := range file.Decls {
			if fd, ok := d.(*ast.FuncDecl); ok {
				if obj, ok := pass.TypesInfo.Defs[fd.Name].(*types.Func); ok {
					if f := prog.FuncValue(obj); f != nil {
						roots = append(roots, f)
					}
				}
			}
		}
	}
	for _, f := range roots {
		e.add(f)
	}
	for _, m := range pkg.Members {
		if g, ok := m.(*ssa.Global); ok {
			e.globals = append(e.globals, g)
		}
	}
	sort.Slice(e.globals, func(i, j int) bool { return e.globals[i].Pos() < e.globals[j].Pos() })
	e.solve()
	return e
}

// add adds f, its literals and every function with a body it refers to.
func (e *effects) add(f *ssa.Function) {
	if f == nil || e.seen[f] || f.Blocks == nil {
		return
	}
	e.seen[f] = true
	e.funcs = append(e.funcs, f)
	for _, a := range f.AnonFuncs {
		e.add(a)
	}
	for _, b := range f.Blocks {
		for _, in := range b.Instrs {
			if st, ok := in.(*ssa.Store); ok {
				if g := rootGlobal(st.Addr); g != nil && g.Pkg == e.pkg {
					// Storing a value runs nothing: the variable carries the value's effect to
					// whatever reads it.
					e.stores[g] = append(e.stores[g], st)
					e.exempt[st] = true
					for _, v := range []ssa.Value{st.Val, st.Addr} {
						e.exemptIfOnlyStored(v)
					}
				}
			}
			for _, op := range in.Operands(nil) {
				if fn, ok := (*op).(*ssa.Function); ok {
					e.add(fn)
				}
			}
		}
	}
}

// exemptIfOnlyStored exempts the instruction that computes v, and the addresses it is computed
// from, when its every use is exempt.
func (e *effects) exemptIfOnlyStored(v ssa.Value) {
	in, ok := v.(ssa.Instruction)
	if !ok {
		return
	}
	switch v := v.(type) {
	case *ssa.MakeInterface, *ssa.MakeClosure, *ssa.ChangeType, *ssa.ChangeInterface, *ssa.Convert,
		*ssa.FieldAddr, *ssa.IndexAddr: // they build a value or an address and run nothing
	case *ssa.UnOp:
		if v.Op != token.MUL { // a load runs nothing
			return
		}
	default:
		return // a call runs what it calls, wherever its result goes
	}
	refs := v.Referrers()
	if refs == nil {
		return
	}
	for _, r := range *refs {
		if _, ok := r.(*ssa.DebugRef); !ok && !e.exempt[r] {
			return
		}
	}
	e.exempt[in] = true
	switch a := v.(type) {
	case *ssa.FieldAddr:
		e.exemptIfOnlyStored(a.X)
	case *ssa.IndexAddr:
		e.exemptIfOnlyStored(a.X)
	}
}

// unused reports whether nothing but debug information uses v.
func unused(v ssa.Value) bool {
	refs := v.Referrers()
	if refs == nil {
		return false
	}
	for _, r := range *refs {
		if _, ok := r.(*ssa.DebugRef); !ok {
			return false
		}
	}
	return true
}

// isRegisterFunc reports whether f is the Register method of a contracts/plugin Seam.
func isRegisterFunc(f *ssa.Function) bool {
	if f == nil {
		return false
	}
	obj, ok := f.Object().(*types.Func)
	if !ok {
		return false
	}
	obj = obj.Origin()
	recv := obj.Type().(*types.Signature).Recv()
	return obj.Name() == "Register" && obj.Pkg() != nil && obj.Pkg().Path() == pluginPkg && recv != nil && isSeam(recv.Type())
}

// rootGlobal is the package variable an address is within, or nil.
func rootGlobal(v ssa.Value) *ssa.Global {
	for {
		switch a := v.(type) {
		case *ssa.Global:
			return a
		case *ssa.FieldAddr:
			v = a.X
		case *ssa.IndexAddr:
			v = a.X
		default:
			return nil
		}
	}
}

// solve iterates until no function or variable gains an effect. An effect, once found, is kept,
// so the iteration ends; the first one found in instruction order is the one recorded.
func (e *effects) solve() {
	for changed := true; changed; {
		changed = false
		for i := 0; i < len(e.funcs); i++ { // scanning may add wrappers
			f := e.funcs[i]
			if e.fn[f] == nil {
				if eff := e.scan(f); eff != nil {
					e.fn[f], changed = eff, true
					e.gen++
				}
			}
		}
		for _, g := range e.globals {
			if e.global[g] == nil {
				for _, st := range e.stores[g] {
					pos := st.Pos()
					if pos == token.NoPos {
						pos = st.Parent().Pos()
					}
					if pos == token.NoPos {
						pos = g.Pos()
					}
					if eff := e.value(pos, st.Val, map[ssa.Value]bool{}); eff != nil {
						e.global[g], changed = eff, true
						e.gen++
						break
					}
				}
			}
		}
	}
}

// scan returns the first effect f's body reaches, given what is known so far.
func (e *effects) scan(f *ssa.Function) *effect {
	for _, b := range f.Blocks {
		for _, in := range b.Instrs {
			if eff := e.instr(f, in); eff != nil {
				return eff
			}
		}
	}
	return nil
}

func (e *effects) instr(f *ssa.Function, in ssa.Instruction) *effect {
	pos := in.Pos()
	if pos == token.NoPos {
		pos = f.Pos()
	}
	if _, ok := in.(*ssa.Go); ok {
		return &effect{Site: e.c.site(pos, "goroutine: a go statement; a plugin runs at a simulated instant on the event loop's one goroutine (#2888 H5)")}
	}
	if _, ok := in.(*ssa.DebugRef); ok || e.exempt[in] {
		return nil // a store in a package variable, or a value only stored: the variable carries it
	}
	if u, ok := in.(*ssa.UnOp); ok && u.Op == token.MUL && unused(u) {
		return nil // a load whose value nothing uses (a range over an array's indices)
	}
	if call, ok := in.(*ssa.Call); ok && isRegisterFunc(call.Call.StaticCallee()) {
		if e.registers == nil {
			for _, a := range call.Call.Args {
				if eff := e.value(pos, a, map[ssa.Value]bool{}); eff != nil {
					e.registers = eff
					break
				}
			}
		}
		return nil
	}
	if mi, ok := in.(*ssa.MakeInterface); ok {
		if eff, where := e.typ(mi.X.Type(), false); eff != nil {
			return eff.through("conversion of " + mi.X.Type().String() + " to an interface" + reflectionVia(where))
		}
	}
	for _, op := range in.Operands(nil) {
		if *op == nil {
			continue
		}
		if eff := e.operand(pos, *op); eff != nil {
			return eff
		}
	}
	return nil
}

// operand is the effect of using v at pos.
func (e *effects) operand(pos token.Pos, v ssa.Value) *effect {
	switch v := v.(type) {
	case *ssa.Function:
		return e.function(pos, v)
	case *ssa.Global:
		return e.globalEffect(pos, v)
	}
	return nil
}

// value is the effect a value stored in a package variable carries.
func (e *effects) value(pos token.Pos, v ssa.Value, seen map[ssa.Value]bool) *effect {
	if seen[v] {
		return nil
	}
	seen[v] = true
	switch v := v.(type) {
	case *ssa.Function:
		return e.function(pos, v)
	case *ssa.MakeClosure:
		return e.function(pos, v.Fn.(*ssa.Function))
	case *ssa.MakeInterface:
		if eff, where := e.typ(v.X.Type(), false); eff != nil {
			return eff.through("conversion of " + v.X.Type().String() + " to an interface" + reflectionVia(where))
		}
		return e.value(pos, v.X, seen)
	case *ssa.ChangeType:
		return e.value(pos, v.X, seen)
	case *ssa.ChangeInterface:
		return e.value(pos, v.X, seen)
	case *ssa.Convert:
		return e.value(pos, v.X, seen)
	case *ssa.UnOp:
		if v.Op == token.MUL {
			if g, ok := v.X.(*ssa.Global); ok {
				return e.globalEffect(pos, g)
			}
		}
	case *ssa.Phi:
		for _, x := range v.Edges {
			if eff := e.value(pos, x, seen); eff != nil {
				return eff
			}
		}
	}
	return nil
}

// function is the effect of referring to f (calling it or taking its value) at pos.
func (e *effects) function(pos token.Pos, f *ssa.Function) *effect {
	for _, t := range f.TypeArgs() {
		if eff, where := e.typeArg(t, false); eff != nil {
			return eff.through("instantiation with " + t.String() + reflectionVia(where))
		}
	}
	if f.Blocks != nil {
		e.add(f)
		if eff := e.fn[f]; eff != nil {
			return eff.through(f.String())
		}
		return nil
	}
	obj, _ := f.Object().(*types.Func)
	if obj == nil {
		if o := f.Origin(); o != nil && o != f {
			return e.function(pos, o)
		}
		return nil // a package initializer of an import, or a synthetic function
	}
	return e.object(pos, obj.Origin())
}

func (e *effects) globalEffect(pos token.Pos, g *ssa.Global) *effect {
	if g.Pkg == e.pkg {
		if eff := e.global[g]; eff != nil {
			return eff.through(e.pkg.Pkg.Path() + "." + g.Name())
		}
		return nil
	}
	if obj, ok := g.Object().(*types.Var); ok {
		return e.object(pos, obj)
	}
	return nil
}

// object is the effect of using obj, an object of any package, at pos in this package.
func (e *effects) object(pos token.Pos, obj types.Object) *effect {
	if obj.Pkg() == nil {
		return nil
	}
	switch e.c.class(obj.Pkg()) {
	case self:
		if fn, ok := obj.(*types.Func); ok {
			if eff := e.nobody[fn]; eff != nil {
				return eff
			}
			if f := e.prog.FuncValue(fn); f != nil && f.Blocks != nil {
				return e.function(pos, f)
			}
		}
		if v, ok := obj.(*types.Var); ok {
			if g, ok := e.pkg.Members[v.Name()].(*ssa.Global); ok {
				return e.globalEffect(pos, g)
			}
		}
	case checked:
		var eff effect
		if e.c.pass.ImportObjectFact(obj, &eff) {
			return eff.through(fullName(obj))
		}
	case standard:
		if msg := stdMessage(obj); msg != "" {
			return &effect{Site: e.c.site(pos, msg)}
		}
	}
	return nil
}

// typ is the first effect a method of t reaches, and where: "" for a method of t's own method
// set, which a value of t converted to an interface (or passed as a type argument) can have called
// through it, else the type reflection reaches it on and the path to it (reached). With foreign,
// only methods declared in other packages (promoted through an embedded field) count.
func (e *effects) typ(t types.Type, foreign bool) (*effect, string) {
	if eff := e.methodEffect(t, foreign, nil); eff != nil {
		return eff, ""
	}
	return e.reached(t, foreign)
}

// methodEffect is the first effect a method of t's method set reaches; with only, just the
// methods it accepts count.
func (e *effects) methodEffect(t types.Type, foreign bool, only func(*types.Func) bool) *effect {
	base := t
	if p, ok := base.(*types.Pointer); ok {
		base = p.Elem()
	}
	if n, ok := base.(*types.Named); ok && n.Obj().Pkg() != nil {
		if cl := e.c.class(n.Obj().Pkg()); cl == standard && !stdTypeRefused(n.Obj().Pkg().Path()) || cl == trusted {
			return nil
		}
	}
	if types.IsInterface(t) {
		return nil
	}
	ms := e.prog.MethodSets.MethodSet(t)
	for i := range ms.Len() {
		m, ok := ms.At(i).Obj().(*types.Func)
		if !ok || m.Pkg() == nil || only != nil && !only(m) {
			continue
		}
		m = m.Origin()
		cl := e.c.class(m.Pkg())
		// The standard library's unexported methods are called only by its own code.
		if cl == self && foreign || cl == standard && (!m.Exported() || !stdTypeRefused(m.Pkg().Path())) {
			continue
		}
		if eff := e.object(token.NoPos, m); eff != nil {
			return eff
		}
	}
	return nil
}

// reflectionVia is how an effect's chain names where, the type a method reflection calls is
// reached on (typ), after the conversion or instantiation: "" for t's own method set.
func reflectionVia(where string) string {
	if where == "" {
		return ""
	}
	return " (reflection reaches " + where + ")"
}

// asmCall matches an assembly instruction that reaches the operating system or code outside the
// file's own functions: a system call or trap, a call through a register, or a reference to a
// symbol of another package.
var asmCall = regexp.MustCompile(`\b(SYSCALL|SVC|SWI|INT|ECALL|CALL|BL|BLR|JAL|JALR|BALR|CALLR)\b|[A-Za-z0-9_]·`)

// bodyless records the effect of each function declared without a body. Its body is assembly or
// a //go:linkname binding to another package's function, neither of which the check can see.
// Assembly is taken to compute only when no file of the package has an instruction asmCall
// matches; a //go:linkname binding never is.
func (e *effects) bodyless() {
	linked := map[string]bool{}
	for _, f := range e.c.files {
		for _, cg := range f.Comments {
			for _, cm := range cg.List {
				if fields := strings.Fields(cm.Text); len(fields) >= 2 && fields[0] == "//go:linkname" {
					linked[fields[1]] = true
				}
			}
		}
	}
	asm := ""
	for _, name := range e.c.pass.OtherFiles {
		if !strings.HasSuffix(name, ".s") && !strings.HasSuffix(name, ".S") {
			asm = filepath.Base(name) + " (not Go or assembly)"
			break
		}
		b, err := e.c.readFile(name)
		if err != nil {
			asm = filepath.Base(name) + " (unreadable)"
			break
		}
		for _, line := range strings.Split(string(b), "\n") {
			line, _, _ = strings.Cut(line, "//")
			if asmCall.MatchString(line) {
				asm = filepath.Base(name)
				break
			}
		}
		if asm != "" {
			break
		}
	}
	for _, f := range e.c.files {
		for _, d := range f.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || fd.Body != nil {
				continue
			}
			obj, _ := e.c.pass.TypesInfo.Defs[fd.Name].(*types.Func)
			if obj == nil {
				continue
			}
			switch {
			case linked[fd.Name.Name]:
				e.nobody[obj] = &effect{Site: e.c.site(fd.Pos(), "unchecked code: "+obj.FullName()+" is bound by //go:linkname to a function the check cannot see (#2888 H5)")}
			case asm != "":
				e.nobody[obj] = &effect{Site: e.c.site(fd.Pos(), "unchecked code: "+obj.FullName()+" is assembly, and "+asm+" makes a system call or a call the check cannot follow (#2888 H5)")}
			}
		}
	}
}

// export records the facts of the package's functions and variables.
func (e *effects) export() {
	for f, eff := range e.fn {
		if obj, ok := f.Object().(*types.Func); ok && obj.Pkg() == e.c.pass.Pkg && f.Synthetic == "" && f.Parent() == nil && f.Origin() == nil &&
			(obj.Name() != "init" || obj.Type().(*types.Signature).Recv() != nil) { // an init function cannot be referred to
			e.c.pass.ExportObjectFact(obj, eff)
		}
	}
	for obj, eff := range e.nobody {
		e.c.pass.ExportObjectFact(obj, eff)
	}
	for g, eff := range e.global {
		if obj, ok := g.Object().(*types.Var); ok {
			e.c.pass.ExportObjectFact(obj, eff)
		}
	}
}

// initEffect is the first refused use the package's own initializers run.
func (e *effects) initEffect() *effect {
	if f := e.pkg.Func("init"); f != nil {
		return e.fn[f]
	}
	return nil
}

// site is a refused use at pos, as a fact records it.
func (c *checker) site(pos token.Pos, msg string) string {
	if !pos.IsValid() {
		return c.pass.Pkg.Path() + ": " + msg
	}
	p := c.pass.Fset.Position(pos)
	return fmt.Sprintf("%s/%s:%d:%d: %s", c.pass.Pkg.Path(), filepath.Base(p.Filename), p.Line, p.Column, msg)
}

// readFile reads one of the package's other files.
func (c *checker) readFile(name string) ([]byte, error) {
	if c.pass.ReadFile != nil {
		return c.pass.ReadFile(name)
	}
	return nil, fmt.Errorf("the driver reads no other files")
}

var _ = analysis.Fact(new(effect))
