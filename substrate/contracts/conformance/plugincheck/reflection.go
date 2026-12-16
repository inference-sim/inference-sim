package plugincheck

import (
	"go/types"
	"strings"

	"golang.org/x/tools/go/types/typeutil"
)

// A value converted to an interface carries more than its own method set: the standard
// library's reflection reaches the values within it and calls their methods through the
// interfaces it tests them for. So reached judges, on each type a value's exported fields,
// elements, keys and pointees lead to, at any depth, the methods reflected names, as typ judges
// the value's own:
//
//   - The methods reflected names: those of the interfaces fmt (Stringer, GoStringer,
//     Formatter, error), encoding (the Text and Binary marshalers, unmarshalers and appenders),
//     encoding/json and its v2, encoding/xml and encoding/gob call on the values within the one
//     they are handed. Not every exported method: those reflection can reach but that only a
//     caller naming them would call (a k8s type's RandFill, a yaml.Node's LongTag) would refuse
//     values no such call is made on. text/template and html/template, which call any method a
//     template names, are not covered.
//   - The pointer method set: a reflector calls a pointer method on any value it can address
//     (an element of a slice, the pointee of a pointer, a field of either) and on a value it
//     makes itself (encoding/json's decoder makes a map's keys and elements, and the value of a
//     nil pointer, with reflect.New), so T's and *T's methods are both reachable on a value of T.
//     The converted value itself is not addressable, so only its own method set is judged (typ),
//     unless the walk reaches its type again through a pointer.
//   - Not an unexported field: reflection marks a value read through one read-only, so it can
//     neither call its methods nor convert it to an interface (fmt prints it without its methods,
//     the encoders skip it). An embedded unexported struct is the exception reflection makes: its
//     exported fields are reachable as the outer value's, so the walk goes through it, judging
//     what it holds but not its own methods (those it promotes are the outer type's).
//   - Not a value of an interface type, nor a function: its dynamic value was judged where it
//     was converted, its function where it was taken. A type parameter is judged where it is
//     instantiated. A channel's elements are followed, as a reflector can receive them.
//
// The walk is breadth first, so the path it names is a shortest one, and it visits each type
// once, so it ends on a recursive type. Types are compared by identity (typeutil.Map), and each
// type's result is kept for the package's later conversions.

// reflected are the methods the standard library's reflection calls on the values within a
// value it is handed, by the interfaces it tests them for.
var reflected = set(
	"String", "GoString", "Format", "Error", // fmt
	"MarshalText", "UnmarshalText", "AppendText", "MarshalBinary", "UnmarshalBinary", "AppendBinary", // encoding
	"MarshalJSON", "UnmarshalJSON", "MarshalJSONTo", "UnmarshalJSONFrom", // encoding/json, encoding/json/v2
	"MarshalXML", "UnmarshalXML", "MarshalXMLAttr", "UnmarshalXMLAttr", // encoding/xml
	"GobEncode", "GobDecode", // encoding/gob
)

// reachEffect is a type's first effect, with the gen it was computed at: one that is nil holds
// only while no function or variable of the package has gained an effect since.
type reachEffect struct {
	eff   *effect
	where string
	gen   int
}

// reach is a type the walk reaches, and how.
type reach struct {
	t     types.Type // never a pointer: the walk goes through them
	label string     // how prev holds it: "field X of T", "element of T", "key of T", "value of T"
	judge bool       // whether reflection can call its methods (not an embedded unexported struct)
	prev  *reach     // nil for the converted value itself
}

// reached is the first effect a method reflection can call on a value within a value of t
// reaches, and where: the type that has the method and the path to it from t.
func (e *effects) reached(t types.Type, foreign bool) (*effect, string) {
	m := &e.reachMap[boolIndex(foreign)]
	if r, ok := m.At(t).(reachEffect); ok && (r.eff != nil || r.gen == e.gen) {
		return r.eff, r.where
	}
	var eff *effect
	where := ""
	var seen [2]typeutil.Map // by judge
	queue := within(&reach{t: deref(t)})
	for i := 0; i < len(queue) && eff == nil; i++ {
		r := queue[i]
		if seen[boolIndex(r.judge)].At(r.t) != nil {
			continue
		}
		seen[boolIndex(r.judge)].Set(r.t, true)
		if r.judge {
			if eff = e.reflectedMethods(r.t, foreign); eff != nil {
				where = r.path()
			}
		}
		queue = append(queue, within(r)...)
	}
	m.Set(t, reachEffect{eff: eff, where: where, gen: e.gen})
	return eff, where
}

// reflectedMethods is the first effect a method reflected names, of a value of t or of a pointer
// to one, reaches.
func (e *effects) reflectedMethods(t types.Type, foreign bool) *effect {
	m := &e.methMap[boolIndex(foreign)]
	if r, ok := m.At(t).(reachEffect); ok && (r.eff != nil || r.gen == e.gen) {
		return r.eff
	}
	eff := e.methodEffect(types.NewPointer(t), foreign, reflected)
	m.Set(t, reachEffect{eff: eff, gen: e.gen})
	return eff
}

// within are the types a value of r.t holds that reflection reaches: its exported fields and the
// fields of an embedded unexported struct, its elements, and its map's keys and values.
func within(r *reach) []*reach {
	var out []*reach
	name := r.t.String()
	add := func(t types.Type, label string, judge bool) {
		t = deref(t)
		if types.IsInterface(t) {
			return
		}
		if _, named := t.(*types.Named); !named {
			switch t.(type) {
			case *types.Basic, *types.Signature:
				return // no methods and nothing within
			}
		}
		out = append(out, &reach{t: t, label: label + " of " + name, judge: judge, prev: r})
	}
	switch u := r.t.Underlying().(type) {
	case *types.Struct:
		for f := range u.Fields() {
			switch {
			case f.Exported():
				add(f.Type(), "field "+f.Name(), true)
			case f.Embedded():
				if _, ok := deref(f.Type()).Underlying().(*types.Struct); ok {
					add(f.Type(), "field "+f.Name(), false)
				}
			}
		}
	case *types.Array:
		add(u.Elem(), "element", true)
	case *types.Slice:
		add(u.Elem(), "element", true)
	case *types.Chan:
		add(u.Elem(), "element", true)
	case *types.Map:
		add(u.Key(), "key", true)
		add(u.Elem(), "value", true)
	}
	return out
}

// path is r's type and the way to it from the converted value, innermost first:
// "example.com/dep.T, field X of struct{X example.com/dep.T}".
func (r *reach) path() string {
	parts := []string{r.t.String()}
	for ; r.prev != nil; r = r.prev {
		parts = append(parts, r.label)
	}
	return strings.Join(parts, ", ")
}

// deref is t without its aliases and pointers, named or not.
func deref(t types.Type) types.Type {
	for {
		t = types.Unalias(t)
		p, ok := t.Underlying().(*types.Pointer)
		if !ok {
			return t
		}
		t = p.Elem()
	}
}

func boolIndex(b bool) int {
	if b {
		return 1
	}
	return 0
}
