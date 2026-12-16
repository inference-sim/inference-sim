package plugincheck

import (
	"go/types"
	"strings"

	"golang.org/x/tools/go/types/typeutil"
)

// A value converted to an interface carries more than its own method set: the standard
// library's reflection reaches the values within it and calls their methods through the
// interfaces it tests them for. So reached judges, on each type a value's exported fields,
// elements, keys and pointees lead to, at any depth, the methods of those interfaces, as typ
// judges the value's own:
//
//   - The interfaces' methods, matched by name and signature (reflectedMethod): fmt's Stringer,
//     GoStringer, Formatter and error; encoding's TextMarshaler, TextUnmarshaler, TextAppender,
//     BinaryMarshaler and BinaryUnmarshaler; encoding/json's Marshaler and Unmarshaler, and the
//     IsZero method it calls for an omitzero field; encoding/xml's Marshaler, Unmarshaler,
//     MarshalerAttr and UnmarshalerAttr; encoding/gob's GobEncoder and GobDecoder; and
//     encoding/json/v2's MarshalerTo and UnmarshalerFrom, which apply under GOEXPERIMENT=jsonv2.
//     A method of the same name and another signature (a Format(layout string) string) is not
//     one, and no other method is judged: those reflection can reach but that only a caller
//     naming them would call (a k8s type's RandFill, a yaml.Node's LongTag) would refuse values
//     no such call is made on. text/template and html/template, which call any method a template
//     names, are not covered.
//   - The pointer method set: a reflector calls a pointer method on a value it can address (an
//     element of a slice, the pointee of a pointer, a field of either) and on a value it makes
//     itself (encoding/json's decoder makes a map's keys and elements, and the value of a nil
//     pointer, with reflect.New). This is judged on every type within the converted value, even
//     a field of a value that is not addressable, which fmt and encoding/json's encoder call only
//     value methods on: it over-approximates them, so that it holds for json.Unmarshal(&v),
//     whose decoder reaches the same fields addressably. The converted value itself is not
//     addressable, so only its own method set is judged (typ), unless it is a pointer: then what
//     it points to, through any number of pointers, is judged on its pointer method set. A type
//     argument is judged as a pointer to it, as generic code can take its address (typeArg).
//   - Not an unexported field: reflection marks a value read through one read-only, so it can
//     neither call its methods nor convert it to an interface (fmt prints it without its methods,
//     the encoders skip it). An embedded unexported struct is the exception reflection makes: its
//     exported fields are reachable as the outer value's, so the walk goes through it, judging
//     what it holds but not its own methods (those it promotes are the outer type's).
//   - Not a value of an interface type, nor a function: its dynamic value was judged where it
//     was converted, its function where it was taken. A type parameter is judged where it is
//     instantiated. Nor a channel's elements: none of these reflectors receives from a channel.
//
// The walk is breadth first, so the path it names is a shortest one within the walk, and it
// visits each type once, so it ends on a recursive type. Types are compared by identity
// (typeutil.Map), and each type's result is kept for the package's later conversions.

// reflectedSigs are the methods reflectedMethod accepts, by name, as their signature's
// parameter and result types, each package-qualified by its path and with byte and rune spelled
// uint8 and int32 (canonical), as tupleString writes them.
var reflectedSigs = map[string]string{
	"String":            "() (string)",                                                // fmt.Stringer
	"GoString":          "() (string)",                                                // fmt.GoStringer
	"Format":            "(fmt.State, int32) ()",                                      // fmt.Formatter: Format(fmt.State, rune)
	"Error":             "() (string)",                                                // error
	"MarshalText":       "() ([]uint8, error)",                                        // encoding.TextMarshaler
	"UnmarshalText":     "([]uint8) (error)",                                          // encoding.TextUnmarshaler
	"AppendText":        "([]uint8) ([]uint8, error)",                                 // encoding.TextAppender
	"MarshalBinary":     "() ([]uint8, error)",                                        // encoding.BinaryMarshaler
	"UnmarshalBinary":   "([]uint8) (error)",                                          // encoding.BinaryUnmarshaler
	"MarshalJSON":       "() ([]uint8, error)",                                        // encoding/json.Marshaler
	"UnmarshalJSON":     "([]uint8) (error)",                                          // encoding/json.Unmarshaler
	"IsZero":            "() (bool)",                                                  // encoding/json, for omitzero
	"MarshalXML":        "(*encoding/xml.Encoder, encoding/xml.StartElement) (error)", // encoding/xml.Marshaler
	"UnmarshalXML":      "(*encoding/xml.Decoder, encoding/xml.StartElement) (error)", // encoding/xml.Unmarshaler
	"MarshalXMLAttr":    "(encoding/xml.Name) (encoding/xml.Attr, error)",             // encoding/xml.MarshalerAttr
	"UnmarshalXMLAttr":  "(encoding/xml.Attr) (error)",                                // encoding/xml.UnmarshalerAttr
	"GobEncode":         "() ([]uint8, error)",                                        // encoding/gob.GobEncoder
	"GobDecode":         "([]uint8) (error)",                                          // encoding/gob.GobDecoder
	"MarshalJSONTo":     "(*encoding/json/jsontext.Encoder) (error)",                  // encoding/json/v2.MarshalerTo (GOEXPERIMENT=jsonv2)
	"UnmarshalJSONFrom": "(*encoding/json/jsontext.Decoder) (error)",                  // encoding/json/v2.UnmarshalerFrom (GOEXPERIMENT=jsonv2)
}

// reflectedMethod reports whether m is the method of an interface reflectedSigs lists: of its
// name and with its signature. The signature is compared as text, each named type qualified by
// its package's path, so it needs none of those packages loaded.
func reflectedMethod(m *types.Func) bool {
	want, ok := reflectedSigs[m.Name()]
	if !ok {
		return false
	}
	sig := m.Type().(*types.Signature)
	return !sig.Variadic() && tupleString(sig.Params())+" "+tupleString(sig.Results()) == want
}

// tupleString is a tuple's types, canonical and package-qualified by path: "([]uint8, error)".
func tupleString(t *types.Tuple) string {
	var parts []string
	for v := range t.Variables() {
		parts = append(parts, types.TypeString(canonical(v.Type()), func(p *types.Package) string { return p.Path() }))
	}
	return "(" + strings.Join(parts, ", ") + ")"
}

// canonical is t without aliases, and with byte and rune, which go/types keeps as basic types of
// their own names although they are identical to uint8 and int32, replaced by those, within the
// slices and pointers the reflected signatures are built from. So []byte and []uint8, or rune
// and int32, print alike.
func canonical(t types.Type) types.Type {
	switch t := types.Unalias(t).(type) {
	case *types.Basic:
		return types.Typ[t.Kind()]
	case *types.Slice:
		return types.NewSlice(canonical(t.Elem()))
	case *types.Pointer:
		return types.NewPointer(canonical(t.Elem()))
	default:
		return t
	}
}

// reachEffect is a type's first effect, with the gen it was computed at: one that is nil holds
// only while no function or variable of the package has gained an effect since.
type reachEffect struct {
	eff   *effect
	where string
	gen   int
}

// typeArg is the first effect a type argument t lets generic code reach, and where (typ): generic
// code can convert a value of t, or a pointer to one it takes the address of, to an interface.
func (e *effects) typeArg(t types.Type, foreign bool) (*effect, string) {
	if eff, where := e.typ(t, foreign); eff != nil {
		return eff, where
	}
	if types.IsInterface(t) {
		return nil, ""
	}
	return e.reached(types.NewPointer(t), foreign)
}

// reach is a type the walk reaches, and how.
type reach struct {
	t     types.Type // never a pointer: the walk goes through them
	label string     // how prev holds it: "field X of T", "element of T", "key of T", "value of T", "pointee of T"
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
	// What a pointer points to, through any number of pointers, is addressable, so it is judged;
	// the converted value itself is not (typ judged its own method set).
	start := &reach{t: deref(t)}
	if !types.Identical(start.t, t) {
		start.judge, start.label, start.prev = true, "pointee of "+t.String(), &reach{t: t}
	}
	queue := []*reach{start}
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

// reflectedMethods is the first effect a method reflectedMethod accepts, of a value of t or of a
// pointer to one, reaches.
func (e *effects) reflectedMethods(t types.Type, foreign bool) *effect {
	m := &e.methMap[boolIndex(foreign)]
	if r, ok := m.At(t).(reachEffect); ok && (r.eff != nil || r.gen == e.gen) {
		return r.eff
	}
	eff := e.methodEffect(types.NewPointer(t), foreign, reflectedMethod)
	m.Set(t, reachEffect{eff: eff, gen: e.gen})
	return eff
}

// within are the types a value of r.t holds that reflection reaches: its exported fields and the
// fields of an embedded unexported struct, an array's or a slice's elements, and a map's keys and
// values.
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
