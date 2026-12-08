package load

// A deterministic gob. gob writes a map's entries in the order Go's map iteration gives, which is
// random, so two writes of equal data differed byte for byte and the committed snapshot changed on
// every -update. Two measures make equal data give equal bytes, each chosen so that reading the
// snapshot costs no more than gob's own decoding did:
//
//   - A map whose values are scalars (a leaf map: a string to an int, a string, a float or a bool) is
//     taken out of the data before encoding and written as a patch: its path, and its keys sorted
//     with their values. The reader decodes the data without it and puts it back, as it already
//     does for the values gob drops. There are a few hundred such maps.
//   - Any other map (the catalog's and registry's tables of models, chips and the like) is encoded as
//     a slice of {K, V} entries sorted by key, through a mirror of its type that is derived by
//     reflection, so a field added to the catalog or the registry is covered with no change here.
//     Only the table is converted; its values are not copied.
//
// A type that gob encodes by its own method (GobEncoder, BinaryMarshaler, TextMarshaler) is left as
// it is. A map held in an interface is not reached: none exists, and TestSnapshotWriterIsDeterministic
// fails if one makes the bytes vary.

import (
	"bytes"
	"encoding"
	"encoding/gob"
	"fmt"
	"reflect"
	"sort"
	"sync"
)

var (
	gobEncoderType      = reflect.TypeOf((*gob.GobEncoder)(nil)).Elem()
	binaryMarshalerType = reflect.TypeOf((*encoding.BinaryMarshaler)(nil)).Elem()
	textMarshalerType   = reflect.TypeOf((*encoding.TextMarshaler)(nil)).Elem()
)

// isLeafMap reports whether t is a map from strings to scalars, which the snapshot carries as a patch.
func isLeafMap(t reflect.Type) bool {
	if t.Kind() != reflect.Map || t.Key().Kind() != reflect.String {
		return false
	}
	switch t.Elem().Kind() {
	case reflect.String, reflect.Bool, reflect.Float32, reflect.Float64,
		reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		return true
	}
	return false
}

// mirrors maps a type to its mirror (the type itself when nothing below it is a map).
type mirrors struct {
	m    map[reflect.Type]reflect.Type
	open map[reflect.Type]bool
}

func mirrorOf(t reflect.Type) (reflect.Type, error) {
	return (&mirrors{m: map[reflect.Type]reflect.Type{}, open: map[reflect.Type]bool{}}).of(t)
}

func (ms *mirrors) of(t reflect.Type) (reflect.Type, error) {
	if m, ok := ms.m[t]; ok {
		return m, nil
	}
	if ms.open[t] {
		return nil, fmt.Errorf("%s is a recursive type: the snapshot mirror cannot order its maps", t)
	}
	ms.open[t] = true
	defer delete(ms.open, t)
	m, err := ms.derive(t)
	if err != nil {
		return nil, err
	}
	ms.m[t] = m
	return m, nil
}

func (ms *mirrors) derive(t reflect.Type) (reflect.Type, error) {
	for _, i := range []reflect.Type{gobEncoderType, binaryMarshalerType, textMarshalerType} {
		if t.Implements(i) || reflect.PointerTo(t).Implements(i) {
			return t, nil
		}
	}
	switch t.Kind() {
	case reflect.Pointer, reflect.Slice, reflect.Array:
		e, err := ms.of(t.Elem())
		if err != nil || e == t.Elem() {
			return t, err
		}
		switch t.Kind() {
		case reflect.Pointer:
			return reflect.PointerTo(e), nil
		case reflect.Slice:
			return reflect.SliceOf(e), nil
		}
		return reflect.ArrayOf(t.Len(), e), nil
	case reflect.Map:
		if isLeafMap(t) {
			return t, nil
		}
		v, err := ms.of(t.Elem())
		if err != nil {
			return nil, err
		}
		if t.Key().Kind() != reflect.String {
			return nil, fmt.Errorf("a map keyed by %s", t.Key())
		}
		return reflect.SliceOf(reflect.StructOf([]reflect.StructField{{Name: "K", Type: t.Key()}, {Name: "V", Type: v}})), nil
	case reflect.Struct:
		var fs []reflect.StructField
		same := true
		for i := 0; i < t.NumField(); i++ {
			f := t.Field(i)
			if !f.IsExported() {
				continue
			}
			m, err := ms.of(f.Type)
			if err != nil {
				return nil, fmt.Errorf("%s.%s: %w", t, f.Name, err)
			}
			same = same && m == f.Type
			fs = append(fs, reflect.StructField{Name: f.Name, Type: m, Tag: f.Tag})
		}
		if same {
			return t, nil
		}
		return reflect.StructOf(fs), nil
	}
	return t, nil
}

// conv converts between a type t and its mirror mt. It is compiled once per type pair, so a
// conversion does no type inspection: that cost the reader about as much as the gob decoding.
type conv struct {
	t, mt  reflect.Type
	same   bool    // t == mt: nothing below holds a map
	elem   *conv   // pointer, slice, array: the element; map: the value
	fields []field // struct: the exported fields, in order
}

type field struct {
	orig, mir int
	c         *conv
}

func compile(t, mt reflect.Type, memo map[reflect.Type]*conv) *conv {
	if c, ok := memo[t]; ok {
		return c
	}
	c := &conv{t: t, mt: mt, same: t == mt}
	memo[t] = c
	if c.same {
		return c
	}
	switch t.Kind() {
	case reflect.Pointer, reflect.Slice, reflect.Array:
		c.elem = compile(t.Elem(), mt.Elem(), memo)
	case reflect.Map:
		c.elem = compile(t.Elem(), mt.Elem().Field(1).Type, memo)
	case reflect.Struct:
		j := 0
		for i := 0; i < t.NumField(); i++ {
			if t.Field(i).IsExported() {
				c.fields = append(c.fields, field{orig: i, mir: j, c: compile(t.Field(i).Type, mt.Field(j).Type, memo)})
				j++
			}
		}
	}
	return c
}

// to converts v, a value of c.t, to c.mt.
func (c *conv) to(v reflect.Value) reflect.Value {
	if c.same {
		return v
	}
	switch c.t.Kind() {
	case reflect.Pointer:
		if v.IsNil() {
			return reflect.Zero(c.mt)
		}
		p := reflect.New(c.mt.Elem())
		p.Elem().Set(c.elem.to(v.Elem()))
		return p
	case reflect.Slice:
		if v.IsNil() {
			return reflect.Zero(c.mt)
		}
		out := reflect.MakeSlice(c.mt, v.Len(), v.Len())
		for i := 0; i < v.Len(); i++ {
			out.Index(i).Set(c.elem.to(v.Index(i)))
		}
		return out
	case reflect.Array:
		out := reflect.New(c.mt).Elem()
		for i := 0; i < v.Len(); i++ {
			out.Index(i).Set(c.elem.to(v.Index(i)))
		}
		return out
	case reflect.Map:
		if v.IsNil() {
			return reflect.Zero(c.mt)
		}
		keys := v.MapKeys()
		sort.Slice(keys, func(i, j int) bool { return keys[i].String() < keys[j].String() })
		out := reflect.MakeSlice(c.mt, len(keys), len(keys))
		for i, k := range keys {
			e := out.Index(i)
			e.Field(0).Set(k)
			e.Field(1).Set(c.elem.to(v.MapIndex(k)))
		}
		return out
	}
	out := reflect.New(c.mt).Elem() // a struct
	for _, f := range c.fields {
		out.Field(f.mir).Set(f.c.to(v.Field(f.orig)))
	}
	return out
}

// from converts m, a value of c.mt, back to c.t.
func (c *conv) from(m reflect.Value) reflect.Value {
	if c.same {
		return m
	}
	switch c.t.Kind() {
	case reflect.Pointer:
		if m.IsNil() {
			return reflect.Zero(c.t)
		}
		p := reflect.New(c.t.Elem())
		p.Elem().Set(c.elem.from(m.Elem()))
		return p
	case reflect.Slice:
		if m.IsNil() {
			return reflect.Zero(c.t)
		}
		out := reflect.MakeSlice(c.t, m.Len(), m.Len())
		for i := 0; i < m.Len(); i++ {
			out.Index(i).Set(c.elem.from(m.Index(i)))
		}
		return out
	case reflect.Array:
		out := reflect.New(c.t).Elem()
		for i := 0; i < m.Len(); i++ {
			out.Index(i).Set(c.elem.from(m.Index(i)))
		}
		return out
	case reflect.Map:
		if m.IsNil() {
			return reflect.Zero(c.t)
		}
		out := reflect.MakeMapWithSize(c.t, m.Len())
		for i := 0; i < m.Len(); i++ {
			e := m.Index(i)
			out.SetMapIndex(e.Field(0), c.elem.from(e.Field(1)))
		}
		return out
	}
	out := reflect.New(c.t).Elem() // a struct
	for _, f := range c.fields {
		out.Field(f.orig).Set(f.c.from(m.Field(f.mir)))
	}
	return out
}

var (
	snapshotMirrorOnce sync.Once
	snapshotConv       *conv
	snapshotMirrorErr  error
)

func snapshotMirrorType() (*conv, error) {
	snapshotMirrorOnce.Do(func() {
		t := reflect.TypeOf(snapshot{})
		mt, err := mirrorOf(t)
		if err != nil {
			snapshotMirrorErr = err
			return
		}
		snapshotConv = compile(t, mt, map[reflect.Type]*conv{})
	})
	return snapshotConv, snapshotMirrorErr
}

// encodeSnapshot writes s as gob through the mirror: equal data give equal bytes.
func encodeSnapshot(s snapshot) ([]byte, error) {
	c, err := snapshotMirrorType()
	if err != nil {
		return nil, err
	}
	var b bytes.Buffer
	if err := gob.NewEncoder(&b).EncodeValue(c.to(reflect.ValueOf(s))); err != nil {
		return nil, err
	}
	return b.Bytes(), nil
}

// decodeSnapshot reads what encodeSnapshot wrote.
func decodeSnapshot(raw []byte) (*snapshot, error) {
	c, err := snapshotMirrorType()
	if err != nil {
		return nil, err
	}
	m := reflect.New(c.mt)
	if err := gob.NewDecoder(bytes.NewReader(raw)).DecodeValue(m); err != nil {
		return nil, err
	}
	s := c.from(m.Elem()).Interface().(snapshot)
	return &s, nil
}

// A mapPatch restores one leaf map taken out of the data: the path to it from the snapshot, and its
// keys in order with the values, in the one list that matches the map's element kind.
type mapPatch struct {
	Path   []step
	Keys   []string
	Strs   []string
	Ints   []int64
	Floats []float64
}

// takeLeafMaps sets every non-empty leaf map under root (a pointer) to nil and returns a patch for each,
// in a fixed order, and a function that puts the maps back.
func takeLeafMaps(root reflect.Value) ([]mapPatch, func(), error) {
	var out []mapPatch
	var saved []func()
	restore := func() {
		for _, f := range saved {
			f()
		}
	}
	var walk func(path []step, v reflect.Value) error
	at := func(path []step, s step) []step { return append(append([]step(nil), path...), s) }
	walk = func(path []step, v reflect.Value) error {
		switch v.Kind() {
		case reflect.Pointer:
			if !v.IsNil() {
				return walk(at(path, step{Op: opElem}), v.Elem())
			}
		case reflect.Struct:
			for i := 0; i < v.NumField(); i++ {
				if v.Type().Field(i).IsExported() {
					if err := walk(at(path, step{Op: opField, Index: i}), v.Field(i)); err != nil {
						return err
					}
				}
			}
		case reflect.Slice, reflect.Array:
			for i := 0; i < v.Len(); i++ {
				if err := walk(at(path, step{Op: opIndex, Index: i}), v.Index(i)); err != nil {
					return err
				}
			}
		case reflect.Map:
			if isLeafMap(v.Type()) {
				if v.Len() == 0 {
					return nil
				}
				if !v.CanSet() {
					return fmt.Errorf("%v: a map the snapshot cannot take out of its data", path)
				}
				p := mapPatch{Path: path}
				keys := sortedMapKeys(v)
				for _, k := range keys {
					p.Keys = append(p.Keys, k.String())
					e := v.MapIndex(k)
					switch e.Kind() {
					case reflect.String:
						p.Strs = append(p.Strs, e.String())
					case reflect.Bool:
						n := int64(0)
						if e.Bool() {
							n = 1
						}
						p.Ints = append(p.Ints, n)
					case reflect.Float32, reflect.Float64:
						p.Floats = append(p.Floats, e.Float())
					case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
						p.Ints = append(p.Ints, int64(e.Uint()))
					default:
						p.Ints = append(p.Ints, e.Int())
					}
				}
				out = append(out, p)
				orig := reflect.ValueOf(v.Interface())
				v.Set(reflect.Zero(v.Type()))
				saved = append(saved, func() { v.Set(orig) })
				return nil
			}
			for _, k := range sortedMapKeys(v) {
				if err := walk(at(path, step{Op: opKey, Key: k.String()}), v.MapIndex(k)); err != nil {
					return err
				}
			}
		}
		return nil
	}
	if err := walk(nil, root); err != nil {
		restore()
		return nil, nil, err
	}
	return out, restore, nil
}

// putLeafMap restores the map of a patch at v.
func putLeafMap(v reflect.Value, p mapPatch) error {
	if !isLeafMap(v.Type()) || !v.CanSet() {
		return fmt.Errorf("a map patch on %s", v.Type())
	}
	var n int
	et := v.Type().Elem()
	switch et.Kind() {
	case reflect.String:
		n = len(p.Strs)
	case reflect.Float32, reflect.Float64:
		n = len(p.Floats)
	default:
		n = len(p.Ints)
	}
	if n != len(p.Keys) {
		return fmt.Errorf("a map patch of %d keys and %d values", len(p.Keys), n)
	}
	m := reflect.MakeMapWithSize(v.Type(), n)
	for i, k := range p.Keys {
		e := reflect.New(et).Elem()
		switch et.Kind() {
		case reflect.String:
			e.SetString(p.Strs[i])
		case reflect.Bool:
			e.SetBool(p.Ints[i] != 0)
		case reflect.Float32, reflect.Float64:
			e.SetFloat(p.Floats[i])
		case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
			e.SetUint(uint64(p.Ints[i]))
		default:
			e.SetInt(p.Ints[i])
		}
		m.SetMapIndex(reflect.ValueOf(k).Convert(v.Type().Key()), e)
	}
	v.Set(m)
	return nil
}
