package load

// The checked snapshot of the embedded data (design §3.3). Reading the embedded catalog and
// registry the long way decodes every YAML file strictly and validates it, which takes most of a
// short run's start-up, and gives the same parsed data on every start of the same binary. The
// snapshot is that parsed data, written once from the checked data (TestEmbeddedSnapshotIsCurrent
// with -update) and embedded beside it.
//
// The snapshot is used only for the embedded data with no overlay, and only when the content hashes
// it records equal those of the embedded files the run read: the hashes are computed from the files
// on every start, as before. A snapshot that does not match its data (stale, or written from other
// data) is not used, and the data are read and checked the long way, so a snapshot can make a start
// slower but never changes what a run reads. TestEmbeddedSnapshotIsCurrent holds the snapshot to the
// checked data: decoded, it is deeply equal to what the long way returns.
//
// Encoding: gob, through a mirror type that writes each map as a slice sorted by key, so equal data
// give equal bytes (snapshot_mirror.go). gob drops a pointer to a zero value and turns an empty slice or map into a nil
// one. The writer records each such place as a patch, and the reader restores it, so the decoded data
// equal the checked data exactly, not only in value.

import (
	_ "embed"
	"fmt"
	"reflect"
	"sort"

	"github.com/inference-sim/inference-sim/substrate/validate/dataset"
)

//go:embed snapshot/embedded.gob
var embeddedSnapshot []byte

// snapshot is the checked embedded data as written.
type snapshot struct {
	// CatalogHash and RegistryHash are the content hashes (Hash) of the files it was written from.
	CatalogHash, RegistryHash string
	Catalog                   *dataset.Catalog
	Registry                  *dataset.Registry
	SetFile                   map[string]string
	// Patches restore what gob does not carry, in the order written (outer before inner).
	CatalogPatches, RegistryPatches []patch
	// MapPatches put back the leaf maps taken out of the data, from the snapshot's own root, after the
	// patches above (snapshot_mirror.go).
	MapPatches []mapPatch
}

// patch puts back one value gob drops: a pointer to a zero value, or an empty slice or map.
type patch struct {
	Path []step
	Kind patchKind
}

type patchKind uint8

const (
	patchZeroPointer patchKind = iota + 1
	patchEmptySlice
	patchEmptyMap
)

// step is one step of a path into the data: a struct field by index, a map entry by its string key,
// a slice element by index, or through a pointer.
type step struct {
	Op    stepOp
	Index int
	Key   string
}

type stepOp uint8

const (
	opField stepOp = iota + 1
	opKey
	opIndex
	opElem
)

// fromSnapshot returns the data the snapshot holds when it was written from files with these
// hashes, and nil otherwise.
func fromSnapshot(raw []byte, catalogHash, registryHash string) (*dataset.Catalog, *dataset.Registry, map[string]string, error) {
	if len(raw) == 0 {
		return nil, nil, nil, nil
	}
	sp, err := decodeSnapshot(raw)
	if err != nil {
		return nil, nil, nil, err
	}
	s := *sp
	if s.CatalogHash != catalogHash || s.RegistryHash != registryHash {
		return nil, nil, nil, nil
	}
	if s.Catalog == nil || s.Registry == nil {
		return nil, nil, nil, fmt.Errorf("the snapshot holds no catalog or registry")
	}
	for _, p := range s.CatalogPatches {
		if err := apply(reflect.ValueOf(s.Catalog), p.Path, p.Kind); err != nil {
			return nil, nil, nil, err
		}
	}
	for _, p := range s.RegistryPatches {
		if err := apply(reflect.ValueOf(s.Registry), p.Path, p.Kind); err != nil {
			return nil, nil, nil, err
		}
	}
	for _, p := range s.MapPatches {
		if err := applyWith(reflect.ValueOf(sp), p.Path, func(v reflect.Value) error { return putLeafMap(v, p) }); err != nil {
			return nil, nil, nil, err
		}
	}
	return sp.Catalog, sp.Registry, sp.SetFile, nil
}

// writeSnapshot encodes the checked data, with the patches that make its decoding exact.
func writeSnapshot(c *dataset.Catalog, r *dataset.Registry, setFile map[string]string, catalogHash, registryHash string) ([]byte, error) {
	s := snapshot{CatalogHash: catalogHash, RegistryHash: registryHash, Catalog: c, Registry: r, SetFile: setFile}
	// The leaf maps are out of the data while it is written, and put back after.
	var restore func()
	var err error
	if s.MapPatches, restore, err = takeLeafMaps(reflect.ValueOf(&s)); err != nil {
		return nil, err
	}
	defer restore()
	plain, err := encodeSnapshot(s)
	if err != nil {
		return nil, err
	}
	back, err := decodeSnapshot(plain)
	if err != nil {
		return nil, err
	}
	if s.CatalogPatches, err = patchesFor(reflect.ValueOf(c), reflect.ValueOf(back.Catalog)); err != nil {
		return nil, fmt.Errorf("catalog: %w", err)
	}
	if s.RegistryPatches, err = patchesFor(reflect.ValueOf(r), reflect.ValueOf(back.Registry)); err != nil {
		return nil, fmt.Errorf("registry: %w", err)
	}
	return encodeSnapshot(s)
}

// patchesFor walks the checked value a and its gob round trip b together and returns a patch for
// each place gob dropped. Any other difference is an error: the snapshot cannot carry it.
func patchesFor(a, b reflect.Value) ([]patch, error) {
	var out []patch
	var walk func(path []step, a, b reflect.Value) error
	at := func(path []step, s step) []step { return append(append([]step(nil), path...), s) }
	walk = func(path []step, a, b reflect.Value) error {
		switch a.Kind() {
		case reflect.Pointer:
			if a.IsNil() {
				if !b.IsNil() {
					return fmt.Errorf("%v: a nil pointer decoded as set", path)
				}
				return nil
			}
			if b.IsNil() {
				out = append(out, patch{Path: path, Kind: patchZeroPointer})
				b = reflect.New(a.Type().Elem())
			}
			return walk(at(path, step{Op: opElem}), a.Elem(), b.Elem())
		case reflect.Struct:
			for i := 0; i < a.NumField(); i++ {
				if !a.Type().Field(i).IsExported() {
					if !a.Field(i).IsZero() {
						return fmt.Errorf("%v: unexported field %s is set", path, a.Type().Field(i).Name)
					}
					continue
				}
				if err := walk(at(path, step{Op: opField, Index: i}), a.Field(i), b.Field(i)); err != nil {
					return err
				}
			}
			return nil
		case reflect.Map:
			if a.IsNil() {
				if !b.IsNil() {
					return fmt.Errorf("%v: a nil map decoded as set", path)
				}
				return nil
			}
			if a.Type().Key().Kind() != reflect.String {
				return fmt.Errorf("%v: a map keyed by %s", path, a.Type().Key())
			}
			if b.IsNil() {
				out = append(out, patch{Path: path, Kind: patchEmptyMap})
				b = reflect.MakeMap(a.Type())
			}
			if a.Len() != b.Len() {
				return fmt.Errorf("%v: %d entries decoded as %d", path, a.Len(), b.Len())
			}
			for _, k := range sortedMapKeys(a) {
				bv := b.MapIndex(k)
				if !bv.IsValid() {
					return fmt.Errorf("%v: key %q lost", path, k.String())
				}
				if err := walk(at(path, step{Op: opKey, Key: k.String()}), a.MapIndex(k), bv); err != nil {
					return err
				}
			}
			return nil
		case reflect.Slice:
			if a.IsNil() {
				if !b.IsNil() {
					return fmt.Errorf("%v: a nil slice decoded as set", path)
				}
				return nil
			}
			if b.IsNil() && a.Len() == 0 {
				out = append(out, patch{Path: path, Kind: patchEmptySlice})
				return nil
			}
			if a.Len() != b.Len() {
				return fmt.Errorf("%v: %d elements decoded as %d", path, a.Len(), b.Len())
			}
			for i := 0; i < a.Len(); i++ {
				if err := walk(at(path, step{Op: opIndex, Index: i}), a.Index(i), b.Index(i)); err != nil {
					return err
				}
			}
			return nil
		case reflect.Interface:
			if a.IsNil() != b.IsNil() {
				return fmt.Errorf("%v: an interface's nil-ness changed", path)
			}
			if a.IsNil() {
				return nil
			}
			if a.Elem().Type() != b.Elem().Type() {
				return fmt.Errorf("%v: an interface holding %s decoded as %s", path, a.Elem().Type(), b.Elem().Type())
			}
			if !reflect.DeepEqual(a.Interface(), b.Interface()) {
				return fmt.Errorf("%v: an interface value changed", path)
			}
			return nil
		case reflect.Array:
			for i := 0; i < a.Len(); i++ {
				if err := walk(at(path, step{Op: opIndex, Index: i}), a.Index(i), b.Index(i)); err != nil {
					return err
				}
			}
			return nil
		default:
			if !reflect.DeepEqual(a.Interface(), b.Interface()) {
				return fmt.Errorf("%v: %v decoded as %v", path, a.Interface(), b.Interface())
			}
			return nil
		}
	}
	if err := walk(nil, a, b); err != nil {
		return nil, err
	}
	return out, nil
}

// apply carries out one patch on the data under v, a pointer.
func apply(v reflect.Value, path []step, kind patchKind) error {
	return applyWith(v, path, func(v reflect.Value) error { return restoreKind(v, kind) })
}

// restoreKind puts back what a patch of this kind names at v.
func restoreKind(v reflect.Value, kind patchKind) error {
	{
		switch kind {
		case patchZeroPointer:
			if v.Kind() != reflect.Pointer || !v.CanSet() {
				return fmt.Errorf("a zero-pointer patch on %s", v.Type())
			}
			v.Set(reflect.New(v.Type().Elem()))
		case patchEmptySlice:
			if v.Kind() != reflect.Slice || !v.CanSet() {
				return fmt.Errorf("an empty-slice patch on %s", v.Type())
			}
			v.Set(reflect.MakeSlice(v.Type(), 0, 0))
		case patchEmptyMap:
			if v.Kind() != reflect.Map || !v.CanSet() {
				return fmt.Errorf("an empty-map patch on %s", v.Type())
			}
			v.Set(reflect.MakeMap(v.Type()))
		default:
			return fmt.Errorf("unknown patch kind %d", kind)
		}
		return nil
	}
}

// applyWith walks path from v and calls fn on the value it reaches; a map element is changed on a
// copy and stored back.
func applyWith(v reflect.Value, path []step, fn func(reflect.Value) error) error {
	if len(path) == 0 {
		return fn(v)
	}
	s, rest := path[0], path[1:]
	switch s.Op {
	case opElem:
		if v.Kind() != reflect.Pointer || v.IsNil() {
			return fmt.Errorf("a pointer step on %s", v.Type())
		}
		return applyWith(v.Elem(), rest, fn)
	case opField:
		if v.Kind() != reflect.Struct || s.Index >= v.NumField() {
			return fmt.Errorf("a field step on %s", v.Type())
		}
		return applyWith(v.Field(s.Index), rest, fn)
	case opIndex:
		if (v.Kind() != reflect.Slice && v.Kind() != reflect.Array) || s.Index >= v.Len() {
			return fmt.Errorf("an index step on %s", v.Type())
		}
		return applyWith(v.Index(s.Index), rest, fn)
	case opKey:
		if v.Kind() != reflect.Map {
			return fmt.Errorf("a key step on %s", v.Type())
		}
		k := reflect.ValueOf(s.Key)
		if k.Type() != v.Type().Key() {
			k = k.Convert(v.Type().Key())
		}
		e := v.MapIndex(k)
		if !e.IsValid() {
			return fmt.Errorf("key %q is missing", s.Key)
		}
		// A pointer element is patched through the pointer: nothing to store back.
		if e.Kind() == reflect.Pointer && !e.IsNil() {
			if len(rest) > 0 && rest[0].Op == opElem {
				return applyWith(e.Elem(), rest[1:], fn)
			}
		}
		// A map element is not addressable: patch a copy and store it back.
		c := reflect.New(e.Type()).Elem()
		c.Set(e)
		if err := applyWith(c, rest, fn); err != nil {
			return err
		}
		v.SetMapIndex(k, c)
		return nil
	}
	return fmt.Errorf("unknown step %d", s.Op)
}

func sortedMapKeys(m reflect.Value) []reflect.Value {
	keys := m.MapKeys()
	sort.Slice(keys, func(i, j int) bool { return keys[i].String() < keys[j].String() })
	return keys
}
