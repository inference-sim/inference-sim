package load

import (
	"bytes"
	"encoding/gob"
	"flag"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/validate/dataset"
)

var updateSnapshot = flag.Bool("update", false, "rewrite snapshot/embedded.gob from the checked embedded data")

// longWay reads and checks the embedded data without the snapshot.
func longWay(t *testing.T) *Data {
	t.Helper()
	saved := embeddedSnapshot
	embeddedSnapshot = nil
	defer func() { embeddedSnapshot = saved }()
	d, err := Embedded()
	if err != nil {
		t.Fatal(err)
	}
	return d
}

// The snapshot is current: it was written from the embedded files this build holds, and decoded it
// is deeply equal to the data the long way reads and checks. With -update it is rewritten first.
func TestEmbeddedSnapshotIsCurrent(t *testing.T) {
	want := longWay(t)
	if *updateSnapshot {
		raw, err := writeSnapshot(want.catalog, want.registry, want.setFile, want.Catalog.Hash, want.Registry.Hash)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join("snapshot", "embedded.gob"), raw, 0o644); err != nil {
			t.Fatal(err)
		}
		embeddedSnapshot = raw
	}
	c, r, setFile, err := fromSnapshot(embeddedSnapshot, want.Catalog.Hash, want.Registry.Hash)
	if err != nil {
		t.Fatal(err)
	}
	if c == nil {
		// A shipped binary must never take the slow path by accident: the substrate CI job runs this on
		// every change under substrate/, data included, and a data change that does not rewrite the
		// snapshot fails here.
		t.Fatal("the snapshot was written from other data: run go test ./substrate/load -run TestEmbeddedSnapshotIsCurrent -update and commit snapshot/embedded.gob")
	}
	if !reflect.DeepEqual(c, want.catalog) || !reflect.DeepEqual(r, want.registry) || !reflect.DeepEqual(setFile, want.setFile) {
		t.Fatal("the snapshot decodes to data other than the checked embedded data")
	}
	got, err := Embedded()
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got.catalog, want.catalog) || !reflect.DeepEqual(got.registry, want.registry) ||
		!reflect.DeepEqual(got.Catalog, want.Catalog) || !reflect.DeepEqual(got.Registry, want.Registry) {
		t.Fatal("Embedded through the snapshot differs from the long way")
	}
}

// A snapshot written from other data is never used: the run reads and checks its files instead.
func TestASnapshotOfOtherDataIsNotUsed(t *testing.T) {
	want := longWay(t)
	stale, err := writeSnapshot(&dataset.Catalog{}, &dataset.Registry{}, nil, "other", "other")
	if err != nil {
		t.Fatal(err)
	}
	if c, _, _, err := fromSnapshot(stale, want.Catalog.Hash, want.Registry.Hash); err != nil || c != nil {
		t.Fatalf("a snapshot of other data was accepted: %v %v", c != nil, err)
	}
	saved := embeddedSnapshot
	embeddedSnapshot = stale
	defer func() { embeddedSnapshot = saved }()
	got, err := Embedded()
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got.catalog, want.catalog) || !reflect.DeepEqual(got.registry, want.registry) {
		t.Fatal("a stale snapshot changed the data a run reads")
	}
}

// The patches restore what gob drops: a pointer to a zero value and an empty slice or map, at any
// depth, including inside a map's struct values and an array's elements.
func TestSnapshotPatchesRestoreWhatGobDrops(t *testing.T) {
	type inner struct {
		Flag  *bool
		Rate  *float64
		Edges []int
		Tags  map[string]int
	}
	type outer struct {
		ByName map[string]inner
		Ptrs   map[string]*inner
		List   []inner
		Pair   [2]inner
	}
	f, z := false, 0.0
	a := &outer{
		ByName: map[string]inner{"x": {Flag: &f, Edges: []int{}}},
		Ptrs:   map[string]*inner{"y": {Rate: &z, Tags: map[string]int{}}},
		List:   []inner{{Flag: &f}, {Edges: []int{}}},
		Pair:   [2]inner{{Flag: &f}, {Rate: &z}},
	}
	b := roundTrip(t, a)
	if reflect.DeepEqual(a, b) {
		t.Fatal("gob kept every value: this test no longer tests a patch")
	}
	ps, err := patchesFor(reflect.ValueOf(a), reflect.ValueOf(b))
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range ps {
		if err := apply(reflect.ValueOf(b), p.Path, p.Kind); err != nil {
			t.Fatal(err)
		}
	}
	if !reflect.DeepEqual(a, b) {
		t.Fatalf("patched %+v, want %+v", b, a)
	}
}

func roundTrip[T any](t *testing.T, v *T) *T {
	t.Helper()
	var buf bytes.Buffer
	if err := gob.NewEncoder(&buf).Encode(v); err != nil {
		t.Fatal(err)
	}
	out := new(T)
	if err := gob.NewDecoder(&buf).Decode(out); err != nil {
		t.Fatal(err)
	}
	return out
}

// A snapshot is read back as the data it was written from, and only when it was written from these
// hashes: an empty one, one of other data (either hash differing), one with no catalog or registry
// and one whose patches do not apply to its data are each answered by reading the files instead
// (nil data) or by an error, never by a wrong catalog.
func TestASnapshotReadsBackAsWrittenAndRefusesTheRest(t *testing.T) {
	cat, reg, set := &dataset.Catalog{Models: map[string]*model.Graph{}}, &dataset.Registry{}, map[string]string{"a": "b"}
	raw, err := writeSnapshot(cat, reg, set, "c1", "r1")
	if err != nil {
		t.Fatal(err)
	}
	c, r, s, err := fromSnapshot(raw, "c1", "r1")
	if err != nil || c == nil || !reflect.DeepEqual(c, cat) || !reflect.DeepEqual(r, reg) || !reflect.DeepEqual(s, set) {
		t.Fatalf("a written snapshot read back as %+v %+v %v, %v", c, r, s, err)
	}
	encode := func(s snapshot) []byte {
		b, err := encodeSnapshot(s)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	badPatch := []patch{{Path: []step{{Op: opField, Index: 99}}, Kind: patchZeroPointer}}
	for _, c := range []struct {
		name           string
		raw            []byte
		catalog, regis string
		wantData       bool
		wantErr        bool
	}{
		{"no snapshot", nil, "c1", "r1", false, false},
		{"other catalog hash", raw, "c2", "r1", false, false},
		{"other registry hash", raw, "c1", "r2", false, false},
		{"not a snapshot", []byte{1}, "c1", "r1", false, true},
		{"no catalog", encode(snapshot{CatalogHash: "c1", RegistryHash: "r1", Registry: reg}), "c1", "r1", false, true},
		{"no registry", encode(snapshot{CatalogHash: "c1", RegistryHash: "r1", Catalog: cat}), "c1", "r1", false, true},
		{"a catalog patch that does not apply", encode(snapshot{CatalogHash: "c1", RegistryHash: "r1", Catalog: cat, Registry: reg, CatalogPatches: badPatch}), "c1", "r1", false, true},
		{"a registry patch that does not apply", encode(snapshot{CatalogHash: "c1", RegistryHash: "r1", Catalog: cat, Registry: reg, RegistryPatches: badPatch}), "c1", "r1", false, true},
	} {
		t.Run(c.name, func(t *testing.T) {
			got, _, _, err := fromSnapshot(c.raw, c.catalog, c.regis)
			if (err != nil) != c.wantErr || (got != nil) != c.wantData {
				t.Fatalf("data %v, error %v; want data %v, error %v", got != nil, err, c.wantData, c.wantErr)
			}
		})
	}
}

// The walk that makes a snapshot exact refuses every difference a patch cannot restore, wherever it
// lies (the first or last element, inside a map value, an array or an interface), and states no patch
// for values gob kept.
func TestPatchesForRefusesWhatASnapshotCannotCarry(t *testing.T) {
	type hidden struct{ x int }
	type withIface struct{ I any }
	one, two := 1, 2
	for _, c := range []struct {
		name    string
		a, b    any
		wantErr bool
	}{
		{"an unexported field that is set", hidden{x: 1}, hidden{x: 1}, true},
		{"a nil pointer decoded as set", (*int)(nil), &one, true},
		{"a nil map decoded as set", map[string]int(nil), map[string]int{}, true},
		{"a nil slice decoded as set", []int(nil), []int{}, true},
		{"a map keyed by a number", map[int]int{1: 1}, map[int]int{1: 1}, true},
		{"entries lost from a map", map[string]int{"a": 1, "b": 2}, map[string]int{"a": 1}, true},
		{"a key replaced", map[string]int{"a": 1}, map[string]int{"b": 1}, true},
		{"a map value that changed", map[string][]int{"k": {1}}, map[string][]int{"k": {2}}, true},
		{"a slice that lost an element", []int{1, 2}, []int{1}, true},
		{"the first slice element changed", []int{1, 2, 3}, []int{9, 2, 3}, true},
		{"the last slice element changed", []int{1, 2, 3}, []int{1, 2, 9}, true},
		{"the first array element changed", [3]int{1, 2, 3}, [3]int{9, 2, 3}, true},
		{"the last array element changed", [3]int{1, 2, 3}, [3]int{1, 2, 9}, true},
		{"an interface that lost its value", withIface{1}, withIface{nil}, true},
		{"an interface that gained a value", withIface{nil}, withIface{1}, true},
		{"an interface holding another type", withIface{1}, withIface{"1"}, true},
		{"an interface holding another value", withIface{1}, withIface{2}, true},
		{"an interface holding the same value", withIface{1}, withIface{1}, false},
		{"a pointer to another value", &one, &two, true},
		{"an empty slice kept by gob", []int{}, []int{}, false},
		{"slices that agree", []int{1, 2}, []int{1, 2}, false},
		{"arrays that agree", [2]int{1, 2}, [2]int{1, 2}, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			ps, err := patchesFor(reflect.ValueOf(c.a), reflect.ValueOf(c.b))
			if (err != nil) != c.wantErr {
				t.Fatalf("error %v, want error %v", err, c.wantErr)
			}
			if !c.wantErr && len(ps) != 0 {
				t.Fatalf("patches %+v for values gob kept", ps)
			}
		})
	}
}

// A patch that does not fit the data it is applied to is an error, not a change: each kind of step
// and each kind of patch is refused on a value of another shape, on an index out of range and on a key
// that is missing.
func TestAPatchThatDoesNotFitTheDataIsRefused(t *testing.T) {
	type inner struct{ P *int }
	type outer struct {
		N    int
		S    []int
		M    map[string]inner
		Ptr  *inner
		List []int
	}
	fresh := func() reflect.Value {
		return reflect.ValueOf(&outer{S: []int{1}, M: map[string]inner{}, List: []int{1}})
	}
	field := func(i int) step { return step{Op: opField, Index: i} }
	for _, c := range []struct {
		name string
		path []step
		kind patchKind
		ok   bool
	}{
		{"a zero pointer where there is a pointer", []step{{Op: opElem}, field(3)}, patchZeroPointer, true},
		{"a zero pointer where there is an int", []step{{Op: opElem}, field(0)}, patchZeroPointer, false},
		{"an empty slice where there is a slice", []step{{Op: opElem}, field(1)}, patchEmptySlice, true},
		{"an empty slice where there is an int", []step{{Op: opElem}, field(0)}, patchEmptySlice, false},
		{"an empty map where there is a map", []step{{Op: opElem}, field(2)}, patchEmptyMap, true},
		{"an empty map where there is a slice", []step{{Op: opElem}, field(1)}, patchEmptyMap, false},
		{"an unknown patch", []step{{Op: opElem}, field(1)}, patchKind(99), false},
		{"a pointer step on a struct", []step{{Op: opElem}, {Op: opElem}}, patchEmptySlice, false},
		{"a field step on a pointer", []step{field(0)}, patchEmptySlice, false},
		{"a field out of range", []step{{Op: opElem}, field(9)}, patchEmptySlice, false},
		{"an index step on a struct", []step{{Op: opElem}, {Op: opIndex, Index: 0}}, patchEmptySlice, false},
		{"an index out of range", []step{{Op: opElem}, field(4), {Op: opIndex, Index: 1}}, patchEmptySlice, false},
		{"a key step on a slice", []step{{Op: opElem}, field(1), {Op: opKey, Key: "k"}}, patchEmptySlice, false},
		{"a key that is missing", []step{{Op: opElem}, field(2), {Op: opKey, Key: "k"}}, patchZeroPointer, false},
		{"an unknown step", []step{{Op: stepOp(99)}}, patchEmptySlice, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			if err := apply(fresh(), c.path, c.kind); (err == nil) != c.ok {
				t.Fatalf("apply: %v, want success %v", err, c.ok)
			}
		})
	}
	// A patch on a map element is stored back into the map.
	o := &outer{M: map[string]inner{"k": {}}}
	if err := apply(reflect.ValueOf(o), []step{{Op: opElem}, field(2), {Op: opKey, Key: "k"}, field(0)}, patchZeroPointer); err != nil || o.M["k"].P == nil {
		t.Fatalf("a zero-pointer patch inside a map value: %v, %+v", err, o.M)
	}
	// A patch cannot reach a value it cannot set: a struct held by value in an interface of the caller.
	if err := apply(reflect.ValueOf(outer{}).Field(1), nil, patchEmptySlice); err == nil {
		t.Fatal("a patch was applied to a value that cannot be set")
	}
}

// Writing the snapshot twice from the same data gives the same bytes: a regenerated snapshot
// differs from the committed one only when the data do, and its hash is a stable name for it.
func TestSnapshotWriterIsDeterministic(t *testing.T) {
	want := longWay(t)
	write := func() []byte {
		raw, err := writeSnapshot(want.catalog, want.registry, want.setFile, want.Catalog.Hash, want.Registry.Hash)
		if err != nil {
			t.Fatal(err)
		}
		return raw
	}
	first := write()
	for i := 0; i < 3; i++ {
		if !bytes.Equal(first, write()) {
			t.Fatalf("write %d differs from the first: equal data gave different bytes", i+2)
		}
	}
}

// A snapshot of data holding maps of every scalar kind, in a table, a slice and a struct, reads back
// as the data, and equal data written twice give equal bytes.
func TestMapsOfEveryScalarKindSurviveTheSnapshotInOrder(t *testing.T) {
	type leaf struct {
		S map[string]string
		I map[string]int32
		U map[string]uint8
		F map[string]float64
		B map[string]bool
		E map[string]int
	}
	type root struct {
		Table map[string]*leaf
		List  []leaf
		One   leaf
	}
	mk := func() leaf {
		return leaf{S: map[string]string{"a": "x", "b": "y", "c": "z"}, I: map[string]int32{"a": -1, "b": 2}, U: map[string]uint8{"a": 200, "b": 1},
			F: map[string]float64{"a": 1.5, "b": -2}, B: map[string]bool{"a": true, "b": false}, E: map[string]int{}}
	}
	l := mk()
	a := &root{Table: map[string]*leaf{"p": &l, "q": {S: map[string]string{"k": "v"}}}, List: []leaf{mk(), mk()}, One: mk()}
	type wrap struct {
		R           *root
		MapPatches  []mapPatch
		Placeholder int
	}
	w := &wrap{R: a}
	ps, restore, err := takeLeafMaps(reflect.ValueOf(w))
	if err != nil {
		t.Fatal(err)
	}
	if a.One.S != nil || len(ps) == 0 {
		t.Fatal("the leaf maps were not taken out")
	}
	restore()
	if !reflect.DeepEqual(a.One, mk()) || len(a.Table["p"].S) != 3 {
		t.Fatal("the leaf maps were not put back")
	}
	ps, restore, err = takeLeafMaps(reflect.ValueOf(w))
	if err != nil {
		t.Fatal(err)
	}
	defer restore()
	b := &wrap{R: roundTrip(t, w).R}
	for _, p := range ps {
		if err := applyWith(reflect.ValueOf(b), p.Path, func(v reflect.Value) error { return putLeafMap(v, p) }); err != nil {
			t.Fatal(err)
		}
	}
	// The empty map is not a patch: gob drops it, as it always has.
	b.R.One.E, b.R.Table["p"].E = map[string]int{}, map[string]int{}
	for i := range b.R.List {
		b.R.List[i].E = map[string]int{}
	}
	restore()
	if !reflect.DeepEqual(a, b.R) {
		t.Fatalf("read back %+v, want %+v", b.R, a)
	}
}
