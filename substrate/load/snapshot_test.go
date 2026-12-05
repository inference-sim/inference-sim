package load

import (
	"bytes"
	"encoding/gob"
	"flag"
	substrate "github.com/inference-sim/inference-sim/substrate"
	"os"
	"path/filepath"
	"reflect"
	"testing"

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
		t.Fatal("the snapshot was written from other data: run go test ./substrate/load -run TestEmbeddedSnapshotIsCurrent -update")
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
// depth, including inside a map's struct values.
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
	}
	f, z := false, 0.0
	a := &outer{
		ByName: map[string]inner{"x": {Flag: &f, Edges: []int{}}},
		Ptrs:   map[string]*inner{"y": {Rate: &z, Tags: map[string]int{}}},
		List:   []inner{{Flag: &f}, {Edges: []int{}}},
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

// The committed snapshot was written from the embedded data this build holds, so a shipped binary
// never takes the slow path by accident. The substrate CI job runs this on every change under
// substrate/, data included; a data change that does not rewrite the snapshot fails here.
func TestCommittedSnapshotMatchesTheEmbeddedData(t *testing.T) {
	_, cat, err := readBase("catalog", "", substrate.Catalog, catalogRules())
	if err != nil {
		t.Fatal(err)
	}
	_, reg, err := readBase("registry", "", substrate.Registry, registryRules())
	if err != nil {
		t.Fatal(err)
	}
	var s snapshot
	if err := gob.NewDecoder(bytes.NewReader(embeddedSnapshot)).Decode(&s); err != nil {
		t.Fatalf("the committed snapshot does not decode: %v", err)
	}
	if s.CatalogHash != cat.Hash || s.RegistryHash != reg.Hash {
		t.Fatalf("the committed snapshot was written from other data (catalog %s, registry %s; embedded %s, %s): "+
			"run go test ./substrate/load -run TestEmbeddedSnapshotIsCurrent -update and commit snapshot/embedded.gob",
			s.CatalogHash, s.RegistryHash, cat.Hash, reg.Hash)
	}
}
