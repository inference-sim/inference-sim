package contracts

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/homes"
)

// SIM-19, generated from the document schemas: for every top-level field of every document, the
// field placed in each other document is refused by name, and the refusal names the document it
// belongs in. The cases are the schemas' own fields (homes.Fields), so a field added to a
// schema is covered the day it is added.
func TestAFieldPlacedInAnotherDocumentIsRefusedByNameAndHome(t *testing.T) {
	loaders := map[homes.Document]func(path string) error{
		homes.Scenario:   func(p string) error { _, err := LoadScenario(p); return err },
		homes.Deployment: func(p string) error { _, err := LoadDeployment(p); return err },
		homes.Workload:   func(p string) error { _, err := LoadWorkloadSpec(p); return err },
		homes.Frame:      func(p string) error { _, err := LoadFrame(p); return err },
	}
	tried := 0
	for _, in := range homes.Documents {
		for _, other := range homes.Documents {
			if other == in {
				continue
			}
			for _, key := range homes.Fields(other) {
				owner, ok := homes.Owner(key)
				if homes.Shared[key] || !ok || owner.Document == in || contains(homes.Fields(in), key) {
					continue // not an input, or the field is this document's own
				}
				path := filepath.Join(t.TempDir(), "doc.yaml")
				if err := os.WriteFile(path, []byte(key+": 1\n"), 0o644); err != nil {
					t.Fatal(err)
				}
				err := loaders[in](path)
				tried++
				if err == nil {
					t.Errorf("%s: %q placed in the %s document was accepted", other, key, in)
					continue
				}
				for _, want := range []string{key, "belongs in the " + string(owner.Document), "not the " + string(in) + " document"} {
					if !strings.Contains(err.Error(), want) {
						t.Errorf("%q in the %s document: the refusal does not say %q:\n%v", key, in, want, err)
					}
				}
			}
		}
	}
	if tried < 40 {
		t.Fatalf("non-vacuity: only %d placements tried", tried)
	}
}

// A field that no document has is refused as an unknown key, with no home named: the answer is
// the decoder's own.
func TestAFieldNoDocumentHasIsRefusedWithoutAHome(t *testing.T) {
	path := filepath.Join(t.TempDir(), "doc.yaml")
	if err := os.WriteFile(path, []byte("kind: Frame\nschema_version: 1\nstop: {rule: workload_end}\nnot_a_field: 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	_, err := LoadFrame(path)
	if err == nil || !strings.Contains(err.Error(), "not_a_field") || strings.Contains(err.Error(), "belongs in") {
		t.Errorf("want the decoder's refusal alone, got %v", err)
	}
}

// A scenario bundle (scenario and deployment in one file) is held to the same rule: a pool field
// written in the scenario half is sent to the deployment.
func TestABundleSendsAStrayFieldToItsDocument(t *testing.T) {
	path := filepath.Join(t.TempDir(), "bundle.yaml")
	body := "kind: Scenario\nname: x\npools: []\n---\nkind: Deployment\nname: x\npools: []\n"
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	_, _, err := LoadBundle(path)
	if err == nil || !strings.Contains(err.Error(), "pools belongs in the deployment document") {
		t.Errorf("want pools sent to the deployment document, got %v", err)
	}
}

func contains(list []string, s string) bool {
	for _, x := range list {
		if x == s {
			return true
		}
	}
	return false
}
