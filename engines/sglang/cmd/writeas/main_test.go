// Original to blis-sglang.

package main

import (
	"os"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/fields"
)

func build(t *testing.T) *Document {
	t.Helper()
	status, err := os.ReadFile("../../fields/status.json")
	if err != nil {
		t.Fatal(err)
	}
	doc, err := Build(status)
	if err != nil {
		t.Fatal(err)
	}
	return doc
}

// fields.json states the generator's placements: every entry's write_as is the generator's for its
// name and source, and every entry has one. So a key the engine block gains or loses, or a variable
// the engine starts or stops reading, fails here until fields.json is regenerated through the
// generator (CI runs the same check with gen_fields.py --check).
func TestFieldsJSONStatesTheGeneratorsPlacement(t *testing.T) {
	doc := build(t)
	l, err := fields.Load("../../fields.json")
	if err != nil {
		t.Fatal(err)
	}
	if len(l.Fields) != len(doc.Fields) {
		t.Errorf("fields.json has %d entries and the generator places %d", len(l.Fields), len(doc.Fields))
	}
	for _, f := range l.Fields {
		want, ok := doc.Fields[string(f.Source)+":"+f.Name]
		switch {
		case f.WriteAs == nil:
			t.Errorf("%s (%s): no write_as", f.Name, f.Source)
		case !ok:
			t.Errorf("%s (%s): the generator does not place it", f.Name, f.Source)
		case *f.WriteAs != want:
			t.Errorf("%s (%s): write_as %+v, the generator writes %+v", f.Name, f.Source, *f.WriteAs, want)
		}
	}
}

// The tables hold the code they cite: each entry is a ServerArgs field whose target is a key of
// the Deployment, and a wrong entry is refused.
func TestTheTablesAreTheCodes(t *testing.T) {
	if err := checkTables(); err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{"pool.role", "pool.parallel.tp", "pool.parallel.enable_expert_parallel"} {
		if !DeploymentPath(p) {
			t.Errorf("%s is a key of the Deployment, and DeploymentPath says not", p)
		}
	}
	if DeploymentPath("pool.parallel.ep") {
		t.Error("pool.parallel.ep is not a key of the Deployment, and DeploymentPath says it is")
	}
	derivedNames["not_a_server_arg"] = "pool.parallel.tpp"
	defer delete(derivedNames, "not_a_server_arg")
	err := checkTables()
	for _, want := range []string{"not_a_server_arg: not a ServerArgs field", "pool.parallel.tpp is not a key"} {
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("a wrong table entry: %v, want %q", err, want)
		}
	}
}
