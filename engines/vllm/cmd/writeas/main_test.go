// Original to blis-vllm.

package main

import (
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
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

// The tables hold the code they cite in both directions: every key of the deployment's parallel
// block is the home of a vLLM setting or the source a derived one is read from, and every table
// entry is a configuration field whose target is a key of the Deployment. A wrong entry is refused.
func TestTheTablesAreTheCodes(t *testing.T) {
	homes := map[string]bool{}
	for _, tag := range parallelNames {
		homes[tag] = true
	}
	for _, from := range derivedNames {
		if p, ok := strings.CutPrefix(from, "pool.parallel."); ok {
			homes[p] = true
		}
	}
	pt := reflect.TypeOf(deployment.Parallelism{})
	for i := 0; i < pt.NumField(); i++ {
		tag, _, _ := strings.Cut(pt.Field(i).Tag.Get("yaml"), ",")
		if !homes[tag] {
			t.Errorf("parallel.%s: no vLLM setting is placed there or derived from it", tag)
		}
	}
	for _, p := range []string{"pd_transfer.connector", "pool.role", "pool.parallel.tp", "pool.parallel.data_parallel_load_balancing"} {
		if !DeploymentPath(p) {
			t.Errorf("%s is a key of the Deployment, and DeploymentPath says not", p)
		}
	}
	for _, p := range []string{"pool.parallel.ep", "pd_transfer.kv_role", "pool", "role"} {
		if DeploymentPath(p) {
			t.Errorf("%s is not a key of the Deployment, and DeploymentPath says it is", p)
		}
	}
	// Known-bad inputs: a table name status.json does not have, and one the engine block takes.
	config := map[string]bool{}
	for _, tb := range []map[string]string{parallelNames, flagNames, derivedNames} {
		for n := range tb {
			config[n] = true
		}
	}
	if err := checkTables(config); err != nil {
		t.Fatal(err)
	}
	delete(config, "tensor_parallel_size")
	if err := checkTables(config); err == nil || !strings.Contains(err.Error(), "tensor_parallel_size") {
		t.Errorf("a table name status.json lacks: %v", err)
	}
	parallelNames["max_num_seqs"] = "tp"
	defer delete(parallelNames, "max_num_seqs")
	config["tensor_parallel_size"], config["max_num_seqs"] = true, true
	if err := checkTables(config); err == nil || !strings.Contains(err.Error(), "max_num_seqs: the engine block takes it") {
		t.Errorf("a table name the block takes: %v", err)
	}
}
