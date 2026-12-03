// Original to blis-sglang.

package blissglang

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/fields"
)

// Behaviour contract (the speculation fields).
//
// The scheduler traces of oracle/scenarios-sched-spec record SGLang's own EAGLE and NEXTN (EAGLE) runs at one to
// sixty-three draft steps, and the port reproduces them; the lowering prices the draft chain of such a pool
// (lower.DraftPasses). So speculative_algorithm, speculative_num_steps and speculative_num_draft_tokens are
// modelled, for the values those traces set and no others: an algorithm outside the EAGLE family (STANDALONE, NGRAM,
// DSPARK, DFLASH ...) is a value no trace covers, and a draft-token count past SGLang's own comparison edge is too.
// speculative_eagle_topk stays not modelled, citing the issue that tracks tree drafting (#2355): no recorded trace
// states it (the scenarios do, the golden traces echo only the fields their record_server_args list names), and the
// engine refuses a value above one by name (sglangengine refuseUnmodelled).
func TestSpeculationFieldsAreModelledForTheValuesTheTracesSet(t *testing.T) {
	l, err := fields.Load("fields.json")
	if err != nil {
		t.Fatal(err)
	}
	byName := map[string]fields.Field{}
	for _, f := range l.Fields {
		byName[f.Name] = f
	}
	for _, c := range []struct {
		field string
		value any
		want  bool
	}{
		{"speculative_algorithm", "EAGLE", true},
		{"speculative_algorithm", "STANDALONE", false},
		{"speculative_algorithm", "NGRAM", false},
		{"speculative_algorithm", "DSPARK", false},
		{"speculative_num_steps", float64(3), true},
		{"speculative_num_steps", float64(5), true},
		{"speculative_num_draft_tokens", float64(4), true},
		{"speculative_num_draft_tokens", float64(6), true},
		{"speculative_num_draft_tokens", float64(1000), false},
	} {
		f, ok := byName[c.field]
		if !ok {
			t.Fatalf("%s is not in the field list", c.field)
		}
		if f.Status != fields.StatusModelled || len(f.Evidence.Traces) == 0 {
			t.Errorf("%s: status %q with %d traces, want modelled with its traces", c.field, f.Status, len(f.Evidence.Traces))
			continue
		}
		got, err := f.ValueClasses.Covers(c.value)
		if err != nil {
			t.Errorf("%s=%v: %v", c.field, c.value, err)
		}
		if got != c.want {
			t.Errorf("%s=%v covered by the evidence: %t, want %t", c.field, c.value, got, c.want)
		}
	}
	topk := byName["speculative_eagle_topk"]
	if topk.Status != fields.StatusNotModelled || !strings.Contains(topk.Evidence.Issue, "#2355") {
		t.Errorf("speculative_eagle_topk: status %q issue %q, want not_modelled citing #2355 until a trace states it", topk.Status, topk.Evidence.Issue)
	}
}
