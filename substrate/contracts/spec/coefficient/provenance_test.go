package coefficient

import (
	"math"
	"slices"
	"testing"

	validate "github.com/inference-sim/inference-sim/substrate/contracts/check"
	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"
)

// problemsOf are the paths and messages of p's errors, relative to at.
func problemsOf(p *validate.Problems) []string {
	var out []string
	for _, e := range p.Errors() {
		out = append(out, e.Path+": "+e.Message)
	}
	slices.Sort(out)
	return out
}

// A value with an evidence record reads and validates as a registry coefficient does: for
// every way the record can be wrong, ValidateProvenance and the entry's own validation report
// the same problems at the same fields, and a valid record passes both (#2888 H2).
func TestValidateProvenanceIsTheEntrysRule(t *testing.T) {
	src := []Source{{Kind: vocab.SourceModel, Cite: "c", Role: vocab.RolePrimary}}
	measuredCase := []Source{{Kind: vocab.SourceMeasuredCase, Cite: "run-1", Role: vocab.RolePrimary}}
	for name, c := range map[string]struct {
		value float64
		pv    Provenance
		bad   bool
	}{
		"measured, uncited (the registry's legacy allowance)": {1, Provenance{Method: vocab.MethodMeasured}, false},
		"assumed with a rationale":                            {1, Provenance{Method: vocab.MethodAssumed, Rationale: "r"}, false},
		"calibrated with its cases and metrics":               {1, Provenance{Method: vocab.MethodCalibrated, Fitted: true, Rationale: "r", Sources: measuredCase, Validated: MetricList{"ttft"}}, false},
		"not charged at zero":                                 {0, Provenance{Method: vocab.MethodNotCharged, Rationale: "r"}, false},
		"an unknown method":                                   {1, Provenance{Method: "fitted"}, true},
		"assumed without a rationale":                         {1, Provenance{Method: vocab.MethodAssumed}, true},
		"a fitted assumption":                                 {1, Provenance{Method: vocab.MethodAssumed, Rationale: "r", Fitted: true}, true},
		"literature uncited":                                  {1, Provenance{Method: vocab.MethodLiterature, Rationale: "r"}, true},
		"roofline uncited":                                    {1, Provenance{Method: vocab.MethodRoofline, Rationale: "r"}, true},
		"transferred without its rule":                        {1, Provenance{Method: vocab.MethodTransferred, Rationale: "r", TransferredFrom: "hardware=h100"}, true},
		"a transfer rule on another method":                   {1, Provenance{Method: vocab.MethodAssumed, Rationale: "r", TransferRule: "x"}, true},
		"calibrated with no measured case":                    {1, Provenance{Method: vocab.MethodCalibrated, Rationale: "r", Sources: src, Validated: MetricList{"ttft"}}, true},
		"calibrated with no held-out metric":                  {1, Provenance{Method: vocab.MethodCalibrated, Rationale: "r", Sources: measuredCase}, true},
		"zero under another method":                           {0, Provenance{Method: vocab.MethodAssumed, Rationale: "r"}, true},
		"not charged above zero":                              {1, Provenance{Method: vocab.MethodNotCharged, Rationale: "r"}, true},
		"a non-finite value":                                  {math.NaN(), Provenance{Method: vocab.MethodMeasured}, true},
		"a source of an unknown kind":                         {1, Provenance{Method: vocab.MethodMeasured, Sources: []Source{{Kind: "blog", Cite: "c", Role: vocab.RolePrimary}}}, true},
		"a source with no citation":                           {1, Provenance{Method: vocab.MethodMeasured, Sources: []Source{{Kind: vocab.SourceModel, Role: vocab.RolePrimary}}}, true},
	} {
		t.Run(name, func(t *testing.T) {
			own := &validate.Problems{}
			ValidateProvenance(own, "x", c.value, c.pv)
			e := Entry{Name: "x", Value: c.value, Units: vocab.UnitDimensionless, Scope: Scope{Hardware: []string{"h200"}},
				Method: c.pv.Method, Fitted: c.pv.Fitted, Sources: c.pv.Sources, Rationale: c.pv.Rationale,
				TransferredFrom: c.pv.TransferredFrom, TransferRule: c.pv.TransferRule, Validated: c.pv.Validated}
			entry := &validate.Problems{}
			e.validate(entry, "x")
			got, want := problemsOf(own), problemsOf(entry)
			if !slices.Equal(got, want) {
				t.Errorf("ValidateProvenance reports %v; the entry's validation reports %v", got, want)
			}
			if (len(got) > 0) != c.bad {
				t.Errorf("problems %v, want refused=%v", got, c.bad)
			}
		})
	}
}
