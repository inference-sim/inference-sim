package engineconfig

import (
	"testing"

	"gopkg.in/yaml.v3"
)

// An unstated redundant count and a stated 0 decode apart, since the engine fills in only an
// unstated one (vllm/config/vllm.py:1626-1630@0fda86a35419).
func TestEPLBKeepsAnUnstatedCountApartFromZero(t *testing.T) {
	var unstated, zero EPLB
	if err := yaml.Unmarshal([]byte("enable_eplb: true\n"), &unstated); err != nil {
		t.Fatal(err)
	}
	if err := yaml.Unmarshal([]byte("enable_eplb: true\nnum_redundant_experts: 0\n"), &zero); err != nil {
		t.Fatal(err)
	}
	if unstated.NumRedundantExperts != nil {
		t.Errorf("unstated count decoded as %d, want none", *unstated.NumRedundantExperts)
	}
	if zero.NumRedundantExperts == nil || *zero.NumRedundantExperts != 0 {
		t.Errorf("stated 0 decoded as %v, want 0", zero.NumRedundantExperts)
	}
}

// An unstated redundant count resolves to the smallest that makes the width divide, as vLLM's
// get_min_num_redundant_experts does (vllm/config/parallel.py:39-41@0fda86a35419); a stated
// count is kept as stated.
func TestRedundantExpertsResolvesAnUnstatedCount(t *testing.T) {
	for _, c := range []struct {
		stated            *int
		experts, ep, want int
	}{
		{nil, 224, 72, 64}, {nil, 128, 12, 4}, {nil, 256, 8, 0}, {nil, 8, 1, 0},
		{new(0), 128, 12, 0}, {new(5), 128, 12, 5},
	} {
		if got := RedundantExperts(c.stated, c.experts, c.ep); got != c.want {
			t.Errorf("RedundantExperts(%v, %d, %d) = %d, want %d", c.stated, c.experts, c.ep, got, c.want)
		}
	}
}
