package lower

import (
	"reflect"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// The plan states the sparse prefill kernel's form for the backend SGLang resolves, whether the document
// states dsa_prefill_backend or leaves it to resolution (dsaSplitBackendResolution): trtllm on SM100 with an
// fp8 cache is the gather, flashmla_sparse on SM90 pads a rank's heads to 64, and flashmla_kv states neither.
func TestTheSparsePrefillFormFollowsTheResolvedBackend(t *testing.T) {
	pad64 := []plan.HeadPad{{Below: 64, Heads: 64}}
	for _, tc := range []struct {
		model, chip, extra, backend string
		pad                         []plan.HeadPad
		gather                      bool
	}{
		{"glm-5.2-fp8", "b200", "kv_cache_dtype: fp8_e4m3\n", "trtllm", nil, true},
		{"glm-5.2-fp8", "h200", "kv_cache_dtype: fp8_e4m3\n", "flashmla_kv", nil, false},
		{"glm-5.2-fp8", "h200", "", "flashmla_sparse", pad64, false},
	} {
		base := "mem_fraction_static: 0.85\n" + tc.extra
		in := func(extra string) PoolInput {
			return PoolInput{Deployment: pool(t, 8, base+extra), Model: catalogGraph(t, tc.model), Chip: chipFile(t, tc.chip)}
		}
		un, err := Pool(in(""))
		if err != nil {
			t.Fatalf("%s on %s: %v", tc.model, tc.chip, err)
		}
		st, err := Pool(in("dsa_prefill_backend: " + tc.backend + "\n"))
		if err != nil {
			t.Fatalf("%s on %s stated: %v", tc.model, tc.chip, err)
		}
		for name, p := range map[string]plan.PoolPlan{"unstated": un.Plan, "stated": st.Plan} {
			if !reflect.DeepEqual(p.SparsePrefillHeadPad, tc.pad) || p.SparsePrefillGather != tc.gather {
				t.Errorf("%s on %s (%s %s): pad %v gather %v, want pad %v gather %v", tc.model, tc.chip, name,
					tc.backend, p.SparsePrefillHeadPad, p.SparsePrefillGather, tc.pad, tc.gather)
			}
		}
	}
}
