package lower

import "testing"

// The plan names the sparse prefill backend SGLang resolves, whether the document states it or
// leaves it to resolution (dsaSplitBackendResolution), so the kernel never guesses from an empty
// field: stating the resolved value changes nothing in the plan.
func TestUnstatedSparsePrefillBackendLowersAsTheResolvedValue(t *testing.T) {
	for _, tc := range []struct{ model, chip, extra, want string }{
		{"glm-5.2-fp8", "b200", "kv_cache_dtype: fp8_e4m3\n", "trtllm"},
		{"glm-5.2-fp8", "h200", "kv_cache_dtype: fp8_e4m3\n", "flashmla_kv"},
		{"glm-5.2-fp8", "h200", "", "flashmla_sparse"},
	} {
		base := "mem_fraction_static: 0.85\n" + tc.extra
		in := func(extra string) PoolInput {
			return PoolInput{Deployment: pool(t, 8, base+extra), Model: catalogGraph(t, tc.model), Chip: chipFile(t, tc.chip)}
		}
		un, err := Pool(in(""))
		if err != nil {
			t.Fatalf("%s on %s: %v", tc.model, tc.chip, err)
		}
		st, err := Pool(in("dsa_prefill_backend: " + tc.want + "\n"))
		if err != nil {
			t.Fatalf("%s on %s stated: %v", tc.model, tc.chip, err)
		}
		if un.Plan.SparsePrefill != tc.want || st.Plan.SparsePrefill != tc.want {
			t.Errorf("%s on %s: unstated %q stated %q, want %q for both", tc.model, tc.chip,
				un.Plan.SparsePrefill, st.Plan.SparsePrefill, tc.want)
		}
	}
}
