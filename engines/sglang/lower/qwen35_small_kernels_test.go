package lower

import "testing"

// A Qwen3.5 pool carries the engine's small-kernel pass count (15 beyond the counted four); the linear-attention
// chunk kernels' measured time rides only on an h200; a model of another architecture carries neither.
func TestQwen35CarriesTheSmallKernelPassesAndOnlyOnAnH200TheGDNTime(t *testing.T) {
	for _, tc := range []struct {
		model, chip string
		passes, ns  float64
	}{
		{"qwen3.5-397b-a17b-fp8", "h200", 15, 26},
		{"qwen3.5-397b-a17b-fp8", "b200", 15, 0},
		{"glm-5.2-fp8", "h200", 0, 0},
	} {
		in := PoolInput{Deployment: pool(t, 8, "mem_fraction_static: 0.85\n"), Model: catalogGraph(t, tc.model), Chip: chipFile(t, tc.chip)}
		l, err := Pool(in)
		if err != nil {
			t.Fatalf("%s on %s: %v", tc.model, tc.chip, err)
		}
		if l.Plan.PrefillSmallKernelPasses != tc.passes || l.Plan.PrefillRecurrentNanos != tc.ns {
			t.Errorf("%s on %s: passes %v, GDN ns %v, want %v and %v", tc.model, tc.chip,
				l.Plan.PrefillSmallKernelPasses, l.Plan.PrefillRecurrentNanos, tc.passes, tc.ns)
		}
	}
}
