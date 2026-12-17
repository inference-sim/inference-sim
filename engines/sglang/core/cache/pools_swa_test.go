// Original to blis-sglang.

package cache

import "testing"

// The hybrid SWA split against SGLang's own config_from_budget at c4af57ff, run on the Laguna-S-2.1 h200 tp-8
// shape (full cell 6,144 B, SWA cell 18,432 B, window 512, page 64, budget 102,829,358,954 B): the ratio
// path, --max-total-tokens over each path, and SWARequestCapPoolConfigurator at max_running_requests 64,
// disable_radix_cache and chunked_prefill_size 8192, with and without the overlap schedule.
func TestHybridSWATokenCapacityIsSGLangs(t *testing.T) {
	const budget, full, page = 102829358954, 6144, 64
	capOf := func(disableOverlap bool) int {
		return SWARequestCap(SWARequestCapInput{PageSize: page, Window: 512, AttnDPSize: 1, MaxRunningRequests: 64,
			EvictionInterval: 128, DisableOverlap: disableOverlap, ChunkedPrefill: 8192})
	}
	ptr := func(v int) *int { return &v }
	for _, tc := range []struct {
		name              string
		s                 HybridSWA
		maxTotal          *int
		wantFull, wantSWA int
	}{
		{"ratio", HybridSWA{SWACellBytes: 18432, Ratio: 0.8, Window: 512}, nil, 4922496, 3937984},
		{"ratio-max-total-tokens", HybridSWA{SWACellBytes: 18432, Ratio: 0.8, Window: 512}, ptr(1000000), 1000000, 800000},
		{"request-cap", HybridSWA{SWACellBytes: 18432, Ratio: 0.8, Window: 512, RequestCap: capOf(false)}, nil, 16539712, 65600},
		{"request-cap-no-overlap", HybridSWA{SWACellBytes: 18432, Ratio: 0.8, Window: 512, RequestCap: capOf(true)}, nil, 16564288, 57408},
		{"request-cap-max-total-tokens", HybridSWA{SWACellBytes: 18432, Ratio: 0.8, Window: 512, RequestCap: capOf(false)}, ptr(1000000), 1000000, 65600},
	} {
		f, s, err := HybridSWATokenCapacity(budget, full, tc.s, page, tc.maxTotal)
		if err != nil || f != tc.wantFull || s != tc.wantSWA {
			t.Errorf("%s: full %d, SWA %d (%v); want SGLang's %d and %d", tc.name, f, s, err, tc.wantFull, tc.wantSWA)
		}
	}
	// validate_swa_pool_size: an SWA pool at or below window + page admits no request.
	if _, _, err := HybridSWATokenCapacity(10000000, full, HybridSWA{SWACellBytes: 18432, Ratio: 0.8, Window: 512}, page, nil); err == nil {
		t.Error("an SWA pool of 320 tokens under a 512-token window was accepted; SGLang raises")
	}
}
