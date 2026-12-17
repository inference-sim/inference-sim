// Original to blis-sglang.

package cache

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/inference-sim/inference-sim/engines/sglang/internal/testgz"
)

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

// Every swa_pools entry of oracle/scenarios-pools/hybrid-swa-sizing.json, sized by the port from the entry's
// inputs, splits the budget as SGLang's own create_memory_pool_configurator and config_from_budget did in the
// golden (oracle/run_pools.py): the configurator chosen, the request cap, both pools' tokens, and the two
// refusals.
func TestHybridSWASplitMatchesTheOracle(t *testing.T) {
	type entry struct {
		Name           string
		DType          string `json:"dtype"`
		FullLayers     int    `json:"full_layers"`
		SWALayers      int    `json:"swa_layers"`
		HeadNum        int    `json:"head_num"`
		HeadDim        int    `json:"head_dim"`
		Window         int    `json:"sliding_window_size"`
		PageSize       int    `json:"page_size"`
		AvailableBytes int64  `json:"available_bytes"`
		AttnDPSize     int    `json:"attn_dp_size"`
		ServerArgs     struct {
			MaxRunningRequests     *int     `json:"max_running_requests"`
			DisableRadixCache      bool     `json:"disable_radix_cache"`
			ChunkedPrefillSize     *int     `json:"chunked_prefill_size"`
			DisableOverlapSchedule bool     `json:"disable_overlap_schedule"`
			MaxTotalTokens         *int     `json:"max_total_tokens"`
			SWAFullTokensRatio     *float64 `json:"swa_full_tokens_ratio"`
			NumSteps               int      `json:"speculative_num_steps"`
			NumDraftTokens         int      `json:"speculative_num_draft_tokens"`
			DisaggregationMode     string   `json:"disaggregation_mode"`
			DecodeExtraSlots       int      `json:"disaggregation_decode_extra_slots"`
		} `json:"server_args"`
	}
	var sq struct {
		SWAPools []entry `json:"swa_pools"`
	}
	raw, err := os.ReadFile(filepath.Join("..", "..", "oracle", "scenarios-pools", "hybrid-swa-sizing.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &sq); err != nil {
		t.Fatal(err)
	}
	type answer struct {
		Name, Configurator, Raises string
		FullCell                   int64 `json:"full_cell_bytes"`
		SWACell                    int64 `json:"swa_cell_bytes"`
		SWACap                     int   `json:"swa_cap"`
		FullTokens                 int   `json:"full_tokens"`
		SWATokens                  int   `json:"swa_tokens"`
	}
	var golden struct {
		SWAPools []answer `json:"swa_pools"`
	}
	raw, err = testgz.ReadFile(filepath.Join(PoolsGoldenDir, "direct", "hybrid-swa-sizing.trace.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &golden); err != nil {
		t.Fatal(err)
	}
	if len(golden.SWAPools) != len(sq.SWAPools) || len(sq.SWAPools) == 0 {
		t.Fatalf("%d golden answers for %d entries", len(golden.SWAPools), len(sq.SWAPools))
	}
	for i, e := range sq.SWAPools {
		g := golden.SWAPools[i]
		elem := int64(2)
		if e.DType == "float8_e4m3fn" {
			elem = 1
		}
		full, swaCell := int64(e.FullLayers*e.HeadNum*2*e.HeadDim)*elem, int64(e.SWALayers*e.HeadNum*2*e.HeadDim)*elem
		if full != g.FullCell || swaCell != g.SWACell {
			t.Errorf("%s: cells %d and %d B, SGLang's %d and %d", e.Name, full, swaCell, g.FullCell, g.SWACell)
		}
		a := e.ServerArgs
		s := HybridSWA{SWACellBytes: swaCell, Ratio: 0.8, Window: e.Window}
		if a.SWAFullTokensRatio != nil {
			s.Ratio = *a.SWAFullTokensRatio
		}
		chunk := 0
		if a.ChunkedPrefillSize != nil {
			chunk = *a.ChunkedPrefillSize
		}
		decode := a.DisaggregationMode == "decode"
		if a.MaxRunningRequests != nil && a.DisableRadixCache && (decode || chunk > 0) {
			s.RequestCap = SWARequestCap(SWARequestCapInput{PageSize: e.PageSize, Window: e.Window, AttnDPSize: max(e.AttnDPSize, 1),
				MaxRunningRequests: *a.MaxRunningRequests, EvictionInterval: 128, DraftTokens: a.NumDraftTokens,
				DecodeReserve: 2 * max(a.NumSteps, a.NumDraftTokens), Decode: decode, DecodeExtraSlots: a.DecodeExtraSlots,
				DisableOverlap: a.DisableOverlapSchedule, ChunkedPrefill: chunk})
		}
		wantCap := g.Configurator == "SWARequestCapPoolConfigurator"
		if (s.RequestCap > 0) != wantCap || s.RequestCap != g.SWACap {
			t.Errorf("%s: request cap %d, SGLang's %s with cap %d", e.Name, s.RequestCap, g.Configurator, g.SWACap)
		}
		f, w, err := HybridSWATokenCapacity(e.AvailableBytes, full, s, e.PageSize, a.MaxTotalTokens)
		if (err != nil) != (g.Raises != "") || f != g.FullTokens || w != g.SWATokens {
			t.Errorf("%s: full %d, SWA %d (%v); SGLang's %d and %d (raises %q)", e.Name, f, w, err, g.FullTokens, g.SWATokens, g.Raises)
		}
	}
}
