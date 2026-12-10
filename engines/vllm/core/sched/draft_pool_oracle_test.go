// Original to blis-vllm.

package sched

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/testgz"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/upstream"
)

// full0 is the golden as the differential test reads it.
func full0(t *testing.T, golden string) trace {
	t.Helper()
	var tr trace
	readJSON(t, golden, &tr)
	return tr
}

// overlayGoldenDir holds the traces oracle/run_scheduler.py records for
// oracle/scenarios/overlay-72024 on vLLM with `vllm-project/vllm#72024` overlaid (build pr-72024).
const overlayGoldenDir = "testdata/golden-overlay-72024"

// The drafter pool's size is vLLM's own: for each build pr-72024 scenario, the size
// _private_pool_num_blocks gave (vllm/v1/core/kv_cache_planning.py:647-694@6cec31a2, recorded as
// kv_private_pools) equals kv.DraftPool.NumBlocks on the scenario's drafter group. A scenario
// whose trace is not yet recorded is skipped by name.
func TestDraftKVPoolDifferentialAgainstVLLM(t *testing.T) {
	scenarios, err := filepath.Glob("../../oracle/scenarios/overlay-72024/*.json")
	if err != nil || len(scenarios) == 0 {
		t.Fatalf("no build pr-72024 oracle scenarios (%v)", err)
	}
	for _, path := range scenarios {
		name := strings.TrimSuffix(filepath.Base(path), ".json")
		t.Run(name, func(t *testing.T) {
			var sc scenario
			readJSON(t, path, &sc)
			var extra struct {
				RequireOverlay string `json:"require_overlay"`
				Config         struct {
					// KVPlan is a planning-only case, which core/vllm TestDraftKVPoolPlanAgainstVLLM checks.
					KVPlan      bool `json:"kv_plan"`
					CacheConfig struct {
						DraftKVPool              bool     `json:"draft_kv_pool"`
						DraftKVPoolCacheFraction *float64 `json:"draft_kv_pool_cache_fraction"`
					} `json:"cache_config"`
				} `json:"config"`
			}
			readJSON(t, path, &extra)
			if extra.Config.KVPlan {
				t.Skip("a planning-only case: core/vllm TestDraftKVPoolPlanAgainstVLLM")
			}
			if extra.RequireOverlay != "72024" || !extra.Config.CacheConfig.DraftKVPool {
				t.Fatalf("a scenario under overlay-72024 states require_overlay 72024 and cache_config.draft_kv_pool")
			}
			golden := filepath.Join(overlayGoldenDir, name+".json")
			if !testgz.Exists(golden) {
				t.Skipf("no golden trace %s yet: the oracle records it on the 72024 overlay", golden)
			}
			var want struct {
				Provenance struct {
					// Overlay is what oracle-traces-vllm overlaid onto the pin's wheel.
					Overlay *struct {
						PR   int    `json:"pr"`
						Head string `json:"head"`
						Pin  string `json:"pin"`
					} `json:"overlay"`
				} `json:"provenance"`
				KVPrivatePools map[string]struct {
					NumBlocks            int `json:"num_blocks"`
					MaxConcurrentBatches int `json:"max_concurrent_batches"`
				} `json:"kv_private_pools"`
			}
			readJSON(t, golden, &want)
			b, _ := engineconfig.LookupBuild(engineconfig.BuildDraftKVPool)
			if o := want.Provenance.Overlay; o == nil || o.PR != b.PR || o.Head != b.Head || o.Pin != upstream.Commit {
				t.Fatalf("%s was not recorded on the pin with build %s overlaid: provenance.overlay %+v", golden, engineconfig.BuildDraftKVPool, o)
			}
			checkProvenance(t, path, full0(t, golden))
			rec, ok := want.KVPrivatePools["1"]
			if !ok || len(want.KVPrivatePools) != 1 {
				t.Fatalf("%s records private pools %+v, want pool 1 alone (DRAFT_KV_POOL_ID)", golden, want.KVPrivatePools)
			}
			cfg := scenarioConfig(t, sc)
			frac := engineconfig.DefaultDraftKVPoolCacheFraction
			if f := extra.Config.CacheConfig.DraftKVPoolCacheFraction; f != nil {
				frac = *f
			}
			var groups []kv.DraftPoolGroup
			for _, g := range cfg.KVGroups {
				if g.DFlash.On {
					g.DFlash.MaxInFlightSteps = rec.MaxConcurrentBatches
					groups = append(groups, kv.DraftPoolGroup{Group: g, BlockSize: cfg.BlockSize,
						ExtraRetained: max(0, cfg.Spec.PrefillLookahead-1)})
				}
			}
			pool := kv.DraftPool{MaxNumSeqs: cfg.MaxNumSeqs, MaxConcurrentBatches: rec.MaxConcurrentBatches,
				MaxNumBatchedTokens: cfg.MaxNumBatchedTokens, MaxInFlightTokens: rec.MaxConcurrentBatches * cfg.MaxNumBatchedTokens,
				MaxModelLen: cfg.MaxModelLen, CacheFraction: frac}
			if got := pool.NumBlocks(groups); got != rec.NumBlocks {
				t.Errorf("drafter pool %d blocks, vLLM %d", got, rec.NumBlocks)
			}
			// And the whole run: every step's decisions, block tables and KV usage, with the drafter
			// in its private pool (scenarioConfig, draftPoolBlocks).
			var full trace
			readJSON(t, golden, &full)
			if d := earliestDivergence(full, run(t, sc)); d != "" {
				t.Errorf("diverges from vLLM with build pr-72024: %s", d)
			}
		})
	}
}
