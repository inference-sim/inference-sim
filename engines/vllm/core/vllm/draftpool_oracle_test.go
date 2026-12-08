// Original to blis-vllm.

package vllm

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/testgz"
)

// draftPlanCase is oracle/scenarios/overlay-72024/ergo-dspark-draft-kv-pool-plan.json's inputs.
type draftPlanCase struct {
	Config struct {
		KVLayers            []map[string]any `json:"kv_layers"`
		BlockSize           int              `json:"block_size"`
		MaxNumSeqs          int              `json:"max_num_seqs"`
		MaxNumBatchedTokens int              `json:"max_num_batched_tokens"`
		MaxModelLen         int              `json:"max_model_len"`
		KVAvailableBytes    int64            `json:"kv_available_bytes"`
		Speculative         struct {
			Method    string `json:"method"`
			NumTokens int    `json:"num_speculative_tokens"`
		} `json:"speculative"`
	} `json:"config"`
}

// vllmPlan is one plan vLLM recorded (oracle/run_scheduler.py kv_plan_record) and the start-up
// verdict beside it.
type vllmPlan struct {
	Startup struct {
		Refused bool   `json:"refused"`
		Message string `json:"message"`
	} `json:"startup"`
	Plan *struct {
		NumBlocks            int            `json:"num_blocks"`
		SharedBytesPerBlock  int64          `json:"shared_bytes_per_block"`
		PrivatePoolNumBlocks map[string]int `json:"private_pool_num_blocks"`
		MaxConcurrentBatches int            `json:"max_concurrent_batches"`
		Groups               []struct {
			BlockSize     int   `json:"block_size"`
			PoolID        int   `json:"pool_id"`
			Layers        int   `json:"layers"`
			PageSizeBytes int64 `json:"page_size_bytes"`
		} `json:"groups"`
	} `json:"plan"`
}

// checkDraftPlan resolves BLIS on the case's inputs at the max_concurrent_batches vLLM planned at
// (async scheduling on exactly when it is above one, at pp 1) and compares the plan field by field.
// It returns BLIS's drafter and shared pool blocks.
func checkDraftPlan(t *testing.T, sc draftPlanCase, want vllmPlan) (draft, shared int) {
	t.Helper()
	if want.Startup.Refused || want.Plan == nil {
		t.Fatalf("vLLM refused the plan: %s", want.Startup.Message)
	}
	plan := want.Plan
	layers, err := json.Marshal(sc.Config.KVLayers)
	if err != nil {
		t.Fatal(err)
	}
	c := sc.Config
	// kv_page_bytes is the kernel's block of every layer at block_size: each layer states its
	// element size here, so it sizes nothing (deriveElemBytes), but draftPool reads it as the
	// sign that the caller sized the pool from memory.
	cfg, err := decodeConfig(block(t, fmt.Sprintf("kv_layers: %s\nblock_size: %d\nmax_num_seqs: %d\nmax_num_batched_tokens: %d\n"+
		"max_model_len: %d\nasync_scheduling: %t\nnum_gpu_blocks: 100000\nkv_available_bytes: %d\nkv_page_bytes: 1\n"+
		"speculative_config: {method: %s, num_speculative_tokens: %d}\nvllm_build: pr-72024\ndraft_kv_pool: true\n",
		layers, c.BlockSize, c.MaxNumSeqs, c.MaxNumBatchedTokens, c.MaxModelLen, plan.MaxConcurrentBatches > 1,
		c.KVAvailableBytes, c.Speculative.Method, c.Speculative.NumTokens)))
	if err != nil {
		t.Fatal(err)
	}
	s, err := resolve(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if s.sched.MaxConcurrentBatches != plan.MaxConcurrentBatches {
		t.Errorf("max_concurrent_batches %d, vLLM %d", s.sched.MaxConcurrentBatches, plan.MaxConcurrentBatches)
	}
	if got := s.sched.DraftPoolBlocks; got != plan.PrivatePoolNumBlocks["1"] || len(plan.PrivatePoolNumBlocks) != 1 {
		t.Errorf("drafter pool %d blocks, vLLM %v", got, plan.PrivatePoolNumBlocks)
	}
	if s.sched.NumBlocks != plan.NumBlocks {
		t.Errorf("shared pool %d blocks, vLLM %d", s.sched.NumBlocks, plan.NumBlocks)
	}
	sharedPer, _, err := kvDraftPoolBytesPerBlock(cfg.KVLayers, false, c.BlockSize, 1, s.sched.KVGroups[len(s.sched.KVGroups)-1].DFlash)
	if err != nil {
		t.Fatal(err)
	}
	if sharedPer != plan.SharedBytesPerBlock {
		t.Errorf("shared pool %d bytes a block, vLLM %d", sharedPer, plan.SharedBytesPerBlock)
	}
	if len(s.sched.KVGroups) != len(plan.Groups) {
		t.Fatalf("%d KV cache groups, vLLM %d", len(s.sched.KVGroups), len(plan.Groups))
	}
	pages := draftPoolGroupPages(t, cfg.KVLayers, c.BlockSize, s.sched.KVGroups[len(s.sched.KVGroups)-1].DFlash)
	if len(pages) != len(plan.Groups) {
		t.Fatalf("%d group pages, vLLM %d groups", len(pages), len(plan.Groups))
	}
	for i, g := range plan.Groups {
		got := s.sched.KVGroups[i]
		if got.PoolID != g.PoolID {
			t.Errorf("group %d in pool %d, vLLM %d", i, got.PoolID, g.PoolID)
		}
		// Each pool unifies its own groups' pages (_pop_draft_kv_pool_layers before
		// get_kv_cache_groups_from_builder, kv_cache_planning.py:1853-1867@6cec31a2): the
		// drafter's page does not widen the target's block size.
		bs := got.BlockSize
		if bs == 0 {
			bs = c.BlockSize
		}
		if g.BlockSize != 0 && bs != g.BlockSize {
			t.Errorf("group %d (pool %d) block_size %d, vLLM %d", i, g.PoolID, bs, g.BlockSize)
		}
		if pages[i].BlockTokens != bs {
			t.Errorf("group %d page of %d tokens, the scheduler's group %d", i, pages[i].BlockTokens, bs)
		}
		if g.PageSizeBytes != 0 && g.Layers > 0 && pages[i].BytesPerBlock != g.PageSizeBytes*int64(g.Layers) {
			t.Errorf("group %d (pool %d) %d bytes a block over its layers, vLLM %d layers of page %d",
				i, g.PoolID, pages[i].BytesPerBlock, g.Layers, g.PageSizeBytes)
		}
	}
	return s.sched.DraftPoolBlocks, s.sched.NumBlocks
}

// The engine-level plan of --draft-kv-pool is vLLM's own: for the KV layers, settings and memory
// of oracle/scenarios/overlay-72024/ergo-dspark-draft-kv-pool-plan.json, which are what BLIS
// derives for Ergo (vllmengine TestErgoDraftKVPoolPlanInputs), the plan BLIS resolves (draftPool)
// has the shared pool's blocks and bytes a block, the drafter pool's blocks, and the groups' pools
// that get_kv_cache_configs planned on vLLM with `vllm-project/vllm#72024` overlaid
// (vllm/v1/core/kv_cache_planning.py:1537-1700@6cec31a2). Three recordings:
//   - the scheduler oracle's kv_pool.plan (core/sched/testdata/golden-overlay-72024), at the
//     max_concurrent_batches the CPU platform leaves (1: vllm/platforms/cpu.py:358-360@6cec31a2);
//   - oracle/draftpool/draftpool-pr72024.json's "platform" plan, the same config;
//   - its "async_restored" plan, with async scheduling set back after the platform's override, at
//     max_concurrent_batches 2, the Ergo run's.
func TestDraftKVPoolPlanAgainstVLLM(t *testing.T) {
	const name = "ergo-dspark-draft-kv-pool-plan"
	var sc draftPlanCase
	readJSONFile(t, filepath.Join("..", "..", "oracle", "scenarios", "overlay-72024", name+".json"), &sc)
	t.Run("scheduler-oracle", func(t *testing.T) {
		golden := filepath.Join("..", "sched", "testdata", "golden-overlay-72024", name+".json")
		if !testgz.Exists(golden) {
			t.Skipf("no golden trace %s yet: the oracle records it on the 72024 overlay", golden)
		}
		var want struct {
			Provenance struct {
				Overlay *struct {
					PR int `json:"pr"`
				} `json:"overlay"`
			} `json:"provenance"`
			KVPool vllmPlan `json:"kv_pool"`
		}
		readJSONFile(t, golden, &want)
		if want.Provenance.Overlay == nil || want.Provenance.Overlay.PR != 72024 {
			t.Fatalf("%s was not recorded with build pr-72024 overlaid", golden)
		}
		checkDraftPlan(t, sc, want.KVPool)
	})
	rec := filepath.Join("..", "..", "oracle", "draftpool", "draftpool-pr72024.json")
	if !testgz.Exists(rec) {
		t.Logf("no %s yet: oracle-traces-vllm records it on the 72024 overlay (oracle/draftpool/oracle_plan.py)", rec)
		return
	}
	var plans struct {
		PR   int    `json:"pr"`
		Head string `json:"head"`
		// Provenance is the run's, which the overlay stamp marks (oracle/overlay/overlay.py stamp).
		Provenance *struct {
			Overlay *struct {
				PR int `json:"pr"`
			} `json:"overlay"`
		} `json:"provenance"`
		Cases []struct {
			Case       string `json:"case"`
			Provenance struct {
				Overlay *struct {
					PR int `json:"pr"`
				} `json:"overlay"`
			} `json:"provenance"`
			Plans map[string]vllmPlan `json:"plans"`
		} `json:"cases"`
	}
	readJSONFile(t, rec, &plans)
	found := false
	for _, c := range plans.Cases {
		if c.Case != name {
			continue
		}
		found = true
		// oracle_plan.py exits on a vLLM without CacheConfig.draft_kv_pool, so a recording that names
		// the PR and its head ran on the overlay; a stamped provenance must name it too.
		if plans.PR != 72024 || plans.Head != "6cec31a283237fa7de954aa80f7b370e25aa4c15" {
			t.Fatalf("%s was not recorded by oracle_plan.py for build pr-72024", rec)
		}
		if p := plans.Provenance; p == nil || p.Overlay == nil || p.Overlay.PR != 72024 {
			t.Fatalf("%s's provenance does not record the 72024 overlay", rec)
		}
		if p := c.Provenance.Overlay; p != nil && p.PR != 72024 {
			t.Fatalf("%s's case records overlay %d", rec, p.PR)
		}
		for _, which := range []string{"platform", "async_restored"} {
			t.Run(which, func(t *testing.T) {
				p, ok := c.Plans[which]
				if !ok {
					t.Fatalf("%s records no %s plan", rec, which)
				}
				draft, shared := checkDraftPlan(t, sc, p)
				t.Logf("max_concurrent_batches %d: drafter %d, shared %d blocks", p.Plan.MaxConcurrentBatches, draft, shared)
			})
		}
	}
	if !found {
		t.Fatalf("%s holds no %s case", rec, name)
	}
}

// draftPoolGroupPages is the pages of the groups draftPool forms: the target's layers grouped
// apart from the drafter's window, then the drafter's, each pool unified on its own.
func draftPoolGroupPages(t *testing.T, runs []KVLayerRun, blockSize int, dflash kv.DFlashParams) []kv.GroupPage {
	t.Helper()
	var target, draft []KVLayerRun
	for _, r := range runs {
		if isDraftPoolRun(r, dflash) {
			draft = append(draft, r)
		} else {
			target = append(target, r)
		}
	}
	var out []kv.GroupPage
	for _, rs := range [][]KVLayerRun{target, draft} {
		layers, err := KVLayers(rs)
		if err != nil {
			t.Fatal(err)
		}
		p, err := kv.GroupPages(layers, kv.GroupOptions{BlockSize: blockSize, DFlash: dflash}, blockSize)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, p...)
	}
	return out
}

func readJSONFile(t *testing.T, path string, v any) {
	t.Helper()
	raw, err := testgz.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			t.Fatalf("%s: missing", path)
		}
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, v); err != nil {
		t.Fatalf("%s: %v", path, err)
	}
}
