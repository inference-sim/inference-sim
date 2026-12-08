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

// The engine-level plan of --draft-kv-pool is vLLM's own: for the KV layers, settings and memory
// of oracle/scenarios/overlay-72024/ergo-dspark-draft-kv-pool-plan.json, the plan BLIS resolves
// (draftPool) has the shared pool's blocks and bytes a block, the drafter pool's blocks, and the
// groups' pools and block sizes that get_kv_cache_configs planned on vLLM with
// `vllm-project/vllm#72024` overlaid (kv_pool.plan; vllm/v1/core/kv_cache_planning.py:1537-1700@6cec31a2).
// The scenario's inputs are what BLIS derives for Ergo (vllmengine TestErgoDraftKVPoolPlanInputs).
func TestDraftKVPoolPlanAgainstVLLM(t *testing.T) {
	const name = "ergo-dspark-draft-kv-pool-plan"
	var sc struct {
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
	readJSONFile(t, filepath.Join("..", "..", "oracle", "scenarios", "overlay-72024", name+".json"), &sc)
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
		KVPool struct {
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
					BlockSize int `json:"block_size"`
					PoolID    int `json:"pool_id"`
					Layers    int `json:"layers"`
				} `json:"groups"`
			} `json:"plan"`
		} `json:"kv_pool"`
	}
	readJSONFile(t, golden, &want)
	if want.Provenance.Overlay == nil || want.Provenance.Overlay.PR != 72024 {
		t.Fatalf("%s was not recorded with build pr-72024 overlaid", golden)
	}
	if want.KVPool.Startup.Refused || want.KVPool.Plan == nil {
		t.Fatalf("vLLM refused the plan: %s", want.KVPool.Startup.Message)
	}
	plan := want.KVPool.Plan
	layers, err := json.Marshal(sc.Config.KVLayers)
	if err != nil {
		t.Fatal(err)
	}
	c := sc.Config
	// The CPU platform the oracle runs on turns async scheduling off (vllm/platforms/cpu.py:358-360@6cec31a2),
	// so vLLM plans at the max_concurrent_batches it recorded; BLIS is resolved at the same.
	// kv_page_bytes is the kernel's block of every layer at block_size: each layer states its
	// element size here, so it sizes nothing (deriveElemBytes), but draftPool reads it as the
	// sign that the caller sized the pool from memory.
	cfg, err := decodeConfig(block(t, fmt.Sprintf("kv_layers: %s\nblock_size: %d\nmax_num_seqs: %d\nmax_num_batched_tokens: %d\n"+
		"max_model_len: %d\nasync_scheduling: %t\nnum_gpu_blocks: 100000\nkv_available_bytes: %d\nkv_page_bytes: 1\n"+
		"speculative_config: {method: %s, num_speculative_tokens: %d}\nvllm_build: pr-72024\ndraft_kv_pool: true\n",
		layers, c.BlockSize, c.MaxNumSeqs, c.MaxNumBatchedTokens, c.MaxModelLen, plan.MaxConcurrentBatches > 1, c.KVAvailableBytes, c.Speculative.Method, c.Speculative.NumTokens)))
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
	// vLLM's groups split equal-page layers into groups of the same size; BLIS's KVGroups are one per
	// group too. Their pools must agree in order.
	if len(s.sched.KVGroups) != len(plan.Groups) {
		t.Fatalf("%d KV cache groups, vLLM %d", len(s.sched.KVGroups), len(plan.Groups))
	}
	for i, g := range plan.Groups {
		if s.sched.KVGroups[i].PoolID != g.PoolID {
			t.Errorf("group %d in pool %d, vLLM %d", i, s.sched.KVGroups[i].PoolID, g.PoolID)
		}
	}
	_ = kv.DraftPoolID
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
