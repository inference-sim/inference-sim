// Original to blis-vllm.

package sched

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/testgz"
)

// parallelResolved is what a scheduler resolved from a scenario's parallel sizes, in the shape of
// the oracle's parallel_record (oracle/run_scheduler.py): the sizes, the scheduler and hash block
// sizes, each group's manager block size, the block size of full attention (the engine core's
// effective_attention_block_size, the FullAttentionManagers' one block size,
// vllm/v1/engine/core.py:460-473@3b3ffc97) and the pool.
type parallelResolved struct {
	TensorParallelSize          int   `json:"tensor_parallel_size"`
	DecodeContextParallelSize   int   `json:"decode_context_parallel_size"`
	CPKVCacheInterleaveSize     int   `json:"cp_kv_cache_interleave_size"`
	SchedulerBlockSize          int   `json:"scheduler_block_size"`
	HashBlockSize               int   `json:"hash_block_size"`
	ManagerBlockSizes           []int `json:"manager_block_sizes"`
	EffectiveAttentionBlockSize *int  `json:"effective_attention_block_size"`
	NumBlocks                   int   `json:"num_blocks"`
}

// parallelRecord reads the resolution off the Go scheduler.
func parallelRecord(tp, dcp, interleave int, s *Scheduler) *parallelResolved {
	rec := &parallelResolved{TensorParallelSize: tp, DecodeContextParallelSize: dcp, CPKVCacheInterleaveSize: interleave,
		SchedulerBlockSize: s.BlockSize(), HashBlockSize: s.KV.HashBlockSize(), NumBlocks: s.cfg.NumBlocks}
	sizes := map[int]bool{}
	for g := 0; g < s.KV.NumGroups(); g++ {
		bs := s.KV.GroupBlockSize(g)
		rec.ManagerBlockSizes = append(rec.ManagerBlockSizes, bs)
		if s.KV.GroupKind(g) == kv.FullAttention {
			sizes[bs] = true
		}
	}
	if len(sizes) == 1 {
		for bs := range sizes {
			rec.EffectiveAttentionBlockSize = &bs
		}
	}
	return rec
}

// TestDecodeContextParallelismAgainstVLLM runs every scenario under oracle/scenarios/dcp, which
// states tensor and decode-context parallel sizes (#2599), through the Go scheduler and compares
// it, step by step, with vLLM's own Scheduler on the same sizes (testdata/golden-dcp, written by
// oracle/run_scheduler.py on a configuration-only multi-query checkpoint): the blocks each
// request holds by content and the free count, which a block span of block_size x DCP changes at
// every allocation, hit and eviction; and the block sizes the engine core resolves (scheduler,
// hash, each manager, effective_attention_block_size). A start-up scenario's verdict is held
// to vLLM's in TestDecodeContextParallelismStartupAgainstVLLM.
func TestDecodeContextParallelismAgainstVLLM(t *testing.T) {
	scenarios, err := filepath.Glob("../../oracle/scenarios/dcp/*.json")
	if err != nil || len(scenarios) == 0 {
		t.Fatalf("no decode-context-parallel scenarios found (%v)", err)
	}
	for _, path := range scenarios {
		name := strings.TrimSuffix(filepath.Base(path), ".json")
		t.Run(name, func(t *testing.T) {
			var sc scenario
			readJSON(t, path, &sc)
			golden := filepath.Join("testdata", "golden-dcp", name+".json")
			var want trace
			readJSON(t, golden, &want)
			checkProvenance(t, path, want)
			if sc.Config.Parallel.DecodeContextParallelSize < 2 {
				t.Fatalf("%s states no decode_context_parallel_size above 1", name)
			}
			got := run(t, sc)
			if d := earliestDivergence(want, got); d != "" {
				t.Fatalf("earliest divergence from vLLM 3b3ffc97: %s", d)
			}
			if want.ParallelRecord == nil {
				t.Fatalf("golden %s records no parallel resolution", name)
			}
			if !reflect.DeepEqual(want.ParallelRecord, got.ParallelRecord) {
				t.Fatalf("resolved sizes: oracle %+v, Go %+v", *want.ParallelRecord, *got.ParallelRecord)
			}
		})
	}
}

// TestDecodeContextParallelismStartupAgainstVLLM holds core/kv's start-up check to vLLM's own
// under decode context parallelism: vLLM's get_kv_cache_configs refuses a pool that cannot hold
// one max_model_len request, and a DCP-sharded full-attention group's request is max_model_len /
// DCP tokens a rank (max_memory_usage_bytes, vllm/v1/kv_cache_interface.py:786-793@3b3ffc97, over
// SingleTypeKVCacheManager.max_allocated_blocks_per_request, vllm/v1/core/single_type_kv_cache_manager.py:
// 122-142@3b3ffc97). The scenarios state the memory at, and one page short of, that need, so a
// check that ignores DCP refuses the first and a check that over-divides accepts the second.
func TestDecodeContextParallelismStartupAgainstVLLM(t *testing.T) {
	scenarios, err := filepath.Glob("../../oracle/scenarios/dcp/*-startup-*.json")
	if err != nil || len(scenarios) == 0 {
		t.Fatalf("no decode-context-parallel start-up scenarios found (%v)", err)
	}
	refused, passed := 0, 0
	for _, path := range scenarios {
		name := strings.TrimSuffix(filepath.Base(path), ".json")
		t.Run(name, func(t *testing.T) {
			var sc scenario
			readJSON(t, path, &sc)
			var want trace
			readJSON(t, filepath.Join("testdata", "golden-dcp", name+".json"), &want)
			checkProvenance(t, path, want)
			if want.KVPool == nil || want.KVPool.Startup == nil {
				t.Fatalf("golden %s records no start-up check", name)
			}
			c := sc.Config
			layers := scenarioLayers(t, c.KVLayers)
			o := kv.GroupOptions{}
			per, err := kv.PoolBytesPerBlock(layers, o, c.BlockSize)
			if err != nil {
				t.Fatal(err)
			}
			limits := kv.RequestLimits{MaxModelLen: c.MaxModelLen,
				MaxInFlightTokens: max(want.KVPool.Startup.MaxConcurrentBatches, 1) * c.MaxNumBatchedTokens,
				DCP:               c.Parallel.DecodeContextParallelSize}
			got := kv.CheckEnoughKVCacheMemory(layers, o, c.BlockSize, limits, c.KVAvailableBytes/per, per,
				c.KVAvailableBytes)
			if (got != nil) != want.KVPool.Startup.Refused {
				t.Fatalf("start-up check: %v, vLLM refused %v (%s)", got, want.KVPool.Startup.Refused,
					want.KVPool.Startup.Message)
			}
			if got == nil {
				passed++
				return
			}
			refused++
			head := want.KVPool.Startup.Message[:strings.Index(want.KVPool.Startup.Message, "Try increasing")]
			if !strings.Contains(got.Error(), head) {
				t.Errorf("start-up refusal\n  %v\nwant vLLM's\n  %s", got, head)
			}
		})
	}
	if refused < 1 || passed < 1 {
		t.Fatalf("compared %d refused and %d passed start-up checks with vLLM's, want at least one of each", refused, passed)
	}
}

// TestDecodeContextParallelismFuzzCorpusAgainstVLLM is the seeded fuzz test of decode context
// parallelism (#2599 B5). BLIS_VLLM_DCP_FUZZ_DIR names a directory of scenarios from
// oracle/gen_fuzz_dcp.py (one full-attention group, and with --multi two groups of unequal pages)
// with the trace vLLM's Scheduler produced for each (oracle/run_scheduler.py in directory mode); CI
// generates both from fixed seeds. Every scenario must match at zero mismatches, in the steps and in
// the block sizes the engine core resolves; a failure names the seed and the earliest divergence.
func TestDecodeContextParallelismFuzzCorpusAgainstVLLM(t *testing.T) {
	dir := os.Getenv("BLIS_VLLM_DCP_FUZZ_DIR")
	if dir == "" {
		t.Skip("BLIS_VLLM_DCP_FUZZ_DIR is unset: the decode-context-parallel fuzz corpus was NOT checked (CI's oracle job sets it)")
	}
	traces, err := testgz.Glob(filepath.Join(dir, "*.trace.json"))
	if err != nil || len(traces) == 0 {
		t.Fatalf("no traces in %s (%v)", dir, err)
	}
	mismatches := 0
	for _, tp := range traces {
		name := strings.TrimSuffix(filepath.Base(tp), ".trace.json")
		var sc scenario
		readJSON(t, filepath.Join(dir, name+".json"), &sc)
		var want trace
		readJSON(t, tp, &want)
		checkProvenance(t, filepath.Join(dir, name+".json"), want)
		got := run(t, sc)
		if d := earliestDivergence(want, got); d != "" {
			mismatches++
			t.Errorf("%s: earliest divergence from vLLM 3b3ffc97: %s", name, d)
		} else if !reflect.DeepEqual(want.ParallelRecord, got.ParallelRecord) {
			mismatches++
			t.Errorf("%s: resolved sizes: oracle %+v, Go %+v", name, want.ParallelRecord, got.ParallelRecord)
		}
	}
	t.Logf("decode-context-parallel fuzz corpus: %d scenarios, %d mismatches", len(traces), mismatches)
}
