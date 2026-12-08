// Original to blis-vllm.

package kv

import (
	"encoding/json"
	"math"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/internal/testgz"
)

// ocCapacity is one capacity answer of the oracle's kv_pool cases (oracle/lower/extract.py
// kv_pool_cases): vLLM's own get_kv_cache_capacity over the groups it forms for the case's layers.
type ocCapacity struct {
	MaxModelLen       int     `json:"max_model_len"`
	MaxInFlightTokens int     `json:"max_in_flight_tokens"`
	ExtraRetained     int     `json:"extra_retained_tokens"`
	NumBlocks         int64   `json:"num_blocks"`
	Tokens            int64   `json:"tokens"`
	MaxConcurrency    float64 `json:"max_concurrency"`
}

type ocCapacityCase struct {
	Model     string       `json:"model"`
	BlockSize int          `json:"block_size"`
	Runs      []ocLayer    `json:"runs"`
	Backend   string       `json:"backend"`
	Capacity  []ocCapacity `json:"capacity"`
}

func loadCapacityOracle(t *testing.T) []ocCapacityCase {
	t.Helper()
	raw, err := testgz.ReadFile("../lower/testdata/vllm_lower.json")
	if err != nil {
		t.Fatal(err)
	}
	var f struct {
		KVPool []ocCapacityCase `json:"kv_pool"`
	}
	if err := json.Unmarshal(raw, &f); err != nil {
		t.Fatal(err)
	}
	var out []ocCapacityCase
	for _, c := range f.KVPool {
		if len(c.Capacity) > 0 {
			out = append(out, c)
		}
	}
	return out
}

// The size an engine core logs at start-up, "GPU KV cache size: N tokens", is vLLM's
// get_kv_cache_capacity over the pool: the pool's blocks over the blocks one max_model_len request
// holds across the KV cache groups, times max_model_len. It is not the pool's blocks times the block
// size, which is 6 to 23 times larger for a DeepSeek-V4 model (inference-sim/inference-sim#2431): that is the figure
// the Result carried as the engine's KV capacity. The expected numbers are vLLM 3b3ffc97's own, from
// oracle/lower/extract.py over DeepSeek-V4-Pro's and V4.1-Flash's registered spec classes, for two
// model lengths, four in-flight budgets (a synchronous and an asynchronous batch queue at several
// token budgets), with and without a multi-token drafter's retained tokens, and two pool sizes.
func TestKVCapacityIsVLLMsStartupFigure(t *testing.T) {
	cases := loadCapacityOracle(t)
	models := map[string]int{}
	for _, c := range cases {
		models[c.Model]++
		layers := layersOfCase(t, ocCase{Runs: c.Runs})
		for _, want := range c.Capacity {
			got, err := KVCapacity(layers, GroupOptions{}, c.BlockSize, RequestLimits{
				MaxModelLen: want.MaxModelLen, MaxInFlightTokens: want.MaxInFlightTokens, ExtraRetained: want.ExtraRetained,
			}, want.NumBlocks)
			if err != nil {
				t.Fatalf("%s %+v: %v", c.Model, want, err)
			}
			if got.Tokens != want.Tokens || math.Abs(got.Concurrency-want.MaxConcurrency) > 1e-9 {
				t.Errorf("%s at max_model_len %d, in flight %d, retained %d, %d blocks: %d tokens at %.6fx, vLLM logs %d tokens at %.6fx",
					c.Model, want.MaxModelLen, want.MaxInFlightTokens, want.ExtraRetained, want.NumBlocks,
					got.Tokens, got.Concurrency, want.Tokens, want.MaxConcurrency)
			}
		}
	}
	for _, m := range []string{"deepseek-v4-pro", "deepseek-v4.1-flash"} {
		if models[m] == 0 {
			t.Errorf("the oracle file holds no capacity answers for %s", m)
		}
	}
}

// A pool of one full-attention group holds a request in cdiv(max_model_len, block_size) blocks, so
// its start-up figure is its block count over that, times max_model_len, which is a block count
// times the block size only when max_model_len is a whole number of blocks.
func TestKVCapacityOfOneFullAttentionGroup(t *testing.T) {
	got, err := KVCapacity(nil, GroupOptions{}, 16, RequestLimits{MaxModelLen: 100}, 700)
	if err != nil {
		t.Fatal(err)
	}
	// cdiv(100, 16) = 7 blocks a request, 700 blocks hold 100 of them: int(100 x 100) tokens.
	if got.BlocksPerRequest != 7 || got.Concurrency != 100 || got.Tokens != 10000 {
		t.Errorf("capacity %+v, want 7 blocks a request, 100x, 10000 tokens", got)
	}
}

// Under decode context parallelism a block spans block_size x dcp tokens, so the start-up figure of a
// pool is its block count times the span. A GLM-5.3 prefill engine run with DCP 8 on 64-token
// blocks logged 4,695 blocks and a KV cache of 2,403,840 tokens (vllm:cache_config_info, #2599):
// 4,695 x 64 x 8 (a model of the pool at the block size alone puts it 8 times lower).
func TestKVCapacityUnderDecodeContextParallelismIsBlocksTimesSpan(t *testing.T) {
	limits := RequestLimits{MaxModelLen: 1048576, DCP: 8}
	got, err := KVCapacity(nil, GroupOptions{}, 64, limits, 4695)
	if err != nil {
		t.Fatal(err)
	}
	// cdiv(cdiv(1048576, 8), 64) = 2048 blocks a request; 4695 / 2048 requests of 1048576 tokens.
	if got.BlocksPerRequest != 2048 || got.Tokens != 2403840 {
		t.Errorf("capacity %+v, want 2048 blocks a request and 2,403,840 tokens", got)
	}
	limits.DCP = 1
	if one, _ := KVCapacity(nil, GroupOptions{}, 64, limits, 4695); one.Tokens != 4695*64 {
		t.Errorf("without DCP the figure is %d tokens, want %d", one.Tokens, 4695*64)
	}
}

// A window beside full attention under DCP is not refused: it stays at the block size, replicated as
// a group that is not dcp_sharded is, while the full-attention group's block spans block_size x dcp,
// so a model of both (the recipe presets of a hybrid model at dcp 4 and 8) runs and its scheduler
// block size is the LCM of the two.
func TestAWindowBesideFullAttentionUnderDCPIsReplicatedNotRefused(t *testing.T) {
	m := NewManagerWith(100, 16, 4096, true, 0, Options{DCP: 4,
		Groups: []Group{{Kind: FullAttention}, {Kind: SlidingWindow, Window: 128}}})
	if m.GroupBlockSize(0) != 64 || m.GroupBlockSize(1) != 16 || m.BlockSize() != 64 || m.HashBlockSize() != 16 {
		t.Errorf("group blocks %d and %d, scheduler %d, hash %d; want 64 and 16, 64, 16",
			m.GroupBlockSize(0), m.GroupBlockSize(1), m.BlockSize(), m.HashBlockSize())
	}
}
