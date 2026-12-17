// Original to blis-vllm.

package vllmengine

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// The scenario of a GLM-5.3 prefill engine run with decode context parallelism, as the issue that
// reported its pool 4.05 times too small states it (4 x 8 H100, tp 1, pcp 8, dcp 8, 64-token blocks),
// with the combine stated as the deployment states it: the model's own default, a2a, is refused
// beside prefill context parallelism.
const dcpGLM = `kind: Scenario
name: dcp8
engine: {kind: vllm}
model: glm-5.3
coefficients: [cost-model-primitives, cost-model-collectives, cost-model-host-overheads, cost-model-attention, cost-model-recurrent, cost-model-memory]
cluster:
  hardware: h100
  fabric: ib-400g
  nodes: 4
  gpus_per_node: 8
---
kind: Deployment
name: dcp8
pools:
  - role: colocated
    nodes: 4
    parallel: {tp: 1, pp: 1, dp: 4, dp_local: 1, pcp: 8, dcp: DCPWIDTH, enable_expert_parallel: true}
    engine:
      all2all_backend: deepep_high_throughput
      quantization: fp8
      kv_cache_dtype: fp8
      block_size: 64
      max_num_batched_tokens: 8192
      max_num_seqs: 4
      max_model_len: MAXLEN
      gpu_memory_utilization: 0.93
      enable_prefix_caching: true
      enforce_eager: true
      dcp_comm_backend: ag_rs
      compilation_config: {cudagraph_mode: NONE}
`

// dcpEngine builds the engine at a decode-context width; the window is the longest the pool holds
// at that width (the issue's table: 613,824 tokens unsharded, and a token more starts only with
// DCP, whose blocks hold 8 times the tokens).
func dcpScenario(t *testing.T, dcp string) string {
	t.Helper()
	maxLen := "613824"
	if dcp != "1" {
		maxLen = "613825"
	}
	path := filepath.Join(t.TempDir(), "dcp8.yaml")
	if err := os.WriteFile(path, []byte(strings.NewReplacer("DCPWIDTH", dcp, "MAXLEN", maxLen).Replace(dcpGLM)), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

// lowered is the plan the cost model prices for the scenario's pool.
func lowered(t *testing.T, dcp string) plan.Lowered {
	t.Helper()
	Register()
	p, err := open(engine.Spec{Kind: "vllm", UpstreamVersion: "0.35.0+3b3ffc977c2a",
		Roots: map[string]string{RootScenario: dcpScenario(t, dcp)}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	return p.model.Lowered()
}

func dcpEngine(t *testing.T, dcp string) engine.Engine {
	t.Helper()
	Register()
	path := dcpScenario(t, dcp)
	e, err := engine.New(engine.Spec{Kind: "vllm", UpstreamVersion: "0.35.0+3b3ffc977c2a", Roots: map[string]string{RootScenario: path}})
	if err != nil {
		t.Fatalf("dcp %s: %v", dcp, err)
	}
	return e
}

// The scheduler and the cost model read one block span: the tokens a block of the pool spans is
// the pool's block size times the decode-context width, in the plan the cost model prices (its page
// of per-rank tokens times the width it shards the context over) and in the blocks the scheduler
// allocates and the router is told of. The engine stated a 64-token block with dcp 8: a span of
// 512, which is what vLLM's cache_config_info reports as effective_attention_block_size on the
// production engines (#2599), and a pool of the same blocks holds 8 times the tokens.
func TestUnderDecodeContextParallelismTheSchedulerAndThePlanReadOneBlockSpan(t *testing.T) {
	one, eight := dcpEngine(t, "1"), dcpEngine(t, "8")
	if got, want := one.Snapshot().KVBlockSize, 64; got != want {
		t.Errorf("without DCP the scheduler's block spans %d tokens, want %d", got, want)
	}
	span := eight.Snapshot().KVBlockSize
	if span != 512 {
		t.Errorf("at dcp 8 the scheduler's block spans %d tokens, want 512 (64 x 8)", span)
	}
	// The plan the cost model prices is lowered from the same pool: its page of per-rank tokens, which
	// the kernel shards the context over dcp ranks of.
	if page := int(lowered(t, "8").Plan.PageTokens); page*8 != span {
		t.Errorf("the plan's page is %d tokens and dcp is 8, a span of %d; the scheduler's block spans %d", page, page*8, span)
	}
	if a, b := one.Snapshot().KVBlocksTotal, eight.Snapshot().KVBlocksTotal; a != b {
		t.Errorf("the pool holds %d blocks at dcp 1 and %d at dcp 8: DCP changes what a block spans, not how many fit", a, b)
	}
}
