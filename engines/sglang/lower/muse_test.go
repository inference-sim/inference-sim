// Original to blis-sglang.

package lower

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

func musePool(t *testing.T, chip, tpBlock string) (*plan.Lowered, error) {
	t.Helper()
	d := pool(t, 8, tpBlock)
	d.Pools[0].Parallel.EnableExpertParallel = true
	return Pool(PoolInput{Deployment: d, Model: catalogGraph(t, "muse-spark-open-816b-a42b-nvfp4"), Chip: chipFile(t, chip)})
}

// SGLang serves Muse Spark (MuseSparkForConditionalGeneration); it lowered as "architecture not
// lowered" before. On a Blackwell part its NVFP4 checkpoint resolves as the oracle records
// (config TestResolveAgainstSGLang, cases cov-muse-*): ModelOpt FP4 read from the checkpoint, an fp8 KV
// cache, the TRT-LLM MHA attention backend on 64-token pages and the TRT-LLM MoE runner. Its experts
// are routed by the model's own fused router, so selection is a launch of its own.
func TestMuseSparkLowersAndResolvesAsSGLangDoes(t *testing.T) {
	block := "context_length: 4096\nspeculative_algorithm: EAGLE\nspeculative_num_steps: 3\nspeculative_eagle_topk: 1\nspeculative_num_draft_tokens: 4\n"
	d := pool(t, 8, block)
	d.Pools[0].Parallel.EnableExpertParallel = true
	res, err := Resolve(PoolInput{Deployment: d, Model: catalogGraph(t, "muse-spark-open-816b-a42b-nvfp4"), Chip: chipFile(t, "b200")})
	if err != nil {
		t.Fatal(err)
	}
	a := res.Args
	if *a.Quantization != "modelopt_fp4" || a.KvCacheDtype != "fp8_e4m3" || *a.AttentionBackend != "trtllm_mha" || *a.PageSize != 64 || a.MoeRunnerBackend != "flashinfer_trtllm" {
		t.Errorf("quantization %q kv %q attention %q page %d runner %q", *a.Quantization, a.KvCacheDtype, *a.AttentionBackend, *a.PageSize, a.MoeRunnerBackend)
	}
	if *a.MemFractionStatic != 0.8 {
		t.Errorf("memory fraction %v, want the 0.8 Muse's launch defaults give on Blackwell", *a.MemFractionStatic)
	}
	low, err := musePool(t, "b200", block)
	if err != nil {
		t.Fatal(err)
	}
	if low.Plan.MoE.Routing != plan.RoutingSeparate {
		t.Errorf("routing %q, want the model's own router as a launch of its own", low.Plan.MoE.Routing)
	}
	if low.Plan.Cache.ElementBytes != 1 || low.Plan.PageTokens != 64 {
		t.Errorf("KV element %v bytes page %v, want 1 and 64", low.Plan.Cache.ElementBytes, low.Plan.PageTokens)
	}
	if len(low.Plan.Cache.WindowHolds) == 0 {
		t.Error("the sliding-window layers state no window ring")
	}
}

// On a Hopper part the same checkpoint resolves to Marlin experts and FlashAttention 3 (muse_spark_hook.py:
// the TRT-LLM runner is SM100's), which the lowering does not price: it is refused by name, not priced
// as the Blackwell kernel.
func TestMuseSparkOnHopperIsRefusedByName(t *testing.T) {
	_, err := musePool(t, "h200", "context_length: 4096\n")
	if !isNotLowered(err) {
		t.Fatalf("Muse Spark on an H200: %v, want a refusal by name", err)
	}
}
