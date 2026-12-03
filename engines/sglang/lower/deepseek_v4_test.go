// Original to blis-sglang.

package lower

import (
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
)

// The facts the lowering hands config.Resolve for a catalog DeepSeek-V4 and V4.1 checkpoint are the
// facts SGLang's own ModelConfig derives for the same architecture (the oracle's dsv4flash-b200-tp8
// and dsv41-h200-tp8 cases): attention_arch MHA, the architecture the V4.1 checkpoint is read as,
// its multimodal reading without a vision tower, the quantization block, ue8m0 scales and 4-bit experts.
func TestDeepseekV4ModelFactsMatchTheOracle(t *testing.T) {
	a := readAnswersByCase(t)
	for _, tc := range []struct{ graph, oracleCase string }{
		{"deepseek-v4-pro", "dsv4flash-b200-tp8"},
		{"deepseek-v4.1-flash", "dsv41-h200-tp8"},
	} {
		want, ok := a[tc.oracleCase]
		if !ok {
			t.Fatalf("the oracle has no case %s", tc.oracleCase)
		}
		got, err := ModelFactsOf(graph(t, tc.graph))
		if err != nil {
			t.Fatal(err)
		}
		// The oracle models a checkpoint of the architecture (the flash model), the catalog graph is a sibling:
		// the architecture's own facts must agree.
		got.HiddenSize, want.HiddenSize = nil, nil
		if len(got.MixedPrecisionMoEQuantAlgos) == 0 && len(want.MixedPrecisionMoEQuantAlgos) == 0 {
			got.MixedPrecisionMoEQuantAlgos, want.MixedPrecisionMoEQuantAlgos = nil, nil
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("%s: facts %+v, SGLang derives %+v", tc.graph, got, want)
		}
	}
}

// A hybrid FP8 + NVFP4 checkpoint (the NVFP4 build of V4-Pro) is read as such: its routed experts store nvfp4.
func TestDeepseekV4NVFP4CheckpointCarriesTheHybridMeta(t *testing.T) {
	f, err := ModelFactsOf(graph(t, "deepseek-v4-pro-nvfp4"))
	if err != nil {
		t.Fatal(err)
	}
	if !f.HasNVFP4MoEMeta || f.IsFP4Experts {
		t.Errorf("nvfp4 checkpoint: hybrid meta %v, mxfp4 experts %v", f.HasNVFP4MoEMeta, f.IsFP4Experts)
	}
	p, err := ModelFactsOf(graph(t, "deepseek-v4-pro"))
	if err != nil {
		t.Fatal(err)
	}
	if p.HasNVFP4MoEMeta || !p.IsFP4Experts {
		t.Errorf("mxfp4 checkpoint: hybrid meta %v, mxfp4 experts %v", p.HasNVFP4MoEMeta, p.IsFP4Experts)
	}
}

const v4Recipe = "attention_backend: dsv4\nkv_cache_dtype: fp8_e4m3\npage_size: 256\nmem_fraction_static: 0.85\nmax_running_requests: 256\n" +
	"chunked_prefill_size: 4096\nmax_prefill_tokens: 16384\ndisable_radix_cache: true\ncontext_length: 32768\n"

func lowerV4(t *testing.T, g, chip string, tp int, block string) *plan.Lowered {
	t.Helper()
	low, err := Pool(PoolInput{Deployment: pool(t, tp, block), Model: graph(t, g), Chip: chipFile(t, chip)})
	if err != nil {
		t.Fatalf("%s on %s: %v", g, chip, err)
	}
	return low
}

// DeepSeek-V4-Pro at tp 8 on each chip SGLang's own resolution models: FlashInfer's 4-bit fused MoE on the
// top-k SGLang computes (a separate selection launch: V4 scores with sqrt-softplus, which no TRT-LLM bypass
// supports), 256-token pages, an fp8 KV record, and the window ring held in pages.
func TestPoolLowersDeepseekV4(t *testing.T) {
	for _, chip := range []string{"h200", "b200", "b300"} {
		low := lowerV4(t, "deepseek-v4-pro", chip, 8, v4Recipe)
		p := low.Plan
		if p.MoE.Routing != plan.RoutingSeparate {
			t.Errorf("%s: routing %q, want a separate selection launch", chip, p.MoE.Routing)
		}
		// SM100 and SM103 run Mxfp4FlashinferTrtllmMoEMethod, FlashInfer's trtllm_fp4_block_scale_routed_moe, which
		// the registry measures; SM90 runs the CUTLASS W4A16 method, which the substrate prices from its format
		// (fp8.py:461-481@c4af57ff).
		want := plan.KernelImpl{}
		if chip != "h200" {
			want = plan.ExpertsFlashInferTRTLLMMXFP4
		}
		if p.MoE.Experts != want {
			t.Errorf("%s: experts kernel %+v, want %+v", chip, p.MoE.Experts, want)
		}
		if p.PageTokens != 256 || p.Cache.Record != "fp8" || p.Cache.ElementBytes != 1 {
			t.Errorf("%s: page %v record %q element %v", chip, p.PageTokens, p.Cache.Record, p.Cache.ElementBytes)
		}
		if len(p.Cache.WindowHolds) == 0 {
			t.Fatalf("%s: no window ring stated", chip)
		}
		for _, h := range p.Cache.WindowHolds {
			// window 128 + 128-step eviction interval + one page + one decode page = 768 tokens = 3 pages of 256.
			if h.Window != 128 || h.Steady != 3 || h.Admission != 3 || h.AdmissionRetained != 3 {
				t.Errorf("%s: window hold %+v, want 3 pages of the cap-mode worst case", chip, h)
			}
		}
	}
}

// The NVFP4 build runs flashinfer_trtllm_routed (model_overrides/deepseek_v4.py:84-86), which also takes
// SGLang's own top-k.
func TestPoolLowersDeepseekV4NVFP4(t *testing.T) {
	low := lowerV4(t, "deepseek-v4-pro-nvfp4", "b300", 8, v4Recipe)
	if low.Plan.MoE.Routing != plan.RoutingSeparate {
		t.Errorf("routing %q", low.Plan.MoE.Routing)
	}
}

// Speculation widens what a decode step reaches: the window hold follows get_decode_reach
// (2 x max(steps, draft tokens) + page - 1) and the draft tokens' eviction interval.
func TestDeepseekV4WindowHoldFollowsTheDraft(t *testing.T) {
	spec := v4Recipe + "speculative_algorithm: EAGLE\nspeculative_num_steps: 3\nspeculative_eagle_topk: 1\nspeculative_num_draft_tokens: 4\n"
	low := lowerV4(t, "deepseek-v4-pro", "b300", 8, spec)
	// 128 + 128 x 4 + 256 + (2 x 4 + 255) = 1159 tokens = 5 pages.
	if got := low.Plan.Cache.WindowHolds[0].Steady; got != 5 {
		t.Errorf("speculative window hold %d pages, want 5", got)
	}
}

// Which collectives a V4 layer runs under tensor parallelism: the attention and MLP all-reduces and the
// vocabulary-parallel embedding's, and none of the sequence-parallel pair.
func TestDeepseekV4CollectivesUnderTensorParallelism(t *testing.T) {
	low := lowerV4(t, "deepseek-v4-pro", "h200", 8, v4Recipe)
	ran := map[string]bool{}
	for _, r := range low.Plan.Collectives.Runs {
		ran[r.Op+"/"+r.Role] = ran[r.Op+"/"+r.Role] || r.Runs
		if (r.Role == "attn_in" || r.Op == "ReduceScatter" || r.Role == "head_in" || r.Role == "mtp_out") && r.Runs {
			t.Errorf("%s %s %s runs without sequence parallelism", r.Section, r.Op, r.Role)
		}
	}
	for _, want := range []string{"AllReduce/attn_out", "AllReduce/mlp_out", "AllReduce/embed_out"} {
		if !ran[want] {
			t.Errorf("%s does not run at tp 8", want)
		}
	}
	if ran["All2All/moe_dispatch_combine"] {
		t.Error("an expert dispatch ran with one data-parallel rank")
	}
	one := lowerV4(t, "deepseek-v4-pro", "h200", 1, v4Recipe)
	for _, r := range one.Plan.Collectives.Runs {
		if r.Runs {
			t.Errorf("tp 1: %s %s %s runs", r.Section, r.Op, r.Role)
		}
	}
}

// A DeepSeek-V4 checkpoint's 4-bit experts need the FlashInfer runner SGLang resolves; another backend is
// refused by name, not priced as if it were that one.
func TestDeepseekV4RefusesAnotherMoERunner(t *testing.T) {
	_, err := Pool(PoolInput{Deployment: pool(t, 8, v4Recipe+"moe_runner_backend: triton\n"), Model: graph(t, "deepseek-v4-pro"), Chip: chipFile(t, "b200")})
	if err == nil {
		t.Fatal("a Triton runner was accepted for 4-bit experts")
	}
	if !strings.Contains(err.Error(), "moe_runner_backend") {
		t.Errorf("refusal %q does not name the setting", err)
	}
}

func epDPPool(t *testing.T, tp, dp int, block string) *deployment.Deployment {
	t.Helper()
	d := pool(t, tp, block)
	d.Pools[0].Parallel.DP, d.Pools[0].Parallel.EnableExpertParallel = dp, true
	return d
}

// Expert parallelism beside data parallelism on DeepSeek-V4 is SGLang's data-parallel attention with
// expert parallelism: tp_size spans every device, attn_dp_size is the pool's dp, ep_size spans every device,
// and SGLang's own replicas (dp_size) stay one.
func TestExpertParallelBesideDataParallelIsAttentionDPOnDeepseekV4(t *testing.T) {
	in := PoolInput{Deployment: epDPPool(t, 1, 8, v4Recipe), Model: graph(t, "deepseek-v4-pro"), Chip: chipFile(t, "b200")}
	res, err := Resolve(in)
	if err != nil {
		t.Fatal(err)
	}
	a := res.Args
	if a.TpSize != 8 || a.AttnDpSize != 8 || a.EpSize != 8 || a.DpSize != 1 {
		t.Errorf("tp %d attn_dp %d ep %d dp %d, want 8, 8, 8, 1", a.TpSize, a.AttnDpSize, a.EpSize, a.DpSize)
	}
	// SGLang divides the per-step chunk over the attention-DP ranks (the oracle's dsv4-b200-tp8-dp8-ep8-recipe).
	if a.ChunkedPrefillSize == nil || *a.ChunkedPrefillSize != 4096/8 {
		t.Errorf("chunked_prefill_size %v, want 512 (4096 over 8 ranks)", a.ChunkedPrefillSize)
	}
	if _, err := Pool(in); err != nil {
		t.Fatal(err)
	}
	// A block that states another width than the pool's disagrees.
	bad := in
	bad.Deployment = epDPPool(t, 1, 8, v4Recipe+"attn_dp_size: 4\n")
	if _, err := Args(bad); err == nil || !strings.Contains(err.Error(), "agree") {
		t.Errorf("a block stating attn_dp_size 4 beside a pool of dp 8: %v", err)
	}
	// Another architecture's attention-DP rules are not ported.
	other := PoolInput{Deployment: epDPPool(t, 1, 8, "mem_fraction_static: 0.8\n"), Model: graph(t, "deepseek-r1-0528"), Chip: chipFile(t, "b200")}
	if _, err := Args(other); !refused(err) {
		t.Errorf("DeepSeek-R1 expert parallel beside data parallel: %v", err)
	}
}

func runsOf(low *plan.Lowered) map[string]bool {
	ran := map[string]bool{}
	for _, r := range low.Plan.Collectives.Runs {
		ran[r.Op+"/"+r.Role] = ran[r.Op+"/"+r.Role] || r.Runs
	}
	return ran
}

// With attention data parallel over the whole group (tp == attn_dp == ep) the layer runs no attention or
// MoE all-reduce and no embedding all-reduce: the MoE input is gathered over the DP ranks and the output
// returned by reduce-scatterv, which the expert dispatch node prices over the 8 ranks; the head gathers.
func TestDeepseekV4CollectivesUnderAttentionDataParallelism(t *testing.T) {
	low, err := Pool(PoolInput{Deployment: epDPPool(t, 1, 8, v4Recipe), Model: graph(t, "deepseek-v4-pro"), Chip: chipFile(t, "b200")})
	if err != nil {
		t.Fatal(err)
	}
	ran := runsOf(low)
	for op, want := range map[string]bool{"AllReduce/attn_out": false, "AllReduce/mlp_out": false, "AllReduce/embed_out": false,
		"All2All/moe_dispatch_combine": true, "AllGather/head_in": true, "AllGather/attn_in": false} {
		if ran[op] != want {
			t.Errorf("%s runs %v, want %v", op, ran[op], want)
		}
	}
	if c := low.Plan.Collectives; c.MoEGroupWidth != 8 || !c.MoEDispatches {
		t.Errorf("MoE group width %d dispatches %v, want 8 and true", c.MoEGroupWidth, c.MoEDispatches)
	}
	// Attention TP 2 beside attention DP 4: the attention all-reduce spans 2 ranks and the MoE output keeps
	// its all-reduce and dp_scatter (the reduce-scatterv needs attention TP 1).
	low, err = Pool(PoolInput{Deployment: epDPPool(t, 2, 4, v4Recipe), Model: graph(t, "deepseek-v4-pro"), Chip: chipFile(t, "b200")})
	if err != nil {
		t.Fatal(err)
	}
	ran = runsOf(low)
	if !ran["AllReduce/attn_out"] || !ran["AllReduce/mlp_out"] || ran["AllReduce/embed_out"] || !ran["All2All/moe_dispatch_combine"] {
		t.Errorf("tp 2 x attention dp 4: runs %v", ran)
	}
}

// DeepSeek-V4.1's Engram layers resolve their lookup by topology in SGLang (layers/engram.py), which is not
// lowered; the pool is refused by name, not priced with another engine's table placement.
func TestDeepseekV41EngramIsRefusedByName(t *testing.T) {
	_, err := Pool(PoolInput{Deployment: pool(t, 8, v4Recipe), Model: graph(t, "deepseek-v4.1-flash"), Chip: chipFile(t, "b200")})
	var nl *NotLowered
	if !errors.As(err, &nl) || !strings.Contains(nl.Name, "Engram") {
		t.Fatalf("V4.1 pool: %v, want a refusal naming Engram", err)
	}
}
