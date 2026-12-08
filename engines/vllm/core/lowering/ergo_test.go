package lowering

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// Ergo's shared-expert all-reduce runs exactly when the attention group is tensor-parallel and the
// routed experts are whole on a rank (expert parallelism); without expert parallelism the shared
// rows ride the routes' all-reduce (vllm/models/ergo/nvidia/moe.py:170-178,222-229@3b3ffc97).
func TestErgoSharedOutRunsUnderTPWithEP(t *testing.T) {
	for _, c := range []struct {
		name string
		lay  layout
		want bool
	}{
		{"tp4 ep8 (gb200_dep2_tp4)", layout{TP: 4, DP: 2, ExpertWidth: 8}, true},
		{"tp4 ep16 (gb200_dep4_tp4)", layout{TP: 4, DP: 4, ExpertWidth: 16}, true},
		{"tp8 without ep", layout{TP: 8, DP: 1, ExpertWidth: 1}, false},
		{"tp1 ep8", layout{TP: 1, DP: 8, ExpertWidth: 8}, false},
	} {
		got, err := c.lay.emits(emitTensorParallelWithExpertParallel)
		if err != nil || got != c.want {
			t.Errorf("%s: shared_out runs = %t (%v), want %t", c.name, got, err, c.want)
		}
	}
	g, err := data.Model("ergo")
	if err != nil {
		t.Fatal(err)
	}
	s := shardingOf(nil, g)
	for _, n := range g.LayerKinds[1].Nodes {
		if n.Role == "shared_out" {
			if c, err := s.emitCondition("layer", true, n); err != nil || c != emitTensorParallelWithExpertParallel {
				t.Errorf("shared_out's condition is %q (%v)", c, err)
			}
		}
	}
}

// The lowering's Ergo MoE table is the MoE-backend oracle's (oracle/ergomoe/ergomoe.json, vLLM
// 3b3ffc97's own selection at 10.0): every case it ran is a key, an experts class where vLLM
// starts and Ergo's load step accepts it, a refusal with vLLM's message where it does not.
func TestErgoMoETableIsTheOracles(t *testing.T) {
	raw, err := os.ReadFile("../../oracle/ergomoe/ergomoe.json")
	if err != nil {
		t.Fatal(err)
	}
	var o struct {
		VLLM  string `json:"vllm"`
		Cases []struct {
			Checkpoint  string `json:"checkpoint"`
			MoEBackend  string `json:"moe_backend"`
			Experts     string `json:"experts_class"`
			Starts      bool   `json:"starts"`
			ErgoAccepts *bool  `json:"ergo_accepts"`
			Raised      *struct {
				At, Message, Type string
			} `json:"raised"`
			ErgoRefusal *struct {
				At, Message string
			} `json:"ergo_refusal"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(raw, &o); err != nil {
		t.Fatal(err)
	}
	if o.VLLM != "3b3ffc977c2acdaebfd3b02ac61ad88584266408" {
		t.Fatalf("the oracle ran vLLM %s", o.VLLM)
	}
	seen := map[[2]string]bool{}
	for _, c := range o.Cases {
		key := [2]string{c.Checkpoint, c.MoEBackend}
		seen[key] = true
		a, ok := ergoMoEOnSM100[key]
		switch {
		case !ok:
			t.Errorf("%v: the oracle ran it; the table has no answer", key)
		case c.Starts:
			if a.experts != c.Experts || a.refused != "" {
				t.Errorf("%v: vLLM starts with %s; the table says %+v", key, c.Experts, a)
			}
		case c.ErgoRefusal != nil:
			if a.refused != c.ErgoRefusal.Message || a.at != c.ErgoRefusal.At {
				t.Errorf("%v: Ergo refuses %q at %s; the table says %+v", key, c.ErgoRefusal.Message, c.ErgoRefusal.At, a)
			}
		case c.Raised != nil:
			if a.at != c.Raised.At || (c.Raised.Message != "" && !strings.HasPrefix(c.Raised.Message, a.refused)) {
				t.Errorf("%v: vLLM raises %s %q at %s; the table says %+v", key, c.Raised.Type, c.Raised.Message, c.Raised.At, a)
			}
		default:
			t.Errorf("%v: the oracle states neither a start nor a refusal", key)
		}
	}
	for key := range ergoMoEOnSM100 {
		if !seen[key] {
			t.Errorf("%v: the table answers a case the oracle did not run", key)
		}
	}
}

// Lowered on GB200 at the recipe's layouts: MXFP4 Ergo on the engine's own MoE choice and
// MXFP8 Ergo on deep_gemm run expert selection as a launch of their own (modular experts);
// MXFP8 on the engine's own choice, and deep_gemm_mega_moe for every checkpoint (on H200 too), are
// refused with vLLM's message; Ergo-bf16 under online MXFP8 serves its routed experts as MXFP8 and nothing else.
func TestErgoMoELowering(t *testing.T) {
	dep2 := "tp: 4, pp: 1, dp: 2, enable_expert_parallel: true"
	dep4 := "tp: 4, pp: 1, dp: 4, enable_expert_parallel: true"
	online := vllmsettings.Settings{Quantization: "online", QuantizationConfigMoE: "mxfp8", MoEBackend: "deep_gemm"}
	for _, c := range []struct {
		name    string
		at      where
		s       vllmsettings.Settings
		refused string
		served  plan.ServedFormat
	}{
		{"ergo auto", where{"ergo", "gb200-nvl72", dep2}, vllmsettings.Settings{}, "", plan.ServedFormat{}},
		{"ergo marlin", where{"ergo", "gb200-nvl72", dep2}, vllmsettings.Settings{MoEBackend: "marlin"}, "", plan.ServedFormat{}},
		{"ergo mega", where{"ergo", "gb200-nvl72", dep2}, vllmsettings.Settings{MoEBackend: "deep_gemm_mega_moe"}, "oracle/mxfp4.py:454", plan.ServedFormat{}},
		{"ergo deep_gemm", where{"ergo", "gb200-nvl72", dep2}, vllmsettings.Settings{MoEBackend: "deep_gemm"}, "oracle/mxfp4.py:942", plan.ServedFormat{}},
		{"mxfp8 deep_gemm", where{"ergo-mxfp8", "gb200-nvl72", dep4}, vllmsettings.Settings{MoEBackend: "deep_gemm"}, "", plan.ServedFormat{}},
		{"mxfp8 auto", where{"ergo-mxfp8", "gb200-nvl72", dep4}, vllmsettings.Settings{}, "ergo/nvidia/moe.py:258", plan.ServedFormat{}},
		{"mxfp8 mega", where{"ergo-mxfp8", "gb200-nvl72", dep4}, vllmsettings.Settings{MoEBackend: "deep_gemm_mega_moe"}, "oracle/mxfp8.py:138", plan.ServedFormat{}},
		{"bf16 online deep_gemm", where{"ergo-bf16", "gb200-nvl72", dep4}, online, "", plan.ServedFormat{DType: "fp8", ScaleElements: 32, ScaleBytes: 1}},
		{"bf16 online auto", where{"ergo-bf16", "gb200-nvl72", dep4}, vllmsettings.Settings{Quantization: "online", QuantizationConfigMoE: "mxfp8"}, "Mxfp8OnlineMoEMethod", plan.ServedFormat{}},
		{"bf16 online mega", where{"ergo-bf16", "gb200-nvl72", dep4}, vllmsettings.Settings{Quantization: "online", QuantizationConfigMoE: "mxfp8", MoEBackend: "deep_gemm_mega_moe"}, "oracle/mxfp8.py:138", plan.ServedFormat{}},
		// vLLM refuses MegaMoE for MXFP4 and MXFP8 experts before any platform check
		// (oracle/mxfp4.py:452-457, oracle/mxfp8.py:136-142@3b3ffc97), so off SM100 too.
		{"ergo mega h200", where{"ergo", "h200", dep2}, vllmsettings.Settings{MoEBackend: "deep_gemm_mega_moe"}, "oracle/mxfp4.py:454", plan.ServedFormat{}},
		{"mxfp8 mega h200", where{"ergo-mxfp8", "h200", dep2}, vllmsettings.Settings{MoEBackend: "deep_gemm_mega_moe"}, "oracle/mxfp8.py:138", plan.ServedFormat{}},
		{"bf16 online mega h200", where{"ergo-bf16", "h200", dep2}, vllmsettings.Settings{Quantization: "online", QuantizationConfigMoE: "mxfp8", MoEBackend: "deep_gemm_mega_moe"}, "oracle/mxfp8.py:138", plan.ServedFormat{}},
		{"online on a quantized checkpoint", where{"ergo-mxfp8", "gb200-nvl72", dep4}, online, "model.py:1558", plan.ServedFormat{}},
		{"dp without ep", where{"ergo", "gb200-nvl72", "tp: 4, pp: 1, dp: 2"}, vllmsettings.Settings{}, "moe.py:172-177", plan.ServedFormat{}},
	} {
		t.Run(c.name, func(t *testing.T) {
			l, err := tryLower(t, c.at, c.s)
			if c.refused != "" {
				if err == nil || !strings.Contains(err.Error(), c.refused) {
					t.Fatalf("err = %v, want a refusal citing %s", err, c.refused)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if l.Plan.MoE.Routing != plan.RoutingSeparate {
				t.Errorf("routing %q, want separate (modular experts)", l.Plan.MoE.Routing)
			}
			if l.Plan.MoE.ServedExperts != c.served {
				t.Errorf("served experts %+v, want %+v", l.Plan.MoE.ServedExperts, c.served)
			}
			if c.served.DType != "" && l.Plan.WeightFormat != "" && l.Plan.WeightFormat != "bf16" {
				t.Errorf("online MXFP8 experts served the linears as %q, want them as stored", l.Plan.WeightFormat)
			}
		})
	}
}

// kv_cache_dtype_skip_layers sliding_window under an FP8 cache keeps the window layers at the
// model dtype (attention.py:333-347@3b3ffc97): the plan states their 2-byte element beside the
// 1-byte one of the other layers, and states nothing without the skip or without a quantized cache.
func TestSkippedSlidingWindowLayersKeepTheModelDType(t *testing.T) {
	at := where{"ergo", "gb200-nvl72", "tp: 4, pp: 1, dp: 2, enable_expert_parallel: true"}
	skip := []string{"sliding_window"}
	for _, c := range []struct {
		s          vllmsettings.Settings
		elem, swin float64
	}{
		{vllmsettings.Settings{CacheDType: "fp8", KVCacheDTypeSkipLayers: skip}, 1, 2},
		{vllmsettings.Settings{CacheDType: "fp8"}, 1, 0},
		{vllmsettings.Settings{KVCacheDTypeSkipLayers: skip}, 2, 0},
	} {
		l := lowered(t, at, c.s)
		if l.Plan.Cache.ElementBytes != c.elem || l.Plan.Cache.SlidingWindowElementBytes != c.swin {
			t.Errorf("%+v: element %v, window element %v; want %v, %v", c.s, l.Plan.Cache.ElementBytes,
				l.Plan.Cache.SlidingWindowElementBytes, c.elem, c.swin)
		}
	}
}

// enable_batch_sharded_sampling is refused where vLLM refuses it and stated as row-sharded sampling
// elsewhere; every Ergo plan states the strict-thinking processor's launches and traffic.
func TestErgoTermsAreStated(t *testing.T) {
	at := where{"ergo", "gb200-nvl72", "tp: 4, pp: 1, dp: 2, enable_expert_parallel: true"}
	l := lowered(t, at, vllmsettings.Settings{BatchShardedSampling: true, MaxNumSeqs: 64})
	// The strict-thinking processor is stated, not noted: 25 eager launches and the FP32 copy, which reads
	// the 4-byte logits and writes 4 bytes (strict_thinking.py:164-186, sampler.py:237-241@3b3ffc97).
	if sp := l.Plan.Sampling; sp.ProcessorLaunches != 25 || sp.ProcessorBytesPerElement != 8 {
		t.Errorf("Ergo's logits processors: %d launches, %v B an element; want 25 and 8", sp.ProcessorLaunches,
			sp.ProcessorBytesPerElement)
	}
	if _, ok := noted(l, "ergo_strict_thinking"); ok {
		t.Error("the strict-thinking processor is priced but still noted as unpriced")
	}
	// Ergo has compute_logits_local (models/ergo/nvidia/model.py:221-223@3b3ffc97), so vLLM shards the
	// sampling by request and the plan states it; without the setting it gathers.
	if !l.Plan.Sampling.RowSharded {
		t.Error("enable_batch_sharded_sampling on Ergo: the plan does not state row-sharded sampling")
	}
	if _, ok := noted(l, "batch_sharded_sampling"); ok {
		t.Error("Ergo's row-sharded sampling is priced but still noted as the all-gather path")
	}
	if lowered(t, at, vllmsettings.Settings{MaxNumSeqs: 64}).Plan.Sampling.RowSharded {
		t.Error("row-sharded sampling stated without enable_batch_sharded_sampling")
	}
	if _, err := tryLower(t, at, vllmsettings.Settings{BatchShardedSampling: true, MaxNumSeqs: 2}); err == nil ||
		!strings.Contains(err.Error(), "vllm.py:3613") {
		t.Errorf("max_num_seqs below TP: %v", err)
	}
	one := where{"ergo", "gb200-nvl72", "tp: 1, pp: 1, dp: 8, enable_expert_parallel: true"}
	if _, err := tryLower(t, one, vllmsettings.Settings{BatchShardedSampling: true}); err == nil ||
		!strings.Contains(err.Error(), "vllm.py:3611") {
		t.Errorf("tp 1: %v", err)
	}
	if sp := lowered(t, dense, vllmsettings.Settings{}).Plan.Sampling; sp.ProcessorLaunches != 0 || sp.ProcessorBytesPerElement != 0 {
		t.Errorf("a model that is not Ergo states Ergo's processor: %+v", sp)
	}
}

// Ergo's head returns FP32 logits (head_dtype float32, vllm/models/ergo/configs.py:63-64@3b3ffc97;
// torch.mm out_dtype, model_executor/layers/logits_processor.py:140-183@3b3ffc97): the plan states a 4-byte
// logits element for Ergo, and none for a model whose head runs at the model dtype.
func TestErgoLogitsAreFP32(t *testing.T) {
	at := where{"ergo", "gb200-nvl72", "tp: 4, pp: 1, dp: 2, enable_expert_parallel: true"}
	if b := lowered(t, at, vllmsettings.Settings{}).Plan.Sampling.LogitsElementBytes; b != 4 {
		t.Errorf("Ergo's logits element is %v bytes, want 4", b)
	}
	if b := lowered(t, dense, vllmsettings.Settings{}).Plan.Sampling.LogitsElementBytes; b != 0 {
		t.Errorf("a bf16-head model states a %v-byte logits element, want 0 (the activation width)", b)
	}
}

// Ergo's per-expert output-norm scales are loaded for the rank's own experts only
// (vllm/models/ergo/nvidia/moe.py:180-211@3b3ffc97): the plan lays the resident table out as
// expert_rows, so it divides by the expert-parallel width.
func TestErgoNormScalesFollowTheExperts(t *testing.T) {
	at := where{"ergo", "gb200-nvl72", "tp: 4, pp: 1, dp: 2, enable_expert_parallel: true"}
	g, err := data.Model("ergo")
	if err != nil {
		t.Fatal(err)
	}
	pos := -1
	for i, n := range g.Embedding {
		if n.Role == "expert_output_norm_scale" {
			pos = i
		}
	}
	for _, nl := range lowered(t, at, vllmsettings.Settings{}).Plan.Sharding {
		if nl.Section == plan.SectionEmbedding && nl.Position == pos && nl.Op == "Gather" {
			if nl.TP != plan.TPExpertRows {
				t.Errorf("expert_output_norm_scale is laid out %q, want %q", nl.TP, plan.TPExpertRows)
			}
			return
		}
	}
	t.Errorf("the plan states no layout for expert_output_norm_scale (embedding position %d)", pos)
}

// Under sequence-parallel MoE (EP with TP4 and DP2) Ergo gathers each MoE layer's routed output over
// TP (vllm/models/ergo/nvidia/moe.py:305-309@3b3ffc97): the plan adds one hidden-wide BF16 all-gather
// to each routed layer kind and none to the dense one; without sequence-parallel MoE (DP 1) it adds
// none.
func TestErgoGathersTheRoutedOutputUnderSequenceParallelMoE(t *testing.T) {
	g, err := data.Model("ergo")
	if err != nil {
		t.Fatal(err)
	}
	gathers := func(l *plan.Lowered) map[string]int {
		out := map[string]int{}
		for _, c := range l.Plan.Collectives.Added {
			if c.Op == "AllGather" {
				out[c.Section] = c.BytesPerToken
			}
		}
		return out
	}
	sp := lowered(t, where{"ergo", "gb200-nvl72", "tp: 4, pp: 1, dp: 2, enable_expert_parallel: true"}, vllmsettings.Settings{})
	if !sp.Plan.Collectives.SequenceParallelMoE {
		t.Fatal("TP4 DP2 with expert parallelism is not sequence-parallel MoE")
	}
	got := gathers(sp)
	for _, lk := range g.LayerKinds {
		want := 0
		if layerRunsRoutedExperts(lk.Nodes) {
			want = g.Global.HiddenSize * 2
		}
		if got[plan.LayerSection(lk.ID)] != want {
			t.Errorf("%s: the routed-output all-gather moves %d B a token, want %d", lk.ID, got[plan.LayerSection(lk.ID)], want)
		}
	}
	if n := len(gathers(lowered(t, where{"ergo", "gb200-nvl72", "tp: 4, pp: 1, dp: 1, enable_expert_parallel: true"},
		vllmsettings.Settings{}))); n != 0 {
		t.Errorf("without sequence-parallel MoE the plan adds %d routed-output all-gathers", n)
	}
}
