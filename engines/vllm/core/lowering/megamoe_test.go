// Original to blis-vllm.

package lowering

import (
	"slices"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	vllmrules "github.com/inference-sim/inference-sim/engines/vllm/core/rulepack"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
)

const (
	megaTP8EP8 = "tp: 8, pp: 1, dp: 1, enable_expert_parallel: true"
	megaDEP8   = "tp: 1, pp: 1, dp: 8, enable_expert_parallel: true"
	megaDEP12  = "tp: 1, pp: 1, dp: 12, enable_expert_parallel: true"
)

var pinMega = vllmsettings.Settings{MoEBackend: "deep_gemm_mega_moe"}

// megaShape is what the plan states about a MegaMoE pool.
type megaShape struct {
	inKernel, sp bool
	fused        []string
}

func megaShapeOf(l *plan.Lowered) megaShape {
	f := slices.Clone(l.Plan.FusedGEMMRoles)
	slices.Sort(f)
	return megaShape{inKernel: l.Plan.Collectives.MoEDispatchInKernel, sp: l.Plan.Collectives.SequenceParallelModel, fused: f}
}

var sharedFused = []string{"shared_down", "shared_gate_up"}

// At the pin every architecture whose code builds DeepGemmMegaMoEExperts (or a subclass keeping its
// forward) under moe_backend deep_gemm_mega_moe runs the dispatch and combine inside the one launch
// (deep_gemm_mega_moe.py:989-1108@3b3ffc97), so the plan states it in-kernel wherever a dispatch runs.
// Whether the shared expert is fused and whether the residual is sequence-parallel is each model's:
//   - DeepSeek-V4 and V4.1 fuse it under sequence parallelism or TP 1
//     (vllm/models/deepseek_v4/nvidia/model.py:378-403@3b3ffc97); the pack's sequence parallelism holds
//     at TP 8 with expert parallelism (model.py:579-592).
//   - Kimi K3 passes no shared expert (vllm/models/kimi_k3/nvidia/model.py:564-578@3b3ffc97) and is
//     sequence-parallel at TP > 1 with expert parallelism (:148-167).
//   - MiniMax-M3.1 passes its replicated MXFP8 shared MLP, which MEGA_MOE_NVFP4 fuses
//     (vllm/models/minimax_m3/nvidia/model.py:586-628@3b3ffc97; deep_gemm_mega_moe.py:171-178), and is
//     sequence-parallel at TP > 1 (model.py:226-239).
//   - GLM-5.3-Flash fuses n_shared_experts at TP 1 (vllm/models/glm5next/common/model.py:400-412@3b3ffc97).
//   - Qwen4-exp leaves its shared expert unfused at TP 1 (vllm/models/qwen4_exp/nvidia/mega_moe.py:8-12,
//     388-400@3b3ffc97).
//
// Without the backend none of it is stated.
func TestMegaMoEIsEachModelsOwnAtThePin(t *testing.T) {
	for _, c := range []struct {
		name string
		at   where
		want megaShape
	}{
		{"deepseek-v4 tp8 ep8", where{"deepseek-v4-pro", "b300", megaTP8EP8}, megaShape{true, true, sharedFused}},
		{"deepseek-v4 dep8", where{"deepseek-v4-pro", "b300", megaDEP8}, megaShape{true, false, sharedFused}},
		{"deepseek-v4.1 tp8 ep8", where{"deepseek-v4.1-flash", "b300", megaTP8EP8}, megaShape{true, true, sharedFused}},
		{"kimi-k3 tp8 ep8", where{"kimi-k3", "b300", megaTP8EP8}, megaShape{true, true, nil}},
		{"kimi-k3.1 tp8 ep8", where{"kimi-k3.1", "b300", megaTP8EP8}, megaShape{true, true, nil}},
		{"kimi-k3 dep8", where{"kimi-k3", "b300", megaDEP8}, megaShape{true, false, nil}},
		{"minimax-m3.1 tp8 ep8", where{"minimax-m3.1-flash", "b300", megaTP8EP8}, megaShape{true, true, sharedFused}},
		{"minimax-m3.1 dep8", where{"minimax-m3.1-flash", "b300", megaDEP8}, megaShape{true, false, sharedFused}},
		{"glm-5.3-flash dep8", where{"glm-5.3-flash", "b300", megaDEP8}, megaShape{true, false, sharedFused}},
		{"qwen4-exp dep8", where{"qwen3.8-flash-next", "b300", megaDEP8}, megaShape{true, false, nil}},
		{"qwen4-exp fp8 dep8", where{"qwen3.8-flash-next-fp8", "gb200-nvl72", megaDEP8}, megaShape{true, false, nil}},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := megaShapeOf(lowered(t, c.at, pinMega)); !megaEqual(got, c.want) {
				t.Errorf("MegaMoE plan %+v, want %+v", got, c.want)
			}
			def := lowered(t, c.at, vllmsettings.Settings{})
			if def.Plan.Collectives.MoEDispatchInKernel || len(def.Plan.FusedGEMMRoles) > 0 {
				t.Errorf("the default MoE backend states an in-kernel dispatch (%t) or fused GEMMs %v",
					def.Plan.Collectives.MoEDispatchInKernel, def.Plan.FusedGEMMRoles)
			}
		})
	}
}

func megaEqual(a, b megaShape) bool {
	return a.inKernel == b.inKernel && a.sp == b.sp && slices.Equal(a.fused, b.fused)
}

// Where vLLM's MegaMoE behaviour for a checkpoint or part is not modelled, the pool keeps the price it
// had: DeepSeek-V4's NVFP4 checkpoint (its MegaMoE layer is MEGA_MOE_MXFP4 whatever the checkpoint,
// vllm/models/deepseek_v4/nvidia/model.py:397@3b3ffc97), Muse Spark (its own class, with a per-step
// sequence parallelism and TRT-LLM path, vllm/models/muse_spark/nvidia/model.py:395-404, 546@3b3ffc97).
// An SM90 part is refused instead (TestMegaMoERefusesWhatTheModelCodeRefuses).
func TestMegaMoEUnmodelledKeepsTheEarlierPlan(t *testing.T) {
	for _, at := range []where{
		{"deepseek-v4-pro-nvfp4", "b300", megaTP8EP8},
		{"muse-spark-open-816b-a42b", "b300", megaTP8EP8},
		{"muse-spark-open-816b-a42b", "h200", megaTP8EP8},
	} {
		t.Run(at.model+"/"+at.chip, func(t *testing.T) {
			l := lowered(t, at, pinMega)
			if l.Plan.Collectives.MoEDispatchInKernel || len(l.Plan.FusedGEMMRoles) > 0 {
				t.Errorf("in-kernel %t, fused %v: an unmodelled MegaMoE pool states neither",
					l.Plan.Collectives.MoEDispatchInKernel, l.Plan.FusedGEMMRoles)
			}
			// vLLM builds a MegaMoE launch here, so the Result says the launch is not priced (SIM-2).
			if v, ok := noteValue(l, "mega_moe"); !ok || v != "not modelled" {
				t.Errorf("mega_moe note = %q (%t), want \"not modelled\"", v, ok)
			}
			if _, ok := noteValue(lowered(t, at, vllmsettings.Settings{}), "mega_moe"); ok {
				t.Error("the default MoE backend carries a mega_moe note")
			}
		})
	}
}

// Kimi K3 and MiniMax M3 keep the residual token-sharded under MegaMoE: attention all-gathers its
// input and reduce-scatters its output (vllm/models/kimi_k3/nvidia/model.py:1001-1013; minimax_m3/
// nvidia/model.py:1384-1385, 776-791@3b3ffc97) instead of all-reducing it, and the MegaMoE launch
// reduces nothing. A dense layer's MLP adds a pair on MiniMax M3, whose MLP stays tensor-parallel
// (model.py:464-485@3b3ffc97), and none on Kimi K3, whose MLP is replicated (model.py:261-286@3b3ffc97).
// The router, the experts and the replicated shared expert run on the shard.
func TestMegaMoESequenceParallelResidual(t *testing.T) {
	for _, c := range []struct {
		model      string
		densePairs int
		sharded    []string
	}{
		{"kimi-k3", 1, []string{"experts", "router", "routed_expert_down_proj", "routed_expert_up_proj", "shared_gate_up", "shared_down"}},
		{"minimax-m3.1-flash", 2, []string{"experts", "router", "shared_gate_up", "shared_down"}},
	} {
		t.Run(c.model, func(t *testing.T) {
			g, err := data.Model(c.model)
			if err != nil {
				t.Fatal(err)
			}
			l := lowered(t, where{c.model, "b300", megaTP8EP8}, pinMega)
			if l.Plan.Collectives.SequenceParallelMoE {
				t.Error("the MegaMoE launch routes the shard itself; FusedMoE's sequence-parallel MoE is not built")
			}
			for _, r := range l.Plan.Collectives.Runs {
				if strings.HasPrefix(r.Section, "layer:") && r.Op == "AllReduce" && r.Runs {
					t.Errorf("%s AllReduce %q runs under the sequence-parallel residual", r.Section, r.Role)
				}
			}
			counts := map[string]map[string]int{}
			for _, a := range l.Plan.Collectives.Added {
				if a.Op != "AllGather" && a.Op != "ReduceScatter" {
					continue
				}
				if a.BytesPerToken != 2*g.Global.HiddenSize {
					t.Errorf("%s %s moves %d B a token, want %d", a.Section, a.Op, a.BytesPerToken, 2*g.Global.HiddenSize)
				}
				if counts[a.Section] == nil {
					counts[a.Section] = map[string]int{}
				}
				counts[a.Section][a.Op]++
			}
			for _, lk := range g.LayerKinds {
				want := c.densePairs
				if layerRunsRoutedExperts(lk.Nodes) {
					want = 1
				}
				got := counts[plan.LayerSection(lk.ID)]
				if got["AllGather"] != want || got["ReduceScatter"] != want {
					t.Errorf("%s: %v, want %d all-gather and reduce-scatter pairs", lk.ID, got, want)
				}
			}
			for _, r := range c.sharded {
				if !slices.Contains(l.Plan.TokenShardedRoles, r) {
					t.Errorf("role %q is not token-sharded", r)
				}
			}
		})
	}
}

// Each model's MegaMoE constructor refuses what vLLM refuses, with vLLM's message, and the closest
// layout it accepts runs (SIM-9).
func TestMegaMoERefusesWhatTheModelCodeRefuses(t *testing.T) {
	for _, c := range []struct {
		name    string
		at      where
		refused string
	}{
		{"kimi-k3 no ep", where{"kimi-k3", "b300", "tp: 8, pp: 1, dp: 1"}, "Kimi K3 MegaMoE requires expert parallel"},
		{"kimi-k3 ep8", where{"kimi-k3", "b300", megaTP8EP8}, ""},
		{"minimax-m3 bf16", where{"minimax-m3", "b300", megaTP8EP8}, "moe_quant_algo: NVFP4"},
		{"minimax-m3 mxfp8", where{"minimax-m3-mxfp8", "b300", megaTP8EP8}, "moe_quant_algo: NVFP4"},
		{"minimax-m3 modelopt mixed", where{"minimax-m3-nvfp4", "b300", megaTP8EP8}, "moe_quant_algo: NVFP4"},
		{"minimax-m3.1 no ep", where{"minimax-m3.1-flash", "b300", "tp: 8, pp: 1, dp: 1"}, "MiniMax M3 MegaMoE requires expert parallel"},
		{"minimax-m3.1 ep8", where{"minimax-m3.1-flash", "b300", megaTP8EP8}, ""},
		{"glm-5.3-flash tp8", where{"glm-5.3-flash", "b300", megaTP8EP8}, "requires tensor_parallel_size=1"},
		{"glm-5.3-flash no ep", where{"glm-5.3-flash", "b300", "tp: 1, pp: 1, dp: 8"}, "GLM-5.3 MegaMoE requires expert parallel"},
		{"glm-5.3-flash nvfp4", where{"glm-5.3-flash-nvfp4", "b300", megaDEP8}, "requires a BF16 or a block-FP8 checkpoint"},
		{"glm-5.3-flash dep8", where{"glm-5.3-flash", "b300", megaDEP8}, ""},
		{"qwen4-exp tp8", where{"qwen3.8-flash-next", "b300", megaTP8EP8}, "supports tensor parallel size 1"},
		{"qwen4-exp no ep", where{"qwen3.8-flash-next", "b300", "tp: 1, pp: 1, dp: 8"}, "Qwen4Exp MegaMoE requires expert parallel"},
		{"qwen4-exp nvfp4", where{"qwen3.8-flash-next-nvfp4", "b300", megaDEP8}, "reads BF16, 128x128 block-FP8, MXFP8 or MXFP4 experts"},
		{"qwen4-exp dep8", where{"qwen3.8-flash-next", "b300", megaDEP8}, ""},
		// Each model's expert divisibility: 896 % 12, 128 % 12, 512 % 12 and 288 % 5 are not 0.
		{"kimi-k3 dep12", where{"kimi-k3", "gb200-nvl72", megaDEP12}, "Kimi K3 num_experts=896 must be divisible by EP size 12"},
		{"minimax-m3.1 dep12", where{"minimax-m3.1-flash", "gb200-nvl72", megaDEP12}, "num_experts=128 divisible by the EP size 12"},
		{"qwen4-exp dep12", where{"qwen3.8-flash-next", "gb200-nvl72", megaDEP12}, "512 experts do not divide evenly over 12 EP ranks"},
		{"glm-5.3-flash dep5", where{"glm-5.3-flash", "b300", "tp: 1, pp: 1, dp: 5, enable_expert_parallel: true"}, "n_physical_experts=288 must be divisible by ep_size=5"},
		// SM90: MXFP4 becomes MEGA_MOE_MXFP4_SM90, swiglu only (deep_gemm_mega_moe.py:333-343@3b3ffc97);
		// other formats but the SM90 block-FP8 ones are refused (:227-232); where vLLM runs the SM90
		// kernel no coefficient prices it (#2889).
		{"kimi-k3 sm90 situ", where{"kimi-k3", "h200", megaTP8EP8}, "mxfp4 experts support ['swiglu'], not 'situ'"},
		{"minimax-m3.1 sm90 nvfp4", where{"minimax-m3.1-flash", "h200", megaTP8EP8}, "on SM90 supports MXFP4 and block-FP8 experts only, not nvfp4"},
		{"qwen4-exp sm90 bf16", where{"qwen3.8-flash-next", "h200", megaDEP8}, "on SM90 supports MXFP4 and block-FP8 experts only, not bf16"},
		{"qwen4-exp sm90 fp8 block", where{"qwen3.8-flash-next-fp8", "h200", megaDEP8}, "on SM90 supports MXFP4 and block-FP8 experts only, not mxfp8"},
		{"glm-5.3-flash sm90 block-fp8", where{"glm-5.3-flash", "h200", megaDEP8}, "no coefficient prices an SM90 mega-MoE kernel"},
	} {
		t.Run(c.name, func(t *testing.T) {
			_, err := tryLower(t, c.at, pinMega)
			if c.refused == "" {
				if err != nil {
					t.Fatal(err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), c.refused) {
				t.Errorf("err = %v, want a refusal with %q", err, c.refused)
			}
			if _, err := tryLower(t, c.at, vllmsettings.Settings{}); err != nil {
				t.Errorf("the default MoE backend is refused too: %v", err)
			}
		})
	}
}

// Every modelled MegaMoE pool routes no padding row (prepare_megamoe.py:110-158@3b3ffc97, under
// VLLM_MOE_SKIP_PADDING's default); the default backend, an unmodelled pool and an SM90 part keep
// routing it.
func TestMegaMoESkipsPaddingWhereModelled(t *testing.T) {
	for _, c := range []struct {
		model  string
		s      vllmsettings.Settings
		family int
		want   bool
	}{
		{"deepseek-v4.1-flash", pinMega, 10, true},
		{"kimi-k3", pinMega, 10, true},
		{"minimax-m3.1-flash", pinMega, 10, true},
		{"glm-5.3-flash", pinMega, 10, true},
		{"qwen3.8-flash-next", pinMega, 10, true},
		{"ergo", megaBuild(vllmsettings.Settings{}), 10, true},
		{"kimi-k3", vllmsettings.Settings{}, 10, false},
		{"kimi-k3", pinMega, 9, false},
		{"muse-spark-open-816b-a42b", pinMega, 10, false},
		{"deepseek-v4-pro-nvfp4", pinMega, 10, false},
	} {
		g, err := data.Model(c.model)
		if err != nil {
			t.Fatal(err)
		}
		if got := MoESkipsPadding(g, engineOf(c.s), c.family); got != c.want {
			t.Errorf("%s (%q, SM%d0): MoESkipsPadding %t, want %t", c.model, c.s.MoEBackend, c.family, got, c.want)
		}
	}
}

// engineOf is the engine configuration that states the settings' build and MoE backend.
func engineOf(s vllmsettings.Settings) engineconfig.Engine {
	return engineconfig.Engine{VLLMBuild: s.VLLMBuild, MoEBackend: s.MoEBackend}
}

// MiniMax M3 MegaMoE refuses MTP draft layers (vllm/models/minimax_m3/nvidia/model.py:1300-1303@3b3ffc97),
// and vLLM rewrites every MTP alias to mtp first (vllm/config/speculative.py:1536-1540@3b3ffc97), so an
// alias is refused like mtp; DSpark is not MTP.
func TestMiniMaxMegaMoERefusesEveryMTPAlias(t *testing.T) {
	at := where{"minimax-m3.1-flash", "b300", megaTP8EP8}
	g, err := data.Model(at.model)
	if err != nil {
		t.Fatal(err)
	}
	pl := deployment.Parallelism{TP: 8, PP: 1, DP: 1, EnableExpertParallel: true}
	for _, m := range []string{"mtp", "minimax_m3_mtp", "deepseek_mtp"} {
		s := pinMega
		s.Speculative = &vllmsettings.Speculative{Method: m, NumSpecTokens: 1}
		if err := refuseMegaMoE(g, s, pl, 10); err == nil || !strings.Contains(err.Error(), "does not support MTP draft layers") {
			t.Errorf("method %s: err %v, want the MTP refusal", m, err)
		}
	}
	s := pinMega
	s.Speculative = &vllmsettings.Speculative{Method: "dspark", NumSpecTokens: 5}
	if err := refuseMegaMoE(g, s, pl, 10); err != nil {
		t.Errorf("dspark refused: %v", err)
	}
}

// noteValue is the value of the plan note named name, and whether there is one.
func noteValue(l *plan.Lowered, name string) (string, bool) {
	for _, n := range l.Notes {
		if n.Name == name {
			return n.Value, true
		}
	}
	return "", false
}

// A modelled MegaMoE pool carries no "not modelled" note.
func TestMegaMoEModelledPoolIsNotNotedUnmodelled(t *testing.T) {
	l := lowered(t, where{"kimi-k3", "b300", megaTP8EP8}, pinMega)
	if v, _ := noteValue(l, "mega_moe"); v != "priced as its parts" {
		t.Errorf("mega_moe note = %q, want \"priced as its parts\"", v)
	}
}

// EPLB's unstated redundant-expert count resolves before the MegaMoE divisibility checks, to the
// smallest count that lets the EP width divide the experts (compute_eplb_num_redundant_experts,
// vllm/config/parallel.py:783-807@3b3ffc97): Qwen4-exp's 512 experts at DEP12 run with 4 redundant
// experts, 516 / 12 = 43 (n_physical_experts, vllm/models/qwen4_exp/nvidia/mega_moe.py:342-352@3b3ffc97).
// A stated count that does not divide is refused, as vLLM refuses it.
func TestMegaMoEResolvesEPLBRedundantExperts(t *testing.T) {
	for _, c := range []struct {
		name    string
		count   *int
		want    int
		refused string
	}{
		{"unstated", nil, 4, ""},
		{"stated four", new(4), 4, ""},
		{"stated three", new(3), 0, "515 experts do not divide evenly over 12 EP ranks"},
	} {
		t.Run(c.name, func(t *testing.T) {
			s := pinMega
			s.EPLB = &vllmsettings.EPLB{Enabled: true, NumRedundantExperts: c.count}
			l, err := tryLower(t, where{"qwen3.8-flash-next", "gb200-nvl72", megaDEP12}, s)
			if c.refused != "" {
				if err == nil || !strings.Contains(err.Error(), c.refused) {
					t.Fatalf("err = %v, want a refusal with %q", err, c.refused)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got := l.Plan.MoE.RedundantExperts; got != c.want {
				t.Errorf("redundant experts = %d, want %d", got, c.want)
			}
		})
	}
}

// A stated routed all2all backend does not take the dispatch from a MegaMoE launch: vLLM accepts it
// beside deep_gemm_mega_moe (bind_passthrough_all2all_backend binds only FLASHINFER_MOE_EP_BACKENDS,
// vllm/config/kernel.py:223-256@3b3ffc97), and DeepGemmMegaMoEExperts.forward never uses the all2all
// manager (vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:989-1108@3b3ffc97). The plan
// prices the dispatch in-kernel, notes the ignored backend, and the default MoE backend keeps it.
func TestMegaMoEIgnoresAStatedRoutedAll2AllBackend(t *testing.T) {
	ll := vllmsettings.Settings{All2AllBackend: "deepep_low_latency"}
	for _, c := range []struct {
		name string
		at   where
		mega vllmsettings.Settings
	}{
		{"kimi-k3 tp8 ep8", where{"kimi-k3", "b300", megaTP8EP8}, vllmsettings.Settings{MoEBackend: pinMega.MoEBackend, All2AllBackend: ll.All2AllBackend}},
		{"kimi-k3 dep8", where{"kimi-k3", "b300", megaDEP8}, vllmsettings.Settings{MoEBackend: pinMega.MoEBackend, All2AllBackend: ll.All2AllBackend}},
		{"deepseek-v4.1 dep8", where{"deepseek-v4.1-flash", "b300", megaDEP8}, vllmsettings.Settings{MoEBackend: pinMega.MoEBackend, All2AllBackend: ll.All2AllBackend}},
		{"ergo dep2", where{"ergo", "gb200-nvl72", megaDEP2}, megaBuild(ll)},
	} {
		t.Run(c.name, func(t *testing.T) {
			l := lowered(t, c.at, c.mega)
			col := l.Plan.Collectives
			if !col.MoEDispatchInKernel || col.MoERoutedAll2All || l.Plan.MoE.Dispatch != (plan.KernelImpl{}) {
				t.Errorf("in-kernel %t, routed %t, dispatch %+v: want the launch's own dispatch",
					col.MoEDispatchInKernel, col.MoERoutedAll2All, l.Plan.MoE.Dispatch)
			}
			if v, ok := noteValue(l, "mega_moe_all2all_backend"); !ok || v != "not run" {
				t.Errorf("mega_moe_all2all_backend note = %q (%t), want \"not run\"", v, ok)
			}
			def := ll
			def.VLLMBuild = c.mega.VLLMBuild
			// At TP8/EP8 with dp 1 the default backend runs no dispatch at all (the override in lower).
			if dc := lowered(t, c.at, def).Plan.Collectives; dc.MoEDispatches && !dc.MoERoutedAll2All {
				t.Error("the default MoE backend does not run the stated DeepEP low-latency all-to-all")
			}
		})
	}
}

// Kimi K3 builds its latent projections replicated (routed_expert_down_proj and
// routed_expert_up_proj are ReplicatedLinear, vllm/models/kimi_k3/nvidia/model.py:507, 524@3b3ffc97),
// on every backend; K3.1 is served by the same class (registry.py:496-499@3b3ffc97).
func TestKimiK3LatentProjectionsAreReplicated(t *testing.T) {
	for _, m := range []string{"kimi-k3", "kimi-k3.1"} {
		g, err := data.Model(m)
		if err != nil {
			t.Fatal(err)
		}
		s := shardingOf(vllmrules.Lookup(rulesVersion), g)
		seen := 0
		for _, lk := range g.LayerKinds {
			for _, n := range lk.Nodes {
				if n.Role != "routed_expert_down_proj" && n.Role != "routed_expert_up_proj" {
					continue
				}
				seen++
				if got := s.tpLayout(n); got != "replicated" {
					t.Errorf("%s %s %s: layout %q, want replicated", m, lk.ID, n.Role, got)
				}
			}
		}
		if seen == 0 {
			t.Errorf("%s states no latent projection", m)
		}
	}
}

// A pool vLLM refuses for both its attention backend and its MegaMoE is refused for the attention
// backend, as vLLM builds each decoder layer's attention before its MoE
// (vllm/models/glm5next/common/model.py:494-539, vllm/models/minimax_m3/nvidia/model.py:1267-1304@3b3ffc97).
func TestMegaMoERefusalFollowsTheAttentionBackends(t *testing.T) {
	s := pinMega
	s.AttentionBackend = "TORCH_SDPA"
	for _, at := range []where{
		{"glm-5.3-flash", "b300", megaTP8EP8}, // MegaMoE alone: requires tensor_parallel_size=1
		{"minimax-m3", "b300", megaTP8EP8},    // MegaMoE alone: moe_quant_algo: NVFP4
	} {
		t.Run(at.model, func(t *testing.T) {
			if _, err := tryLower(t, at, pinMega); err == nil {
				t.Fatal("the MegaMoE pool alone lowers; the case needs a MegaMoE refusal")
			}
			_, err := tryLower(t, at, s)
			if err == nil || !strings.Contains(err.Error(), "TORCH_SDPA is only supported") {
				t.Errorf("err = %v, want the attention-backend refusal", err)
			}
		})
	}
}
