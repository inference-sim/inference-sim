package lowering

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
)

// Whether expert selection is a launch of its own depends on the experts class vLLM 3b3ffc97
// resolves (fused_moe/runner/moe_runner.py:647-692@3b3ffc97): the lowering states it, so the cost
// model counts the launch only where it happens (inference-sim/inference-sim#2649).
func TestTheLoweringStatesWhetherExpertSelectionIsItsOwnLaunch(t *testing.T) {
	h200 := where{"deepseek-v3", "h200", "tp: 8, pp: 1, dp: 1"}
	b200 := where{"deepseek-v3", "b200", "tp: 8, pp: 1, dp: 1"}
	for _, c := range []struct {
		name string
		at   where
		s    vllmsettings.Settings
		want plan.MoERouting
		note bool
	}{
		// Hopper has no TRT-LLM experts: Triton's or FlashInfer's CUTLASS, both modular.
		{"fp8 block on hopper", h200, vllmsettings.Settings{}, plan.RoutingSeparate, false},
		{"bf16 on hopper", where{"qwen3-30b-a3b", "h200", "tp: 8, pp: 1, dp: 1"}, vllmsettings.Settings{}, plan.RoutingSeparate, false},
		// Blackwell: the TRT-LLM monolithic experts take the router logits.
		{"fp8 block on blackwell", b200, vllmsettings.Settings{}, plan.RoutingFused, true},
		{"fp8 block on blackwell, flashinfer_trtllm", b200, vllmsettings.Settings{MoEBackend: "flashinfer_trtllm"}, plan.RoutingFused, true},
		// A stated modular backend runs the selection first on either part.
		{"fp8 block on blackwell, triton", b200, vllmsettings.Settings{MoEBackend: "triton"}, plan.RoutingSeparate, false},
		{"fp8 block on hopper, deep_gemm", h200, vllmsettings.Settings{MoEBackend: "deep_gemm"}, plan.RoutingSeparate, false},
		// The TRT-LLM monolithic experts run only where their parallel configuration holds
		// (_supports_parallel_config, trtllm_fp8_moe.py:225-232@3b3ffc97, trtllm_bf16_moe.py:280-287@3b3ffc97,
		// trtllm_nvfp4_moe.py:519-524@3b3ffc97); elsewhere the modular class selects first. Above one
		// data-parallel rank the block-FP8 monolithic kernel is handed vLLM's top-k (vLLM
		// a14b387d73, moe_runner.py:647-667@3b3ffc97).
		{"fp8 block on blackwell, dp2", where{"deepseek-v3", "b200", "tp: 4, pp: 1, dp: 2"}, vllmsettings.Settings{},
			plan.RoutingSeparate, false},
		{"fp8 block on blackwell, dp2 ep, deepep", where{"deepseek-v3", "b200", "tp: 4, pp: 1, dp: 2, enable_expert_parallel: true"},
			vllmsettings.Settings{All2AllBackend: "deepep_low_latency"}, plan.RoutingSeparate, false},
		{"fp8 block on blackwell, eplb", b200, vllmsettings.Settings{EPLB: &vllmsettings.EPLB{Enabled: true}},
			plan.RoutingSeparate, false},
		{"bf16 on blackwell, dp8 ep, allgather_reducescatter", where{"qwen3-30b-a3b", "b200", "tp: 1, pp: 1, dp: 8, enable_expert_parallel: true"},
			vllmsettings.Settings{All2AllBackend: "allgather_reducescatter"}, plan.RoutingFused, true},
		{"bf16 on blackwell, dp8 ep, deepep", where{"qwen3-30b-a3b", "b200", "tp: 1, pp: 1, dp: 8, enable_expert_parallel: true"},
			vllmsettings.Settings{All2AllBackend: "deepep_low_latency"}, plan.RoutingSeparate, false},
		// all2all_backend "auto" is resolved by the lowering (ResolvedAll2AllBackendFor,
		// vllm/config/parallel.py:105-168, vllm/config/vllm.py:1195-1211@3b3ffc97): on one HGX B200 node
		// and on GB200 it is flashinfer_nvlink_one_sided, an all-to-all kernel that is not AG/RS, so
		// the BF16 monolithic experts do not run (trtllm_bf16_moe.py:280-287@3b3ffc97) and the
		// modular class selects first.
		{"bf16 on blackwell, dp8 ep, auto", where{"qwen3-30b-a3b", "b200", "tp: 1, pp: 1, dp: 8, enable_expert_parallel: true"},
			vllmsettings.Settings{}, plan.RoutingSeparate, false},
		{"bf16 on gb200, dp4 ep, auto", where{"qwen3-30b-a3b", "gb200-nvl72", "tp: 1, pp: 1, dp: 4, enable_expert_parallel: true"},
			vllmsettings.Settings{All2AllBackend: "auto"}, plan.RoutingSeparate, false},
		// No routed experts: nothing to select.
		{"dense", dense, vllmsettings.Settings{}, plan.RoutingNotStated, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			l := lowered(t, c.at, c.s)
			if got := l.Plan.MoE.Routing; got != c.want {
				t.Errorf("MoE.Routing = %q, want %q", got, c.want)
			}
			if _, ok := noted(l, "moe_routing"); ok != c.note {
				t.Errorf("moe_routing note recorded = %v, want %v", ok, c.note)
			}
		})
	}
}

// The same model resolves modular on one part and monolithic on another, so the plan states
// different routing for one graph.
func TestOneGraphResolvesModularOnHopperAndMonolithicOnBlackwell(t *testing.T) {
	hop := lowered(t, where{"deepseek-v3", "h200", "tp: 8, pp: 1, dp: 1"}, vllmsettings.Settings{})
	bw := lowered(t, where{"deepseek-v3", "b200", "tp: 8, pp: 1, dp: 1"}, vllmsettings.Settings{})
	if hop.Plan.MoE.Routing == bw.Plan.MoE.Routing {
		t.Fatalf("hopper and blackwell both resolve routing %q for deepseek-v3", hop.Plan.MoE.Routing)
	}
}
