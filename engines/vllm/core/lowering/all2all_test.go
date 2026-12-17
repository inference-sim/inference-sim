package lowering

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
)

// The plan states the all-to-all the engine runs, not the name it was given (inference-sim/inference-sim#2429): a
// deprecated alias is the backend it runs as, an unstated backend beside a MoE backend that
// dispatches itself is passthrough, and passthrough runs no framework all-to-all, so the dispatch
// the plan names is the MoE backend's own megakernel (megaMoEDispatch), which the cost model
// prices as a routed all-to-all where the layout dispatches. Any other backend is named by itself,
// for the cost model to price from its own coefficients or to say it has none.
func TestThePlanStatesTheAll2AllBackendTheEngineRuns(t *testing.T) {
	for _, c := range []struct {
		name     string
		s        vllmsettings.Settings
		dispatch plan.KernelImpl
		noted    string // the all2all_backend note, "" for none
	}{
		{"an unstated backend is the gather-and-scatter dispatch", vllmsettings.Settings{}, plan.KernelImpl{}, ""},
		{"a removed backend runs as the gather-and-scatter dispatch", vllmsettings.Settings{All2AllBackend: "pplx"}, plan.KernelImpl{}, "allgather_reducescatter"},
		{"DeepEP low-latency is itself", vllmsettings.Settings{All2AllBackend: "deepep_low_latency"}, plan.DispatchDeepEPLowLatency, ""},
		{"auto runs as the gather-and-scatter dispatch", vllmsettings.Settings{All2AllBackend: "auto"}, plan.KernelImpl{}, "allgather_reducescatter"},
		{"auto beside a self-communicating MoE backend is the default, so passthrough",
			vllmsettings.Settings{All2AllBackend: "auto", MoEBackend: "flashinfer_moe_ep_cutedsl"}, plan.KernelImpl{Library: "flashinfer_moe_ep_cutedsl"}, "passthrough"},
		{"the deprecated FlashInfer alias runs as the two-sided backend",
			vllmsettings.Settings{All2AllBackend: "flashinfer_all2allv"},
			plan.KernelImpl{Library: "flashinfer_nvlink_two_sided"}, "flashinfer_nvlink_two_sided"},
		{"a backend with no alias is named by itself", vllmsettings.Settings{All2AllBackend: "mori_high_throughput"},
			plan.KernelImpl{Library: "mori_high_throughput"}, ""},
		{"a self-communicating MoE backend binds the default backend to passthrough, which runs no framework all-to-all",
			vllmsettings.Settings{MoEBackend: "flashinfer_moe_ep_cutedsl"}, plan.KernelImpl{Library: "flashinfer_moe_ep_cutedsl"}, "passthrough"},
		{"passthrough stated beside it is the same", vllmsettings.Settings{All2AllBackend: "passthrough", MoEBackend: "flashinfer_moe_ep_cutedsl"},
			plan.KernelImpl{Library: "flashinfer_moe_ep_cutedsl"}, ""},
		{"the other FlashInfer MoE-EP megakernel names itself", vllmsettings.Settings{MoEBackend: "flashinfer_moe_ep_mega_deep_gemm"},
			plan.KernelImpl{Library: "flashinfer_moe_ep_mega_deep_gemm"}, "passthrough"},
	} {
		t.Run(c.name, func(t *testing.T) {
			l := lowered(t, moe, c.s)
			if l.Plan.MoE.Dispatch != c.dispatch {
				t.Errorf("MoE.Dispatch %+v, want %+v", l.Plan.MoE.Dispatch, c.dispatch)
			}
			v, ok := noted(l, "all2all_backend")
			if c.noted == "" && ok || c.noted != "" && (!ok || v != c.noted) {
				t.Errorf("all2all_backend note %q (%t), want %q", v, ok, c.noted)
			}
		})
	}
}

// vLLM refuses what bind_passthrough_all2all_backend refuses (vllm/config/kernel.py:206-227@3b3ffc97): a
// FlashInfer MoE-EP backend beside an explicit all2all_backend, and passthrough beside any other MoE
// backend. The lowering refuses both by name, citing vLLM's source, and builds the pairs vLLM
// accepts; the note for a bound passthrough says the communication is inside the MoE kernel.
func TestTheLoweringRefusesWhatVLLMsPassthroughBindingRefuses(t *testing.T) {
	for _, c := range []struct {
		name    string
		s       vllmsettings.Settings
		refused bool
	}{
		{"an explicit DeepEP backend beside a self-communicating MoE backend",
			vllmsettings.Settings{All2AllBackend: "deepep_low_latency", MoEBackend: "flashinfer_moe_ep_cutedsl"}, true},
		{"an explicit backend beside the other self-communicating MoE backend",
			vllmsettings.Settings{All2AllBackend: "mori_high_throughput", MoEBackend: "flashinfer_moe_ep_mega_deep_gemm"}, true},
		{"passthrough beside Triton", vllmsettings.Settings{All2AllBackend: "passthrough", MoEBackend: "triton"}, true},
		{"passthrough beside an unstated MoE backend", vllmsettings.Settings{All2AllBackend: "passthrough"}, true},
		{"the default backend stated beside a self-communicating MoE backend",
			vllmsettings.Settings{All2AllBackend: "allgather_reducescatter", MoEBackend: "flashinfer_moe_ep_cutedsl"}, false},
		{"a removed backend (runs as the default) beside a self-communicating MoE backend",
			vllmsettings.Settings{All2AllBackend: "pplx", MoEBackend: "flashinfer_moe_ep_cutedsl"}, false},
		{"passthrough beside a self-communicating MoE backend",
			vllmsettings.Settings{All2AllBackend: "passthrough", MoEBackend: "flashinfer_moe_ep_cutedsl"}, false},
		{"an explicit DeepEP backend beside Triton", vllmsettings.Settings{All2AllBackend: "deepep_low_latency", MoEBackend: "triton"}, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			_, err := tryLower(t, moe, c.s)
			if !c.refused {
				if err != nil {
					t.Fatalf("refused: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), "vllm/config/kernel.py") {
				t.Fatalf("err %v, want a refusal naming the combination and vLLM's source", err)
			}
		})
	}
	l := lowered(t, moe, vllmsettings.Settings{MoEBackend: "flashinfer_moe_ep_cutedsl"})
	if v, ok := noted(l, "all2all_backend"); !ok || v != "passthrough" {
		t.Fatalf("all2all_backend note %q (%t), want passthrough", v, ok)
	}
	for _, n := range l.Notes {
		if n.Name == "all2all_backend" && !strings.Contains(n.Reason, "priced as the routed all-to-all its megakernel runs") {
			t.Errorf("the passthrough note does not say how the MoE kernel's own communication is priced: %s", n.Reason)
		}
	}
}

// X3, SUB-6: the plan states the MoE dispatch, for the cost model to price and not to derive.
// With expert parallelism off, a data-parallel MoE shares its experts across the data-parallel
// ranks and gathers their tokens (tp x dp ranks); with it on and one data-parallel rank, the
// experts see every token and nothing is dispatched; with it on over several ranks, the
// dispatch spans the expert group, and moves routed bytes only where a DeepEP-style kernel runs.
func TestThePlanStatesWhereTheMoEDispatchesAndHowWide(t *testing.T) {
	for _, c := range []struct {
		name     string
		parallel string
		s        vllmsettings.Settings
		width    int
		runs     bool
		routed   bool
	}{
		{"tensor parallel alone dispatches nothing", "tp: 8, pp: 1, dp: 1", vllmsettings.Settings{}, 1, false, false},
		{"data parallel without expert parallelism gathers across tp x dp", "tp: 2, pp: 1, dp: 4",
			vllmsettings.Settings{}, 8, true, false},
		{"expert parallelism over the tensor group dispatches nothing", "tp: 8, pp: 1, dp: 1, enable_expert_parallel: true",
			vllmsettings.Settings{}, 8, false, false},
		{"expert parallelism across data-parallel ranks gathers by default", "tp: 1, pp: 1, dp: 8, enable_expert_parallel: true",
			vllmsettings.Settings{}, 8, true, false},
		{"a DeepEP kernel moves routed bytes", "tp: 1, pp: 1, dp: 8, enable_expert_parallel: true",
			vllmsettings.Settings{All2AllBackend: "deepep_low_latency"}, 8, true, true},
		{"a stated kernel with expert parallelism off still gathers", "tp: 1, pp: 1, dp: 8",
			vllmsettings.Settings{All2AllBackend: "deepep_low_latency"}, 8, true, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			at := moe
			at.parallel = c.parallel
			got := lowered(t, at, c.s).Plan.Collectives
			if got.MoEDispatches != c.runs || got.MoERoutedAll2All != c.routed || max(got.MoEGroupWidth, 1) != max(c.width, 1) {
				t.Errorf("states width %d, dispatches %t, routed %t; want %d, %t, %t",
					got.MoEGroupWidth, got.MoEDispatches, got.MoERoutedAll2All, c.width, c.runs, c.routed)
			}
		})
	}
}
