package lowering

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/testgz"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
)

// beamMoEOracleCase is one case of oracle/beammoe/beammoe.json.
type beamMoEOracleCase struct {
	Checkpoint string `json:"checkpoint"`
	MoEBackend string `json:"moe_backend"`
	Layout     string `json:"layout"`
	TP         int    `json:"tp"`
	DP         int    `json:"dp"`
	EP         bool   `json:"enable_expert_parallel"`
	Experts    string `json:"experts_class"`
	Monolithic *bool  `json:"monolithic"`
	Raised     *struct {
		At, Message, Type string
	} `json:"raised"`
}

func readBeamMoEOracle(t *testing.T) []beamMoEOracleCase {
	t.Helper()
	raw, err := testgz.ReadFile("../../oracle/beammoe/beammoe.json")
	if err != nil {
		t.Fatal(err)
	}
	var o struct {
		VLLM       string              `json:"vllm"`
		Capability string              `json:"capability"`
		Cases      []beamMoEOracleCase `json:"cases"`
	}
	if err := json.Unmarshal(raw, &o); err != nil {
		t.Fatal(err)
	}
	if o.VLLM != "3b3ffc977c2acdaebfd3b02ac61ad88584266408" || o.Capability != "10.0" {
		t.Fatalf("the oracle ran vLLM %s at %s", o.VLLM, o.Capability)
	}
	return o.Cases
}

var beamOracleCatalog = map[string]string{
	"beam": "beam-1.0-501b-a23b", "beam-fp8": "beam-1.0-501b-a23b-fp8", "beam-nvfp4": "beam-1.0-501b-a23b-nvfp4",
}

// The lowering's Beam MoE table is the MoE-backend oracle's (oracle/beammoe/beammoe.json, vLLM
// 3b3ffc97's own BeamSparseMoeBlock at 10.0): every case it ran is a key, with its experts class
// and whether it is monolithic where vLLM starts, and vLLM's message and site where it raises.
func TestBeamMoETableIsTheOracles(t *testing.T) {
	digits := regexp.MustCompile(`\d+`)
	seen := map[[3]string]bool{}
	for _, c := range readBeamMoEOracle(t) {
		key := [3]string{c.Checkpoint, c.MoEBackend, digits.ReplaceAllString(c.Layout, "")}
		seen[key] = true
		a, ok := beamMoEOnSM100[key]
		switch {
		case !ok:
			t.Errorf("%v: the oracle ran it and the table has no entry", key)
		case c.Raised != nil:
			if a.refused == "" || !strings.HasPrefix(c.Raised.Message, a.refused) || c.Raised.At != a.at+"@3b3ffc97" {
				t.Errorf("%v: table %+v, oracle raised %q at %s", key, a, c.Raised.Message, c.Raised.At)
			}
		default:
			if a.refused != "" || a.experts != c.Experts || c.Monolithic == nil || a.monolithic != *c.Monolithic {
				t.Errorf("%v: table %+v, oracle runs %s (monolithic %v)", key, a, c.Experts, c.Monolithic)
			}
		}
	}
	for key := range beamMoEOnSM100 {
		if !seen[key] {
			t.Errorf("%v: in the table, not run by the oracle", key)
		}
	}
}

// On GB200 the plan's expert selection for every oracle case is vLLM's: a launch of its own beside a
// modular experts class, none inside a monolithic one, and vLLM's own refusal where it raises.
func TestBeamMoERoutingIsTheOracles(t *testing.T) {
	for _, c := range readBeamMoEOracle(t) {
		name := fmt.Sprintf("%s/%s/%s", c.Checkpoint, c.MoEBackend, c.Layout)
		t.Run(name, func(t *testing.T) {
			par := fmt.Sprintf("tp: %d, pp: 1, dp: %d", c.TP, c.DP)
			if c.EP {
				par += ", enable_expert_parallel: true"
			}
			s := vllmsettings.Settings{}
			if c.MoEBackend != "auto" {
				s.MoEBackend = c.MoEBackend
			}
			l, err := tryLower(t, where{beamOracleCatalog[c.Checkpoint], "gb200-nvl72", par}, s)
			if c.Raised != nil {
				if err == nil || !strings.Contains(err.Error(), "engines/vllm/oracle/beammoe/beammoe.json") ||
					!strings.Contains(err.Error(), strings.Split(c.Raised.Message, " FusedMoEParallelConfig(")[0]) {
					t.Fatalf("err = %v, want vLLM's %q", err, c.Raised.Message)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			want := plan.RoutingSeparate
			if *c.Monolithic {
				want = plan.RoutingFused
			}
			if l.Plan.MoE.Routing != want {
				t.Errorf("routing %q, want %q (%s)", l.Plan.MoE.Routing, want, c.Experts)
			}
		})
	}
}

// Beam's FP8 checkpoint stores its experts with one scale per output channel and quantizes their
// activations per token (compressed-tensors, the catalog's config.json), so its routed experts are
// fp8Channel, not block FP8; the per-channel FP8-dynamic checkpoints of other families keep the block
// label, since their graphs state no granularity (inference-sim/inference-sim#2988). Off SM100, where the oracle did not
// run, per-channel experts on the engine's choice are modular (vLLM's CUTLASS), so selection is a
// launch of its own, and the Hopper block-FP8 experts kernel is not stated for them.
func TestPerChannelFP8ExpertsAreNotBlockFP8(t *testing.T) {
	for _, c := range []struct{ model, want string }{
		{"beam-1.0-501b-a23b-fp8", fp8Channel},
		{"beam-1.0-501b-a23b", "bf16"},
		{"beam-1.0-501b-a23b-nvfp4", "nvfp4"},
		{"deepseek-v3", "fp8_block"},
		{"gemma-4-26b-a4b-it-fp8-dynamic", "fp8_block"},
		{"llama-4-scout-17b-16e-instruct-fp8-dynamic", "fp8_block"},
	} {
		g, err := data.Model(c.model)
		if err != nil {
			t.Fatal(err)
		}
		if got := routedExpertFormat(g); got != c.want {
			t.Errorf("%s: routed experts %q, want %q", c.model, got, c.want)
		}
	}
	for _, chip := range []string{"h200", "gb200-nvl72"} {
		for _, backend := range []string{"", "cutlass", "triton"} {
			l := lowered(t, where{"beam-1.0-501b-a23b-fp8", chip, "tp: 8, pp: 1, dp: 1"}, vllmsettings.Settings{MoEBackend: backend})
			if l.Plan.MoE.Routing != plan.RoutingSeparate {
				t.Errorf("%s moe_backend %q: routing %q, want separate", chip, backend, l.Plan.MoE.Routing)
			}
			if chip == "h200" && l.Plan.MoE.Experts != (plan.KernelImpl{}) && backend == "" {
				t.Errorf("h200: experts kernel %+v stated for per-channel FP8 experts; vLLM runs its CUTLASS experts, "+
					"not the block-FP8 Triton or FlashInfer CUTLASS ones", l.Plan.MoE.Experts)
			}
		}
	}
}

// D3: Beam's MegaMoE recipe (--moe-backend flashinfer_moe_ep_cutedsl, --data-parallel-size 4
// --enable-expert-parallel on one GB200 tray) binds all2all_backend to passthrough
// (vllm/config/kernel.py:223-257@3b3ffc97) and runs FlashInferMoeEpExperts, modular (oracle/beammoe).
// The plan names the megakernel as the dispatch, so its dispatch and combine are priced as a routed
// all-to-all over the expert group, selection is a launch of its own, and the Result says the
// megakernel is priced as its parts. Over the tensor group alone (TEP4) nothing is dispatched, as
// for any backend there.
func TestBeamMegaMoEDispatchIsTheMegakernels(t *testing.T) {
	s := vllmsettings.Settings{MoEBackend: "flashinfer_moe_ep_cutedsl"}
	dep := lowered(t, where{"beam-1.0-501b-a23b-nvfp4", "gb200-nvl72", "tp: 1, pp: 1, dp: 4, enable_expert_parallel: true"}, s)
	if dep.Plan.MoE.Dispatch != (plan.KernelImpl{Library: "flashinfer_moe_ep_cutedsl"}) ||
		!dep.Plan.Collectives.MoEDispatches || !dep.Plan.Collectives.MoERoutedAll2All {
		t.Errorf("DEP4: dispatch %+v, dispatches %t, routed %t; want the megakernel's routed all-to-all",
			dep.Plan.MoE.Dispatch, dep.Plan.Collectives.MoEDispatches, dep.Plan.Collectives.MoERoutedAll2All)
	}
	if dep.Plan.MoE.Routing != plan.RoutingSeparate {
		t.Errorf("DEP4: routing %q, want separate (FlashInferMoeEpExperts is modular)", dep.Plan.MoE.Routing)
	}
	if v, ok := noted(dep, "mega_moe"); !ok || v != "priced as its parts" {
		t.Errorf("DEP4: mega_moe note %q (%t)", v, ok)
	}
	tep := lowered(t, where{"beam-1.0-501b-a23b-nvfp4", "gb200-nvl72", "tp: 4, pp: 1, dp: 1, enable_expert_parallel: true"}, s)
	if tep.Plan.Collectives.MoEDispatches || tep.Plan.Collectives.MoERoutedAll2All {
		t.Errorf("TEP4: dispatches %t, routed %t; want no dispatch", tep.Plan.Collectives.MoEDispatches, tep.Plan.Collectives.MoERoutedAll2All)
	}
	if _, ok := noted(tep, "mega_moe"); ok {
		t.Errorf("TEP4: a mega_moe note where nothing is dispatched")
	}
}

// The deferred MoE finalize reads the experts class the MoE-backend oracle records (beamExpertsClass):
// for every case it ran on the Beam checkpoints, the class it built where vLLM starts, and none where
// it raises; on another part, or for a model that is not Beam, there is no class.
func TestBeamExpertsClassIsTheOracles(t *testing.T) {
	for _, c := range readBeamMoEOracle(t) {
		g, err := data.Model(beamOracleCatalog[c.Checkpoint])
		if err != nil {
			t.Fatal(err)
		}
		s := vllmsettings.Settings{}
		if c.MoEBackend != "auto" {
			s.MoEBackend = c.MoEBackend
		}
		pl := deployment.Parallelism{TP: c.TP, PP: 1, DP: c.DP, EnableExpertParallel: c.EP}
		want := c.Experts
		if c.Raised != nil {
			want = ""
		}
		if got := beamExpertsClass(g, 10, pl, s); got != want {
			t.Errorf("%s/%s/%s: experts class %q, want %q", c.Checkpoint, c.MoEBackend, c.Layout, got, want)
		}
		if got := beamExpertsClass(g, 9, pl, s); got != "" {
			t.Errorf("%s/%s/%s on SM90: experts class %q, want none", c.Checkpoint, c.MoEBackend, c.Layout, got)
		}
	}
	g, err := data.Model("deepseek-v3")
	if err != nil {
		t.Fatal(err)
	}
	if got := beamExpertsClass(g, 10, deployment.Parallelism{TP: 8, PP: 1, DP: 1}, vllmsettings.Settings{}); got != "" {
		t.Errorf("deepseek-v3: experts class %q, want none", got)
	}
}

// A stated moe_backend flashinfer_trtllm for the per-channel FP8 Beam checkpoint is refused off the
// SM100 family with vLLM's own message: both TRT-LLM FP8 classes refuse the device first
// (_supports_current_device, trtllm_fp8_moe.py:200-208@3b3ffc97) and return_or_raise raises the last
// rejection (fused_moe/oracle/base.py:336-342@3b3ffc97); on SM100 the oracle's quantization-scheme
// refusal stands. The closest deployment, moe_backend unstated, runs on each part (SIM-9), and on
// SM90 its routing is separate (vLLM's CUTLASS experts are modular).
func TestBeamFP8FlashInferTRTLLMIsRefusedOnEveryPart(t *testing.T) {
	g, err := data.Model("beam-1.0-501b-a23b-fp8")
	if err != nil {
		t.Fatal(err)
	}
	const device = "Fp8 MoE backend 'FLASHINFER_TRTLLM' does not support the deployment configuration since " +
		"kernel does not support current device cuda."
	const scheme = "Fp8 MoE backend 'FLASHINFER_TRTLLM' does not support the deployment configuration since " +
		"kernel does not support quantization scheme"
	for _, c := range []struct {
		chip, refusal string
		routing       plan.MoERouting
	}{
		{"a100-80", device, plan.RoutingNotStated},
		{"h100", device, plan.RoutingSeparate},
		{"h200", device, plan.RoutingSeparate},
		{"rtx6000pro-server", device, plan.RoutingNotStated},
		{"b200", scheme, plan.RoutingSeparate},
	} {
		at := where{g.Name, c.chip, "tp: 8, pp: 1, dp: 1"}
		if _, err := tryLower(t, at, vllmsettings.Settings{MoEBackend: "flashinfer_trtllm"}, g); err == nil ||
			!strings.Contains(err.Error(), c.refusal) {
			t.Errorf("%s moe_backend flashinfer_trtllm: %v, want vLLM's refusal %q", c.chip, err, c.refusal)
		}
		l, err := tryLower(t, at, vllmsettings.Settings{}, g)
		if err != nil {
			t.Errorf("%s moe_backend unstated: %v", c.chip, err)
			continue
		}
		if l.Plan.MoE.Routing != c.routing {
			t.Errorf("%s moe_backend unstated: routing %q, want %q", c.chip, l.Plan.MoE.Routing, c.routing)
		}
	}
	// The BF16 and NVFP4 checkpoints' experts are not per-channel FP8: not this refusal.
	for _, name := range []string{"beam-1.0-501b-a23b", "beam-1.0-501b-a23b-nvfp4"} {
		m, err := data.Model(name)
		if err != nil {
			t.Fatal(err)
		}
		if err := fp8ChannelTRTLLMRefusal(m, 9, "flashinfer_trtllm"); err != nil {
			t.Errorf("%s: %v, want no per-channel FP8 refusal", name, err)
		}
	}
}
