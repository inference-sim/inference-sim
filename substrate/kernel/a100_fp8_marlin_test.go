// Original to blis-substrate.

package latencykernel

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// withWeightOnlyFP8Ramp adds, in test data only, a w8a16_fp8 ramp for the scenario's chip at a tenth of
// its BF16 asymptote: a ramp so far below the BF16 one that reading it moves the price unmistakably.
func withWeightOnlyFP8Ramp(t *testing.T, in Inputs, chip string) Inputs {
	t.Helper()
	only := func(e coefficient.Entry) bool {
		return len(e.Scope.Hardware) > 0 && len(e.Scope.Hardware) <= 2 && e.Scope.Hardware[0] == chip && len(e.Scope.Model) == 0
	}
	out := make([]*coefficient.Set, len(in.Coefficients))
	var eps, half bool
	for i, s := range in.Coefficients {
		c := *s
		c.Coefficients = append([]coefficient.Entry(nil), s.Coefficients...)
		for _, e := range s.Coefficients {
			switch {
			case e.Name == "gemm_eps_max_bf16" && only(e) && !eps:
				e.Name, e.Value, eps = "gemm_eps_max_w8a16_fp8", e.Value/10, true
				c.Coefficients = append(c.Coefficients, e)
			case e.Name == "gemm_m_half_bf16" && only(e) && !half:
				e.Name, half = "gemm_m_half_w8a16_fp8", true
				c.Coefficients = append(c.Coefficients, e)
			}
		}
		out[i] = &c
	}
	if !eps || !half {
		t.Fatalf("no bf16 ramp scoped to %s's part to derive the fixture from", chip)
	}
	in.Coefficients = out
	return in
}

// a100FP8 opens GLM-5.1 FP8 at tensor parallel 8 on an A100 through the fixture lowering, with the edit
// applied to the plan; it builds nothing.
func a100FP8(t *testing.T, d *load.Data, edit func(*plan.Lowered)) Inputs {
	t.Helper()
	_, sets := perturbationTexts(d)
	body := "kind: Scenario\nname: p\nmodel: glm-5.1-fp8\ncoefficients: " + sets + "\nengine: {kind: vllm}\ncluster:\n  hardware: a100-80\n" +
		"  fabric: ib-400g\n  nodes: 1\n  gpus_per_node: 8\n---\nkind: Deployment\nname: d\npools:\n  - role: colocated\n    nodes: 1\n" +
		"    parallel: {tp: 8, pp: 1, dp: 1, enable_expert_parallel: false}\n"
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "s.yaml"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	r := Repos{Scenarios: dir, Data: d, Release: "0.33.0", Rules: func(string) enginefacts.EngineRules { return windowedRules{} },
		DraftModel: noDrafter, Lower: lowerTo(8192, 64, 0, edit)}
	in, err := OpenInputs("s.yaml", r, 0)
	if err != nil {
		t.Fatal(err)
	}
	return in
}

// An A100 has no FP8 tensor cores (the catalog states no FP8 peak). An engine that serves a block-FP8
// checkpoint there weight-only says so in its plan (PoolPlan.DenseGEMM: SGLang c4af57ff runs Marlin W8A16
// below SM89, layers/quantization/fp8.py:512-520). Such a pool is priced, and the stated kernel decides which
// ramp prices the dense GEMMs: on a registry that holds a w8a16_fp8 ramp for the part, stating Marlin moves a
// prefill's price. A plan that states no such kernel is refused, as before: the substrate does not pick a
// weight-only kernel for an engine. vLLM 0fda86a has its own FP8 Marlin path below SM89
// (MarlinFP8ScaledMMLinearKernel, vllm/model_executor/kernels/linear/__init__.py:358, 490;
// layers/quantization/utils/marlin_utils_fp8.py:29), which its lowering does not state yet, so its plan is the
// unstated one here.
func TestAnFP8CheckpointOnAPartWithoutFP8IsPricedByTheWeightOnlyKernelThePlanStates(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := New(a100FP8(t, d, func(*plan.Lowered) {})); err == nil || !strings.Contains(err.Error(), "compute peak") {
		t.Fatalf("a block-FP8 plan that states no weight-only kernel on a part with no FP8 peak must be refused; got %v", err)
	}
	marlin := a100FP8(t, d, func(l *plan.Lowered) { l.Plan.DenseGEMM = plan.GEMMMarlinW8A16 })
	plain := mustKernel(t, marlin)
	ramp := mustKernel(t, withWeightOnlyFP8Ramp(t, marlin, "a100-80"))
	p, r := prefillSeconds(plain, 4096), prefillSeconds(ramp, 4096)
	t.Logf("4096-token prefill with Marlin stated: registry %.4g s, fixture w8a16_fp8 ramp %.4g s", p, r)
	if p <= 0 {
		t.Fatalf("the prefill is priced at %.4g s", p)
	}
	if r <= p*1.2 {
		t.Errorf("stating Marlin W8A16 on a ramp at a tenth of the BF16 asymptote prices %.4g s against %.4g s on the BF16 ramp; the stated kernel's ramp must price the dense GEMMs", r, p)
	}
}
