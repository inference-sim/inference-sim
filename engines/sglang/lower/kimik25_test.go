// Original to blis-sglang.

package lower

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// SGLang serves Kimi K2.5 (KimiK25ForConditionalGeneration): a DeepSeek-V3 text model with
// compressed-tensors int4 routed experts. It lowered as "architecture not lowered" before. Resolution is
// the oracle's (config TestResolveAgainstSGLang, cases kimik25-*): on a Blackwell part the TRT-LLM runner
// takes the int4 experts (_deepseek_moe_quant_resolution, is_kimi_k2_k25_thinking_int4) with the
// DeepSeek-V3 router fused into it; on a Hopper part the runner stays auto and the experts run Marlin
// W4A16 behind SGLang's own top-k.
func TestKimiK25LowersWithInt4Experts(t *testing.T) {
	for _, tc := range []struct {
		chip, runner string
		routing      plan.MoERouting
	}{
		{"b200", "flashinfer_trtllm", plan.RoutingFused},
		{"h200", "auto", plan.RoutingSeparate},
	} {
		d := pool(t, 8, "context_length: 32768\nmem_fraction_static: 0.85\n")
		in := PoolInput{Deployment: d, Model: catalogGraph(t, "kimi-k2.5"), Chip: chipFile(t, tc.chip)}
		res, err := Resolve(in)
		if err != nil {
			t.Fatalf("%s: %v", tc.chip, err)
		}
		// Resolution names the quantization on SM100 only (_deepseek_moe_quant_resolution); the loader reads
		// the checkpoint's on a Hopper part.
		if res.Args.MoeRunnerBackend != tc.runner || (tc.chip == "b200") != (res.Args.Quantization != nil) {
			t.Errorf("%s: runner %q quantization %v", tc.chip, res.Args.MoeRunnerBackend, res.Args.Quantization)
		}
		low, err := Pool(in)
		if err != nil {
			t.Fatalf("%s: %v", tc.chip, err)
		}
		if low.Plan.MoE.Routing != tc.routing || low.Plan.WeightFormat != "" {
			t.Errorf("%s: routing %q weight format %q, want %q and the checkpoint's own", tc.chip, low.Plan.MoE.Routing, low.Plan.WeightFormat, tc.routing)
		}
	}
}

// On a Blackwell part the int4 experts run SGLang's TRT-LLM MXINT4 kernel, which the registry does not measure: the
// plan states the substitution (the Marlin W4A16 grouped ramp prices them) as a note, so a Result names it. On a
// Hopper part the experts are Marlin's own and no substitution is stated.
func TestKimiK25NamesTheMxint4PriceSubstitutionOnBlackwellOnly(t *testing.T) {
	has := func(chip string) bool {
		d := pool(t, 8, "context_length: 32768\nmem_fraction_static: 0.85\n")
		low, err := Pool(PoolInput{Deployment: d, Model: catalogGraph(t, "kimi-k2.5"), Chip: chipFile(t, chip)})
		if err != nil {
			t.Fatal(err)
		}
		for _, n := range low.Notes {
			if n.Name == "int4_experts_ramp" {
				return true
			}
		}
		return false
	}
	if !has("b200") || has("h200") {
		t.Errorf("substitution noted on b200: %v, on h200: %v; want true, false", has("b200"), has("h200"))
	}
}
