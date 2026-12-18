// Original to blis-sglang.

package lower

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/sglang/config"
)

// The plan carries no attention backend, and SGLang's Triton fused MoE is priced by a ramp measured
// on another build of the kernel (or on the dense block-FP8 GEMM ramp): neither is a measurement of
// what SGLang runs, so a pool on those paths names both substitutions, and a Result does. DeepSeek-R1
// on an H200 at SGLang's defaults takes both paths; a runner that is not Triton's states no Triton note.
func TestAPoolNamesItsAttentionBackendAndTritonExpertsSubstitutions(t *testing.T) {
	a := r1Args(t)
	prefill, decode := AttentionBackends(&a)
	want := prefill
	if decode != prefill {
		want = "prefill " + prefill + ", decode " + decode
	}
	named := map[string]string{}
	for _, n := range lowerWith(t, nil).Notes {
		named[n.Name] = n.Value
	}
	if named["attention_backend"] != want || want == "" {
		t.Errorf("attention_backend named %q, want the resolved %q", named["attention_backend"], want)
	}
	if named["moe_runner_backend"] != "auto" {
		t.Errorf("moe_runner_backend named %q, want auto (Triton's fused MoE)", named["moe_runner_backend"])
	}
	for _, n := range lowerWith(t, func(a *config.ServerArgs) { a.MoeRunnerBackend = "flashinfer_trtllm" }).Notes {
		if n.Name == "moe_runner_backend" && strings.Contains(n.Reason, "Triton fused MoE") {
			t.Error("the TRT-LLM runner states the Triton experts substitution")
		}
	}
}

// A P/D node on Mooncake moves its KV with the external mooncake transfer engine, which BLIS prices as
// a peer write: the pool names that substitution, and a node on NIXL, or a colocated pool, does not.
func TestAMooncakePDPoolNamesTheTransferEngineSubstitution(t *testing.T) {
	has := func(set func(a *config.ServerArgs)) bool {
		for _, n := range lowerWith(t, set).Notes {
			if n.Name == "disaggregation_transfer_backend" && n.Value == "mooncake" &&
				strings.Contains(n.Reason, "mooncake-transfer-engine") {
				return true
			}
		}
		return false
	}
	if !has(func(a *config.ServerArgs) {
		a.DisaggregationMode, a.DisaggregationTransferBackend = "prefill", "mooncake"
	}) {
		t.Error("a Mooncake prefill pool names no transfer-engine substitution")
	}
	if has(func(a *config.ServerArgs) { a.DisaggregationMode, a.DisaggregationTransferBackend = "prefill", "nixl" }) {
		t.Error("a NIXL prefill pool names the Mooncake substitution")
	}
	if has(nil) {
		t.Error("a colocated pool names the Mooncake substitution")
	}
}

// A speculating P/D node names how its drafter's KV is priced in the transfer; a colocated speculating
// pool, or a P/D node that does not speculate, does not.
func TestASpeculatingPDPoolNamesTheDraftKVSubstitution(t *testing.T) {
	alg := "EAGLE"
	has := func(set func(a *config.ServerArgs)) bool {
		for _, n := range lowerWith(t, set).Notes {
			if n.Name == "pd_draft_kv" && strings.Contains(n.Reason, "pd-draft-kv") {
				return true
			}
		}
		return false
	}
	if !has(func(a *config.ServerArgs) { a.DisaggregationMode, a.SpeculativeAlgorithm = "prefill", &alg }) {
		t.Error("a speculating prefill pool names no draft-KV substitution")
	}
	if has(func(a *config.ServerArgs) { a.SpeculativeAlgorithm = &alg }) {
		t.Error("a colocated speculating pool names the P/D draft-KV substitution")
	}
	if has(func(a *config.ServerArgs) { a.DisaggregationMode = "decode" }) {
		t.Error("a P/D pool without speculation names the draft-KV substitution")
	}
}
