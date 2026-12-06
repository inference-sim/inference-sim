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
