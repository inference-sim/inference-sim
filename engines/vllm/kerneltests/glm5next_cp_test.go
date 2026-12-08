package latencykernel_test

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
)

// GLM-5.3-Flash builds its latent attention as a plain MLAAttention (Glm5NextMLAAttention
// through MultiHeadLatentAttentionWrapper, vllm/models/glm5next/common/attention.py:599@3b3ffc97;
// vllm/model_executor/layers/mla.py:123@3b3ffc97), which refuses PCP with DCP when it is built
// (supports_pcp_dcp = False, vllm/model_executor/layers/attention/mla_attention.py:463@3b3ffc97, raised
// at :769-772@3b3ffc97). LAW: New refuses the pair with vLLM's own message, and PCP alone is
// refused for another reason (its KDA layers), never this one.
func TestGLM53FlashRefusesPCPWithDCPInVLLMsWords(t *testing.T) {
	build := func(pcp, dcp int) error {
		t.Helper()
		in := fixtureInputs(t, dcpSparseFixture)
		withModel(t, &in, "glm-5.3-flash")
		pool := &in.Deployment.Pools[0]
		pool.Parallel.TP, pool.Parallel.PCP, pool.Parallel.DCP = 4, pcp, dcp
		// An fp8_ds_mla cache, which FlashMLA-sparse takes on Hopper beside PCP and DCP, so
		// the backend choice does not refuse first.
		editPoolEngine(t, pool, func(e *engineconfig.Engine) {
			e.DCPCommBackend, e.CacheDType = "ag_rs", "fp8_ds_mla"
		})
		_, err := newKernel(in)
		return err
	}
	const msg = "MLAAttention does not support PCP+DCP."
	if err := build(2, 8); err == nil || !strings.Contains(err.Error(), msg) {
		t.Errorf("pcp 2 with dcp 8: %v, want vLLM's %q", err, msg)
	}
	if err := build(2, 1); err == nil || strings.Contains(err.Error(), msg) {
		t.Errorf("pcp 2 alone: %v, want a refusal that is not %q", err, msg)
	}
}
