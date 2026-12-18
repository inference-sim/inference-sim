// Original to blis-vllm.

package kernelmodel

import (
	"fmt"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	sim "github.com/inference-sim/inference-sim/engines/vllm/core/runconfig"
)

// cudagraphAssumptions is the divergence a deployment that states cudagraph_mode or the capture
// sizes carries: the kernel prices the stated value under the graph mode the engine lowering
// resolves (engines/vllm/core/lowering), which agrees with the pinned vLLM on the default mode
// (FULL_AND_PIECEWISE at optimization levels 2 and 3, vllm/config/vllm.py:366, 387@3b3ffc97), on the
// DeepEP high-throughput and MoonEP forced-off cases (vllm/config/compilation.py:1415-1431@3b3ffc97;
// vllm/config/vllm.py:2321-2333@3b3ffc97; use_all2all, vllm/config/parallel.py:1012-1017@3b3ffc97) and
// on the capture sizes (VllmConfig._set_cudagraph_sizes; TestKernelCaptureTokensAreVLLMs). They differ
// in one way the kernel cannot see, tracked in inference-sim/inference-sim#2626: the pinned vLLM lowers
// a stated mode where the attention backend cannot capture a full graph for a mixed batch or for a
// spec-decode batch, and refuses a mode with full graphs where the backend can capture none
// (CompilationConfig.resolve_cudagraph_mode_and_sizes, vllm/config/compilation.py:1577-1699@3b3ffc97).
// VllmConfig also lowers the mode for a pooling model (vllm/config/vllm.py:2124-2132@3b3ffc97), an
// encoder-decoder model (vllm/config/vllm.py:2133-2145@3b3ffc97) and a KV connector that needs
// PIECEWISE (LMCache with use_layerwise, vllm/config/vllm.py:2147-2172@3b3ffc97); the catalog has no
// such model and the engine block cannot state that connector option (inference-sim/inference-sim#2633),
// so those are not part of the divergence here.
//
// The text names the field and the stated value, as the language_model_only assumption does, so a
// point's substitution list can copy it.
func cudagraphAssumptions(e engineconfig.Engine) []string {
	var out []string
	if m := e.CUDAGraphMode; m != "" && !strings.EqualFold(m, "NONE") {
		out = append(out, fmt.Sprintf("compilation_config.cudagraph_mode = %s: priced in the mode the engine lowering resolves; the pinned vLLM also resolves the mode "+
			"against the attention backend's cudagraph support and may run a lower mode or refuse this one, which the kernel "+
			"does not see (inference-sim/inference-sim#2626); the default mode and the capture sizes agree with the pinned vLLM", m))
	}
	if len(e.CUDAGraphCaptureSizes) > 0 {
		out = append(out, fmt.Sprintf("compilation_config.cudagraph_capture_sizes = %v: the sizes that run "+
			"equal the pinned vLLM's resolution, but the mode they are captured under can differ, as cudagraph_mode's "+
			"assumption says (inference-sim/inference-sim#2626)", e.CUDAGraphCaptureSizes))
	}
	return out
}

// cudagraphSubstitution is the machine-readable form of what the assumptions above can only warn of,
// for the case the cost model resolves and so can state: a deployment that STATES a cudagraph_mode which
// the kernel prices as another one (the layout cannot honour it: a DeepEP high-throughput or MoonEP
// all-to-all cannot be captured, so the pool runs no graphs). The grade reads Substitutions, not the
// assumptions' text, and a point priced in another mode than the one it states must not be graded as the
// stated deployment. A divergence the kernel cannot see (the pinned vLLM lowering a mode against the
// attention backend, which needs the backend's cudagraph support) is not proved by any resolution here and stays an
// assumption. An unstated mode that the layout turns off is the engine's own default resolving, not a
// stated mode priced as another, and is not listed.
func cudagraphSubstitution(e engineconfig.Engine, overrides []kernel.Override) *sim.Substitution {
	if e.CUDAGraphMode == "" {
		return nil
	}
	for _, o := range overrides {
		if o.Field == "cudagraph_mode" && !strings.EqualFold(o.Requested, o.Resolved) {
			return &sim.Substitution{Setting: "compilation_config.cudagraph_mode", Stated: e.CUDAGraphMode, Priced: o.Resolved,
				Reason: o.Reason}
		}
	}
	return nil
}
