// Original to blis-vllm.

package lowering

import (
	"fmt"
	"strconv"

	blisvllm "github.com/inference-sim/inference-sim/engines/vllm"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// The FlashInfer attention backend and the trtllm-gen prefill kernel it runs, as kernel_impls.json
// names them.
const (
	backendFlashInfer   = "FLASHINFER"
	backendFlashAttn    = "FLASH_ATTN"
	trtllmPrefillKernel = "trtllm_batch_context_with_kv_cache"
)

// defaultAttentionBackend is the backend vLLM picks for a causal, non-latent attention layer on a
// part of the compute-capability major: the first of _get_backend_priorities (vllm/platforms/
// cuda.py:154-179@3b3ffc97), FLASHINFER on SM100 and FLASH_ATTN elsewhere on CUDA. "" for a part
// that states no capability.
func defaultAttentionBackend(major int) string {
	switch major {
	case 0:
		return ""
	case 10:
		return backendFlashInfer
	}
	return backendFlashAttn
}

// checkAttentionBackend refuses a stated attention_backend other than the backend vLLM would pick
// for the target's layers on this part: the cost model prices attention from the registry's pooled
// attention pairs, which are timings of the default selection, so another backend would be priced
// as that one. A model with latent attention picks among the MLA backends, which this check does
// not resolve, so a stated backend is refused for it.
func checkAttentionBackend(eng vllmsettings.Settings, g *model.Graph, major int) error {
	if s := eng.Speculative; s != nil && s.AttentionBackend != "" {
		// The draft model's backend (speculative_config.attention_backend). vLLM's priority list
		// puts FLASHINFER first for a causal layer on SM100 and FLASH_ATTN first for a non-causal
		// one, the drafter's block attention of DFlash-style drafters (cuda.py:155-179@3b3ffc97);
		// elsewhere FLASH_ATTN leads both. The cost model prices the draft's attention from the
		// pooled pair of the part whichever of these runs.
		ok := s.AttentionBackend == backendFlashAttn || (major == 10 && s.AttentionBackend == backendFlashInfer)
		if !ok {
			return fmt.Errorf("speculative_config.attention_backend %s: only a backend vLLM's priority list puts first "+
				"for the draft's layers on this part (vllm/platforms/cuda.py:154-179@3b3ffc97) is modelled "+
				"(https://github.com/inference-sim/inference-sim/issues/2627)", s.AttentionBackend)
		}
	}
	if eng.AttentionBackend == "" {
		return nil
	}
	if hasLatentAttention(g) {
		return fmt.Errorf("attention_backend %s: the backend vLLM selects for a model with latent attention is not "+
			"resolved here, so a stated one would be priced as the default (https://github.com/inference-sim/inference-sim/issues/2627)",
			eng.AttentionBackend)
	}
	if want := defaultAttentionBackend(major); eng.AttentionBackend != want {
		return fmt.Errorf("attention_backend %s: vLLM picks %s for a causal attention layer on this part "+
			"(_get_backend_priorities, vllm/platforms/cuda.py:154-179@3b3ffc97), and the cost model prices that "+
			"selection; another backend is not modelled (https://github.com/inference-sim/inference-sim/issues/2627)",
			eng.AttentionBackend, want)
	}
	return nil
}

func hasLatentAttention(g *model.Graph) bool {
	for _, a := range stackPrimaryAttentions(g) {
		if a.AttentionKind == model.AttentionMLA || a.AttentionKind == model.AttentionSparseMLA {
			return true
		}
	}
	return false
}

// trtllmPrefill reports whether FlashInfer's prefill of one layer runs the trtllm-gen kernel:
// use_trtllm_attention (vllm/utils/flashinfer.py:934-1028@3b3ffc97) as FlashInferMetadataBuilder
// calls it for the prefill (v1/attention/backends/flashinfer.py:1916-1932). force is
// attention_config.use_trtllm_attention (nil: auto-detect); a page of 128 tokens or more forces it
// (:1917-1919). cache is the layer's own cache dtype ("auto" for a layer kept at the model dtype by
// kv_cache_dtype_skip_layers, :1150-1186), and qFP8 whether its query is quantized to FP8
// (get_q_data_type, :1404-1435). The platform is taken to support trtllm-gen prefill (SM100,
// supports_trtllm_attention :885-907, with NVIDIA's artifactory reachable), and decode context
// parallelism is off.
func trtllmPrefill(force *bool, pageSize int, cache string, qFP8, sinks bool) bool {
	if pageSize >= 128 {
		t := true
		force = &t
	}
	switch {
	case force != nil && !*force:
		return false
	case qFP8, sinks:
		return true
	case force == nil:
		return cache == "auto"
	}
	return true
}

// trtllmPrefillKernels states, for each layer of the target whose primary attention is non-latent,
// the kernel FlashInfer runs for its prefill when that is trtllm-gen, so the cost model prices it
// from the registry's trtllm-gen prefill lane, the pair of the layer's own cache dtype (VAL-8).
// It does so only where the deployment states a FlashInfer attention knob
// (attention_config.use_trtllm_attention or disable_flashinfer_q_quantization): left unset, the
// prefill keeps the part's pooled attention pair, which averages the trtllm-gen and the other
// kernels' rows, as before. Nothing is stated off SM100 (supports_trtllm_attention is false for
// prefill, vllm/utils/flashinfer.py:900-907), under decode context parallelism (:957-966), for a
// head ratio the kernel refuses (:977-985), for a model with latent attention (the MLA backends
// do not run this kernel), or at pipeline width above 1, where the stage of each layer is not
// computed here. The draft model runs its own backend and is not stated. Decode is not stated:
// the registry prices decode from one family whatever kernel runs it.
func trtllmPrefillKernels(g *model.Graph, c *lowerContext, eng vllmsettings.Settings, served model.DType, dcp, pp int,
	note func(name, value, reason string)) ([]plan.LoweredLayer, error) {
	if eng.UseTRTLLMAttention == nil && !eng.DisableFlashInferQQuantization {
		return nil, nil
	}
	major, minor := capability(c.chip)
	if major != 10 || hasLatentAttention(g) || max(dcp, 1) > 1 {
		return nil, nil
	}
	if pp > 1 {
		note("trtllm_prefill_kernel", "unstated",
			"the pipeline stage of each layer is not computed here, so at pipeline-parallel width above 1 the "+
				"trtllm-gen prefill kernel is not stated and the pooled attention prefill pair prices the prefill")
		return nil, nil
	}
	quantized := cacheDTypeBytes(eng.CacheDType, served) < cacheDTypeBytes("auto", served)
	skipSWA := skippedSlidingWindowBytes(eng, served) > 0
	autoDtype := plan.Dtype(model.DTypeBF16)
	if served.Bytes() >= 2 {
		autoDtype = plan.Dtype(served)
	}
	byID := map[string]model.LayerKind{}
	for _, lk := range g.LayerKinds {
		byID[lk.ID] = lk
	}
	var out []plan.LoweredLayer
	counts := map[plan.Dtype]int{}
	for i, id := range g.Stack.Expand() {
		var a model.Node
		found := false
		for _, n := range byID[id].Nodes {
			if n.Op == model.OpAttention && n.ReadsEngineKV() {
				a, found = n, true
				break
			}
		}
		if !found || a.NumKVHeads <= 0 || a.NumQHeads%a.NumKVHeads != 0 {
			continue
		}
		cache, dtype := "auto", autoDtype
		if quantized && (!skipSWA || a.AttentionKind != model.AttentionSWA) {
			cache, dtype = "fp8", plan.Dtype(model.DTypeFP8)
		}
		qFP8 := cache == "fp8" && !eng.DisableFlashInferQQuantization
		if !trtllmPrefill(eng.UseTRTLLMAttention, eng.BlockSize, cache, qFP8, a.Sinks) {
			continue
		}
		k, err := blisvllm.Implementation(plan.PrimAttentionPrefill, blisvllm.AttentionSelection(backendFlashInfer),
			"flashinfer", trtllmPrefillKernel, major, minor)
		if err != nil {
			return nil, err
		}
		out = append(out, plan.LoweredLayer{Layer: i, Primitive: plan.PrimAttentionPrefill, KernelImpl: k,
			Shape: plan.PrimitiveShape{Dtype: dtype}})
		counts[dtype]++
	}
	if len(out) > 0 {
		value := ""
		for _, d := range []plan.Dtype{plan.Dtype(model.DTypeBF16), plan.Dtype(model.DTypeFP16), plan.Dtype(model.DTypeFP8)} {
			if counts[d] > 0 {
				if value != "" {
					value += ", "
				}
				value += strconv.Itoa(counts[d]) + " layers on a " + string(d) + " cache"
			}
		}
		note("trtllm_prefill_kernel", value,
			"FlashInfer runs the trtllm-gen prefill kernel ("+trtllmPrefillKernel+") for these layers "+
				"(use_trtllm_attention, vllm/utils/flashinfer.py:934-1028@3b3ffc97), and the registry's trtllm-gen "+
				"prefill lane of each layer's cache dtype prices it; the other layers keep the pooled pair")
	}
	return out, nil
}
