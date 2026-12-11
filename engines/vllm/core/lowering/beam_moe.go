// Original to blis-vllm.

package lowering

import (
	"fmt"
	"strings"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// beamCheckpoint names a Beam checkpoint by its routed experts, as the MoE-backend oracle names it
// (oracle/beammoe/beammoe.json): "beam" for BF16 experts, "beam-fp8" for compressed-tensors FP8 with
// one scale per output channel and dynamic per-token activations, "beam-nvfp4" for ModelOpt NVFP4.
// It is "" for a model that is not Beam or experts of another format.
func beamCheckpoint(g *model.Graph) string {
	if !isBeam(g) {
		return ""
	}
	switch routedExpertFormat(g) {
	case "bf16":
		return "beam"
	case fp8Channel:
		return "beam-fp8"
	case string(model.DTypeNVFP4):
		return "beam-nvfp4"
	}
	return ""
}

// beamLayoutClass names a pool's MoE layout as the oracle's cases do: "TP" without expert
// parallelism, "TEP" with it over the tensor group alone, "DEP" with it across data-parallel ranks.
// TP > 1 beside DP > 1 with expert parallelism makes the MoE input sequence-parallel, which Beam
// refuses (refuseBeamStartup) unless the all2all backend is outside the sequence-parallel set; the
// oracle did not run that layout, so it has no class.
func beamLayoutClass(pl deployment.Parallelism) string {
	switch {
	case !pl.EnableExpertParallel:
		return "TP"
	case pl.DP <= 1:
		return "TEP"
	case pl.TP <= 1:
		return "DEP"
	}
	return ""
}

// beamMoEAnswer is what vLLM does with one Beam checkpoint, one --moe-backend and one layout class
// on SM100: the experts class it builds and whether it is monolithic (takes the router logits and
// selects the experts itself), or the message it raises (refused), and where.
type beamMoEAnswer struct {
	experts    string
	monolithic bool
	refused    string
	at         string
}

// beamMoEOnSM100 is the decided table of the Beam MoE-backend oracle (oracle/beammoe, beammoe.json:
// vLLM's own BeamSparseMoeBlock built under its CudaPlatform at 10.0, at the layouts the model's
// recipes publish on GB200 trays: BF16 at TP8 and TEP8, FP8 at TP8, TEP8 and DEP8, NVFP4 at TP4, TEP4
// and DEP4; TestBeamMoETableIsTheOracles holds the two equal). The key is checkpoint, the normalized
// --moe-backend ("auto" for none) and the layout class. A message vLLM ends with the layer's
// FusedMoEParallelConfig is kept up to it. COVERAGE LIMIT: each class is applied at every width;
// the oracle ran the widths above only.
var beamMoEOnSM100 = map[[3]string]beamMoEAnswer{
	{"beam", "auto", "TP"}:                             {experts: "TrtLlmBf16ExpertsMonolithic", monolithic: true},
	{"beam", "auto", "TEP"}:                            {experts: "TrtLlmBf16ExpertsMonolithic", monolithic: true},
	{"beam", "triton", "TP"}:                           {experts: "TritonExperts", monolithic: false},
	{"beam", "triton", "TEP"}:                          {experts: "TritonExperts", monolithic: false},
	{"beam", "flashinfer_trtllm", "TP"}:                {experts: "TrtLlmBf16ExpertsMonolithic", monolithic: true},
	{"beam", "flashinfer_trtllm", "TEP"}:               {experts: "TrtLlmBf16ExpertsMonolithic", monolithic: true},
	{"beam", "flashinfer_cutlass", "TP"}:               {experts: "FlashInferExperts", monolithic: false},
	{"beam", "flashinfer_cutlass", "TEP"}:              {experts: "FlashInferExperts", monolithic: false},
	{"beam", "cutlass", "TP"}:                          {refused: "moe_backend='cutlass' is not supported for unquantized MoE. Expected one of ['triton', 'batched_triton', 'flashinfer_trtllm', 'flashinfer_cutlass', 'flashinfer_cutedsl', 'aiter'].", at: "vllm/model_executor/layers/fused_moe/oracle/unquantized.py:213"},
	{"beam", "cutlass", "TEP"}:                         {refused: "moe_backend='cutlass' is not supported for unquantized MoE. Expected one of ['triton', 'batched_triton', 'flashinfer_trtllm', 'flashinfer_cutlass', 'flashinfer_cutedsl', 'aiter'].", at: "vllm/model_executor/layers/fused_moe/oracle/unquantized.py:213"},
	{"beam", "deep_gemm", "TP"}:                        {refused: "moe_backend='deep_gemm' is not supported for unquantized MoE. Expected one of ['triton', 'batched_triton', 'flashinfer_trtllm', 'flashinfer_cutlass', 'flashinfer_cutedsl', 'aiter'].", at: "vllm/model_executor/layers/fused_moe/oracle/unquantized.py:213"},
	{"beam", "deep_gemm", "TEP"}:                       {refused: "moe_backend='deep_gemm' is not supported for unquantized MoE. Expected one of ['triton', 'batched_triton', 'flashinfer_trtllm', 'flashinfer_cutlass', 'flashinfer_cutedsl', 'aiter'].", at: "vllm/model_executor/layers/fused_moe/oracle/unquantized.py:213"},
	{"beam", "marlin", "TP"}:                           {experts: "TrtLlmBf16ExpertsMonolithic", monolithic: true},
	{"beam", "marlin", "TEP"}:                          {experts: "TrtLlmBf16ExpertsMonolithic", monolithic: true},
	{"beam", "flashinfer_cutedsl", "TP"}:               {refused: "Unquantized MoE backend 'FlashInfer CuTeDSL' does not support the deployment configuration since kernel does not support current device cuda.", at: "vllm/model_executor/layers/fused_moe/oracle/base.py:338"},
	{"beam", "flashinfer_cutedsl", "TEP"}:              {refused: "Unquantized MoE backend 'FlashInfer CuTeDSL' does not support the deployment configuration since kernel does not support current device cuda.", at: "vllm/model_executor/layers/fused_moe/oracle/base.py:338"},
	{"beam", "flashinfer_moe_ep_cutedsl", "TP"}:        {refused: "moe_backend='flashinfer_moe_ep_cutedsl' is not supported for unquantized MoE. Expected one of ['triton', 'batched_triton', 'flashinfer_trtllm', 'flashinfer_cutlass', 'flashinfer_cutedsl', 'aiter'].", at: "vllm/model_executor/layers/fused_moe/oracle/unquantized.py:213"},
	{"beam", "flashinfer_moe_ep_cutedsl", "TEP"}:       {refused: "moe_backend='flashinfer_moe_ep_cutedsl' is not supported for unquantized MoE. Expected one of ['triton', 'batched_triton', 'flashinfer_trtllm', 'flashinfer_cutlass', 'flashinfer_cutedsl', 'aiter'].", at: "vllm/model_executor/layers/fused_moe/oracle/unquantized.py:213"},
	{"beam-fp8", "auto", "TP"}:                         {experts: "TritonOrCutlassExperts", monolithic: false},
	{"beam-fp8", "auto", "TEP"}:                        {experts: "TritonOrCutlassExperts", monolithic: false},
	{"beam-fp8", "auto", "DEP"}:                        {experts: "TritonOrCutlassExperts", monolithic: false},
	{"beam-fp8", "triton", "TP"}:                       {experts: "TritonExperts", monolithic: false},
	{"beam-fp8", "triton", "TEP"}:                      {experts: "TritonExperts", monolithic: false},
	{"beam-fp8", "triton", "DEP"}:                      {experts: "TritonExperts", monolithic: false},
	{"beam-fp8", "flashinfer_trtllm", "TP"}:            {refused: "Fp8 MoE backend 'FLASHINFER_TRTLLM' does not support the deployment configuration since kernel does not support quantization scheme QuantKey(f8e4m3fn,scale(f32,static,per_channel),symmetric)xQuantKey(f8e4m3fn,scale(f32,dynamic,per_token),symmetric).", at: "vllm/model_executor/layers/fused_moe/oracle/base.py:338"},
	{"beam-fp8", "flashinfer_trtllm", "TEP"}:           {refused: "Fp8 MoE backend 'FLASHINFER_TRTLLM' does not support the deployment configuration since kernel does not support quantization scheme QuantKey(f8e4m3fn,scale(f32,static,per_channel),symmetric)xQuantKey(f8e4m3fn,scale(f32,dynamic,per_token),symmetric).", at: "vllm/model_executor/layers/fused_moe/oracle/base.py:338"},
	{"beam-fp8", "flashinfer_trtllm", "DEP"}:           {refused: "Fp8 MoE backend 'FLASHINFER_TRTLLM' does not support the deployment configuration since kernel does not support quantization scheme QuantKey(f8e4m3fn,scale(f32,static,per_channel),symmetric)xQuantKey(f8e4m3fn,scale(f32,dynamic,per_token),symmetric).", at: "vllm/model_executor/layers/fused_moe/oracle/base.py:338"},
	{"beam-fp8", "flashinfer_cutlass", "TP"}:           {refused: "Fp8 MoE backend 'FLASHINFER_CUTLASS' does not support the deployment configuration since kernel does not support quantization scheme QuantKey(f8e4m3fn,scale(f32,static,per_channel),symmetric)xQuantKey(f8e4m3fn,scale(f32,dynamic,per_token),symmetric).", at: "vllm/model_executor/layers/fused_moe/oracle/base.py:338"},
	{"beam-fp8", "flashinfer_cutlass", "TEP"}:          {refused: "Fp8 MoE backend 'FLASHINFER_CUTLASS' does not support the deployment configuration since kernel does not support quantization scheme QuantKey(f8e4m3fn,scale(f32,static,per_channel),symmetric)xQuantKey(f8e4m3fn,scale(f32,dynamic,per_token),symmetric).", at: "vllm/model_executor/layers/fused_moe/oracle/base.py:338"},
	{"beam-fp8", "flashinfer_cutlass", "DEP"}:          {refused: "Fp8 MoE backend 'FLASHINFER_CUTLASS' does not support the deployment configuration since kernel does not support quantization scheme QuantKey(f8e4m3fn,scale(f32,static,per_channel),symmetric)xQuantKey(f8e4m3fn,scale(f32,dynamic,per_token),symmetric).", at: "vllm/model_executor/layers/fused_moe/oracle/base.py:338"},
	{"beam-fp8", "cutlass", "TP"}:                      {experts: "TritonOrCutlassExperts", monolithic: false},
	{"beam-fp8", "cutlass", "TEP"}:                     {experts: "TritonOrCutlassExperts", monolithic: false},
	{"beam-fp8", "cutlass", "DEP"}:                     {experts: "TritonOrCutlassExperts", monolithic: false},
	{"beam-fp8", "deep_gemm", "TP"}:                    {refused: "Fp8 MoE backend 'DEEPGEMM' does not support the deployment configuration since kernel does not support quantization scheme QuantKey(f8e4m3fn,scale(f32,static,per_channel),symmetric)xQuantKey(f8e4m3fn,scale(f32,dynamic,per_token),symmetric).", at: "vllm/model_executor/layers/fused_moe/oracle/base.py:338"},
	{"beam-fp8", "deep_gemm", "TEP"}:                   {refused: "Fp8 MoE backend 'DEEPGEMM' does not support the deployment configuration since kernel does not support quantization scheme QuantKey(f8e4m3fn,scale(f32,static,per_channel),symmetric)xQuantKey(f8e4m3fn,scale(f32,dynamic,per_token),symmetric).", at: "vllm/model_executor/layers/fused_moe/oracle/base.py:338"},
	{"beam-fp8", "deep_gemm", "DEP"}:                   {refused: "Fp8 MoE backend 'DEEPGEMM' does not support the deployment configuration since kernel does not support quantization scheme QuantKey(f8e4m3fn,scale(f32,static,per_channel),symmetric)xQuantKey(f8e4m3fn,scale(f32,dynamic,per_token),symmetric).", at: "vllm/model_executor/layers/fused_moe/oracle/base.py:338"},
	{"beam-fp8", "marlin", "TP"}:                       {experts: "MarlinExperts", monolithic: false},
	{"beam-fp8", "marlin", "TEP"}:                      {experts: "MarlinExperts", monolithic: false},
	{"beam-fp8", "marlin", "DEP"}:                      {experts: "MarlinExperts", monolithic: false},
	{"beam-fp8", "flashinfer_cutedsl", "TP"}:           {refused: "moe_backend='flashinfer_cutedsl' is not supported for FP8 MoE. Expected one of ['triton', 'deep_gemm', 'cutlass', 'flashinfer_trtllm', 'flashinfer_cutlass', 'flashinfer_moe_ep_cutedsl', 'marlin', 'humming', 'aiter', 'hpc'].", at: "vllm/model_executor/layers/fused_moe/oracle/fp8.py:311"},
	{"beam-fp8", "flashinfer_cutedsl", "TEP"}:          {refused: "moe_backend='flashinfer_cutedsl' is not supported for FP8 MoE. Expected one of ['triton', 'deep_gemm', 'cutlass', 'flashinfer_trtllm', 'flashinfer_cutlass', 'flashinfer_moe_ep_cutedsl', 'marlin', 'humming', 'aiter', 'hpc'].", at: "vllm/model_executor/layers/fused_moe/oracle/fp8.py:311"},
	{"beam-fp8", "flashinfer_cutedsl", "DEP"}:          {refused: "moe_backend='flashinfer_cutedsl' is not supported for FP8 MoE. Expected one of ['triton', 'deep_gemm', 'cutlass', 'flashinfer_trtllm', 'flashinfer_cutlass', 'flashinfer_moe_ep_cutedsl', 'marlin', 'humming', 'aiter', 'hpc'].", at: "vllm/model_executor/layers/fused_moe/oracle/fp8.py:311"},
	{"beam-fp8", "flashinfer_moe_ep_cutedsl", "TP"}:    {refused: "Fp8 MoE backend 'FLASHINFER_MOE_EP_CUTEDSL' does not support the deployment configuration since kernel does not support quantization scheme QuantKey(f8e4m3fn,scale(f32,static,per_channel),symmetric)xQuantKey(f8e4m3fn,scale(f32,dynamic,per_token),symmetric).", at: "vllm/model_executor/layers/fused_moe/oracle/base.py:338"},
	{"beam-fp8", "flashinfer_moe_ep_cutedsl", "TEP"}:   {refused: "Fp8 MoE backend 'FLASHINFER_MOE_EP_CUTEDSL' does not support the deployment configuration since kernel does not support quantization scheme QuantKey(f8e4m3fn,scale(f32,static,per_channel),symmetric)xQuantKey(f8e4m3fn,scale(f32,dynamic,per_token),symmetric).", at: "vllm/model_executor/layers/fused_moe/oracle/base.py:338"},
	{"beam-fp8", "flashinfer_moe_ep_cutedsl", "DEP"}:   {refused: "Fp8 MoE backend 'FLASHINFER_MOE_EP_CUTEDSL' does not support the deployment configuration since kernel does not support quantization scheme QuantKey(f8e4m3fn,scale(f32,static,per_channel),symmetric)xQuantKey(f8e4m3fn,scale(f32,dynamic,per_token),symmetric).", at: "vllm/model_executor/layers/fused_moe/oracle/base.py:338"},
	{"beam-nvfp4", "auto", "TP"}:                       {experts: "TrtLlmNvFp4ExpertsMonolithic", monolithic: true},
	{"beam-nvfp4", "auto", "TEP"}:                      {experts: "TrtLlmNvFp4ExpertsMonolithic", monolithic: true},
	{"beam-nvfp4", "auto", "DEP"}:                      {experts: "TrtLlmNvFp4ExpertsModular", monolithic: false},
	{"beam-nvfp4", "triton", "TP"}:                     {refused: "moe_backend='triton' is not supported for NvFP4 MoE. Expected one of ['b12x', 'cutlass', 'flashinfer_trtllm', 'flashinfer_cutlass', 'flashinfer_cutedsl', 'flashinfer_moe_ep_cutedsl', 'flashinfer_b12x', 'marlin', 'humming', 'emulation'].", at: "vllm/model_executor/layers/fused_moe/oracle/nvfp4.py:194"},
	{"beam-nvfp4", "triton", "TEP"}:                    {refused: "moe_backend='triton' is not supported for NvFP4 MoE. Expected one of ['b12x', 'cutlass', 'flashinfer_trtllm', 'flashinfer_cutlass', 'flashinfer_cutedsl', 'flashinfer_moe_ep_cutedsl', 'flashinfer_b12x', 'marlin', 'humming', 'emulation'].", at: "vllm/model_executor/layers/fused_moe/oracle/nvfp4.py:194"},
	{"beam-nvfp4", "triton", "DEP"}:                    {refused: "moe_backend='triton' is not supported for NvFP4 MoE. Expected one of ['b12x', 'cutlass', 'flashinfer_trtllm', 'flashinfer_cutlass', 'flashinfer_cutedsl', 'flashinfer_moe_ep_cutedsl', 'flashinfer_b12x', 'marlin', 'humming', 'emulation'].", at: "vllm/model_executor/layers/fused_moe/oracle/nvfp4.py:194"},
	{"beam-nvfp4", "flashinfer_trtllm", "TP"}:          {experts: "TrtLlmNvFp4ExpertsMonolithic", monolithic: true},
	{"beam-nvfp4", "flashinfer_trtllm", "TEP"}:         {experts: "TrtLlmNvFp4ExpertsMonolithic", monolithic: true},
	{"beam-nvfp4", "flashinfer_trtllm", "DEP"}:         {experts: "TrtLlmNvFp4ExpertsModular", monolithic: false},
	{"beam-nvfp4", "flashinfer_cutlass", "TP"}:         {experts: "FlashInferExperts", monolithic: false},
	{"beam-nvfp4", "flashinfer_cutlass", "TEP"}:        {experts: "FlashInferExperts", monolithic: false},
	{"beam-nvfp4", "flashinfer_cutlass", "DEP"}:        {experts: "FlashInferExperts", monolithic: false},
	{"beam-nvfp4", "cutlass", "TP"}:                    {experts: "CutlassExpertsFp4", monolithic: false},
	{"beam-nvfp4", "cutlass", "TEP"}:                   {experts: "CutlassExpertsFp4", monolithic: false},
	{"beam-nvfp4", "cutlass", "DEP"}:                   {experts: "CutlassExpertsFp4", monolithic: false},
	{"beam-nvfp4", "deep_gemm", "TP"}:                  {refused: "moe_backend='deep_gemm' is not supported for NvFP4 MoE. Expected one of ['b12x', 'cutlass', 'flashinfer_trtllm', 'flashinfer_cutlass', 'flashinfer_cutedsl', 'flashinfer_moe_ep_cutedsl', 'flashinfer_b12x', 'marlin', 'humming', 'emulation'].", at: "vllm/model_executor/layers/fused_moe/oracle/nvfp4.py:194"},
	{"beam-nvfp4", "deep_gemm", "TEP"}:                 {refused: "moe_backend='deep_gemm' is not supported for NvFP4 MoE. Expected one of ['b12x', 'cutlass', 'flashinfer_trtllm', 'flashinfer_cutlass', 'flashinfer_cutedsl', 'flashinfer_moe_ep_cutedsl', 'flashinfer_b12x', 'marlin', 'humming', 'emulation'].", at: "vllm/model_executor/layers/fused_moe/oracle/nvfp4.py:194"},
	{"beam-nvfp4", "deep_gemm", "DEP"}:                 {refused: "moe_backend='deep_gemm' is not supported for NvFP4 MoE. Expected one of ['b12x', 'cutlass', 'flashinfer_trtllm', 'flashinfer_cutlass', 'flashinfer_cutedsl', 'flashinfer_moe_ep_cutedsl', 'flashinfer_b12x', 'marlin', 'humming', 'emulation'].", at: "vllm/model_executor/layers/fused_moe/oracle/nvfp4.py:194"},
	{"beam-nvfp4", "marlin", "TP"}:                     {experts: "MarlinExperts", monolithic: false},
	{"beam-nvfp4", "marlin", "TEP"}:                    {experts: "MarlinExperts", monolithic: false},
	{"beam-nvfp4", "marlin", "DEP"}:                    {experts: "MarlinExperts", monolithic: false},
	{"beam-nvfp4", "flashinfer_cutedsl", "TP"}:         {refused: "NvFp4 MoE backend 'FLASHINFER_CUTEDSL' does not support the deployment configuration since kernel does not support current device cuda.", at: "vllm/model_executor/layers/fused_moe/oracle/base.py:338"},
	{"beam-nvfp4", "flashinfer_cutedsl", "TEP"}:        {refused: "NvFp4 MoE backend 'FLASHINFER_CUTEDSL' does not support the deployment configuration since kernel does not support current device cuda.", at: "vllm/model_executor/layers/fused_moe/oracle/base.py:338"},
	{"beam-nvfp4", "flashinfer_cutedsl", "DEP"}:        {refused: "NvFp4 MoE backend 'FLASHINFER_CUTEDSL' does not support the deployment configuration since kernel does not support current device cuda.", at: "vllm/model_executor/layers/fused_moe/oracle/base.py:338"},
	{"beam-nvfp4", "flashinfer_moe_ep_cutedsl", "TP"}:  {refused: "NvFp4 MoE backend 'FLASHINFER_MOE_EP_CUTEDSL' does not support the deployment configuration since kernel does not support parallel config", at: "vllm/model_executor/layers/fused_moe/oracle/base.py:338"},
	{"beam-nvfp4", "flashinfer_moe_ep_cutedsl", "TEP"}: {experts: "FlashInferMoeEpExperts", monolithic: false},
	{"beam-nvfp4", "flashinfer_moe_ep_cutedsl", "DEP"}: {experts: "FlashInferMoeEpExperts", monolithic: false},
}

// beamMoE resolves Beam's routed MoE as vLLM 3b3ffc97 does on SM100 (beamMoEOnSM100): a monolithic
// experts class selects the experts inside its own launch (fused), a modular one is handed the
// router's top-k, a launch of its own (MoERunner._apply_quant_method,
// fused_moe/runner/moe_runner.py:647-692@3b3ffc97), and a refusal is vLLM's own message. ok is false
// for a model that is not Beam, a part outside the SM100 family, or a case the oracle did not run,
// which the generic routingMode resolves.
func beamMoE(g *model.Graph, family int, pl deployment.Parallelism, eng vllmsettings.Settings) (r plan.MoERouting, ok bool, err error) {
	a, ckpt, backend, found := beamMoEAnswerFor(g, family, pl, eng)
	switch {
	case !found:
		return "", false, nil
	case a.refused != "":
		return "", true, fmt.Errorf("vLLM 3b3ffc97 refuses %s with moe_backend %q at tp %d, dp %d, expert parallelism %t "+
			"on SM100: %s (%s@3b3ffc97; engines/vllm/oracle/beammoe/beammoe.json)",
			ckpt, backend, pl.TP, pl.DP, pl.EnableExpertParallel, a.refused, a.at)
	case a.monolithic:
		return plan.RoutingFused, true, nil
	}
	return plan.RoutingSeparate, true, nil
}

// beamExpertsClass is the routed experts class vLLM 3b3ffc97 builds for a Beam pool on SM100, as
// the MoE-backend oracle records it (beamMoEOnSM100), or "" for a model that is not Beam, a part
// outside the SM100 family, a case the oracle did not run, or one vLLM refuses.
func beamExpertsClass(g *model.Graph, family int, pl deployment.Parallelism, eng vllmsettings.Settings) string {
	if a, _, _, found := beamMoEAnswerFor(g, family, pl, eng); found && a.refused == "" {
		return a.experts
	}
	return ""
}

// beamMoEAnswerFor looks a Beam pool up in beamMoEOnSM100: the answer, the checkpoint and the
// normalized --moe-backend it was looked up by, and whether the oracle ran the case.
func beamMoEAnswerFor(g *model.Graph, family int, pl deployment.Parallelism, eng vllmsettings.Settings) (a beamMoEAnswer, ckpt, backend string, found bool) {
	ckpt = beamCheckpoint(g)
	if ckpt == "" || family != 10 {
		return beamMoEAnswer{}, ckpt, "", false
	}
	backend = strings.ReplaceAll(strings.ToLower(eng.MoEBackend), "-", "_")
	if backend == "" {
		backend = "auto"
	}
	a, found = beamMoEOnSM100[[3]string{ckpt, backend, beamLayoutClass(pl)}]
	return a, ckpt, backend, found
}
