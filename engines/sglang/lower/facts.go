// Original to blis-sglang.

package lower

import (
	"cmp"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	"github.com/inference-sim/inference-sim/engines/sglang/config"
)

// chipMemoryMiB is what nvidia-smi reports as memory.total for each chip the catalog names and the
// oracle's cases state (oracle/serverargs/cases.json "chips", each with its source). SGLang reads
// this figure, not the catalog's GiB, in get_device_memory_capacity (utils/common.py@297e54fd), so
// a chip with no entry is refused rather than converted by a guess.
var chipMemoryMiB = map[string]float64{
	"H100":        81559,
	"H200":        143771,
	"B200":        183359,
	"B300":        275040,
	"GB200-NVL72": 189471,
	"GB300":       284208,
	// A100 80GB (both catalog names, the SXM4 part) and L40S: nvidia-smi memory.total as
	// https://thundergolfer.com/blog/nvidia-gpu-memory-capacity tabulates it (the H100 and H200 source above).
	"A100-80":  81920,
	"A100-SXM": 81920,
	"L40S":     46068,
	// RTX PRO 6000 Blackwell Server Edition: nvidia-smi memory.total as substrate/catalog/hardware/rtx6000pro-server.yaml
	// _comment_memory cites it (97887 MiB, AISimulate's collection host).
	"RTX6000PRO-SERVER": 97887,
}

// preLoadHold is the device memory CUDA, the driver and SGLang's own start-up (its distributed and
// communicator setup) hold before the weights load: nvidia-smi's memory.total (chipMemoryMiB) less what
// SGLang reads free at `Load weight begin. avail mem=` (get_available_gpu_memory, utils/device.py:432,
// logged at model_executor/model_runner.py:1366@c4af57ff). It is SGLang's engine-path figure, so this module states it with its
// method (design section 9) and the catalog carries none.
type preLoadHold struct {
	GiB    float64
	Method string // measured, transferred or assumed
	Source string
}

// preLoadHolds are SGLang's holds by catalog chip. measured: the median over SGLang's own nightly job
// logs on the part (each run's avail mem against nvidia-smi's total in the same log; runs 33256748905 to
// 43035132369; the range is the spread over runs and parallel widths, the larger at TP 8).
var preLoadHolds = map[string]preLoadHold{
	"H100":  {1.15, "measured", "SGLang nightly logs, NVIDIA H100 80GB HBM3: median 1.147 GiB over 80 runs (1.137-2.597)"},
	"H200":  {2.44, "measured", "SGLang nightly logs, NVIDIA H200: median 2.441 GiB over 81 runs (2.401-2.561)"},
	"B200":  {2.84, "measured", "SGLang nightly logs, NVIDIA B200: median 2.842 GiB over 133 runs (1.502-3.912)"},
	"B300":  {3.01, "measured", "SGLang nightly logs, NVIDIA B300 SXM6 AC: median 3.014 GiB over 8 runs (2.964-3.014)"},
	"GB300": {3.14, "measured", "SGLang nightly logs, NVIDIA GB300: median 3.137 GiB over 44 runs (3.077-3.207)"},
	// No SGLang log runs these parts.
	"GB200-NVL72":       {3.14, "transferred", "GB300's measured hold, the same Grace-Blackwell four-GPU tray and host software; rule: identity"},
	"RTX6000PRO-SERVER": {1.16, "transferred", "the RTX 5090's measured hold (SGLang nightly logs: median 1.163 GiB over 9 runs), the same GB202 die and SM120; rule: identity"},
	"A100-80":           {1.155, "assumed", "the mean of SGLang's measured holds on the H100 (1.15) and the RTX 5090 (1.16), single-part figures that agree across SM90 and SM120"},
	"A100-SXM":          {1.155, "assumed", "as A100-80, the same part"},
	"L40S":              {1.155, "assumed", "the mean of SGLang's measured holds on the H100 (1.15) and the RTX 5090 (1.16), single-part figures that agree across SM90 and SM120"},
}

// PreModelLoadGiB is the memory SGLang reads free on one GPU of the chip before it loads the weights:
// nvidia-smi's total less SGLang's hold, with the hold's method and source. A chip with no hold is refused.
func PreModelLoadGiB(c *hardware.Chip) (gib float64, method, source string, err error) {
	name := strings.ToUpper(c.Name)
	mib, ok := chipMemoryMiB[name]
	h, held := preLoadHolds[name]
	if !ok || !held {
		return 0, "", "", &NotLowered{Name: "the memory SGLang reads free before the weights load on chip " + c.Name, Issue: issueLower}
	}
	return mib/1024 - h.GiB, h.Method, h.Source, nil
}

// ChipOf is the chip as SGLang's resolution reads it: the compute capability from the catalog chip
// and the nvidia-smi memory the oracle's cases state for it.
func ChipOf(c *hardware.Chip) (config.Chip, error) {
	major, minor, ok := capability(c.ComputeCapability)
	if !ok {
		return config.Chip{}, fmt.Errorf("chip %q states no ComputeCapability (%q), which SGLang's resolution reads", c.Name, c.ComputeCapability)
	}
	mib, ok := chipMemoryMiB[strings.ToUpper(c.Name)]
	if !ok {
		return config.Chip{}, &NotLowered{Name: "chip " + c.Name, Issue: issueLower}
	}
	return config.Chip{Capability: [2]int{major, minor}, MemoryMiB: mib}, nil
}

func capability(s string) (major, minor int, ok bool) {
	a, b, found := strings.Cut(s, ".")
	if !found {
		return 0, 0, false
	}
	major, err1 := strconv.Atoi(a)
	minor, err2 := strconv.Atoi(b)
	return major, minor, err1 == nil && err2 == nil && major > 0
}

// archFacts are the facts of a checkpoint's configuration that the catalog graph does not carry,
// by the architecture SGLang serves it with (the oracle records them for each model it resolves:
// model_facts in config/testdata/serverargs.json, compared in TestModelFactsMatchTheOracle).
type archFacts struct {
	modelType     string
	dsa           bool
	dsaIndexKpool *int
	asymmetricKV  bool
	// mixedWidths is an architecture whose checkpoints' per-node widths the lowering reads where the
	// graph states no quantization method or block of its own: DeepSeek-V3's and GLM-5's NVFP4 routed
	// experts beside BF16 layers (deepseek-r1-0528-fp4-v2, glm-5-nvfp4), whose config.json declares no
	// quantization. Without it a graph of mixed node widths is refused, since its method is not read.
	// A checkpoint that states its block (quant_block) needs no entry.
	mixedWidths bool
	// modelOptNotLowered is an architecture whose ModelOpt (NVFP4) checkpoint takes a path this lowering
	// does not model, so a graph stating quant_method modelopt is refused by that cause rather than lowered
	// as unquantized experts.
	modelOptNotLowered string
	// ctNVFP4NotLowered is an architecture whose compressed-tensors NVFP4 checkpoint takes a path this lowering
	// does not model, so a graph stating quant_method compressed-tensors over nvfp4 nodes is refused by that cause.
	ctNVFP4NotLowered string
	// multimodal is a model whose checkpoint carries a vision tower: textModelType is the language
	// model's own type, and the tower's depth and width are the vision_config's (the facts
	// adjust_mem_fraction_for_vlm reads).
	multimodal                 bool
	textModelType              string
	visionLayers, visionHidden int
	// towerFromGraph takes visionLayers and visionHidden from the graph's priced vision tower: the
	// depth of its stack and the width of its patch embedding. SGLang's KimiK25VisionConfig reads
	// num_hidden_layers and hidden_size (configs/kimi_k25.py:45-46, 67-68); the vendor config names the
	// same dimensions vt_num_hidden_layers and vt_hidden_size, which the deriver's MoonViT tower reads.
	towerFromGraph bool
	// textArch is the architecture of the language model a multimodal class builds, when it is one of
	// another entry (models/kimi_k25.py builds DeepseekV3ForCausalLM over text_config): its router, and so
	// whether SGLang's TRT-LLM MoE selects the experts inside the kernel, is that model's.
	textArch string
	// translatedTo is the architecture SGLang's config translation reads this one as
	// (configs/deepseek_v41.py:38-39: DeepseekV41ForCausalLM is served as DeepseekV4ForCausalLM).
	translatedTo string
	// scaleFmt is quantization_config.scale_fmt; fp4Experts is expert_dtype "fp4" (the routed experts
	// are stored as 4-bit floats under an fp8 checkpoint); scaleElements is the graph's weight_scale
	// elements when they are not the block's area (a 1x32 scale under a [32, 32] block_size field).
	scaleFmt      string
	fp4Experts    bool
	scaleElements int
	// textOnlyMultimodal is a checkpoint whose class is multimodal while its configuration has no vision tower.
	textOnlyMultimodal bool
	// nestedHidden is an architecture whose configuration class keeps hidden_size in its text_config
	// alone, so hf_config.hidden_size, which the resolution reads, is None (the oracle's model_facts for
	// every Qwen3.5 case; Qwen3_5MoeConfig states no top-level hidden_size).
	nestedHidden bool
	// attentionSinks is ModelConfig.has_attention_sinks (the checkpoint's learned sink logits).
	attentionSinks bool
	// compressedKV is an architecture SGLang runs on its compressed-KV attention path
	// (configs/model_config.py uses_compressed_kv_attention): attention_arch is MHA there, whatever
	// the graph's attention nodes are called.
	compressedKV bool
	// mlpHiddenAct is hf_config.mlp_hidden_act where SGLang's resolution reads it (_nemotron_h_overrides).
	mlpHiddenAct string
}

func ptr[T any](v T) *T { return &v }

var archTable = map[string]archFacts{
	// The dense decoder-only architectures: SGLang's resolution has no model override for them
	// (arg_groups/model_overrides/ names none), so the oracle's cases on them are the check.
	"LlamaForCausalLM":      {modelType: "llama"},
	"Qwen2ForCausalLM":      {modelType: "qwen2"},
	"Qwen3ForCausalLM":      {modelType: "qwen3"},
	"MistralForCausalLM":    {modelType: "mistral"},
	"GraniteForCausalLM":    {modelType: "granite"},
	"DeepseekV3ForCausalLM": {mixedWidths: true, modelType: "deepseek_v3", asymmetricKV: true},
	"GlmMoeDsaForCausalLM":  {mixedWidths: true, modelType: "glm_moe_dsa", dsa: true, dsaIndexKpool: ptr(1)},
	// DeepSeek-V4 and V4.1 (the oracle's model_facts for both are in config/testdata/serverargs.json):
	// fp8 checkpoints with ue8m0 scales whose routed experts are 4-bit floats. V4.1 is read as V4
	// after SGLang's config translation, with its own model_type and a [32, 32] block.
	"DeepseekV4ForCausalLM": {mixedWidths: true, modelType: "deepseek_v4", scaleFmt: "ue8m0", fp4Experts: true, compressedKV: true},
	"DeepseekV41ForCausalLM": {mixedWidths: true, modelType: "deepseek_v41", translatedTo: "DeepseekV4ForCausalLM",
		scaleElements: 32, scaleFmt: "ue8m0", fp4Experts: true, textOnlyMultimodal: true, compressedKV: true},
	// Kimi K2.5: a DeepSeek-V3 text model (MLA, routed experts) behind a MoonViT vision tower (the oracle's
	// model_facts, cases kimik25-*). The tower's depth and width are read from the graph's encoder
	// (towerFromGraph), which the deriver builds from the checkpoint's vision_config; the checkpoint's
	// quantization is read from the graph too (int4Group32), so its ModelOpt NVFP4 sibling is not taken for it.
	"KimiK25ForConditionalGeneration": {modelType: "kimi_k25", textModelType: "kimi_k2", asymmetricKV: true, multimodal: true,
		towerFromGraph: true, textArch: "DeepseekV3ForCausalLM"},
	// MiniMax-M2.5: a grouped-query attention decoder over routed experts, block-fp8 (the oracle's model_facts,
	// cases minimaxm25-*).
	// Its ModelOpt FP4 checkpoint runs the routed FlashInfer TRT-LLM experts on SM100
	// (model_overrides/minimax_m2.py:23-28@c4af57ff), which is not lowered here.
	"MiniMaxM2ForCausalLM": {mixedWidths: true, modelType: "minimax_m2",
		modelOptNotLowered: "a ModelOpt FP4 checkpoint of MiniMaxM2ForCausalLM (its routed TRT-LLM NVFP4 experts)"},
	// GPT-OSS: sliding-window and full attention with learned sinks over MXFP4 experts (the oracle's
	// model_facts, cases gptoss-*).
	"GptOssForCausalLM": {modelType: "gpt_oss", textModelType: "gpt_oss", attentionSinks: true},
	// Nemotron-H: a hybrid of Mamba2 and attention layers over latent routed experts.
	"NemotronHForCausalLM": {modelType: "nemotron_h", mlpHiddenAct: "relu2"},
	// Qwen3.5 (qwen35.go): a hybrid of Gated DeltaNet and attention layers with a vision tower.
	"Qwen3_5MoeForConditionalGeneration": {mixedWidths: true, modelType: "qwen3_5_moe", nestedHidden: true,
		multimodal: true, textModelType: "qwen3_5_moe_text", visionLayers: 24, visionHidden: 1152},
	// Dense Qwen3.5 (qwen3.8-27b): the same hybrid with a dense MLP; the oracle's model_facts (cases qwen35dense-*)
	// read the vision tower as 24 layers of width 1152.
	"Qwen3_5ForConditionalGeneration": {mixedWidths: true, modelType: "qwen3_5", nestedHidden: true,
		multimodal: true, textModelType: "qwen3_5_text", visionLayers: 24, visionHidden: 1152},
	// Mixtral and Qwen3 MoE: grouped-query attention over routed experts, bf16 checkpoints (the oracle's model_facts,
	// cases mixtral-* and qwen3moe-*). Mixtral has no model override (arg_groups/model_overrides/ names none); Qwen3
	// MoE takes the Qwen3 family's (model_overrides/qwen3_moe.py:32-43@c4af57ff).
	"MixtralForCausalLM":  {modelType: "mixtral"},
	"Qwen3MoeForCausalLM": {mixedWidths: true, modelType: "qwen3_moe"},
	// Laguna (models/laguna.py@c4af57ff): grouped-query attention, sliding-window on three layers of four, with a
	// softplus output gate per head, over 256 routed experts and one shared expert, bf16 (the oracle's model_facts,
	// cases laguna-s21-*). SGLang has no model override for it (arg_groups/model_overrides/ names none). Its
	// compressed-tensors NVFP4 checkpoints serve the routed experts with CompressedTensorsW4A4Nvfp4MoE on SM100 and
	// FP4 Marlin below it (layers/quantization/compressed_tensors/compressed_tensors.py:1100-1114@c4af57ff), and their
	// NVFP4 linear layers with CompressedTensorsW4A4Fp4 or W4A16Fp4 (:865-880), which no oracle case covers.
	"LagunaForCausalLM": {modelType: "laguna",
		// The refusal keeps the architecture-level wording the agreement ratchets hold for these cases
		// (internal/ratchetcheck admits no reworded cause); only the bf16 checkpoint lowers.
		ctNVFP4NotLowered: "architecture LagunaForCausalLM"},
}

// modelAttention gives ModelConfig.attention_arch and whether any node holds the engine's KV
// cache. Compressed KV uses MHA (python/sglang/srt/configs/model_config.py:1632-1645@c4af57ff).
func modelAttention(g *model.Graph) (arch string, holdsKV bool) {
	arch = "MHA"
	compressedKV := archTable[g.Global.Architecture].compressedKV
	g.EachNode(func(_ string, n model.Node) {
		holdsKV = holdsKV || n.ReadsEngineKV()
		if !compressedKV && n.Op == model.OpAttention && (n.AttentionKind == model.AttentionMLA || n.AttentionKind == model.AttentionSparseMLA) {
			arch = "MLA"
		}
	})
	return arch, holdsKV
}

// ModelFactsOf is the model as SGLang's resolution reads it, from the catalog graph. The graph
// states the architecture, the hidden width, the served weight format and its block scale; the
// rest is the architecture's own (archTable). An architecture, or a weight format, outside what the
// oracle covers is refused by name.
func ModelFactsOf(g *model.Graph) (config.ModelFacts, error) {
	arch := g.Global.Architecture
	t, ok := archTable[arch]
	if !ok {
		return config.ModelFacts{}, &NotLowered{Name: "architecture " + arch, Issue: issueLower}
	}
	if t.modelOptNotLowered != "" && g.Global.QuantMethod == "modelopt" {
		return config.ModelFacts{}, &NotLowered{Name: t.modelOptNotLowered, Issue: issueLower}
	}
	if t.ctNVFP4NotLowered != "" && g.Global.QuantMethod == "compressed-tensors" && storesNVFP4(g) {
		return config.ModelFacts{}, &NotLowered{Name: t.ctNVFP4NotLowered, Issue: issueLower}
	}
	hidden := g.Global.HiddenSize
	f := config.ModelFacts{
		Architecture: cmp.Or(t.translatedTo, arch), ModelType: t.modelType, TextModelType: cmp.Or(t.textModelType, t.modelType),
		IsDeepseekDSA: t.dsa, DSAIndexKpool: t.dsaIndexKpool,
		HasAsymmetricKV: t.asymmetricKV, HiddenSize: &hidden,
	}
	if t.nestedHidden {
		f.HiddenSize = nil
	}
	if t.textOnlyMultimodal {
		f.IsMultimodal = true
	}
	f.IsFP4Experts = t.fp4Experts
	f.IsKimiInt4 = int4Group32(g)
	f.HasAttentionSinks = t.attentionSinks
	// An MXFP4 checkpoint declares quantization_config.quant_method mxfp4; its routed experts store the
	// 4-bit format the graph states per node.
	mxfp4 := g.Global.QuantMethod == "mxfp4"
	if mxfp4 {
		m := "mxfp4"
		f.QuantMethod = &m
	}
	if t.mlpHiddenAct != "" {
		f.MlpHiddenAct = ptr(t.mlpHiddenAct)
	}
	// A ModelOpt checkpoint that stores both NVFP4 and FP8 nodes is MIXED_PRECISION (modeloptQuant): its method
	// is read from the graph, so its mixed node formats are not an unread method.
	modeloptMixed := g.Global.QuantMethod == "modelopt" && modeloptMixedFormats(g)
	if t.scaleFmt != "" {
		sf := t.scaleFmt
		f.QuantScaleFmt = &sf
	}
	if t.multimodal {
		f.IsMultimodal, f.MultimodalBreakableGraphSupported, f.HasVisionConfig = true, true, true
		layers, hidden := t.visionLayers, t.visionHidden
		if t.towerFromGraph {
			var ok bool
			if layers, hidden, ok = towerDims(g); !ok {
				return config.ModelFacts{}, &NotLowered{Name: "a " + arch + " graph that prices no single vision tower (the tower's depth and width are read from it)", Issue: issueLower}
			}
		}
		f.VisionNumHiddenLayers, f.VisionHiddenSize = ptr(layers), ptr(hidden)
	}
	f.AttentionArch, _ = modelAttention(g)
	// _deepseek_moe_quant_resolution reads the first expert tensor of a DeepseekV3ForCausalLM
	// checkpoint's safetensors header when the checkpoint declares no quantization. The lowering has
	// no header: this fact is read from the graph's weight dtype (an fp8 graph stands for a
	// float8_e4m3fn header). A graph whose dtype is bf16 for a checkpoint whose header is fp8 would
	// differ from SGLang here. The catalog graph is derived from the checkpoint's config.json, not
	// its safetensors header, so this holds only as far as the weight dtype follows the header;
	// TestBlackwellModelFactsMatchTheOracle holds the four catalog graphs of DeepSeek-R1 and GLM-5
	// to the oracle's reading of the header.
	f.HasFP8WeightsInCheckpoint = arch == "DeepseekV3ForCausalLM" && g.Global.WeightDType == model.DTypeFP8
	// A compressed-tensors int4 graph states its method (quant_method), so its bf16 attention nodes are the
	// method's ignore list, not an unread method; the int4 branch below decides whether its layout is one taken.
	ctInt4 := g.Global.WeightDType == model.DTypeINT4 && g.Global.QuantMethod == "compressed-tensors"
	// A block-FP8 checkpoint states its block (quantization_config.weight_block_size, the graph's
	// quant_block) and the fp8 method, or none: SGLang serves each other method through its own
	// config (mxfp8 is Fp8Config with use_mxfp8, layers/quantization/fp8.py:338-341@c4af57ff). Its
	// method is the one the graph reads, so its nodes of another width are the method's unquantized
	// modules (its BF16 head), not an unread method.
	block := g.Global.QuantBlock
	blockFP8 := g.Global.WeightDType == model.DTypeFP8 && len(block) == 2 &&
		(g.Global.QuantMethod == "" || g.Global.QuantMethod == "fp8")
	if g.Global.WeightDType == model.DTypeFP8 && !blockFP8 {
		// An fp8 graph that is not block FP8 is refused by its own reason rather than given a block,
		// and before the mixed-width check below, which would name none: another method (mxfp8,
		// whose Fp8Config needs compute capability 100, fp8.py:318-331@c4af57ff; compressed-tensors),
		// or no block at all (a per-tensor or per-channel checkpoint, or a graph derived before the
		// deriver recorded the block).
		if q := g.Global.QuantMethod; q != "" && q != "fp8" {
			return config.ModelFacts{}, &NotLowered{Name: "fp8 weights of quant method " + q, Issue: issueLower}
		}
		if len(block) != 2 {
			return config.ModelFacts{}, &NotLowered{Name: "fp8 weights whose graph states no quant_block (a per-tensor or per-channel checkpoint, or a graph derived before the deriver recorded quantization_config.weight_block_size: re-derive it)", Issue: issueLower}
		}
	}
	if !blockFP8 && !t.mixedWidths && !ctInt4 && !mxfp4 && !modeloptMixed {
		var mixed model.DType
		g.EachNode(func(_ string, n model.Node) {
			if n.WeightDType != "" && n.WeightDType != g.Global.WeightDType {
				mixed = n.WeightDType
			}
		})
		if mixed != "" {
			return config.ModelFacts{}, &NotLowered{Name: "a " + string(mixed) + " weight_dtype on nodes of a " + string(g.Global.WeightDType) + " graph (the checkpoint's quantization method is not read from the graph)", Issue: issueLower}
		}
	}
	switch g.Global.WeightDType {
	case model.DTypeINT4:
		// A compressed-tensors checkpoint whose integer groups are 4-bit, symmetric and 32 wide: the graph's
		// quant_method names the loader and its weight scale the group (int4Group32). Another int4 layout is
		// not one the oracle covers.
		if !f.IsKimiInt4 {
			return config.ModelFacts{}, &NotLowered{Name: "int4 weights other than compressed-tensors symmetric groups of 32", Issue: issueLower}
		}
		m := "compressed-tensors"
		f.QuantMethod = &m
	case model.DTypeBF16:
	case model.DTypeFP8:
		// The block is the quant_weight_block_size SGLang's ModelConfig reads from quantization_config
		// (the oracle's model_facts); a resident scale that is not its block's is a different method
		// (cmp.Or: DeepSeek-V4.1 holds one scale per 1 x 32 of a 32 x 32 block).
		if s := g.Global.WeightScale; s != nil && s.Elements != cmp.Or(t.scaleElements, block[0]*block[1]) {
			return config.ModelFacts{}, &NotLowered{Name: "fp8 weights of another block scale", Issue: issueLower}
		}
		m := "fp8"
		f.QuantMethod, f.QuantWeightBlockSize = &m, slices.Clone(block)
	default:
		return config.ModelFacts{}, &NotLowered{Name: "weight format " + string(g.Global.WeightDType), Issue: issueLower}
	}
	if m, algos, ok := modeloptQuant(g); ok {
		f.QuantMethod, f.MixedPrecisionMoEQuantAlgos = &m, algos
		// ModelConfig.quantization is the rewritten method, and quant_algo the block's own
		// (_nemotron_h_overrides reads both, model_overrides/nemotron_h.py:31-55). No server
		// argument is read here: a stated --quantization replaces it in the resolution.
		f.ModelQuantization = ptr(m)
		switch m {
		case "modelopt_mixed":
			f.QuantAlgo = ptr("MIXED_PRECISION")
		case "modelopt_fp4":
			f.QuantAlgo = ptr("NVFP4")
		case "modelopt_fp8":
			f.QuantAlgo = ptr("FP8")
		}
	} else if f.QuantMethod == nil && g.Global.QuantMethod != "" {
		// Any other declared method is hf_config.quantization_config.quant_method as the checkpoint
		// states it, which is what the resolution reads (run_serverargs.py model_facts).
		m := g.Global.QuantMethod
		f.QuantMethod = &m
	}
	switch {
	case f.ModelQuantization != nil:
	case f.QuantMethod != nil:
		// ModelConfig.quantization is the checkpoint's quant_method when nothing overrides it
		// (_verify_quantization, configs/model_config.py:2334-2425@c4af57ff). A stated --quantization is applied
		// by the resolution (config.ModelConfigQuantization), which reads this as the checkpoint's own.
		f.ModelQuantization = ptr(*f.QuantMethod)
	case g.Global.QuantMethod == "" && storesNVFP4Only(g):
		// A checkpoint whose config.json states no quantization but whose weights are NVFP4 carries a
		// hf_quant_config.json with quant_algo NVFP4, which _parse_quant_hf_config reads through
		// _parse_modelopt_quant_config (model_config.py:2060-2090, 2137-2138@c4af57ff) as modelopt_fp4.
		// hf.quantization_config stays absent, so quant_method and quant_algo remain None.
		f.ModelQuantization = ptr("modelopt_fp4")
	}
	return f, nil
}

// modeloptQuant is the quant_method SGLang's ModelConfig gives a ModelOpt checkpoint, and the expert
// layers' algorithms it reads from a MIXED_PRECISION one. _parse_quant_hf_config rewrites a ModelOpt
// block's method from its quant_algo (_parse_modelopt_quant_config, configs/model_config.py:2107-2140@
// c4af57ff): an FP4 algorithm is modelopt_fp4, FP8 is modelopt_fp8, and MIXED_PRECISION with an NVFP4
// layer is modelopt_mixed; _mixed_precision_moe_quant_algos (arg_groups/model_overrides/qwen3_moe.py:
// 20-29) collects the algorithms of the *.experts layers. The graph states the block's method
// (quant_method) and each node's stored format, which is what the algorithm quantizes the weights to:
// nvfp4 for NVFP4, fp8 for FP8. A checkpoint that states no quantization_config in its config.json
// (its ModelOpt block is in hf_quant_config.json, which SGLang reads only when config.json has none)
// carries no quant_method in its graph and is left as it is. Limit: the stored format does not tell
// NVFP4 from W4A16_NVFP4, whose weights are also nvfp4; a W4A16 expert layer would be read as NVFP4.
func modeloptQuant(g *model.Graph) (method string, expertAlgos []string, ok bool) {
	var formats, expert = map[model.DType]bool{}, map[model.DType]bool{}
	g.EachNode(func(_ string, n model.Node) {
		if n.WeightDType == "" {
			return
		}
		formats[n.WeightDType] = true
		if n.Op == model.OpGroupedGEMM && n.Role == "experts" {
			expert[n.WeightDType] = true
		}
	})
	switch g.Global.QuantMethod {
	case "modelopt":
		switch {
		case formats[model.DTypeNVFP4] && formats[model.DTypeFP8]:
			// A ModelOpt block whose quant_algo is MIXED_PRECISION states quant_method modelopt and a
			// quantized_layers map (Nemotron-3-Super NVFP4); its nodes store both formats, which a
			// single-algorithm block never does (an NVFP4 block leaves its excluded modules bf16).
			return "modelopt_mixed", expertAlgosOf(expert), true
		case formats[model.DTypeNVFP4]:
			return "modelopt_fp4", nil, true
		case formats[model.DTypeFP8]:
			return "modelopt_fp8", nil, true
		}
		// A block that states no algorithm SGLang knows keeps its method (the parse returns None).
		return "modelopt", nil, true
	case "modelopt_mixed":
		if formats[model.DTypeNVFP4] {
			return "modelopt_mixed", expertAlgosOf(expert), true
		}
	}
	return "", nil, false
}

// expertAlgosOf is _mixed_precision_moe_quant_algos read from the stored formats of the routed
// expert layers: nvfp4 for NVFP4, fp8 for FP8, sorted.
func expertAlgosOf(expert map[model.DType]bool) []string {
	algo := map[model.DType]string{model.DTypeNVFP4: "NVFP4", model.DTypeFP8: "FP8"}
	var out []string
	for d := range expert {
		if a, quantized := algo[d]; quantized {
			out = append(out, a)
		}
	}
	slices.Sort(out)
	return out
}

// modeloptMixedFormats reports whether the graph stores both NVFP4 and FP8 nodes.
func modeloptMixedFormats(g *model.Graph) bool {
	var fp4, fp8 bool
	g.EachNode(func(_ string, n model.Node) {
		fp4 = fp4 || n.WeightDType == model.DTypeNVFP4
		fp8 = fp8 || n.WeightDType == model.DTypeFP8
	})
	return fp4 && fp8
}

// int4Group32 is is_kimi_k2_k25_thinking_int4 of _deepseek_moe_quant_resolution (overrides.py:959-965): a
// compressed-tensors checkpoint whose group_0 weights are 4-bit integers in groups of 32 with the group
// strategy. It is a fact of the checkpoint's quantization_config, which the graph carries: quant_method,
// weight_dtype int4 (num_bits 4, type int) and the resident weight scale, which the deriver states only for
// integer groups of the group strategy (int_group_scale), one per group_size weights. No architecture is
// named: a ModelOpt NVFP4 checkpoint of the same class (kimi-k2.5-nvfp4) states another method and width.
// The kernels that take these groups (CompressedTensorsMxInt4MoE, _is_mxint4a16, compressed_tensors.py:757-768;
// the Triton WNA16 kernel, _is_wna16_triton_moe_supported, :747-755) also require symmetric, static groups,
// which the graph does not state: an asymmetric group-32 int4 checkpoint would be read as these.
func int4Group32(g *model.Graph) bool {
	s := g.Global.WeightScale
	return g.Global.WeightDType == model.DTypeINT4 && g.Global.QuantMethod == "compressed-tensors" && s != nil && s.Elements == 32
}

// towerDims is the depth and width of the graph's one priced vision tower: the layers its stack repeats and
// the width its patch embedding projects to. ok is false for a graph that prices no tower, or more than one.
func towerDims(g *model.Graph) (layers, hidden int, ok bool) {
	if g.Encoder == nil || len(g.Encoder.Towers) != 1 {
		return 0, 0, false
	}
	t := g.Encoder.Towers[0]
	layers = t.Stack.Layers()
	for _, n := range t.Embedding {
		if n.Op == model.EncoderGEMM && n.Role == "patch_embed" {
			hidden = n.N
		}
	}
	return layers, hidden, layers > 0 && hidden > 0
}

// textArchitecture is the architecture whose language model the graph's class builds: textArch where the
// table names one, the graph's own otherwise.
func textArchitecture(g *model.Graph) string {
	return cmp.Or(archTable[g.Global.Architecture].textArch, g.Global.Architecture)
}

// modeloptServesItsOwn reports whether SGLang serves a ModelOpt checkpoint in its own stored formats
// under the stated quantization q: the checkpoint's parsed method is a specific ModelOpt one and q is a
// method that is that one or compatible with it (compatible_quantization_methods, configs/model_config.py:
// 2320-2333), so the resolution neither requantizes nor refuses.
func modeloptServesItsOwn(g *model.Graph, q string) bool {
	m, _, ok := modeloptQuant(g)
	if !ok {
		return false
	}
	switch m {
	case "modelopt_fp8", "modelopt_fp4", "modelopt_mixed":
	default:
		return false
	}
	switch q {
	case m, "modelopt", "modelopt_fp8", "modelopt_fp4", "modelopt_mixed":
		return true
	}
	return false
}

// storesNVFP4Only reports whether some node of g stores NVFP4 weights and none stores FP8: a single-algorithm
// NVFP4 ModelOpt checkpoint. A graph that also stores FP8 may be MIXED_PRECISION or another method, which only
// the checkpoint's quant_algo tells.
func storesNVFP4Only(g *model.Graph) bool {
	var nvfp4, fp8 bool
	g.EachNode(func(_ string, n model.Node) {
		switch n.WeightDType {
		case model.DTypeNVFP4:
			nvfp4 = true
		case model.DTypeFP8:
			fp8 = true
		}
	})
	return nvfp4 && !fp8
}
