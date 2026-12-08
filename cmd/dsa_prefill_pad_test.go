package cmd

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// prefillStepClassMS runs one request of tokens prompt tokens through the GLM-5 h200 tp8 SGLang scenario
// (model swapped for model, chip for chip) and returns the milliseconds the prefill step spent in each kernel class.
func prefillStepClassMS(t *testing.T, model, chip string, tokens int) (total float64, byClass map[string]float64) {
	return prefillStepClassMSTP(t, model, chip, 8, tokens)
}

// prefillStepClassMSTP is prefillStepClassMS at tensor parallelism tp (a GB300 node holds 4 GPUs).
func prefillStepClassMSTP(t *testing.T, model, chip string, tp, tokens int) (total float64, byClass map[string]float64) {
	return prefillStepClassFile(t, filepath.Join("..", "testdata", "bytegate", "scenarios", "sglang-glm5-h200-tp8.yaml"), "", model, chip, tp, tokens)
}

// prefillStepClassFile is prefillStepClassMSTP for a scenario file, with the engine block's kv_cache_dtype line
// replaced by kvLine where kvLine is not empty.
func prefillStepClassFile(t *testing.T, file, kvLine, model, chip string, tp, tokens int) (total float64, byClass map[string]float64) {
	t.Helper()
	src, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	text := strings.ReplaceAll(strings.ReplaceAll(string(src), "model: glm-5\n", "model: "+model+"\n"), "hardware: h200", "hardware: "+chip)
	if kvLine != "" {
		text = strings.ReplaceAll(text, "      kv_cache_dtype: fp8\n", kvLine)
	}
	if tp != 8 {
		text = strings.ReplaceAll(strings.ReplaceAll(text, "tp: 8", "tp: "+strconv.Itoa(tp)), "gpus_per_node: 8", "gpus_per_node: "+strconv.Itoa(tp))
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "probe.yaml"), []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	args := append([]string{"run", "--scenarios", dir, "--scenario", "probe.yaml", "--num-instances", "1", "--seed", "1", "--concurrency", "1"},
		burst(1, 1, tokens, 2)[0:]...)
	// burst states a rate; a closed loop of one request needs none.
	args = withoutFlag(args, "--rate")
	stdout, stderr, err := runKernelCLI(t, args...)
	if err != nil {
		t.Fatalf("%v\n%s", err, lastLines(stderr, 5))
	}
	eng, _ := resultDoc(t, stdout)["reports"].(map[string]any)["engine"].(map[string]any)
	cl, _ := eng["cluster"].(map[string]any)["class_shares"].(map[string]any)["prefill"].(map[string]any)
	if cl == nil {
		t.Fatalf("the run reports no prefill class times")
	}
	steps, secs := cl["steps"].(float64), cl["seconds"].(float64)
	byClass = map[string]float64{}
	for c, sh := range cl["shares"].(map[string]any) {
		byClass[c] = sh.(float64) * secs / steps * 1e3
	}
	return secs / steps * 1e3, byClass
}

func withoutFlag(args []string, flag string) []string {
	for i, a := range args {
		if a == flag && i+1 < len(args) {
			return append(append([]string{}, args[:i]...), args[i+2:]...)
		}
	}
	return args
}

// GLM-5's attention is DeepSeek Sparse Attention on FlashMLA's sparse kernels, which are instantiated at 64
// query heads on SM90: under tensor parallelism 8 a rank holds 8 of the model's 64 heads and the kernel
// computes 64 (sglang/srt/layers/attention/dsa_backend.py:3398-3419 at c4af57ff). A trace of GLM-5.1-FP8 on
// an H200 at tp 8 (SGLang CI, one 4,096-token prefill step) spends 141 ms in the attention kernels and 382 ms
// in the whole step; one 8,192-token step 271 and 700 ms. The model charged the 8 real heads, 28 ms for the
// 4,096-token step, and a 8,192-token GLM-5.2-FP8 step 292 ms against 586 ms in the job log. Its attention must
// be within a quarter of the trace's 141 ms, and a step of 8,192 tokens within a fifth of the logged 586 ms.
func TestDSAPrefillAttentionRunsPaddedHeadsOnHopper(t *testing.T) {
	_, c := prefillStepClassMS(t, "glm-5.1-fp8", "h200", 4096)
	if a := c["mla_attention"]; a < 0.75*141 || a > 1.25*141 {
		t.Errorf("GLM-5.1-FP8 h200 tp8, 4,096-token prefill: attention %.1f ms, the SGLang CI trace measures 141 ms (want within 25 percent)", a)
	}
	total, _ := prefillStepClassMS(t, "glm-5.2-fp8", "h200", 8192)
	if total < 0.8*586 || total > 1.2*586 {
		t.Errorf("GLM-5.2-FP8 h200 tp8, 8,192-token prefill step: %.1f ms, the job log's step is 584 to 591 ms (want within 20 percent)", total)
	}
}

// The padding is stated for SM90 only: a Blackwell part's prefill is priced as before.
func TestDSAPrefillPaddingIsHopperOnly(t *testing.T) {
	_, hopper := prefillStepClassMS(t, "glm-5.2-fp8", "h200", 4096)
	_, blackwell := prefillStepClassMS(t, "glm-5.2-fp8", "b200", 4096)
	if blackwell["mla_attention"] > 0.5*hopper["mla_attention"] {
		t.Errorf("b200 attention %.1f ms against h200 %.1f ms: the Hopper head padding must not apply to Blackwell", blackwell["mla_attention"], hopper["mla_attention"])
	}
}

// On data-center Blackwell the sparse prefill is TRT-LLM-gen's fmhaSm100f StaticTokenSparse kernel, which takes the
// rank's own heads (Q8 at tp 8, Q16 at tp 4) and gathers each query's 2,048 selected cache entries from HBM: its
// time does not depend on the head count and is the gathered bytes over the HBM rate. The SGLang CI traces of one
// 8,192-token GLM-5.2 prefill step measure the attention kernels at 101.5 ms on a B200 (tp 8) and at 99.8 and
// 100.4 ms on a GB300 (tp 4, 16 heads a rank). The model charged the part-wide FLOPs pair on the real heads: 28 ms on
// the B200. The prefill step's attention class holds the indexer's scoring too, so the bound is a quarter above.
func TestBlackwellSparsePrefillIsAGatherNotFLOPs(t *testing.T) {
	_, b200 := prefillStepClassMSTP(t, "glm-5.2-fp8", "b200", 8, 8192)
	_, gb300 := prefillStepClassMSTP(t, "glm-5.2-nvfp4", "gb300", 4, 8192)
	for name, c := range map[string][3]float64{"b200 tp8": {b200["mla_attention"], 101.5, 0}, "gb300 tp4": {gb300["mla_attention"], 100.1, 0}} {
		if c[0] < 0.9*c[1] || c[0] > 1.25*c[1] {
			t.Errorf("%s: sparse prefill attention %.1f ms, the SGLang CI trace measures %.1f ms (want 0.9 to 1.25 times)", name, c[0], c[1])
		}
	}
	if r := b200["mla_attention"] / gb300["mla_attention"]; r < 0.8 || r > 1.25 {
		t.Errorf("b200 over gb300 attention %.2f: twice the heads a rank must not change a gather-bound kernel's time", r)
	}
}

// vLLM at 3b3ffc97 reaches FlashMLA's sparse kernels only with an fp8 cache on Hopper (a bf16 or auto cache takes
// FLASH_ATTN_MLA_SPARSE, vllm/platforms/cuda.py:138-153@3b3ffc97, flashattn_mla_sparse.py:41-47@3b3ffc97), and then
// with fewer than 32 heads a rank (mla/flashmla_sparse.py:66-76, 97-104, 486-488@3b3ffc97) runs the FP8 decode kernel
// for prefill, heads padded to 64. A GLM-5 prefill
// on an H200 at tp 8 (8 heads a rank) with an fp8 cache therefore does the 8-fold attention work of SGLang's native
// 64-head pad; with a bf16 cache the model states no pad.
func TestVLLMDSAPrefillPadFollowsItsOwnRule(t *testing.T) {
	file := filepath.Join("..", "testdata", "kernel", "glm5-h200-tp8.yaml")
	_, fp8 := prefillStepClassFile(t, file, "", "glm-5", "h200", 8, 4096)
	_, bf16 := prefillStepClassFile(t, file, "      kv_cache_dtype: auto\n", "glm-5", "h200", 8, 4096)
	if r := fp8["mla_attention"] / bf16["mla_attention"]; r < 3 {
		t.Errorf("vLLM GLM-5 h200 tp8, 4,096-token prefill: attention with an fp8 cache is %.2f times the bf16 cache's (%.1f against %.1f ms), want the 64-head pad's several-fold work",
			r, fp8["mla_attention"], bf16["mla_attention"])
	}
	_, sg := prefillStepClassMSTP(t, "glm-5", "h200", 8, 4096)
	if r := fp8["mla_attention"] / sg["mla_attention"]; r < 0.5 || r > 2 {
		t.Errorf("vLLM fp8-cache attention %.1f ms against SGLang's native 64-head pad %.1f ms: both run 64 padded heads", fp8["mla_attention"], sg["mla_attention"])
	}
}

// SGLang pads the native flashmla_sparse path (a bf16 cache); with an fp8 cache on Hopper it takes flashmla_kv
// (dsa_backend.py:5084-5093), a different kernel the CI traces do not time, so no pad is stated: the fp8 prefill
// attention is the unpadded price, a fraction of the bf16 one's 8-fold work.
func TestSGLangDSAPadIsTheBF16PathsOnly(t *testing.T) {
	file := filepath.Join("..", "testdata", "bytegate", "scenarios", "sglang-glm5-h200-tp8.yaml")
	_, bf16 := prefillStepClassFile(t, file, "", "glm-5", "h200", 8, 4096)
	src, _ := os.ReadFile(file)
	withFP8 := filepath.Join(t.TempDir(), "fp8.yaml")
	if err := os.WriteFile(withFP8, []byte(strings.Replace(string(src), "      mem_fraction_static: 0.85\n", "      mem_fraction_static: 0.85\n      kv_cache_dtype: fp8_e4m3\n", 1)), 0o644); err != nil {
		t.Fatal(err)
	}
	_, fp8 := prefillStepClassFile(t, withFP8, "", "glm-5", "h200", 8, 4096)
	if r := bf16["mla_attention"] / fp8["mla_attention"]; r < 3 {
		t.Errorf("SGLang GLM-5 h200 tp8, 4,096-token prefill: attention with a bf16 cache is %.2f times the fp8 cache's (%.1f against %.1f ms), want the pad's several-fold work on the bf16 path only", r, bf16["mla_attention"], fp8["mla_attention"])
	}
}

// editedScenario writes file with old replaced by new, to a temporary file, and returns its path.
func editedScenario(t *testing.T, file, old, new string) string {
	t.Helper()
	src, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(src), old) {
		t.Fatalf("%s holds no %q", file, old)
	}
	out := filepath.Join(t.TempDir(), "edited.yaml")
	if err := os.WriteFile(out, []byte(strings.Replace(string(src), old, new, 1)), 0o644); err != nil {
		t.Fatal(err)
	}
	return out
}

// The gather is TRT-LLM-gen's kernel: SGLang takes it where dsa_prefill_backend resolves to trtllm (the Blackwell fp8
// default, engines/sglang/config/models.go dsaSplitBackendResolution). A deployment that states another backend runs
// another kernel, which the gather does not price.
func TestSGLangGatherNeedsTheTRTLLMBackend(t *testing.T) {
	file := filepath.Join("..", "testdata", "bytegate", "scenarios", "sglang-glm5-h200-tp8.yaml")
	_, dflt := prefillStepClassFile(t, file, "", "glm-5.2-fp8", "b200", 8, 8192)
	other := editedScenario(t, file, "      mem_fraction_static: 0.85\n", "      mem_fraction_static: 0.85\n      dsa_prefill_backend: flashmla_sparse\n")
	_, stated := prefillStepClassFile(t, other, "", "glm-5.2-fp8", "b200", 8, 8192)
	if r := dflt["mla_attention"] / stated["mla_attention"]; r < 2 {
		t.Errorf("SGLang GLM-5.2 b200 tp8, 8,192-token prefill: attention %.1f ms on the default (trtllm) backend and %.1f ms with dsa_prefill_backend flashmla_sparse stated: the gather must price only the trtllm kernel", dflt["mla_attention"], stated["mla_attention"])
	}
}

// vLLM's FLASHINFER_MLA_SPARSE runs the trtllm-gen kernel on a TP-only layout; under decode context parallelism its
// "auto" kernel is prims_ts (flashinfer_mla_sparse.py:507-521@3b3ffc97), which the gather does not price.
func TestVLLMGatherNeedsNoDecodeContextParallelism(t *testing.T) {
	file := filepath.Join("..", "testdata", "kernel", "glm5-h200-tp8.yaml")
	_, tponly := prefillStepClassFile(t, file, "", "glm-5.2-fp8", "b200", 8, 8192)
	dcp := editedScenario(t, file, "      tp: 8\n", "      tp: 8\n      dcp: 2\n")
	_, withDCP := prefillStepClassFile(t, dcp, "", "glm-5.2-fp8", "b200", 8, 8192)
	if r := tponly["mla_attention"] / withDCP["mla_attention"]; r < 1.5 {
		t.Errorf("vLLM GLM-5.2 b200 tp8, 8,192-token prefill: attention %.1f ms TP-only and %.1f ms at decode context parallelism 2: the gather must price only the trtllm-gen kernel", tponly["mla_attention"], withDCP["mla_attention"])
	}
}
