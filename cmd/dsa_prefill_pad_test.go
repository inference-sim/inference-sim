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
	t.Helper()
	src, err := os.ReadFile(filepath.Join("..", "testdata", "bytegate", "scenarios", "sglang-glm5-h200-tp8.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	text := strings.ReplaceAll(strings.ReplaceAll(string(src), "model: glm-5\n", "model: "+model+"\n"), "hardware: h200", "hardware: "+chip)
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
