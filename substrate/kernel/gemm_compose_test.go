package latencykernel

import (
	"math"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// decodeBatchOf is n decode rows each reading ctx cached tokens.
func decodeBatchOf(n, ctx int) kernel.Batch {
	reqs := make([]kernel.ReqShape, n)
	for i := range reqs {
		reqs[i] = kernel.ReqShape{Scheduled: 1, Computed: ctx, PromptLen: ctx}
	}
	return kernel.Batch{DecodeThreshold: 1, Reqs: reqs}
}

// A dense GEMM is one kernel: its weights stream while its tensor cores work, so a memory-bound GEMM takes the weight stream's time, not the stream plus the compute
// beside it. NVIDIA's measured H100 bf16 GEMM sweep (AISimulate systems/data/h100_sxm/gemm/vllm/0.31.0, kernel torch.nn.functional.linear) prices Llama-3.1-70B's
// four per-layer projections at tp 4 over 80 layers at 12.72 to 13.91 ms for 1 to 128 tokens (12.83, 12.78, 13.71, 13.91 ms at 1, 8, 64, 128), flat while the
// weights are the bound; the lm_head adds about 0.2 ms. The step's dense-GEMM class must sit on that table, not 47% to 90% over it where the compute term was added
// on top of the stream (18.8 to 23.2 ms).
func TestAMemoryBoundDenseStepPricesItsGEMMsOnTheKernelTable(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	k := mustKernel(t, planCase(t, d, "llama-3.1-70b-instruct", "h100", 1, "tp: 4, pp: 1, dp: 1", nil))
	for _, c := range []struct {
		rows  int
		table float64 // ms, the four projections over 80 layers
	}{{1, 12.83}, {8, 12.78}, {64, 13.71}, {128, 13.91}} {
		got := float64(k.StepTime(decodeBatchOf(c.rows, 128)).PerClass[kernel.ClassDenseGEMM]) / float64(time.Millisecond)
		want := c.table + 0.2
		if got < 0.93*want || got > 1.07*want {
			t.Errorf("%d decode rows: dense GEMM class %.2f ms, the kernel table puts the GEMMs at %.2f ms (+-7%%)", c.rows, got, want)
		}
	}
}

// What a memory-bound GEMM costs does not depend on how fast the compute beside it is: slowing the compute ramp (a larger half-saturation token count) leaves the
// step's dense-GEMM time unchanged while the weight stream is still the longer term, and the compute term still binds once it is the longer.
func TestAMemoryBoundGEMMIsIndifferentToItsComputeRamp(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	in := planCase(t, d, "llama-3.1-70b-instruct", "h100", 1, "tp: 4, pp: 1, dp: 1", nil)
	base := mustKernel(t, in)
	slow := mustKernel(t, scaleEntry(in, "gemm_m_half_bf16", 1.4))
	dense := func(k *Kernel, rows int) time.Duration {
		return k.StepTime(decodeBatchOf(rows, 128)).PerClass[kernel.ClassDenseGEMM]
	}
	// 4 decode rows: compute 6 ms (9 ms slowed) under a 12.8 ms stream.
	if a, b := dense(base, 4), dense(slow, 4); math.Abs(float64(a-b)) > 0.01*float64(a) {
		t.Errorf("a memory-bound GEMM step moved with the compute ramp: %v against %v", a, b)
	}
	// 512 rows: compute-bound, so a slower ramp must show.
	if a, b := dense(base, 512), dense(slow, 512); b <= a {
		t.Errorf("a compute-bound GEMM step ignored a slower compute ramp: %v against %v", a, b)
	}
}

// The correction is scoped to models with no routed experts: a mixture-of-experts model's step is what it was (its sum-over-resources edge was chosen against
// whole-forward measurements of such models, and is already the low side there), while a dense model's step falls by the compute the weight stream covered.
func TestOnlyDenseModelsHideTheirGEMMComputeUnderTheStream(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	change := func(model, chip, parallel string) float64 {
		k := mustKernel(t, planCase(t, d, model, chip, 1, parallel, nil))
		hidden := float64(k.StepTime(decodeBatchOf(4, 1024)).NoOverlap)
		k.gemmComputeNotHidden = true
		summed := float64(k.StepTime(decodeBatchOf(4, 1024)).NoOverlap)
		return (summed - hidden) / summed
	}
	if got := change("llama-3.1-70b-instruct", "h100", "tp: 4, pp: 1, dp: 1"); got < 0.15 {
		t.Errorf("a dense model's decode step fell %.1f%%, want the covered compute (over 15%%)", 100*got)
	}
	if got := change("llama-3.1-70b-instruct", "b200", "tp: 4, pp: 1, dp: 1"); got < 0.10 {
		t.Errorf("a bf16 dense model's decode step on a Blackwell part fell %.1f%%; its table agrees with the max too", 100*got)
	}
	if got := change("llama-3.3-70b-instruct-fp8", "b200", "tp: 4, pp: 1, dp: 1"); got > 1e-9 {
		t.Errorf("an FP8 dense model's decode step on B200 fell %.1f%%: the part has no gemm_floor_fp8_dense, so the sum stays until its launch term is refitted", 100*got)
	}
	if got := change("kimi-k2.5", "b200", "tp: 8, pp: 1, dp: 1"); got > 1e-9 {
		t.Errorf("a mixture-of-experts model's decode step fell %.1f%%: its layers, its first dense layers and its drafter must keep the summed edge (drafter and first dense layers included)", 100*got)
	}
}

// An FP8 GEMM is a roofline plus a per-kernel floor: AISimulate's FP8 sweep for Llama-3.3-70B's four projections at tp 4 over 80 layers reads 7.64, 8.21, 8.63 and 9.47 ms
// on H100 (1, 8, 64, 128 tokens), which max(compute, stream) alone puts 16% to 33% under and the old sum 33% over. The step's dense-GEMM class (lm_head and the rest included, so a little above the table) must sit within 20% above to 8% below the table.
func TestFP8DenseStepPricesItsGEMMsOnTheKernelTable(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		chip  string
		table map[int]float64 // ms
	}{
		{"h100", map[int]float64{1: 7.64, 8: 8.21, 64: 8.63, 128: 9.47}},
	} {
		k := mustKernel(t, planCase(t, d, "llama-3.3-70b-instruct-fp8", c.chip, 1, "tp: 4, pp: 1, dp: 1", nil))
		for rows, want := range c.table {
			got := float64(k.StepTime(decodeBatchOf(rows, 128)).PerClass[kernel.ClassDenseGEMM]) / float64(time.Millisecond)
			if got < 0.92*want || got > 1.20*want {
				t.Errorf("%s, %d decode rows: dense GEMM class %.2f ms, the kernel table puts the GEMMs at %.2f ms (-8%% to +20%%)", c.chip, rows, got, want)
			}
		}
	}
}
