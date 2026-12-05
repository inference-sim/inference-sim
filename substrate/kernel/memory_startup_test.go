package latencykernel

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/contracts/units"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// The memory a rank holds inside the KV budget besides its weights, as the kernel plans it, against
// what vLLM's own start-up decomposition logged for the same deployment (inference-sim/blis-substrate
// #2375). vLLM subtracts the non-torch growth and the peak activation, and its logged peak activation
// already holds the CUDA-graph estimate (vllm/v1/worker/gpu_worker.py:720-756@v0.33.0), so the logged
// figure is peak activation + (consumed memory - Model loading took). The units are fit-role
// InferenceX start-ups of Kimi-K2.5-NVFP4 on B300 at TP4, vLLM 0.26.1rc1, whose derived figures the
// registry vendors (registry/validator/testdata/anchors/memory_startup_fit_units.json); the log's
// SHA-256 names each.

// startupCaptureSizes is vLLM's default capture list for a ceiling (vllm/config/vllm.py), as the
// memory writer computes it: 1, 2, 4, then every 8 below 256 and every 16 from 256.
func startupCaptureSizes(ceiling int) []int {
	var s []int
	for _, x := range []int{1, 2, 4} {
		if x <= ceiling {
			s = append(s, x)
		}
	}
	for x := 8; x <= ceiling && x < 256; x += 8 {
		s = append(s, x)
	}
	for x := 256; x <= ceiling; x += 16 {
		s = append(s, x)
	}
	return s
}

func TestPlannedNonKVMemoryIsWhatTheStartupLogged(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	const gib = 1 << 30
	for _, u := range []struct {
		log                         string
		ceiling, maxNumSeqs         int
		peakActivation, nonTorchGiB float64 // logged: peak activation; consumed - Model loading took
	}{
		{"bc8525f97df4bfd12f1fb6e656371844767afae072fbf8ca90e6ae54467cc930", 2, 1, 2.72, 140.76 - 139.81},
		{"a6bdd871412489bfc56ff1b2d9281eb4a794eaadf5d4e107ef541d1b4ecfafe7", 64, 32, 2.89, 140.87 - 139.81},
		{"dfae9668a6fd5d702801032e488caefe5e54855fa6ec1f267fa79d525c96e830", 512, 256, 3.83, 140.87 - 139.81},
	} {
		t.Run(fmt.Sprintf("ceiling%d", u.ceiling), func(t *testing.T) {
			in := planCase(t, d, "kimi-k2.5-nvfp4", "b300", 1, "tp: 4, pp: 1, dp: 1", func(l *plan.Lowered) {
				l.Plan.WeightFormat = string(model.DTypeNVFP4)
				l.Plan.Batch = plan.BatchLimits{Requests: u.maxNumSeqs, Tokens: 8192}
				l.Plan.Graphs.Buckets = startupCaptureSizes(u.ceiling)
				l.Plan.Graphs.Ceiling = units.Tokens(u.ceiling)
			})
			f := mustKernel(t, in).FixedBytes()
			planned := float64(f.ActivationPeak+f.CUDAGraph+f.NonTorchInBudget) / gib
			logged := u.peakActivation + u.nonTorchGiB
			// The fit's own spread on these units plus the log's 0.01 GiB rounding of each figure.
			if math.Abs(planned-logged) > 0.25 {
				t.Errorf("log %s: planned %.3f GiB inside the budget besides the weights (activation %.3f, "+
					"graphs %.3f, non-torch %.3f); vLLM logged %.3f", u.log[:12], planned,
					float64(f.ActivationPeak)/gib, float64(f.CUDAGraph)/gib, float64(f.NonTorchInBudget)/gib, logged)
			}
		})
	}
}

// Where no fit-unit group measured the non-torch growth, the kernel charges the general overhead form
// fitted on every fit unit (inference-sim/inference-sim#2409), so the memory it holds inside the budget
// is what vLLM logged on start-ups of models the fit never saw. The units are InferenceX start-ups of
// gpt-oss-120b and minimax-m2.5, neither of which is among the fit models; each figure is the engine's
// logged overhead: consumed memory minus Model loading took, plus the transient peak (peak activation
// minus the CUDA-graph estimate), from the paper repository's avail_table.csv (row ids below). The
// tolerance is the form's leave-one-model-out p90 error on the fit units (1.33 GiB) plus the log's
// 0.01 GiB rounding. The CUDA-graph term is not part of this comparison: it is a separate entry. Not
// covered, and left as remaining: a single-rank deployment (row 416862, gpt-oss-120b tp1, logged 1.39 GiB, planned
// 2.84: the fit units hold no tp1 deployment without data parallelism, so the form has no tp1 term).
func TestAnUnmeasuredGroupChargesTheOverheadTheStartupsLogged(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	const gib = 1 << 30
	for _, u := range []struct {
		row               string
		model, chip, par  string
		maxNumSeqs, mnbt  int
		ceiling           int
		loggedOverheadGiB float64
	}{
		{"416861 gpt-oss-120b h200 tp2", "gpt-oss-120b", "h200", "tp: 2, pp: 1, dp: 1", 64, 8192, 128, 1.64},
		{"417467 gpt-oss-120b b200 tp4", "gpt-oss-120b", "b200", "tp: 4, pp: 1, dp: 1", 512, 8192, 512, 2.73},
		{"417471 gpt-oss-120b b200 tp2", "gpt-oss-120b", "b200", "tp: 2, pp: 1, dp: 1", 512, 8192, 512, 2.58},
		{"417608 minimax-m2.5 b200 tp4", "minimax-m2.5", "b200", "tp: 4, pp: 1, dp: 1", 1024, 16384, 512, 4.15},
		{"417607 minimax-m2.5 b200 tp2", "minimax-m2.5", "b200", "tp: 2, pp: 1, dp: 1", 1024, 16384, 512, 4.31},
	} {
		t.Run(u.row, func(t *testing.T) {
			in := planCase(t, d, u.model, u.chip, 1, u.par, func(l *plan.Lowered) {
				l.Plan.Batch = plan.BatchLimits{Requests: u.maxNumSeqs, Tokens: units.Tokens(u.mnbt)}
				l.Plan.Graphs.Buckets = startupCaptureSizes(u.ceiling)
				l.Plan.Graphs.Ceiling = units.Tokens(u.ceiling)
			})
			k := mustKernel(t, in)
			f := k.FixedBytes()
			planned := float64(f.ActivationPeak+f.NonTorchInBudget) / gib
			if math.Abs(planned-u.loggedOverheadGiB) > 1.35 {
				t.Errorf("planned %.2f GiB of activation and non-torch (activation %.2f, non-torch %.2f); vLLM logged %.2f",
					planned, float64(f.ActivationPeak)/gib, float64(f.NonTorchInBudget)/gib, u.loggedOverheadGiB)
			}
			_, _, assumed := k.Evidence()
			want := fmt.Sprintf("nontorch_in_budget_bytes_%drank", min(max(tpOf(u.par), 1), 8))
			if !slices.ContainsFunc(assumed, func(s string) bool { return s == want }) {
				t.Errorf("the generic charge is not stated on the point among %v", assumed)
			}
		})
	}
}

// A group a fit measured keeps its measurement: the generic form is only for the groups none did.
func TestAMeasuredNonTorchGroupKeepsItsMeasurement(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	k := mustKernel(t, planCase(t, d, "kimi-k2.5-nvfp4", "b300", 1, "tp: 4, pp: 1, dp: 1", nil))
	if got := float64(k.FixedBytes().NonTorchInBudget) / (1 << 30); math.Abs(got-0.95) > 0.01 {
		t.Fatalf("charged %.3f GiB where the group measured 0.950", got)
	}
}

// tpOf reads the tensor-parallel width of a "tp: N, ..." parallelism string.
func tpOf(par string) int {
	var n int
	fmt.Sscanf(par, "tp: %d", &n)
	return n
}
