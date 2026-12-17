// Original to blis-vllm.
package latencykernel_test

import (
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	. "github.com/inference-sim/inference-sim/substrate/kernel"
)

func v41PCPHTInputs(t testing.TB, width int) Inputs {
	t.Helper()
	in := v41PCPInputs(t, width)
	editEngine(t, &in, func(e *engineconfig.Engine) { e.All2AllBackend = "deepep_high_throughput" })
	return in
}

// Changing only the measured HT rate must change dispatch/combine time in
// proportion to the local input rows, not the gathered expert input rows.
func TestV41PCPHTPricesLocalDispatchAndCompleteExpertInput(t *testing.T) {
	var previous time.Duration
	for _, width := range []int{2, 4, 8} {
		t.Run(fmt.Sprintf("pcp%d", width), func(t *testing.T) {
			in := v41PCPHTInputs(t, width)
			base := build(t, in)
			if base.Resolved().ExpertParallel() != 8 {
				t.Fatal("fixed-eight-GPU layout did not resolve EP8")
			}
			b := prefillOf(32768, 98304)
			got := base.StepTime(b)
			sets := make([]*coefficient.Set, len(in.Coefficients))
			found := false
			for i, s := range in.Coefficients {
				c := *s
				c.Coefficients = append([]coefficient.Entry(nil), s.Coefficients...)
				for j := range c.Coefficients {
					if c.Coefficients[j].Name == "moe_a2a_rate_deepep_high_throughput_8rank_h200" {
						c.Coefficients[j].Value /= 2
						found = true
					}
				}
				sets[i] = &c
			}
			if !found {
				t.Fatal("fixture has no measured H200 EP8 HT rate")
			}
			in.Coefficients = sets
			slow := build(t, in).StepTime(b)
			delta := slow.PerClass[kernel.ClassCollectives] - got.PerClass[kernel.ClassCollectives]
			if delta <= 0 {
				t.Fatal("HT rate did not affect communication")
			}
			if previous > 0 && absDuration(previous-2*delta) > 100*time.Nanosecond {
				t.Fatalf("doubling PCP did not halve rate-dependent traffic: %s vs %s", previous, delta)
			}
			previous = delta
			wrong := buildEditingPlan(t, in, func(p *plan.Lowered) { p.Plan.PrefillExpertsGathered = false }).StepTime(b)
			if wrong.NoOverlap >= slow.NoOverlap {
				t.Fatal("dropping remote expert inputs did not reduce compute cost")
			}
			if wrong.PerClass[kernel.ClassCollectives] != slow.PerClass[kernel.ClassCollectives] {
				t.Fatal("expert input count changed local HT dispatch traffic")
			}
		})
	}
}

func TestV41PCPHTChargesItsBufferAndHandlesRaggedChunks(t *testing.T) {
	for _, width := range []int{2, 4, 8} {
		t.Run(fmt.Sprintf("pcp%d", width), func(t *testing.T) {
			k := build(t, v41PCPHTInputs(t, width))
			agrs := build(t, v41PCPInputs(t, width))
			if extra := k.FixedBytes().CommBuffers - agrs.FixedBytes().CommBuffers; extra != 1<<30 {
				t.Fatalf("HT buffer increment = %d, want 1 GiB per rank", extra)
			}
			if k.SequenceFixedBytes() != agrs.SequenceFixedBytes() || k.SequenceVariableBytes(131072) != agrs.SequenceVariableBytes(131072) {
				t.Fatal("switching dispatch backend changed the complete attention caches")
			}
			for _, n := range []int{2, 7, 17, 1001, 32767} {
				if got := k.StepTime(prefillOf(n, 32769)); got.NoOverlap <= 0 {
					t.Fatalf("chunk %d: %v", n, got)
				}
			}
		})
	}
}

func TestV41PCPHTLongPromptChunks(t *testing.T) {
	for _, width := range []int{2, 4, 8} {
		k := build(t, v41PCPHTInputs(t, width))
		for _, prompt := range []int{65536, 131072} {
			var total time.Duration
			for done := 0; done < prompt; done += 32768 {
				total += k.StepTime(prefillOf(min(32768, prompt-done), done)).NoOverlap
			}
			if total <= 0 {
				t.Fatal("nonpositive long-prompt forward time")
			}
			t.Logf("HT prompt=%d TP%d/PCP%d: %s", prompt, 8/width, width, total)
		}
	}
}

func TestV41PCPHTDisclosesMissingMeasuredCoefficients(t *testing.T) {
	in := v41PCPHTInputs(t, 4)
	sets := make([]*coefficient.Set, len(in.Coefficients))
	for i, s := range in.Coefficients {
		c := *s
		c.Coefficients = nil
		for _, e := range s.Coefficients {
			if !strings.Contains(e.Name, "deepep_high_throughput") {
				c.Coefficients = append(c.Coefficients, e)
			}
		}
		sets[i] = &c
	}
	in.Coefficients = sets
	k := build(t, in)
	for _, origin := range k.Provenance() {
		if origin.Name == "moe_a2a_deepep_high_throughput" && strings.Contains(origin.Scope, "generic routed all-to-all") {
			return
		}
	}
	t.Fatal("missing HT coefficients did not disclose the generic fallback")
}

func absDuration(d time.Duration) time.Duration {
	if d < 0 {
		return -d
	}
	return d
}
