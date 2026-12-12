// Original to blis-vllm.
package latencykernel_test

import (
	"fmt"
	"reflect"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	. "github.com/inference-sim/inference-sim/substrate/kernel"
)

func v41PCPInputs(t testing.TB, width int) Inputs {
	t.Helper()
	in := fixtureInputs(t, v41)
	in.Deployment.Pools[0].Parallel.TP = 8 / width
	in.Deployment.Pools[0].Parallel.PCP = width
	in.Deployment.Pools[0].Parallel.EnableExpertParallel = true
	editEngine(t, &in, func(e *engineconfig.Engine) {
		e.Speculative = nil
		e.EnforceEager = true
		e.All2AllBackend = "allgather_reducescatter"
		e.MaxNumBatchedTokens = 32768
		e.MaxNumSeqs = 64
		off := false
		e.EnablePrefixCaching = &off
		e.SWABoundedReplay = &off
		e.AsyncScheduling = &off
	})
	return in
}

// Removing any exchange or incorrectly shrinking a gathered stream must change
// the resource it belongs to, even when that resource is not the bottleneck.
func TestV41PCPPricesGatheredStreams(t *testing.T) {
	in := v41PCPInputs(t, 4)
	b := prefillOf(32768, 98304)
	base := build(t, in).StepTime(b)
	for _, tc := range []struct {
		name          string
		edit          func(*plan.Lowered)
		communication bool
	}{
		{"latent and SWA gathers", func(p *plan.Lowered) {
			for i := range p.Plan.PrefillExchanges {
				p.Plan.PrefillExchanges[i].TokenBytes = nil
			}
		}, true},
		{"compressor boundary exchange", func(p *plan.Lowered) {
			for i := range p.Plan.PrefillExchanges {
				p.Plan.PrefillExchanges[i].TailBytes = nil
			}
		}, true},
		{"global metadata", func(p *plan.Lowered) { p.Plan.PrefillMetadataBytes = nil }, true},
		{"gathered indexer and inserts", func(p *plan.Lowered) { p.Plan.GatheredTokenRoles = nil }, false},
		{"replicated cache inserts", func(p *plan.Lowered) { p.Plan.GatheredCacheWrites = false }, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := buildEditingPlan(t, in, tc.edit).StepTime(b)
			if got.NoOverlap >= base.NoOverlap {
				t.Fatalf("removing %s did not reduce cost: %s >= %s", tc.name, got.NoOverlap, base.NoOverlap)
			}
			if tc.communication && got.PerClass[kernel.ClassCollectives] >= base.PerClass[kernel.ClassCollectives] {
				t.Fatalf("removing %s did not reduce communication; host launch counts alone cannot cover it", tc.name)
			}
		})
	}
}

func TestV41PCPExpertInputIsNotLostWithTheQuerySplit(t *testing.T) {
	in := v41PCPInputs(t, 4)
	b := prefillOf(32768, 98304)
	base := build(t, in).StepTime(b)
	wrong := buildEditingPlan(t, in, func(p *plan.Lowered) { p.Plan.PrefillExpertsGathered = false }).StepTime(b)
	if wrong.NoOverlap >= base.NoOverlap {
		t.Fatal("missing remote expert inputs did not under-price prefill")
	}
}

func TestV41PCP1LeavesThePlanAndPriceUnchanged(t *testing.T) {
	in := v41PCPInputs(t, 1)
	a := build(t, in)
	in.Deployment.Pools[0].Parallel.PCP = 0
	z := build(t, in)
	for _, b := range []kernel.Batch{prefillOf(32768, 0), prefillOf(1001, 32769), decodeBatch(8, 1, 98304)} {
		if x, y := a.StepTime(b), z.StepTime(b); !reflect.DeepEqual(x, y) {
			t.Fatal("PCP1 changed the disabled baseline")
		}
	}
}

func TestV41PCPSmallAndRaggedChunks(t *testing.T) {
	for _, width := range []int{2, 4} {
		k := build(t, v41PCPInputs(t, width))
		for _, n := range []int{2, 7, 17, 1001, 32767} {
			if got := k.StepTime(prefillOf(n, 32769)); got.NoOverlap <= 0 {
				t.Fatalf("PCP%d chunk %d: %v", width, n, got)
			}
		}
	}
}

func TestV41PCPKeepsCompleteCachePerRank(t *testing.T) {
	var fixed, variable int64
	for _, width := range []int{1, 2, 4} {
		k := build(t, v41PCPInputs(t, width))
		f, v := k.SequenceFixedBytes(), k.SequenceVariableBytes(131072)
		if width == 1 {
			fixed, variable = f, v
		}
		if f != fixed || v != variable {
			t.Fatalf("PCP%d: cache shrank: fixed=%d variable=%d, want %d/%d", width, f, v, fixed, variable)
		}
	}
}

// Fixed eight physical ranks and the same global chunk budget. These are
// roofline predictions, not hardware accuracy measurements or search winners.
func TestV41PCPLongPromptChunks(t *testing.T) {
	for _, prompt := range []int{65536, 131072} {
		var previous time.Duration
		for _, width := range []int{1, 2, 4} {
			k := build(t, v41PCPInputs(t, width))
			var total time.Duration
			for done := 0; done < prompt; done += 32768 {
				total += k.StepTime(prefillOf(min(32768, prompt-done), done)).NoOverlap
			}
			t.Logf("prompt=%d TP%d/PCP%d, cumulative prefill=%s", prompt, 8/width, width, total)
			if width > 1 && total == previous {
				t.Fatalf("PCP%d changed no long-prompt price", width)
			}
			previous = total
		}
	}
}

func TestV41PCPPrefillOnEightGPUs(t *testing.T) {
	for _, width := range []int{1, 2, 4} {
		t.Run(fmt.Sprintf("pcp%d", width), func(t *testing.T) {
			in := v41PCPInputs(t, width)
			k := build(t, in)
			for _, prefix := range []int{0, 32768, 98304} {
				got := k.StepTime(prefillOf(32768, prefix))
				if got.NoOverlap <= 0 {
					t.Fatalf("prefix %d: nonpositive step: %+v", prefix, got)
				}
				t.Logf("tp=%d pcp=%d prefix=%d step=%s", 8/width, width, prefix, got.NoOverlap)
			}
		})
	}
}

var executionSettings = []struct {
	name string
	edit func(*engineconfig.Engine)
}{
	{"every setting stated", func(*engineconfig.Engine) {}},
	{"async scheduling unstated", func(e *engineconfig.Engine) { e.AsyncScheduling = nil }},
	{"prefix caching unstated", func(e *engineconfig.Engine) { e.EnablePrefixCaching = nil }},
	{"cuda graphs on", func(e *engineconfig.Engine) { e.EnforceEager = false }},
}

func TestV41PCPPricesRemoteExpertInputUnderEveryExecutionSetting(t *testing.T) {
	b := prefillOf(32768, 98304)
	for _, tc := range executionSettings {
		t.Run(tc.name, func(t *testing.T) {
			in := v41PCPInputs(t, 4)
			editEngine(t, &in, tc.edit)
			base := build(t, in).StepTime(b)
			wrong := buildEditingPlan(t, in, func(p *plan.Lowered) {
				p.Plan.PrefillExpertsGathered = false
			}).StepTime(b)
			if wrong.NoOverlap >= base.NoOverlap {
				t.Fatalf("with %s the remote expert input is not priced: %s without it against %s with it",
					tc.name, wrong.NoOverlap, base.NoOverlap)
			}
		})
	}
}

// Compare device work only: graph capture and scheduling can change host time.
func TestV41PCPExpertAndExchangeWorkIsTheSameUnderEveryExecutionSetting(t *testing.T) {
	b := prefillOf(32768, 98304)
	for _, width := range []int{2, 4, 8} {
		t.Run(fmt.Sprintf("pcp%d", width), func(t *testing.T) {
			var want kernel.StepEstimate
			for i, tc := range executionSettings {
				in := v41PCPInputs(t, width)
				editEngine(t, &in, tc.edit)
				got := build(t, in).StepTime(b)
				if i == 0 {
					want = got
					continue
				}
				for _, class := range []kernel.Class{kernel.ClassGroupedMoE, kernel.ClassCollectives} {
					if got.PerClass[class] != want.PerClass[class] {
						t.Errorf("%s: %s is %s, want %s as with every setting stated", tc.name,
							class, got.PerClass[class], want.PerClass[class])
					}
				}
			}
		})
	}
}

func v41PCPDSparkInputs(t testing.TB, width int) Inputs {
	t.Helper()
	in := v41PCPInputs(t, width)
	editEngine(t, &in, func(e *engineconfig.Engine) {
		e.Speculative = &engineconfig.Speculative{Method: "dspark", NumSpecTokens: 2}
	})
	return in
}

func TestV41PCPPricesRemoteExpertInputUnderFixedDSparkPrefill(t *testing.T) {
	b := prefillOf(32768, 98304)
	for _, width := range []int{2, 4, 8} {
		t.Run(fmt.Sprintf("pcp%d", width), func(t *testing.T) {
			in := v41PCPDSparkInputs(t, width)
			base := build(t, in).StepTime(b)
			wrong := buildEditingPlan(t, in, func(p *plan.Lowered) {
				p.Plan.PrefillExpertsGathered = false
			}).StepTime(b)
			if wrong.NoOverlap >= base.NoOverlap {
				t.Fatalf("under fixed DSpark the remote expert input is not priced: %s without it "+
					"against %s with it", wrong.NoOverlap, base.NoOverlap)
			}
		})
	}
}

// With DCP1, PCP distributes decode requests across context ranks.
func TestV41PCPVerifyStepCountsEachExecutedRowOnce(t *testing.T) {
	const requests, queryLen = 16, 3
	for _, width := range []int{2, 4, 8} {
		t.Run(fmt.Sprintf("pcp%d", width), func(t *testing.T) {
			in := v41PCPDSparkInputs(t, width)
			var lowered plan.Lowered
			k := buildEditingPlan(t, in, func(p *plan.Lowered) { lowered = *p })
			if !lowered.Plan.PrefillExpertsGathered {
				t.Fatal("the DSpark deployment does not gather its expert input")
			}
			b := decodeBatch(requests, queryLen, 8192)
			got := k.StepTime(b)
			fewer := buildEditingPlan(t, in, func(p *plan.Lowered) {
				p.Plan.PrefillExpertsGathered = false
			}).StepTime(b)
			if got.PerClass[kernel.ClassGroupedMoE] <= fewer.PerClass[kernel.ClassGroupedMoE] {
				t.Fatalf("the verify step routes no more expert work with the gather than without: "+
					"%s against %s", got.PerClass[kernel.ClassGroupedMoE], fewer.PerClass[kernel.ClassGroupedMoE])
			}
			if width == 2 {
				return
			}
			narrow := build(t, v41PCPDSparkInputs(t, 2)).StepTime(b)
			if got.PerClass[kernel.ClassGroupedMoE] != narrow.PerClass[kernel.ClassGroupedMoE] {
				t.Errorf("pcp%d routes %s of expert work and pcp2 routes %s; the pool sees the same "+
					"rows either way, so a row is counted more than once at one of them",
					width, got.PerClass[kernel.ClassGroupedMoE], narrow.PerClass[kernel.ClassGroupedMoE])
			}
		})
	}
}

func TestV41PCPDSparkKeepsTheInferredExchanges(t *testing.T) {
	var spec, plain plan.Lowered
	buildEditingPlan(t, v41PCPDSparkInputs(t, 4), func(p *plan.Lowered) { spec = *p })
	buildEditingPlan(t, v41PCPInputs(t, 4), func(p *plan.Lowered) { plain = *p })
	if len(spec.Plan.PrefillExchanges) != 0 || len(spec.Plan.GatheredTokenRoles) != 0 {
		t.Errorf("the DSpark deployment states %d exchanges and %d gathered roles; its verify-step "+
			"compressor traffic is unaudited, so it keeps the inferred gather",
			len(spec.Plan.PrefillExchanges), len(spec.Plan.GatheredTokenRoles))
	}
	if len(plain.Plan.PrefillExchanges) == 0 {
		t.Error("expected explicit prefill exchanges without speculation")
	}
}
