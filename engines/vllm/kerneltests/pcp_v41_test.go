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
	wrong := buildEditingPlan(t, in, func(p *plan.Lowered) { p.Plan.PrefillExpertGroups = 0 }).StepTime(b)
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
