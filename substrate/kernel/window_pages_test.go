package latencykernel

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// SUB-6, X3: how many pages a request holds in a window ring is the engine's rule. The plan
// states them (Plan.Cache.WindowHolds) for the cases the cost model reads without a request in
// hand, and the cost model prices the pages a caller states for the rest (WindowShapes,
// SequenceBoundedBytesPages): the steady hold is what a decoding request's pages cost, the
// admission hold what the most tokens in flight cost, and stating other pages moves the price.
func TestTheWindowPagesThePlanStatesArePricedAsTheEngineStatesThem(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	// planRules group no caches, so every stated cache is sized at its own pages: the path where
	// each window cache is a ring of its own.
	in := planCase(t, d, "deepseek-v4.1-flash", "h200", 1, "tp: 8, pp: 1, dp: 1", nil)
	k := mustKernel(t, in)
	if len(k.WindowShapes()) == 0 {
		t.Fatal("a model with window caches lists no window ring")
	}
	if k.SequenceFixedBytes() <= 0 || k.SequenceAdmissionBytes() < k.SequenceFixedBytes() {
		t.Fatalf("steady hold %d, admission hold %d", k.SequenceFixedBytes(), k.SequenceAdmissionBytes())
	}
	steady := 1 + max(k.low.Drafts.Chain, 0)
	if got, want := k.SequenceBoundedBytes(steady), k.SequenceFixedBytes(); got != want {
		t.Errorf("a request with %d tokens in flight holds %d B by the engine's rule and %d B by the plan's steady hold", steady, got, want)
	}
	batches := max(in.Deployment.Pools[0].Parallel.PP, 1)
	if k.low.InFlight > 1 {
		batches++
	}
	if got, want := k.SequenceBoundedBytes(batches*int(k.low.Batch.Tokens)), k.SequenceAdmissionBytes(); got != want {
		t.Errorf("a request at the most tokens in flight holds %d B by the engine's rule and %d B by the plan's admission hold", got, want)
	}

	// Stating more pages for a ring moves the hold, and a ring the plan names no pages for is refused.
	more := planCase(t, d, "deepseek-v4.1-flash", "h200", 1, "tp: 8, pp: 1, dp: 1", func(l *plan.Lowered) {
		l.Plan.Cache.WindowHolds = nil
	})
	more.Lowered.Plan.Cache.WindowHolds = nil
	if _, err := New(more); err == nil || !strings.Contains(err.Error(), "WindowHolds") {
		t.Errorf("a plan that states no pages for the rings of its model was accepted: %v", err)
	}
	raised := cloneLowered(*in.Lowered)
	for i := range raised.Plan.Cache.WindowHolds {
		raised.Plan.Cache.WindowHolds[i].Steady += 2
	}
	in.Lowered = &raised
	if mustKernel(t, in).SequenceFixedBytes() <= k.SequenceFixedBytes() {
		t.Error("stating more steady pages in every ring did not raise the steady hold")
	}
}

// SequenceBoundedBytes and SequenceBoundedBytesAt are the engine adapter's (the pages a request
// holds in a ring are the engine's rule); the kernel's tests read them through the test rules.
func (k *Kernel) SequenceBoundedBytes(inFlightTokens int) int64 {
	return k.SequenceBoundedBytesPages(k.testPages(max(inFlightTokens, 0), k.maxModelLen))
}

func (k *Kernel) SequenceBoundedBytesAt(computedTokens, inFlightTokens int) int64 {
	inFlight := max(inFlightTokens, 0)
	seen := max(computedTokens, 0) + inFlight
	if k.maxModelLen > 0 {
		seen = min(seen, k.maxModelLen)
	}
	if seen == 0 {
		seen = -1
	}
	return k.SequenceBoundedBytesPages(k.testPages(inFlight, seen))
}

func (k *Kernel) testPages(inFlight, tokens int) []int {
	shapes := k.WindowShapes()
	out := make([]int, len(shapes))
	for i, w := range shapes {
		if tokens >= 0 {
			out[i] = windowedRules{}.WindowPagesPerRequest(w.Cache, w.EngineBlock, inFlight, k.RetainedTokens(), tokens)
		}
	}
	return out
}

// Each field of a window hold moves the hold it names: the steady pages the decoding request's, the
// admission pages the reservation of a request at the most tokens in flight, the retained variant
// that reservation while the deployment speculates, and the key which ring the pages are for.
func TestEachWindowHoldTheEngineStatesMovesAHold(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	spec := func(l *plan.Lowered) { l.Plan.Drafts.Chain, l.Plan.Drafts.RetainedTokens = 5, 4 }
	hold := func(name string, speculating bool, edit func([]plan.WindowHold), read func(*Kernel) int64) {
		t.Helper()
		var f func(*plan.Lowered)
		if speculating {
			f = spec
		}
		in := planCase(t, d, "deepseek-v4.1-flash", "h200", 1, "tp: 8, pp: 1, dp: 1", f)
		base := mustKernel(t, in)
		if speculating && !base.speculating {
			t.Fatalf("%s: the case does not speculate", name)
		}
		raised := cloneLowered(*in.Lowered)
		edit(raised.Plan.Cache.WindowHolds)
		in.Lowered = &raised
		if got, was := read(mustKernel(t, in)), read(base); got == was {
			t.Errorf("%s: stating another value leaves the hold at %d B", name, was)
		}
	}
	each := func(f func(h *plan.WindowHold)) func([]plan.WindowHold) {
		return func(hs []plan.WindowHold) {
			for i := range hs {
				f(&hs[i])
			}
		}
	}
	steady := func(k *Kernel) int64 { return k.SequenceFixedBytes() }
	admission := func(k *Kernel) int64 { return k.SequenceAdmissionBytes() }
	hold("Steady", false, each(func(h *plan.WindowHold) { h.Steady += 2 }), steady)
	hold("Admission", false, each(func(h *plan.WindowHold) { h.Admission += 2 }), admission)
	hold("AdmissionRetained", true, each(func(h *plan.WindowHold) { h.AdmissionRetained += 2 }), admission)
	// The key: two rings that hold different pages exchange their keys, and some pair is one the
	// kernel prices (a ring no cache uses is never asked for).
	moved := false
	for i := 0; i < 8 && !moved; i++ {
		for j := i + 1; j < 8 && !moved; j++ {
			in := planCase(t, d, "deepseek-v4.1-flash", "h200", 1, "tp: 8, pp: 1, dp: 1", nil)
			base := mustKernel(t, in)
			raised := cloneLowered(*in.Lowered)
			hs := raised.Plan.Cache.WindowHolds
			if j >= len(hs) || hs[i].Steady == hs[j].Steady {
				continue
			}
			hs[i].Window, hs[j].Window = hs[j].Window, hs[i].Window
			hs[i].Block, hs[j].Block = hs[j].Block, hs[i].Block
			in.Lowered = &raised
			if k, err := New(in); err == nil && steady(k) != steady(base) {
				moved = true
			} else if err != nil {
				moved = true // a key the kernel prices refused the plan: the key decides the price
			}
		}
	}
	if !moved {
		t.Error("Window and Block: exchanging the keys of two rings leaves every hold unchanged")
	}
}

// SUB-15: how the engine's attention backends page a cache is its statement (Plan.Cache.Paging), not
// the graph's. A cache the plan states another page for is sized at it; one it names no page for takes
// the engine's block and no padding.
func TestTheCachePagingTheEngineStatesMovesThePrice(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	in := planCase(t, d, "deepseek-v4.1-flash", "h200", 1, "tp: 8, pp: 1, dp: 1", nil)
	if len(in.Lowered.Plan.Cache.Paging) == 0 {
		t.Fatal("the fixture states no paging for a model whose backends fix the pages of its caches")
	}
	was := prices(t, in)
	for name, edit := range map[string]func(*plan.CachePaging){
		"BlockSize":     func(p *plan.CachePaging) { p.BlockSize *= 2 },
		"PageAlignment": func(p *plan.CachePaging) { p.PageAlignment = 1024 },
		"Cache":         func(p *plan.CachePaging) { p.Cache = "nowhere" },
	} {
		changed := planCase(t, d, "deepseek-v4.1-flash", "h200", 1, "tp: 8, pp: 1, dp: 1", nil)
		l := cloneLowered(*changed.Lowered)
		l.Plan.Cache.Paging = append([]plan.CachePaging(nil), l.Plan.Cache.Paging...)
		for i := range l.Plan.Cache.Paging {
			if name == "Cache" && i > 0 {
				break // two entries cannot name one cache
			}
			edit(&l.Plan.Cache.Paging[i])
		}
		changed.Lowered = &l
		// A window cache's hold is stated for the page it is paged at, so the holds follow it.
		l.Plan.Cache.WindowHolds = nil
		changed = completeRuns(changed)
		if got := prices(t, changed); got == was {
			t.Errorf("%s: stating another value leaves every price unchanged", name)
		}
	}
}
