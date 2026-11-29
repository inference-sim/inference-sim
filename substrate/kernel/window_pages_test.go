package latencykernel

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/load"
)

// SUB-6, X3: how many pages a request holds in a window ring is the engine's rule. The cost model
// lists the rings (WindowShapes) and prices the pages a caller states for them, so a caller that
// states the engine's pages gets the price the engine's rules gave, and one that states more pages
// pays more.
func TestTheWindowPagesACallerStatesAreWhatTheBoundedBytesAreBuiltFrom(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	// planRules group no caches, so every stated cache is sized at its own pages: the path where
	// each window cache is a ring of its own.
	k := mustKernel(t, planCase(t, d, "deepseek-v4.1-flash", "h200", 1, "tp: 8, pp: 1, dp: 1", nil))
	shapes := k.WindowShapes()
	if len(shapes) == 0 {
		t.Fatal("a model with window caches lists no window ring")
	}
	pagesFor := func(inFlight, extra, tokens int) []int {
		out := make([]int, len(shapes))
		for i, w := range shapes {
			if tokens >= 0 {
				out[i] = k.rules.WindowPagesPerRequest(w.Cache, w.EngineBlock, inFlight, extra, tokens)
			}
		}
		return out
	}
	for _, c := range []struct{ inFlight, tokens int }{{1, 4096}, {6, 4096}, {8192, 262144}, {1, 17}, {512, -1}} {
		got := k.SequenceBoundedBytesPages(pagesFor(c.inFlight, k.extraRetainedTokens(), c.tokens))
		want := k.sequenceBoundedBytes(k.cacheBoundedBytesUpTo(c.inFlight, k.extraRetainedTokens(), c.tokens))
		if got != want {
			t.Errorf("in flight %d, %d tokens seen: stated pages give %d bytes, the engine's rules %d",
				c.inFlight, c.tokens, got, want)
		}
	}
	more := pagesFor(1, 0, 4096)
	for i := range more {
		more[i] += 3
	}
	if k.SequenceBoundedBytesPages(more) <= k.SequenceBoundedBytesPages(pagesFor(1, 0, 4096)) {
		t.Error("stating more pages in every ring did not raise the bounded bytes")
	}
}
