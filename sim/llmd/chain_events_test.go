package llmd

import (
	"strconv"
	"testing"

	"github.com/inference-sim/inference-sim/sim"
)

// A vLLM engine keys its blocks by its own 64-bit hashes, in decimal. chainEvents maps
// each to the prefix chain the canonicalizer keyed the same block of the prompt by, so a block the
// engine cached from a prompt names the chain the router was shown (canonicalBlock). Removals
// resolve to the chain of the store they undo, and the mapping goes with the last store.
func TestEngineKeyedEventsNameThePromptsChains(t *testing.T) {
	const bs = 4
	prompt := make([]sim.TokenID, 3*bs)
	for i := range prompt {
		prompt[i] = sim.TokenID(100 + i)
	}
	var want []string
	chain := ""
	for s := 0; s < len(prompt); s += bs {
		chain = hashBlock(chain, prompt[s:s+bs])
		want = append(want, chain)
	}
	key := func(i int) string { return strconv.Itoa(7000 + i) }
	var stores []sim.KVEvent
	for i := 0; i < 3; i++ {
		e := sim.KVEvent{Hash: key(i), Tokens: prompt[i*bs : (i+1)*bs]}
		if i > 0 {
			e.Parent = key(i - 1)
		}
		stores = append(stores, e)
	}
	chains := map[string]*engineChain{}
	got := chainEvents(chains, stores)
	for i, e := range got {
		if e.Hash != want[i] {
			t.Fatalf("block %d names chain %s, want the prompt's %s", i, e.Hash, want[i])
		}
		if i > 0 && e.Parent != want[i-1] {
			t.Fatalf("block %d's parent is %s, want %s", i, e.Parent, want[i-1])
		}
	}
	// The same block stored twice (a recompute), then removed once: it stays mapped until its
	// second removal.
	chainEvents(chains, stores[2:3])
	rm := chainEvents(chains, []sim.KVEvent{{Removed: true, Hash: key(2)}})
	if rm[0].Hash != want[2] || chains[key(2)] == nil {
		t.Fatalf("first removal: %+v, mapped %v", rm[0], chains[key(2)] != nil)
	}
	chainEvents(chains, []sim.KVEvent{{Removed: true, Hash: key(2)}})
	if chains[key(2)] != nil {
		t.Fatal("the block is still mapped after its last store was removed")
	}
	// A compatibility engine's events are BLIS chain hashes already: passed through.
	compat := []sim.KVEvent{{Hash: want[0], Tokens: prompt[:bs]}}
	if out := chainEvents(map[string]*engineChain{}, compat); out[0].Hash != want[0] {
		t.Fatalf("a chain-keyed event was rewritten to %s", out[0].Hash)
	}
}

// A location-only offload store (Tier set, no tokens) for a hash the router has no chain for must be
// dropped, not mapped to a chain invented from no tokens: that bogus chain, shared by every such
// block, would be reused by a later GPU store of the hash (#3085, review kalantar). A GPU store must
// always name hashBlock(parent chain, its tokens).
func TestLocationOnlyStoreForAnUnmappedHashDoesNotPoisonTheChain(t *testing.T) {
	tokens := []sim.TokenID{1, 2, 3, 4}
	want := hashBlock("", tokens) // the chain the block's own tokens name
	chains := map[string]*engineChain{}
	h := "111"
	gpuStore := sim.KVEvent{Hash: h, Tokens: tokens}

	chainEvents(chains, []sim.KVEvent{gpuStore})                      // block enters the GPU cache
	chainEvents(chains, []sim.KVEvent{{Removed: true, Hash: h}})      // GPU evicts it; the mapping is dropped
	cpu := chainEvents(chains, []sim.KVEvent{{Hash: h, Tier: "cpu"}}) // its CPU store arrives after, unmapped
	if len(cpu) != 0 {
		t.Errorf("an unmapped location-only store was published as %+v, want it unpublished", cpu)
	}
	if chains[h] == nil || chains[h].chain != "" {
		t.Fatalf("the location-only store should hold a chainless placeholder, got %+v", chains[h])
	}

	out := chainEvents(chains, []sim.KVEvent{gpuStore}) // the block is cached again
	if out[0].Hash != want {
		t.Fatalf("the GPU store names chain %s, want its tokens' chain %s (a bogus chain was reused)", out[0].Hash, want)
	}

	// A removal of a location-only store that was dropped (its hash never mapped) is skipped, not a
	// panic.
	if rm := chainEvents(map[string]*engineChain{}, []sim.KVEvent{{Removed: true, Hash: "999", Tier: "cpu"}}); len(rm) != 0 {
		t.Errorf("an unmapped tier removal was published as %+v, want it skipped", rm)
	}
}

// A removal publishes on its own tier only, so a cpu removal cannot use up a GPU store's pin
// (#3085, review kalantar). A hash whose cpu store arrived unmapped (never indexed) then got a GPU
// store: the cpu removal publishes nothing, and the GPU removal still publishes exactly one gpu
// removal — the router keeps no stale gpu entry.
func TestTierRemovalDoesNotConsumeAGPUStorePin(t *testing.T) {
	tokens := []sim.TokenID{1, 2, 3, 4}
	chainX := hashBlock("", tokens)
	chains := map[string]*engineChain{}
	h := "222"

	chainEvents(chains, []sim.KVEvent{{Hash: h, Tier: "cpu"}})           // unmapped: placeholder, unpublished
	gpu := chainEvents(chains, []sim.KVEvent{{Hash: h, Tokens: tokens}}) // names the chain, published on ""
	if len(gpu) != 1 || gpu[0].Hash != chainX || gpu[0].Tier != "" {
		t.Fatalf("GPU store published %+v, want one store of %s on the GPU tier", gpu, chainX)
	}
	if rm := chainEvents(chains, []sim.KVEvent{{Removed: true, Hash: h, Tier: "cpu"}}); len(rm) != 0 {
		t.Errorf("the cpu removal published %+v, want nothing: no cpu store was indexed", rm)
	}
	gpuRm := chainEvents(chains, []sim.KVEvent{{Removed: true, Hash: h}})
	if len(gpuRm) != 1 || gpuRm[0].Tier != "" || !gpuRm[0].Removed || gpuRm[0].Hash != chainX {
		t.Fatalf("GPU removal published %+v, want exactly one removal of %s on the GPU tier", gpuRm, chainX)
	}
	if chains[h] != nil {
		t.Errorf("the mapping is still present after every holder was removed: %+v", chains[h])
	}
}
