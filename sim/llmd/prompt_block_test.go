package llmd

import (
	"slices"
	"testing"

	embed "github.com/llm-d/llm-d-router/blisembed"

	"github.com/inference-sim/inference-sim/sim"
)

// A router that indexes no KV events hashes a prompt at its own granularity, whatever page the
// engine is paged at. A router that indexes them must report the engine's original page size.
func TestRouterPromptHashingGranularityIsTheRoutersOwnUnlessItIndexesKVEvents(t *testing.T) {
	for _, page := range []int{1, 16, 64, 256} {
		if got := promptPageSize(false, page); got != routerDefaultBlockSizeTokens {
			t.Errorf("engine page %d, no KV events: the router hashes at %d, want its own %d", page, got, routerDefaultBlockSizeTokens)
		}
		if got := promptPageSize(true, page); got != page {
			t.Errorf("engine page %d, KV events indexed: the router hashes at %d, want the engine's page", page, got)
		}
	}
}

// Hashing at the router's granularity does not hash token by token for an engine paged at one token:
// a long prompt is cut in blocks of the router's size, not in as many blocks as it has tokens.
func TestAPromptIsHashedInBlocksOfTheRoutersGranularityNotOneTokenEach(t *testing.T) {
	prompt := make([]sim.TokenID, 4096)
	for i := range prompt {
		prompt[i] = sim.TokenID(i)
	}
	c := newPromptCanon(1, promptPageSize(false, 1), 1<<16)
	c.canonical(prompt)
	if want := (len(prompt) + routerDefaultBlockSizeTokens - 1) / routerDefaultBlockSizeTokens; len(c.chains) != want {
		t.Errorf("a %d-token prompt made %d chains, want %d", len(prompt), len(c.chains), want)
	}
}

// Each engine page still has one hash. A child stored in a later batch must continue
// its parent's last producer key, including the adapter identity of the first page.
func TestPrecisePrefix_StoresPreservePagesAndSharedKeys(t *testing.T) {
	c := newPromptCanon(1, 12, 12, embed.PrefixIndex{BlockSize: 4}, embed.PrefixIndex{BlockSize: 6})
	g := &Gateway{canon: c}
	prompt := tokens(24, 1)
	root := identityRoot("adapter", nil)
	want := c.canonicalSession(root, "session", prompt)
	first := sim.KVEvent{Hash: "1", Tokens: prompt[:12], LoRAName: "adapter"}
	second := sim.KVEvent{Hash: "2", Parent: "1", Tokens: prompt[12:], LoRAName: "adapter"}
	chains := map[string]*engineChain{}
	var parent uint64
	for i, e := range []sim.KVEvent{first, second} {
		evs := chainEvents(chains, []sim.KVEvent{e})
		if err := c.pinBlock(evs[0], 12); err != nil {
			t.Fatal(err)
		}
		batch := g.kvEventBatch(0, 12, evs)
		store := batch.Events[0].(embed.BlockStored)
		if store.BlockSize != 12 || len(store.Hashes) != 1 || store.Parent != parent ||
			!slices.Equal(store.Tokens, want[i*12:(i+1)*12]) {
			t.Fatalf("page %d: unexpected store %+v", i, store)
		}
		parent = store.Hashes[0]
	}
	for _, shared := range []int{4, 6, 16, 18} {
		other := slices.Clone(prompt)
		other[shared]++
		if got := c.canonicalUnder(root, other); !slices.Equal(got[:shared], want[:shared]) {
			t.Errorf("lost the %d-token shared prefix", shared)
		}
	}
}

// Two pages share one producer key. Dropping one copy of a page must keep
// all of its keys, and dropping the last copy must release only its own keys.
func TestPrecisePrefix_PinsSharedKeysUntilTheLastRemoval(t *testing.T) {
	c := newPromptCanon(1, 4, 2, embed.PrefixIndex{BlockSize: 2})
	a := []sim.TokenID{1, 2, 3, 4}
	b := []sim.TokenID{1, 2, 5, 6}
	ha, hb := hashBlock("", a), hashBlock("", b)
	before := c.canonical(a)
	for _, e := range []sim.KVEvent{
		{Hash: ha, Tokens: a},
		{Hash: ha, Tokens: a}, // a second pod stores the same GPU page
		{Hash: ha, Tier: "cpu"},
		{Hash: hb, Tokens: b},
	} {
		if err := c.pinBlock(e, 4); err != nil {
			t.Fatal(err)
		}
	}
	churn := func() []uint32 {
		c.canonical([]sim.TokenID{9, 8, 7, 6, 5, 4})
		return c.canonical(a)
	}
	for remaining := 2; remaining > 0; remaining-- {
		c.unpinBlock(ha)
		if got := churn(); !slices.Equal(got, before) {
			t.Fatalf("%d copies remain, but the page's tokens changed from %v to %v", remaining, before, got)
		}
	}
	c.unpinBlock(ha)
	if got := churn(); !slices.Equal(got[:2], before[:2]) || slices.Equal(got[2:], before[2:]) {
		t.Fatalf("only the shared key should survive the last copy of the first page: %v -> %v", before, got)
	}
	// A pod with smaller pages stores the shared key as a page of its own.
	small := sim.KVEvent{Hash: hashBlock("", a[:2]), Tokens: a[:2]}
	if err := c.pinBlock(small, 2); err != nil {
		t.Fatal(err)
	}
	c.unpinBlock(hb)
	if got := churn(); !slices.Equal(got[:2], before[:2]) {
		t.Fatalf("removing the larger pages released the smaller page: %v -> %v", before, got)
	}
	c.unpinBlock(small.Hash)
	if got := churn(); slices.Equal(got[:2], before[:2]) {
		t.Errorf("the shared key survived churn after all pages were removed: %v -> %v", before, got)
	}
}

// A location-only update cannot supply the canonical parent for a child store.
func TestPrecisePrefix_ChildNeedsTheParentTokens(t *testing.T) {
	c := newPromptCanon(1, 4, 2, embed.PrefixIndex{BlockSize: 2})
	if err := c.pinBlock(sim.KVEvent{Hash: "parent", Tier: "cpu"}, 4); err != nil {
		t.Fatal(err)
	}
	child := sim.KVEvent{Hash: "child", Parent: "parent", Tokens: tokens(4, 2)}
	if err := c.pinBlock(child, 4); err == nil {
		t.Fatal("accepted a child without its parent's tokens")
	}
	if err := c.pinBlock(sim.KVEvent{Hash: "parent", Tokens: tokens(4, 1)}, 4); err != nil {
		t.Fatal(err)
	}
	if err := c.pinBlock(child, 4); err != nil {
		t.Fatalf("the parent now has tokens: %v", err)
	}
}
