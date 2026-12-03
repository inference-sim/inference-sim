package llmd

import (
	"testing"

	"github.com/inference-sim/inference-sim/sim"
)

// A router that indexes no KV events hashes a prompt at its own granularity, whatever page the
// engine is paged at; one that does uses the engine's page, because its keys must be the engine's blocks.
func TestRouterPromptHashingGranularityIsTheRoutersOwnUnlessItIndexesKVEvents(t *testing.T) {
	for _, page := range []int{1, 16, 64, 256} {
		if got := promptBlockSize(false, page); got != routerDefaultBlockSizeTokens {
			t.Errorf("engine page %d, no KV events: the router hashes at %d, want its own %d", page, got, routerDefaultBlockSizeTokens)
		}
		if got := promptBlockSize(true, page); got != page {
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
	c := newPromptCanon(1, promptBlockSize(false, 1), 1<<16)
	c.canonical(prompt)
	if want := (len(prompt) + routerDefaultBlockSizeTokens - 1) / routerDefaultBlockSizeTokens; len(c.chains) != want {
		t.Errorf("a %d-token prompt made %d chains, want %d", len(prompt), len(c.chains), want)
	}
}
