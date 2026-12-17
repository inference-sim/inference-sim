package llmd

import (
	"testing"

	embed "github.com/llm-d/llm-d-router/blisembed"

	cengine "github.com/inference-sim/inference-sim/engines/vllm/core/runconfig"
	"github.com/inference-sim/inference-sim/sim/cluster"
)

// The canonicalizer remembers at least twice what the router's approximate prefix indexes can,
// counted in its own chains: 64 tokens unless the router takes KV events, then the engine's page
// (or a smaller precise producer's block). With llm-d's autoTune each endpoint's index holds its KV
// blocks of max(engine block, 64) tokens, so over 16-token blocks an entry is one 64-token chain and
// the capacity is the former 2 x the engines' blocks, over 256-token blocks it is four chains, and
// with KV events over 16-token pages it is four 16-token chains. Without an approximate index it
// keeps the former 2 x the engines' blocks.
func TestCanonCapacityCoversTheApproxPrefixIndexes(t *testing.T) {
	blocks := []int64{2132, 2132, 2132, 2132} // four engines of 2,132 KV blocks
	autoTune := embed.Requirements{ApproxPrefixIndexes: []embed.ApproxPrefixIndex{
		{Name: "approx", FollowsEndpoint: true, EntriesPerEndpoint: 31250, BlockTokens: 64, MinBlockTokens: 64}}}
	if got, want := canonCapacity(autoTune, blocks, 16, 64), 2*4*2132; got != want {
		t.Errorf("autoTune, 16-token blocks: %d chains, want %d (one 64-token chain an entry)", got, want)
	}
	if got, want := canonCapacity(autoTune, blocks, 256, 64), 2*4*2132*4; got != want {
		t.Errorf("autoTune, 256-token blocks: %d chains, want %d (four 64-token chains an entry)", got, want)
	}
	if got, want := canonCapacity(autoTune, blocks, 16, 16), 2*4*4*2132; got != want {
		t.Errorf("autoTune, KV events over 16-token pages: %d chains, want %d (four 16-token chains an entry)", got, want)
	}
	fixed := embed.Requirements{ApproxPrefixIndexes: []embed.ApproxPrefixIndex{
		{Name: "approx", EntriesPerEndpoint: 4000, BlockTokens: 128, MinBlockTokens: 64}}}
	if got, want := canonCapacity(fixed, blocks, 16, 64), 2*4*4000*2; got != want {
		t.Errorf("fixed: %d chains, want %d", got, want)
	}
	if got, want := canonCapacity(embed.Requirements{}, blocks, 16, 64), 2*4*2132; got != want {
		t.Errorf("no approximate index: %d chains, want the former %d", got, want)
	}
	small := embed.Requirements{ApproxPrefixIndexes: []embed.ApproxPrefixIndex{
		{Name: "approx", EntriesPerEndpoint: 10, BlockTokens: 64, MinBlockTokens: 64}}}
	if got, want := canonCapacity(small, blocks, 16, 64), 2*4*2132; got != want {
		t.Errorf("a small index: %d chains, want no less than the former %d", got, want)
	}
}

// Start sizes the canonicalizer from the default router's implicit approximate index (autoTune):
// one 64-token chain per engine block at 16 and 64-token blocks, four at 256, doubled.
func TestGateway_CanonCapacityFollowsTheDefaultRoutersIndex(t *testing.T) {
	for _, tc := range []struct {
		block  int64
		chains int // 64-token chains per engine block
	}{{16, 1}, {64, 1}, {256, 4}} {
		dep := testDeployment(4)
		editEngine(&dep, func(c *cengine.SimConfig) {
			c.KVCacheConfig = cengine.NewKVCacheConfig(10000, tc.block, 0, 0, 0, 0)
			c.BlockSizeTokens = tc.block
		})
		cs := newCluster(dep, cluster.NewSliceRequestSource(testRequests(1, 7, 500, 0)), nil)
		gw := New(Options{Model: "test-model"})
		cs.SetGateway(gw)
		if err := cs.Run(); err != nil {
			t.Fatalf("%d-token blocks: Run: %v", tc.block, err)
		}
		var kv int64
		for _, inst := range cs.Instances() {
			kv += inst.TotalKVBlocks()
		}
		if got, want := gw.canon.capacity, 2*int(kv)*tc.chains; got != want {
			t.Errorf("%d-token blocks: %d chains, want %d", tc.block, got, want)
		}
	}
}
