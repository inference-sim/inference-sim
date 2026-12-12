package llmd

import (
	"testing"

	embed "github.com/llm-d/llm-d-router/blisembed"
)

// The canonicalizer remembers at least twice what the router's approximate prefix indexes can: with
// llm-d's autoTune, each endpoint's KV blocks of 64-token entries (four 16-token engine blocks
// each), so 4 x the engines' blocks, doubled. Without an approximate index it keeps the former
// 2 x the engines' blocks.
func TestCanonCapacityCoversTheApproxPrefixIndexes(t *testing.T) {
	blocks := []int64{2132, 2132, 2132, 2132} // four A30 engines' KV blocks of 16 tokens
	autoTune := embed.Requirements{ApproxPrefixIndexes: []embed.ApproxPrefixIndex{
		{Name: "approx", FollowsEndpoint: true, EntriesPerEndpoint: 31250, BlockTokens: 64, MinBlockTokens: 64}}}
	if got, want := canonCapacity(autoTune, blocks, 16), 2*4*4*2132; got != want {
		t.Errorf("autoTune: %d chains, want %d (8 x the engines' 8528 blocks)", got, want)
	}
	fixed := embed.Requirements{ApproxPrefixIndexes: []embed.ApproxPrefixIndex{
		{Name: "approx", EntriesPerEndpoint: 1000, BlockTokens: 128, MinBlockTokens: 64}}}
	if got, want := canonCapacity(fixed, blocks, 16), 2*4*1000*8; got != want {
		t.Errorf("fixed: %d chains, want %d", got, want)
	}
	if got, want := canonCapacity(embed.Requirements{}, blocks, 16), 2*4*2132; got != want {
		t.Errorf("no approximate index: %d chains, want the former %d", got, want)
	}
	small := embed.Requirements{ApproxPrefixIndexes: []embed.ApproxPrefixIndex{
		{Name: "approx", EntriesPerEndpoint: 10, BlockTokens: 64, MinBlockTokens: 64}}}
	if got, want := canonCapacity(small, blocks, 16), 2*4*2132; got != want {
		t.Errorf("a small index: %d chains, want no less than the former %d", got, want)
	}
}
