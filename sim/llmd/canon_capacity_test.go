package llmd

import (
	"slices"
	"testing"

	embed "github.com/llm-d/llm-d-router/blisembed"

	cengine "github.com/inference-sim/inference-sim/engines/vllm/core/runconfig"
	"github.com/inference-sim/inference-sim/sim"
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

// Start with one pod and leave room for three more on the same node.
func canonScaleDeployment(block int64) cluster.DeploymentConfig {
	dep := testDeployment(1)
	editEngine(&dep, func(c *cengine.SimConfig) {
		c.KVCacheConfig = cengine.NewKVCacheConfig(32, block, 0, 0, 0, 0)
	})
	dep.NodePools = []cluster.NodePoolConfig{{Name: "p", GPUType: "H100", GPUsPerNode: 4, InitialNodes: 1, MaxNodes: 1, GPUMemoryGiB: 80}}
	return dep
}

// A turn before scale-up and its follow-up must show the router the same prefix.
// Nine intervening prompts introduce 72 chains, more than one pod's capacity
// but fewer than the four pods' combined index entries.
func TestGateway_ScaleUpPreservesPromptPrefixes(t *testing.T) {
	dep := canonScaleDeployment(64)
	dep.InstanceLifecycle.WarmStartInitialInstances = true
	dep.InstanceLifecycle.LoadingDelay = cluster.DelaySpec{Mean: 0.01}
	reqs := testRequests(11, 7, 100000, 0)
	for i, r := range reqs {
		r.InputTokens = make([]sim.TokenID, 512)
		r.InputTokens[0] = sim.TokenID(i)
		r.OutputTokens = r.OutputTokens[:1]
	}
	first, follow := reqs[0], reqs[len(reqs)-1]
	first.SessionID, follow.SessionID = "chat", "chat"
	follow.InputTokens = append(slices.Clone(first.InputTokens), 1)

	cs := newCluster(dep, cluster.NewSliceRequestSource(reqs), nil)
	gw := New(Options{Model: "test-model"})
	cs.SetGateway(gw)
	var before, after []uint32
	gw.observe = func(kind, id string) {
		if kind == "request" {
			switch id {
			case first.ID:
				before = slices.Clone(gw.flights[id].prompt)
			case follow.ID:
				after = slices.Clone(gw.flights[id].prompt)
			}
		}
	}
	cs.Schedule(50000, cluster.PriorityGatewayBackground, false, func() {
		if len(before) == 0 {
			t.Fatal("scale-up preceded the first turn")
		}
		if err := cluster.NewDirectActuator(cs).Apply([]cluster.ScaleDecision{{
			ModelID: dep.Model, Variant: cluster.NewVariantSpec("H100", 1), Delta: 3,
		}}); err != nil {
			t.Fatal(err)
		}
	})
	if err := cs.Run(); err != nil {
		t.Fatal(err)
	}
	if got := cs.AggregatedMetrics().CompletedRequests; got != len(reqs) {
		t.Fatalf("completed %d of %d requests", got, len(reqs))
	}
	if len(after) <= len(before) || !slices.Equal(before, after[:len(before)]) {
		t.Error("the router saw different tokens for the same prefix after scale-up")
	}
}

// The peak number of live pods bounds the capacity even when old pods remain
// in the cluster's history. Each index entry spans four 64-token chains here.
func TestGateway_CanonCapacityAcrossPodReplacement(t *testing.T) {
	for _, override := range []int{0, 7} {
		dep := canonScaleDeployment(256)
		cs := newCluster(dep, cluster.NewSliceRequestSource(nil), nil)
		gw := New(Options{Model: "test-model"})
		gw.canonCapacity = override
		cs.SetGateway(gw)
		if err := gw.Start(cs); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(gw.Stop)
		act := cluster.NewDirectActuator(cs)
		one := gw.canon.capacity
		for _, step := range []struct{ delta, peak int }{
			{2, 3},  // grow from one to three
			{0, 3},  // repeat a lifecycle notification
			{-2, 3}, // drain two idle pods
			{1, 3},  // replace one, still below the peak
			{2, 4},  // exceed the previous peak
		} {
			if step.delta == 0 {
				pods := cs.Instances()
				gw.OnInstanceChange(pods[len(pods)-1])
			} else if err := act.Apply([]cluster.ScaleDecision{{
				ModelID: dep.Model, Variant: cluster.NewVariantSpec("H100", 1), Delta: step.delta,
			}}); err != nil {
				t.Fatal(err)
			}
			want := step.peak * one
			if override > 0 {
				want = override
			}
			if got := gw.canon.capacity; got != want {
				t.Errorf("override %d, delta %+d, peak %d: got %d chains, want %d", override, step.delta, step.peak, got, want)
			}
		}
	}
}
