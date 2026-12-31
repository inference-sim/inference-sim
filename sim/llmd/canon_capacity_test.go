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
	pod := endpointCapacity{gpuBlocks: 2132}
	blocks := []endpointCapacity{pod, pod, pod, pod}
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

func TestCanonCapacityFollowsOffloadPerEndpoint(t *testing.T) {
	both := embed.ApproxPrefixIndex{FollowsEndpoint: true, FollowsHBM: true, FollowsOffload: true, MinBlockTokens: 64}
	hbm := both
	hbm.FollowsOffload = false
	cpu := both
	cpu.FollowsHBM = false
	fixed := embed.ApproxPrefixIndex{EntriesPerEndpoint: 10, BlockTokens: 128}
	// The four 64 GiB CPU tiers in #3159 each hold 524,288 tokens.
	pod := endpointCapacity{gpuBlocks: 832, offloadTokens: 524288}
	for _, tc := range []struct {
		name                     string
		indexes                  []embed.ApproxPrefixIndex
		endpoints                []endpointCapacity
		engineBlock, chainTokens int64
		want                     int
	}{
		{"four CPU tiers", []embed.ApproxPrefixIndex{both}, []endpointCapacity{pod, pod, pod, pod}, 64, 64, 65536},
		{"HBM only", []embed.ApproxPrefixIndex{hbm}, []endpointCapacity{pod}, 64, 64, 2 * 832},
		{"CPU only", []embed.ApproxPrefixIndex{cpu, fixed},
			[]endpointCapacity{{gpuBlocks: 100, offloadTokens: 90 * 64}}, 64, 64, 2 * (90 + 10*2)},
		{"larger tier per endpoint", []embed.ApproxPrefixIndex{both, fixed},
			[]endpointCapacity{{gpuBlocks: 100, offloadTokens: 512}, {gpuBlocks: 50, offloadTokens: 12800}},
			64, 64, 2 * (100 + 200 + 2*10*2)},
		{"whole router blocks in smaller chains", []embed.ApproxPrefixIndex{both},
			[]endpointCapacity{{gpuBlocks: 40, offloadTokens: 16016}}, 16, 16, 2 * 250 * 4},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := embed.Requirements{ApproxPrefixIndexes: tc.indexes}
			if got := canonCapacity(req, tc.endpoints, tc.engineBlock, tc.chainTokens); got != tc.want {
				t.Errorf("got %d chains, want %d", got, tc.want)
			}
		})
	}
}

// CPU configuration appears after the first step. The default router sees
// 1,000 chunks of 16 tokens on the primary tier, then sees them again on
// subsequent scrapes. A secondary tier leaves the CPU labels empty.
func TestGateway_CanonCapacityGrowsOnTheFirstOffloadScrape(t *testing.T) {
	dep := testDeployment(1)
	editEngine(&dep, func(c *cengine.SimConfig) { c.KVCacheConfig = cengine.NewKVCacheConfig(40, 16, 0, 0, 0, 0) })
	extra := "enable_scale_out: true\n" +
		"placement: {hardware: H100, tensor: 1, ranks_per_node: 8, nodes: 1}\n" +
		"kv_offload: {connector: OffloadingConnector, spec: TieringOffloadingSpec, cpu_bytes: 4096000, bytes_per_block: 4096, " +
		"secondary_tiers: [{type: fs, root_dir: /mnt, device_class: nvme_gen4}]}\n"
	dep.NewEngine = compatEngineFactoryStating(false, pdTicks, extra)
	cs := newCluster(dep, cluster.NewSliceRequestSource(testRequests(3, 7, 500000, 0)), nil)
	gw := New(Options{Model: "test-model"})
	var limits []int
	gw.observe = func(kind, _ string) {
		if kind == "request" {
			limits = append(limits, gw.canon.capacity)
		}
	}
	cs.SetGateway(gw)
	if err := cs.Run(); err != nil {
		t.Fatal(err)
	}
	if want := []int{2 * 39, 2 * 250, 2 * 250}; !slices.Equal(limits, want) {
		t.Errorf("canonicalizer limits at the three requests = %v, want %v", limits, want)
	}
}

// The GPU floor covers both ranks, but a replica behind one endpoint has
// only one approximate index. Its second rank adds no separate HBM index.
func TestGateway_CanonCapacityCountsOneOffloadIndexPerReplica(t *testing.T) {
	dep := testDeployment(2)
	dep.DPLockstepRanks = 2
	editEngine(&dep, func(c *cengine.SimConfig) { c.KVCacheConfig = cengine.NewKVCacheConfig(40, 16, 0, 0, 0, 0) })
	cs := newCluster(dep, cluster.NewSliceRequestSource(nil), nil)
	gw := New(Options{Model: "test-model"})
	if err := gw.Start(cs); err != nil {
		t.Fatal(err)
	}
	defer gw.Stop()
	if got, want := gw.canon.capacity, 2*2*39; got != want {
		t.Fatalf("initial capacity = %d, want %d", got, want)
	}
	gw.observeOffloadCapacity(cs.Instances()[0].ID(), 16000)
	if got, want := gw.canon.capacity, 2*250; got != want {
		t.Errorf("capacity after offload scrape = %d, want %d", got, want)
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

// When a second pod joins, its GPU index adds to the first pod's reported
// CPU tier. A later scrape updates just the second pod's contribution.
func TestGateway_ScaleUpKeepsReportedOffloadCapacity(t *testing.T) {
	dep := canonScaleDeployment(64)
	cs := newCluster(dep, cluster.NewSliceRequestSource(nil), nil)
	gw := New(Options{Model: "test-model"})
	cs.SetGateway(gw)
	if err := gw.Start(cs); err != nil {
		t.Fatal(err)
	}
	defer gw.Stop()
	gpu := gw.canon.capacity
	const cpu = 2 * 250 // 16,000 tokens in 64-token blocks, doubled
	gw.observeOffloadCapacity(cs.Instances()[0].ID(), 16000)
	if err := cluster.NewDirectActuator(cs).Apply([]cluster.ScaleDecision{{
		ModelID: dep.Model, Variant: cluster.NewVariantSpec("H100", 1), Delta: 1,
	}}); err != nil {
		t.Fatal(err)
	}
	if got, want := gw.canon.capacity, cpu+gpu; got != want {
		t.Fatalf("capacity after scale-up = %d, want %d", got, want)
	}
	gw.observeOffloadCapacity(cs.Instances()[1].ID(), 16000)
	if got, want := gw.canon.capacity, 2*cpu; got != want {
		t.Errorf("capacity after second pod's scrape = %d, want %d", got, want)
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
