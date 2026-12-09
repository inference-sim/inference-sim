// Original to this repository: inference-sim#2922. The offload-tier copies of an external
// data-parallel group: the group's lockstep steps start CPU-tier stores and loads (vLLM's
// OffloadingConnector, one per rank), which the leader's step must start as the collapsed driver
// starts them. A copy left unstarted never lands, the rank's scheduler keeps the finished request
// waiting for its store, and the group dummy-steps forever: a run that never ends.

package sim

import (
	"fmt"
	"maps"
	"slices"
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm/dprankview"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
)

// externalOffloadDPGroup builds a dp-rank external-balancing vLLM group whose every rank runs an
// OffloadingConnector beside a CPU tier, at a fixed step price. The GPU cache is too small to keep
// one prompt past the next, so a repeated prompt is served from the CPU tier.
func externalOffloadDPGroup(t *testing.T, dp int, async bool) *vllm.DPGroup {
	t.Helper()
	src := fmt.Sprintf("block_size: 16\nmax_num_seqs: 8\nmax_num_batched_tokens: 256\nmax_model_len: 160\n"+
		"num_gpu_blocks: 12\nasync_scheduling: %t\npipeline_parallel_size: 1\n"+
		"enable_prefix_caching: true\ndata_parallel_size: %d\ndata_parallel_external_lb: true\n"+
		"placement: {hardware: H100, tensor: 1, ranks_per_node: 8, nodes: 1}\n"+
		"kv_offload: {connector: OffloadingConnector, cpu_bytes: 819200, bytes_per_block: 4096}\n", async, dp)
	var n yaml.Node
	if err := yaml.Unmarshal([]byte(src), &n); err != nil {
		t.Fatal(err)
	}
	f := vllm.Factory{Pricer: func(engine.Spec) (vllm.Pricer, error) { return vllm.FixedPricer(100), nil }}
	eng, err := f.New(engine.Spec{Kind: vllm.Kind, UpstreamVersion: vllm.Version, Config: *n.Content[0]})
	if err != nil {
		t.Fatalf("building the external offloading dp=%d group: %v", dp, err)
	}
	g, ok := eng.(*vllm.DPGroup)
	if !ok {
		t.Fatalf("built %T, want a *DPGroup", eng)
	}
	return g
}

// TestExternalDP_GroupTierCopiesLandAndTheGroupGoesIdle pins inference-sim#2922: every CPU-tier copy
// an external group's steps start is started and lands, every request each rank serves completes,
// and once they have the group asks for no further step, so the run ends. Copies land through the
// host's tier path (OnTierPriced, then TierLanded at a fixed 100 us), as the cluster runs them. The
// unfixed leader started only P/D pulls from a group step, so no store ever landed and the group
// kept stepping dummy batches: the pump below never drained.
func TestExternalDP_GroupTierCopiesLandAndTheGroupGoesIdle(t *testing.T) {
	for _, async := range []bool{false, true} {
		t.Run(fmt.Sprintf("async=%t", async), func(t *testing.T) {
			const dp = 2
			g := externalOffloadDPGroup(t, dp, async)
			views := dprankview.NewEndpointViews(g)
			drivers := make([]*EngineDriver, len(views))
			for k, v := range views {
				drivers[k] = NewEngineDriver(v, EngineDriverConfig{Horizon: 1 << 40, Environment: tierEnv(100)})
			}
			for k := range drivers {
				drivers[k].JoinGroup(drivers[0], k)
			}

			// The host's tier path: a copy starts when its driver hands it over and lands 100 us later.
			type landing struct {
				d  *EngineDriver
				id engine.TransferID
				at int64
			}
			var pending []landing
			started, landed := map[engine.TransferID]bool{}, map[engine.TransferID]bool{}
			// startAt is when each copy started moving; stepEnd is when the forward pass of the real
			// step that started it ends, read off the leader's in-flight steps after each event.
			startAt, stepEnd := map[engine.TransferID]int64{}, map[engine.TransferID]int64{}
			noteSteps := func() {
				for _, gb := range drivers[0].groupInFlight {
					for _, tr := range gb.b.TransfersStarted {
						if _, seen := stepEnd[tr.ID]; tr.Tier != "" && !seen {
							stepEnd[tr.ID] = gb.end
						}
					}
				}
			}
			for _, d := range drivers {
				d.OnTierPriced = func(id engine.TransferID, _ kernel.TransferDemand, at int64) {
					if started[id] {
						t.Fatalf("tier copy %d started twice", id)
					}
					started[id], startAt[id] = true, at
					pending = append(pending, landing{d: d, id: id, at: at + 100})
				}
			}

			// Prompts repeat on their rank after another prompt has passed through its small GPU
			// cache, so the CPU tier is written and then read back. Request i goes to rank i%dp.
			var reqs []*Request
			at := int64(0)
			for i, name := range []string{"a", "b", "c", "d", "a2", "b2", "e", "f", "a3", "b3"} {
				base, n := 100000*(i+1), 96
				switch name[0] {
				case 'a':
					base = 1000
				case 'b':
					base = 2000
				}
				in := make([]TokenID, 0, n+1)
				for k := 0; k < n; k++ {
					in = append(in, TokenID(base+k))
				}
				in = append(in, TokenID(i))
				r := &Request{ID: name, InputTokens: in, OutputTokens: tokens(3), ArrivalTime: at}
				r.MaxOutputLen = len(r.OutputTokens)
				reqs = append(reqs, r)
				drivers[i%dp].InjectArrivalAt(r, at)
				at += 3000
			}

			// The earliest of the drivers' events and the copies' landings, a landing first on a tie
			// (the cluster's own events run before an instance's at one instant).
			drained := false
			for range 200_000 {
				best, bt := -1, int64(0)
				for j, d := range drivers {
					if d.HasPendingEvents() {
						if tt := d.PeekNextEventTime(); best == -1 || tt < bt {
							best, bt = j, tt
						}
					}
				}
				li := -1
				for j, l := range pending {
					if li == -1 || l.at < pending[li].at {
						li = j
					}
				}
				if li >= 0 && (best == -1 || pending[li].at <= bt) {
					l := pending[li]
					pending = append(pending[:li], pending[li+1:]...)
					landed[l.id] = true
					l.d.TierLanded(l.id, l.at)
					noteSteps()
					continue
				}
				if best == -1 {
					drained = true
					break
				}
				drivers[best].ProcessNextEvent()
				noteSteps()
			}
			if !drained {
				t.Fatalf("the group never went idle: %d tier copies started, %d landed; the run would not end",
					len(started), len(landed))
			}
			if len(started) == 0 {
				t.Fatal("no tier copy started: the CPU tier was not exercised")
			}
			if len(landed) != len(started) {
				t.Errorf("%d tier copies started, %d landed", len(started), len(landed))
			}
			// The worker submits a step's copies after its forward pass, so a copy a real step started
			// moves no earlier than that step's end, as on the collapsed driver (startTierTransfer).
			if len(stepEnd) == 0 {
				t.Fatal("no real step started a tier copy: the copies' start was not exercised")
			}
			for _, id := range slices.Sorted(maps.Keys(stepEnd)) {
				if at, ok := startAt[id]; !ok || at < stepEnd[id] {
					t.Errorf("tier copy %d started at %d (started %t), before its step's forward pass ended at %d", id, at, ok, stepEnd[id])
				}
			}
			for i, r := range reqs {
				if r.State != StateCompleted || r.GeneratedTokens != len(r.OutputTokens) {
					t.Errorf("request %s (rank %d) ended %q with %d of %d tokens, want completed",
						r.ID, i%dp, r.State, r.GeneratedTokens, len(r.OutputTokens))
				}
			}
			// Each rank's report states the prompt tokens its CPU tier served: a repeat finds the
			// stores of its earlier prompt landed.
			for k, d := range drivers {
				if d.Metrics.CPUTierHitTokens == 0 {
					t.Errorf("rank %d served no prompt tokens from its CPU tier: its stores never landed", k)
				}
			}
		})
	}
}
