// Original to this repository: H2 of the DP external load-balancing RFC (inference-sim#2699).
// Driver-level pins for the rewritten leader step: one leader drives the shared group's lockstep
// steps in flight (BC-H2-2, BC-H2-5), the member drivers never step one of their own, and every
// request a rank serves completes with the output the workload fixed (BC-H2-4 / INV-1). The engine
// is a real vLLM external data-parallel group behind the dprankview views, as the build site wires
// it; the test stands in for the cluster's event loop with a minimal earliest-event driver pump.

package sim

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm/dprankview"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// externalDPGroupEngine builds a dp-rank external-balancing vLLM group at a fixed step price.
func externalDPGroupEngine(t *testing.T, dp int) *vllm.DPGroup {
	return externalDPGroupEngineAsync(t, dp, false)
}

// externalDPGroupEngineAsync builds the group with async scheduling on or off. With async on each
// rank's batch queue holds two steps (InFlightLimit 2), so the leader keeps two lockstep steps in
// flight -- the in-flight path BC-H2-5 is about; with it off, one.
func externalDPGroupEngineAsync(t *testing.T, dp int, async bool) *vllm.DPGroup {
	t.Helper()
	src := fmt.Sprintf("block_size: 16\nmax_num_seqs: 8\nmax_num_batched_tokens: 256\nmax_model_len: 512\n"+
		"num_gpu_blocks: 400\nasync_scheduling: %t\npipeline_parallel_size: 1\n"+
		"enable_prefix_caching: true\ndata_parallel_size: %d\ndata_parallel_external_lb: true\n", async, dp)
	var n yaml.Node
	if err := yaml.Unmarshal([]byte(src), &n); err != nil {
		t.Fatal(err)
	}
	f := vllm.Factory{Pricer: func(engine.Spec) (vllm.Pricer, error) { return vllm.FixedPricer(100), nil }}
	eng, err := f.New(engine.Spec{Kind: vllm.Kind, UpstreamVersion: vllm.Version, Config: *n.Content[0]})
	if err != nil {
		t.Fatal(err)
	}
	g, ok := eng.(*vllm.DPGroup)
	if !ok {
		t.Fatalf("a dp=%d external engine is %T, not a *DPGroup", dp, eng)
	}
	return g
}

// externalDPDrivers wraps g's per-rank views in drivers and joins them into one group, rank 0 the
// leader, as sim/cluster's buildDPReplicas does for an external shared-group replica.
func externalDPDrivers(t *testing.T, g *vllm.DPGroup) []*EngineDriver {
	t.Helper()
	views := dprankview.NewEndpointViews(g)
	drivers := make([]*EngineDriver, len(views))
	for k, v := range views {
		drivers[k] = NewEngineDriver(v, EngineDriverConfig{Horizon: 1 << 60})
	}
	for k := range drivers {
		drivers[k].JoinGroup(drivers[0], k)
	}
	return drivers
}

// TestLeaderDrivesGroupInFlightMembersNeverStep pins BC-H2-2 and BC-H2-5: the rewritten leader
// step keeps each lockstep step in flight on the leader driver alone, and the member drivers never
// schedule a group step of their own (their groupInFlight stays empty). Every request routed to a
// rank completes with the workload's output (BC-H2-4 / INV-1), and the per-request output matches a
// direct leaderless engine loop over an identically-assigned group (the leader path does not
// corrupt the engine's own result).
func TestLeaderDrivesGroupInFlightMembersNeverStep(t *testing.T) {
	const dp = 4
	g := externalDPGroupEngine(t, dp)
	drivers := externalDPDrivers(t, g)

	// Distinct prompts, assigned round-robin to the endpoints: request i goes to rank i%dp.
	const n = 24
	reqs := make([]*Request, n)
	for i := range reqs {
		r := &Request{ID: fmt.Sprintf("r%d", i), InputTokens: tokens(20 + i), OutputTokens: tokens(3 + i%4),
			ArrivalTime: int64(i * 10)}
		r.MaxOutputLen = len(r.OutputTokens)
		reqs[i] = r
		drivers[i%dp].InjectArrivalAt(r, r.ArrivalTime)
	}

	// Watch the members' in-flight depth across the whole run: a member that ever stepped the group
	// would hold a batch here.
	memberStepped := false
	checkMembers := func() {
		for _, m := range drivers[1:] {
			if len(m.groupInFlight) != 0 {
				memberStepped = true
			}
		}
	}
	for range 1_000_000 {
		best := -1
		var bt int64
		for i, d := range drivers {
			if !d.HasPendingEvents() {
				continue
			}
			if t := d.PeekNextEventTime(); best == -1 || t < bt {
				best, bt = i, t
			}
		}
		if best == -1 {
			break
		}
		drivers[best].ProcessNextEvent()
		checkMembers()
	}

	if memberStepped {
		t.Error("a member driver held an in-flight group step; only the leader (rank 0) may step the shared group")
	}
	for i, r := range reqs {
		if r.State != StateCompleted {
			t.Errorf("request %s (rank %d) ended in state %q, not completed", r.ID, i%dp, r.State)
			continue
		}
		if want := len(r.OutputTokens); r.GeneratedTokens != want {
			t.Errorf("request %s generated %d tokens, want %d (the workload's output)", r.ID, r.GeneratedTokens, want)
		}
	}

	// The leader path's per-request output must equal a direct leaderless engine loop's over an
	// identically-assigned fresh group: the leader step reproduces the engine's own result.
	want := directLoopOutputs(t, dp, n)
	for _, r := range reqs {
		if got, ok := want[r.ID]; !ok || got != r.GeneratedTokens {
			t.Errorf("request %s generated %d tokens through the leader path, %d (ok=%v) driving the engine directly",
				r.ID, r.GeneratedTokens, got, ok)
		}
	}
}

// TestExternalDP_PerRankKVEventsReachOwnEndpoint pins H2b (BC-H1-4 delivery): the leader routes
// each rank's KV events to that rank's driver sink and no other, so every endpoint's downstream
// index sees only its own rank's blocks. Driving distinct prompts onto two ranks and nothing onto
// the others, each of the two sinks receives store events and the idle ranks' sinks receive none.
func TestExternalDP_PerRankKVEventsReachOwnEndpoint(t *testing.T) {
	const dp = 4
	g := externalDPGroupEngine(t, dp)
	drivers := externalDPDrivers(t, g)

	stores := make([]int, dp)
	for k := range drivers {
		k := k
		if err := drivers[k].SetKVEventSink(func(_ int64, evs []KVEvent) {
			for _, e := range evs {
				if !e.Removed && !e.Cleared {
					stores[k]++
				}
			}
		}); err != nil {
			t.Fatalf("rank %d: SetKVEventSink: %v", k, err)
		}
	}

	// Rank 1 and rank 2 each serve their own prompts; ranks 0 and 3 serve nothing.
	i := 0
	for _, rank := range []int{1, 2} {
		for j := 0; j < 4; j++ {
			r := &Request{ID: fmt.Sprintf("r%d", i), InputTokens: tokens(30 + 7*i), OutputTokens: tokens(3), ArrivalTime: int64(i * 10)}
			r.MaxOutputLen = len(r.OutputTokens)
			drivers[rank].InjectArrivalAt(r, r.ArrivalTime)
			i++
		}
	}

	for range 1_000_000 {
		best := -1
		var bt int64
		for i, d := range drivers {
			if !d.HasPendingEvents() {
				continue
			}
			if t := d.PeekNextEventTime(); best == -1 || t < bt {
				best, bt = i, t
			}
		}
		if best == -1 {
			break
		}
		drivers[best].ProcessNextEvent()
	}

	if stores[1] == 0 || stores[2] == 0 {
		t.Fatalf("rank 1 sink saw %d stores, rank 2 saw %d; each serving endpoint must receive its own KV events", stores[1], stores[2])
	}
	for _, idle := range []int{0, 3} {
		if stores[idle] != 0 {
			t.Errorf("idle rank %d's sink saw %d store events; no rank's events may reach an endpoint that served nothing", idle, stores[idle])
		}
	}
}

// collapsedGroupEngine wraps a shared external DP group as one collapsed instance for the normal
// single-driver kick path: Add places each request on its assigned rank (as the router would place
// it), while Schedule, Complete and everything else step the whole group. It stands in for the
// internal-balancer collapsed instance with a fixed, known per-rank assignment, so the collapsed
// kick and the leader path can run the identical per-rank workload and their step timelines be
// compared (BC-H2-5). Embedding promotes every engine method; only Add is overridden.
type collapsedGroupEngine struct {
	*vllm.DPGroup
	assign map[string]int
}

func (e *collapsedGroupEngine) Add(r engine.Request, now engine.Time) error {
	return e.AddToEndpoint(e.assign[r.ID], r, now)
}

// TestLeaderPathMatchesCollapsedKickUnderAsync is BC-H2-5's evidence: under async scheduling (two
// lockstep steps in flight, the whole point of the in-flight rewrite) the leader path's timeline
// equals the collapsed single-driver kick's over the same engine with the same per-rank
// assignment. It asserts equal max in-flight depth (and that it exceeds one, so the in-flight path
// is actually exercised) and, per request, equal finish time, first-token time and inter-token
// latencies. It fails if groupStepEnd stops re-kicking (requests hang or finish late) or if the
// group is stepped one at a time (depth 1, timeline shifts).
func TestLeaderPathMatchesCollapsedKickUnderAsync(t *testing.T) {
	const dp = 4
	const n = 24
	assign := map[string]int{}
	mkReqs := func() []*Request {
		rs := make([]*Request, n)
		for i := range rs {
			id := fmt.Sprintf("r%d", i)
			r := &Request{ID: id, InputTokens: tokens(20 + i), OutputTokens: tokens(3 + i%4), ArrivalTime: int64(i * 7)}
			r.MaxOutputLen = len(r.OutputTokens)
			rs[i] = r
			assign[id] = i % dp
		}
		return rs
	}

	// Collapsed kick: one driver over the shared group, forced assignment, async on.
	gCollapsed := externalDPGroupEngineAsync(t, dp, true)
	collapsedReqs := mkReqs()
	cd := NewEngineDriver(&collapsedGroupEngine{DPGroup: gCollapsed, assign: assign}, EngineDriverConfig{Horizon: 1 << 60})
	for _, r := range collapsedReqs {
		cd.InjectArrivalAt(r, r.ArrivalTime)
	}
	collapsedDepth := 0
	for range 1_000_000 {
		if !cd.HasPendingEvents() || cd.PeekNextEventTime() > cd.Horizon {
			break
		}
		cd.ProcessNextEvent()
		collapsedDepth = max(collapsedDepth, len(cd.inFlight))
	}

	// Leader path: N view-drivers over a fresh group, same assignment, async on.
	gLeader := externalDPGroupEngineAsync(t, dp, true)
	drivers := externalDPDrivers(t, gLeader)
	leaderReqs := mkReqs()
	for _, r := range leaderReqs {
		drivers[assign[r.ID]].InjectArrivalAt(r, r.ArrivalTime)
	}
	leaderDepth := 0
	for range 1_000_000 {
		best := -1
		var bt int64
		for i, d := range drivers {
			if !d.HasPendingEvents() {
				continue
			}
			if tt := d.PeekNextEventTime(); best == -1 || tt < bt {
				best, bt = i, tt
			}
		}
		if best == -1 {
			break
		}
		drivers[best].ProcessNextEvent()
		leaderDepth = max(leaderDepth, len(drivers[0].groupInFlight))
	}

	if collapsedDepth != leaderDepth {
		t.Errorf("max in-flight depth: collapsed kick %d, leader path %d; the leader must keep as many lockstep steps in flight as the collapsed kick", collapsedDepth, leaderDepth)
	}
	if collapsedDepth < 2 {
		t.Fatalf("async in-flight depth stayed at %d, not above one: the differential does not exercise the two-steps-in-flight path BC-H2-5 is about", collapsedDepth)
	}

	byID := func(rs []*Request) map[string]*Request {
		m := make(map[string]*Request, len(rs))
		for _, r := range rs {
			m[r.ID] = r
		}
		return m
	}
	lead := byID(leaderReqs)
	for _, c := range collapsedReqs {
		l := lead[c.ID]
		if c.State != StateCompleted || l == nil || l.State != StateCompleted {
			t.Errorf("%s: states collapsed=%q leader=%v; both must complete", c.ID, c.State, l)
			continue
		}
		if c.DepartureTime != l.DepartureTime {
			t.Errorf("%s: finish time collapsed=%d leader=%d; the leader path's step ends must match the collapsed kick's", c.ID, c.DepartureTime, l.DepartureTime)
		}
		if c.FirstTokenTime != l.FirstTokenTime {
			t.Errorf("%s: first-token time collapsed=%d leader=%d", c.ID, c.FirstTokenTime, l.FirstTokenTime)
		}
		if !slices.Equal(c.ITL, l.ITL) {
			t.Errorf("%s: inter-token latencies collapsed=%v leader=%v", c.ID, c.ITL, l.ITL)
		}
	}
}

// directLoopOutputs drives a fresh external group with the same round-robin assignment straight
// through Schedule/Complete (no sim drivers), returning each finished request's output-token count.
func directLoopOutputs(t *testing.T, dp, n int) map[string]int {
	t.Helper()
	g := externalDPGroupEngine(t, dp)
	for i := 0; i < n; i++ {
		r := engine.Request{ID: fmt.Sprintf("r%d", i), Prompt: make([]int32, 20+i),
			Output: make([]int32, 3+i%4), MaxOutputTokens: 3 + i%4}
		if err := g.AddToEndpoint(i%dp, r, 0); err != nil {
			t.Fatalf("direct loop: add %s to endpoint %d: %v", r.ID, i%dp, err)
		}
	}
	out := map[string]int{}
	now := engine.Time(0)
	for range 1_000_000 {
		b, err := g.Schedule(now)
		if err != nil {
			t.Fatalf("direct loop: schedule at %d: %v", now, err)
		}
		if b.Empty() {
			if w, ok := g.NextWake(now); ok {
				now = max(w, now+1)
				continue
			}
			return out
		}
		now += g.StepTime(b)
		res, err := g.Complete(b.ID, engine.Outcome{}, now)
		if err != nil {
			t.Fatalf("direct loop: complete at %d: %v", now, err)
		}
		for _, f := range res.Finished {
			out[f.ID] = f.OutputTokens
		}
	}
	t.Fatal("direct loop: the group never went idle")
	return nil
}

// perTokenDPClassPricer is a per-token FixedPricer for a data-parallel group: it prices each
// rank's step per scheduled token, and states each rank's price as that rank's own class
// beside one shared host class, so of any lockstep step the rank that runs the most tokens is
// the slowest — and its classes are the ones the group states (DPGroup.StepTimeClasses).
type perTokenDPClassPricer struct{}

const perTokenUs = 10

func (perTokenDPClassPricer) batchTokens(b engine.Batch) int {
	var n int
	for _, s := range b.Reqs {
		n += s.Tokens
	}
	return n
}

func (p perTokenDPClassPricer) StepTime(b engine.Batch) engine.Duration {
	return max(engine.Duration(p.batchTokens(b))*perTokenUs, 1)
}

// StepTimesAcrossDP implements core/vllm.DPPricer, pricing each rank's own batch.
func (p perTokenDPClassPricer) StepTimesAcrossDP(ranks []engine.Batch) []engine.Duration {
	out := make([]engine.Duration, len(ranks))
	for i, b := range ranks {
		out[i] = p.StepTime(b)
	}
	return out
}

// StepTimesClassesAcrossDP implements core/vllm.DPClassStepPricer: each rank's price and its
// class times from one estimate, three fifths the rank's own class and two fifths the host's.
func (p perTokenDPClassPricer) StepTimesClassesAcrossDP(ranks []engine.Batch) ([]engine.Duration, []map[string]int64) {
	times := p.StepTimesAcrossDP(ranks)
	classes := make([]map[string]int64, len(ranks))
	for i, t := range times {
		classes[i] = map[string]int64{
			fmt.Sprintf("rank%d", i): int64(t) * 3 / 5,
			"host":                   int64(t) * 2 / 5,
		}
	}
	return times, classes
}

// externalDPGroupEnginePriced builds a dp-rank external-balancing vLLM group under pricer,
// prefix caching off so a rank's prefill runs its whole prompt as stated.
func externalDPGroupEnginePriced(t *testing.T, pricer vllm.Pricer, dp int) *vllm.DPGroup {
	t.Helper()
	src := fmt.Sprintf("block_size: 16\nmax_num_seqs: 8\nmax_num_batched_tokens: 256\nmax_model_len: 512\n"+
		"num_gpu_blocks: 400\nasync_scheduling: false\npipeline_parallel_size: 1\n"+
		"enable_prefix_caching: false\ndata_parallel_size: %d\ndata_parallel_external_lb: true\n", dp)
	var n yaml.Node
	if err := yaml.Unmarshal([]byte(src), &n); err != nil {
		t.Fatal(err)
	}
	f := vllm.Factory{Pricer: func(engine.Spec) (vllm.Pricer, error) { return pricer, nil }}
	eng, err := f.New(engine.Spec{Kind: vllm.Kind, UpstreamVersion: vllm.Version, Config: *n.Content[0]})
	if err != nil {
		t.Fatal(err)
	}
	g, ok := eng.(*vllm.DPGroup)
	if !ok {
		t.Fatalf("a dp=%d external engine is %T, not a *DPGroup", dp, eng)
	}
	return g
}

// TestGroupClassSharesAreThePerStepSlowestRanks pins the per-step reduction (#2827 review): a
// lockstep step's classes are recorded at that step's slowest rank on the leader's separate
// group ledger — the per-replica figure the Result's cluster block reads — not one rank's over
// the whole window (ClassLedger.Over seconds derive from the recorded interval, so a
// whole-window pick cannot see the slowest rank of any one step). A per-token pricer makes
// rank 0 the prefill step's slowest (its request prefills 40 tokens against rank 1's two
// requests' 21) and rank 1 the decode step's (two decode tokens against rank 0's one), so the
// group ledger states the prefill phase as rank 0's classes and the decode phase as rank 1's,
// at each step's own duration — while each rank's own ledger states the same steps at its own
// classes, over the same intervals its busy ledger takes.
func TestGroupClassSharesAreThePerStepSlowestRanks(t *testing.T) {
	const dp = 2
	g := externalDPGroupEnginePriced(t, perTokenDPClassPricer{}, dp)
	drivers := externalDPDrivers(t, g)

	// Rank 0 holds one long prompt; rank 1 two shorter ones. Each request takes its first
	// token with its prefill, so exactly one decode step follows, and the slowest rank
	// changes with the step: rank 0 (40 prefill tokens against 21), then rank 1 (two decode
	// tokens against one).
	mk := func(id string, prompt int) *Request {
		r := &Request{ID: id, InputTokens: tokens(prompt), OutputTokens: tokens(2), ArrivalTime: 0}
		r.MaxOutputLen = len(r.OutputTokens)
		return r
	}
	reqs := []*Request{mk("a", 40), mk("b", 10), mk("c", 11)}
	drivers[0].InjectArrivalAt(reqs[0], reqs[0].ArrivalTime)
	for _, r := range reqs[1:] {
		drivers[1].InjectArrivalAt(r, r.ArrivalTime)
	}
	for range 1_000_000 {
		best := -1
		var bt int64
		for i, d := range drivers {
			if !d.HasPendingEvents() {
				continue
			}
			if t := d.PeekNextEventTime(); best == -1 || t < bt {
				best, bt = i, t
			}
		}
		if best == -1 {
			break
		}
		drivers[best].ProcessNextEvent()
	}
	for _, r := range reqs {
		if r.State != StateCompleted {
			t.Fatalf("request %s ended in state %q, not completed", r.ID, r.State)
		}
	}

	// The leader's group ledger is the per-replica figure: the prefill step ran rank 0's
	// classes for its duration (40 tokens x 10us), the decode step rank 1's (2 x 10us).
	grp := drivers[0].Metrics.GroupClasses.Over(0, 1<<40)
	pre, ok := grp[PhasePrefill]
	if !ok {
		t.Fatalf("the group ledger states no prefill phase: %v", grp)
	}
	if pre.Steps != 1 || math.Abs(pre.Seconds-40*perTokenUs*1e-6) > 1e-12 {
		t.Errorf("the prefill step counts %v steps over %vs; one step at rank 0's 40-token price", pre.Steps, pre.Seconds)
	}
	if sh := pre.Shares["rank0"]; math.Abs(sh-0.6) > 1e-9 {
		t.Errorf("the prefill step's classes are rank 0's (0.6 rank0 / 0.4 host), got %v", pre.Shares)
	}
	if _, is := pre.Shares["rank1"]; is {
		t.Errorf("the prefill step's classes are rank 0's, but rank 1's appear: %v", pre.Shares)
	}
	dec, ok := grp[PhaseDecode]
	if !ok {
		t.Fatalf("the group ledger states no decode phase: %v", grp)
	}
	if dec.Steps != 1 || math.Abs(dec.Seconds-2*perTokenUs*1e-6) > 1e-12 {
		t.Errorf("the decode step counts %v steps over %vs; one step at rank 1's two-token price", dec.Steps, dec.Seconds)
	}
	if sh := dec.Shares["rank1"]; math.Abs(sh-0.6) > 1e-9 {
		t.Errorf("the decode step's classes are rank 1's (0.6 rank1 / 0.4 host), got %v", dec.Shares)
	}
	if _, is := dec.Shares["rank0"]; is {
		t.Errorf("the decode step's classes are rank 1's, but rank 0's appear: %v", dec.Shares)
	}

	// Each rank's own ledger states the same steps at its own classes, over the same
	// [start, end) its busy ledger took — not the group's slowest-rank reduction.
	for rank, name := range map[int]string{0: "rank0", 1: "rank1"} {
		own := drivers[rank].Metrics.Classes.Over(0, 1<<40)
		p, ok := own[PhasePrefill]
		if !ok {
			t.Fatalf("rank %d's own ledger states no prefill phase: %v", rank, own)
		}
		if p.Steps != 1 || math.Abs(p.Seconds-40*perTokenUs*1e-6) > 1e-12 {
			t.Errorf("rank %d's prefill step counts %v steps over %vs; the whole group step, not the rank's own price", rank, p.Steps, p.Seconds)
		}
		if sh := p.Shares[name]; math.Abs(sh-0.6) > 1e-9 {
			t.Errorf("rank %d's prefill classes are its own (0.6 %s / 0.4 host), got %v", rank, name, p.Shares)
		}
		d, ok := own[PhaseDecode]
		if !ok {
			t.Fatalf("rank %d's own ledger states no decode phase: %v", rank, own)
		}
		if d.Steps != 1 || math.Abs(d.Seconds-2*perTokenUs*1e-6) > 1e-12 {
			t.Errorf("rank %d's decode step counts %v steps over %vs; the whole group step, not the rank's own price", rank, d.Steps, d.Seconds)
		}
		if sh := d.Shares[name]; math.Abs(sh-0.6) > 1e-9 {
			t.Errorf("rank %d's decode classes are its own (0.6 %s / 0.4 host), got %v", rank, name, d.Shares)
		}
	}
}
