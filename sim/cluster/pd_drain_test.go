package cluster

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"testing"

	"pgregory.net/rapid"

	cengine "github.com/inference-sim/inference-sim/engines/vllm/core/runconfig"
	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/enginetest"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// A P/D drain (#2826 H3a): a scale-down decision applied through the DirectActuator, as the
// built-in model autoscaler applies one, drains a prefill or decode pod under load.

const (
	// The prefill and decode pods are told apart by their chip, so a scale-down decision for
	// one variant drains the oldest pod of that role.
	pdDrainPrefillGPU = "A100"
	pdDrainDecodeGPU  = "H100"
)

// pdDrainHarness is a P/D deployment of one model under load, with the times each pod began
// draining and terminated.
type pdDrainHarness struct {
	cs           *ClusterSimulator
	n            int
	model        string
	drainedAt    map[InstanceID]int64
	terminatedAt map[InstanceID]int64
}

// newPDDrainHarness builds prefill+decode pods serving n requests gapUs apart, each handoff taking
// transferUs alone, with drain_policy policy.
func newPDDrainHarness(policy string, prefill, decode, n int, gapUs, transferUs int64) *pdDrainHarness {
	cfg := newTestDisaggDeploymentConfig(prefill+decode, prefill, decode)
	cfg.InstanceLifecycle = InstanceLifecycleConfig{DrainPolicy: policy}
	setPDPrice(&cfg, func(int64, plan.Endpoint, plan.Endpoint) int64 { return transferUs })
	reqs := testGenerateRequests(42, math.MaxInt64, 1/float64(gapUs), n, 0, 400, 50, 200, 600, 60, 10, 30, 100)
	return pdDrainHarnessOf(cfg, reqs)
}

// pdDrainHarnessOf is newPDDrainHarness for a given deployment and workload.
func pdDrainHarnessOf(cfg DeploymentConfig, reqs []*sim.Request) *pdDrainHarness {
	cs := newTestCluster(cfg, NewSliceRequestSource(reqs), nil)
	h := &pdDrainHarness{cs: cs, n: len(reqs), model: cs.instances[0].Model,
		drainedAt: map[InstanceID]int64{}, terminatedAt: map[InstanceID]int64{}}
	for _, inst := range cs.instances {
		inst.State, inst.TPDegree = sim.InstanceStateActive, 1
		inst.gpu = pdDrainDecodeGPU
		if cs.poolMembership[string(inst.ID())] == PoolRolePrefill {
			inst.gpu = pdDrainPrefillGPU
		}
		prev := inst.onTransition
		inst.onTransition = func(i *InstanceSimulator) {
			switch i.State {
			case sim.InstanceStateDraining:
				h.drainedAt[i.ID()] = cs.clock
			case sim.InstanceStateTerminated:
				h.terminatedAt[i.ID()] = cs.clock
			}
			if prev != nil {
				prev(i)
			}
		}
	}
	// The actuator alone: the decisions are the test's, applied as the pipeline applies them.
	cs.autoscaler = newTestPipeline(&countingCollector{}, &nopAnalyzer{}, &nopEngine{}, NewDirectActuator(cs))
	return h
}

// scaleDownAt removes one pod of role at time at.
func (h *pdDrainHarness) scaleDownAt(at int64, role PoolRole) {
	gpu := pdDrainDecodeGPU
	if role == PoolRolePrefill {
		gpu = pdDrainPrefillGPU
	}
	h.cs.schedule(&ScaleActuationEvent{At: at, Decisions: []ScaleDecision{
		{ModelID: h.model, Variant: NewVariantSpec(gpu, 1), Delta: -1}}}, &h.cs.autoscalerSender)
}

// touching is the disaggregated requests whose prefill or decode pod is id, in ID order.
func (h *pdDrainHarness) touching(id InstanceID) []*ParentRequest {
	var out []*ParentRequest
	for _, p := range h.cs.ParentRequests() {
		if p.PrefillInstanceID == id || p.DecodeInstanceID == id {
			out = append(out, p)
		}
	}
	return out
}

// fate is the request's fate, failing when it has none.
func (h *pdDrainHarness) fate(t interface{ Fatalf(string, ...any) }, id string) sim.Fate {
	f, ok := h.cs.Fates().Fate(id)
	if !ok {
		t.Fatalf("%s has no fate", id)
	}
	return f.Fate
}

// openAt reports whether p's handoff was open at time at: dispatched by then, its KV not on its
// decode pod yet, and the request not ended.
func openAt(p *ParentRequest, at int64) bool {
	return p.PrefillEnqueueTime <= at && (p.TransferCompleteTime == 0 || p.TransferCompleteTime > at) &&
		(p.CompletionTime == 0 || p.CompletionTime > at)
}

type lawReporter interface {
	Helper()
	Errorf(string, ...any)
	Fatalf(string, ...any)
}

// checkGracefulDrain holds the WAIT and REDIRECT laws for every pod that drained: it terminated,
// no request was dropped, no pod was paired after its drain began, every request it decoded
// completed, and it outlived every handoff to or from it.
func (h *pdDrainHarness) checkGracefulDrain(t lawReporter) {
	t.Helper()
	if l := newClusterLedger(h.cs); l.accounted() != h.n {
		t.Errorf("INV-1: %d requests accounted, want %d [%s]", l.accounted(), h.n, l)
	}
	m := h.cs.AggregatedMetrics()
	if m.DroppedUnservable != 0 || h.cs.droppedAtDecodeKV != 0 {
		t.Errorf("a graceful scale-down dropped %d requests (%d at the decode pod's KV), want none",
			m.DroppedUnservable, h.cs.droppedAtDecodeKV)
	}
	for _, id := range drainedPods(h.drainedAt) {
		began := h.drainedAt[id]
		end, ok := h.terminatedAt[id]
		if !ok {
			t.Errorf("%s began draining at %d and never terminated", id, began)
			continue
		}
		for _, p := range h.touching(id) {
			if p.PrefillEnqueueTime > began {
				t.Errorf("%s: paired with %s at %d, after its drain began at %d", p.ID, id, p.PrefillEnqueueTime, began)
			}
			if p.TransferCompleteTime == 0 || p.TransferCompleteTime > end {
				t.Errorf("%s: %s terminated at %d with its handoff open (KV on the decode pod at %d)", p.ID, id, end, p.TransferCompleteTime)
			}
			if p.DecodeInstanceID == id && h.fate(t, p.ID) != sim.FateCompleted {
				t.Errorf("%s: routed to draining decode pod %s, fate %s, want completed", p.ID, id, h.fate(t, p.ID))
			}
			if p.PrefillSubReq != nil && p.PrefillSubReq.Redirected {
				t.Errorf("%s: its prefill sub-request was re-routed alone", p.ID)
			}
		}
	}
}

// checkImmediateDrain holds the IMMEDIATE laws for every pod that drained: it terminated the
// instant its drain began; every request it touched either completed with all its work on it done
// by then, or was dropped; every drop of the run is one of those, each counted once (the fate
// ledger refuses a second fate, and INV-1 closes).
func (h *pdDrainHarness) checkImmediateDrain(t lawReporter) {
	t.Helper()
	if l := newClusterLedger(h.cs); l.accounted() != h.n {
		t.Errorf("INV-1: %d requests accounted, want %d [%s]", l.accounted(), h.n, l)
	}
	dropped := map[string]bool{}
	for _, id := range drainedPods(h.drainedAt) {
		began := h.drainedAt[id]
		if end, ok := h.terminatedAt[id]; !ok || end != began {
			t.Errorf("%s began draining at %d and terminated at %d (%v), want the same instant", id, began, end, ok)
		}
		for _, p := range h.touching(id) {
			switch f := h.fate(t, p.ID); f {
			case sim.FateDropped:
				dropped[p.ID] = true
			case sim.FateCompleted:
				if p.PrefillInstanceID == id && p.TransferCompleteTime > began {
					t.Errorf("%s completed with its KV pulled from %s at %d, after the pod terminated at %d", p.ID, id, p.TransferCompleteTime, began)
				}
				if p.DecodeInstanceID == id && p.DecodeEnqueueTime > began {
					t.Errorf("%s completed on decode pod %s, enqueued at %d after it terminated at %d", p.ID, id, p.DecodeEnqueueTime, began)
				}
			default:
				t.Errorf("%s: fate %s, want completed or dropped", p.ID, f)
			}
		}
	}
	for _, id := range drainedPods(h.drainedAt) {
		began := h.drainedAt[id]
		for _, p := range h.touching(id) {
			// No transfer starts from a prefill pod after it terminated: a handoff whose KV it
			// held is dropped at transfer start or pull start, before anything moves.
			if p.PrefillInstanceID == id && p.TransferStartTime > began && p.TransferCompleteTime != 0 {
				t.Errorf("%s: a transfer from %s started at %d, after the pod terminated at %d", p.ID, id, p.TransferStartTime, began)
			}
		}
	}
	if got := h.cs.AggregatedMetrics().DroppedUnservable; got != len(dropped) {
		t.Errorf("%d requests dropped in the run, want exactly the %d the terminated pods held or handed off", got, len(dropped))
	}
}

func drainedPods(m map[InstanceID]int64) []InstanceID {
	out := make([]InstanceID, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	for i := 1; i < len(out); i++ {
		for j := i; j > 0 && out[j] < out[j-1]; j-- {
			out[j], out[j-1] = out[j-1], out[j]
		}
	}
	return out
}

// Scenario (differential against the pre-H3a behaviour, which dropped 41 handoffs routed to a
// draining decode pod and terminated a draining prefill pod with 5 handoffs from it still open):
// one pod of each role drained under load, by each policy.
func TestPDDrain_UnderLoad(t *testing.T) {
	const (
		n        = 300
		gap      = 300    // µs between arrivals: a backlog on every pod
		transfer = 20_000 // µs per handoff: many open at the drain
		drainAt  = 30_000
	)
	for _, role := range []PoolRole{PoolRolePrefill, PoolRoleDecode} {
		for _, policy := range []DrainPolicyName{DrainPolicyWait, DrainPolicyRedirect, DrainPolicyImmediate} {
			t.Run(fmt.Sprintf("%s/%s", policy, role), func(t *testing.T) {
				h := newPDDrainHarness(string(policy), 2, 2, n, gap, transfer)
				h.scaleDownAt(drainAt, role)
				mustRun(t, h.cs)
				if len(h.drainedAt) != 1 {
					t.Fatalf("%d pods drained, want 1", len(h.drainedAt))
				}
				id := drainedPods(h.drainedAt)[0]
				if got := h.cs.poolMembership[string(id)]; got != role {
					t.Fatalf("drained %s of role %s, want a %s pod", id, got, role)
				}
				open := 0
				for _, p := range h.touching(id) {
					if openAt(p, drainAt) {
						open++
					}
				}
				if open == 0 {
					t.Fatalf("no handoff to or from %s was open at the drain: the scenario does not exercise the contract", id)
				}
				if policy == DrainPolicyImmediate {
					h.checkImmediateDrain(t)
					return
				}
				h.checkGracefulDrain(t)
				if c := h.cs.AggregatedMetrics().CompletedRequests; c != n {
					t.Errorf("completed = %d, want all %d", c, n)
				}
			})
		}
	}
}

// Property (INV-1 under random scale-down sequences, each policy): in a 3-prefill, 3-decode
// deployment, up to four pods drained at random instants under random load. WAIT and REDIRECT
// drop nothing and every drained pod outlives its handoffs; IMMEDIATE drops exactly what the
// terminated pods held or handed off, each once.
func TestPDDrain_ConservationUnderRandomScaleDowns(t *testing.T) {
	for _, policy := range []DrainPolicyName{DrainPolicyWait, DrainPolicyRedirect, DrainPolicyImmediate} {
		t.Run(string(policy), func(t *testing.T) {
			rapid.Check(t, func(rt *rapid.T) {
				n := rapid.IntRange(10, 80).Draw(rt, "n")
				gap := rapid.Int64Range(100, 3_000).Draw(rt, "gap")
				transfer := rapid.Int64Range(1, 30_000).Draw(rt, "transfer")
				h := newPDDrainHarness(string(policy), 3, 3, n, gap, transfer)
				for i, k := 0, rapid.IntRange(1, 4).Draw(rt, "drains"); i < k; i++ {
					role := PoolRolePrefill
					if rapid.Bool().Draw(rt, "decode") {
						role = PoolRoleDecode
					}
					h.scaleDownAt(rapid.Int64Range(0, int64(n)*gap).Draw(rt, "at"), role)
				}
				mustRun(rt, h.cs)
				if policy == DrainPolicyImmediate {
					h.checkImmediateDrain(rt)
				} else {
					h.checkGracefulDrain(rt)
				}
			})
		})
	}
}

// INV-6: the same drain twice gives the same requests the same latencies.
func TestPDDrain_Deterministic(t *testing.T) {
	run := func() map[string]float64 {
		h := newPDDrainHarness(string(DrainPolicyWait), 2, 2, 120, 300, 20_000)
		h.scaleDownAt(20_000, PoolRoleDecode)
		h.scaleDownAt(25_000, PoolRolePrefill)
		mustRun(t, h.cs)
		return h.cs.AggregatedMetrics().RequestE2Es
	}
	a, b := run(), run()
	if len(a) != len(b) || len(a) == 0 {
		t.Fatalf("E2E counts %d and %d", len(a), len(b))
	}
	for id, v := range a {
		if b[id] != v {
			t.Errorf("%s: E2E %v then %v", id, v, b[id])
		}
	}
}

// REDIRECT re-routes the requests still queued on a drained instance, on an engine driven through
// engine.Engine (the driver aborts each and the cluster routes it again), and then waits for the
// rest as WAIT does. Before, the driver refused to drain any engine that had no DrainWaiting
// method of its own, which no engine has: every REDIRECT scale-down panicked.
func TestScaleDown_RedirectReroutesTheQueue(t *testing.T) {
	const n = 6
	cfg := newTestDeploymentConfig(2)
	cfg.InstanceLifecycle = InstanceLifecycleConfig{DrainPolicy: string(DrainPolicyRedirect)}
	editEngine(&cfg, func(c *simConfig) { c.BatchConfig = cengine.NewBatchConfig(1, 2048, 0) })
	reqs := newTestRequests(n)
	for _, r := range reqs {
		r.ArrivalTime = 0
	}
	cs := newTestCluster(cfg, NewSliceRequestSource(reqs), nil)
	for _, inst := range cs.instances {
		inst.Model, inst.gpu, inst.TPDegree = "m1", "A100", 1
		inst.State = sim.InstanceStateActive
	}
	inst0 := cs.instances[0]
	var redirectedFrom0 []string
	cs.autoscaler = newTestPipeline(&countingCollector{}, &nopAnalyzer{}, &nopEngine{}, NewDirectActuator(cs))
	cs.schedule(&ScaleActuationEvent{At: 5_000, Decisions: []ScaleDecision{
		{ModelID: "m1", Variant: NewVariantSpec("A100", 1), Delta: -1}}}, &cs.autoscalerSender)
	mustRun(t, cs)
	for _, r := range reqs {
		if r.Redirected {
			redirectedFrom0 = append(redirectedFrom0, r.ID)
		}
	}
	if len(redirectedFrom0) == 0 {
		t.Fatal("no request was re-routed: the drained instance had none queued, so the test exercises nothing")
	}
	if got := cs.AggregatedMetrics().CompletedRequests; got != n {
		t.Errorf("completed = %d, want all %d", got, n)
	}
	if inst0.State != sim.InstanceStateTerminated {
		t.Errorf("drained instance state %q, want Terminated", inst0.State)
	}
	for _, id := range redirectedFrom0 {
		if f, ok := cs.Fates().Fate(id); !ok || f.Fate != sim.FateCompleted {
			t.Errorf("re-routed %s: fate %+v, want completed", id, f)
		}
	}
	assertClusterINV1Conservation(t, cs, n, noRejections, "REDIRECT scale-down")
}

// REDIRECT, like WAIT, releases an instance that holds nothing at once. Without that check a
// REDIRECT-drained idle instance has no event of its own and stays Draining, holding its GPUs.
func TestScaleDown_RedirectReleasesAnIdleInstance(t *testing.T) {
	_, inst0, a := drainFixture(t, string(DrainPolicyRedirect), 0)
	scaleDownOne(t, a)
	if inst0.State != sim.InstanceStateTerminated {
		t.Errorf("state = %q, want an idle instance Terminated at once", inst0.State)
	}
}

// A draining P/D pod stays while a request is in flight on it that its engine does not hold
// yet (handed to it, its arrival still in the engine's admission pipeline), and while a handoff
// the router opened to it after its drain began is open.
func TestPDDrain_PodStaysForInFlightAndLateHandoffs(t *testing.T) {
	h := newPDDrainHarness(string(DrainPolicyWait), 1, 1, 1, 1000, 1000)
	cs := h.cs
	dec := cs.instances[1]
	if cs.poolMembership[string(dec.ID())] != PoolRoleDecode {
		t.Fatalf("precondition: %s is not the decode pod", dec.ID())
	}
	dec.TransitionTo(sim.InstanceStateDraining)
	cs.watchDrain(dec)
	if !cs.drainDone(dec) {
		t.Fatal("precondition: an idle watched pod with nothing in flight is done")
	}

	cs.inFlightRequests[string(dec.ID())] = 1
	if cs.drainDone(dec) {
		t.Error("a pod with a request in flight on it is done")
	}
	cs.inFlightRequests[string(dec.ID())] = 0

	late := &ParentRequest{ID: "late", PrefillInstanceID: cs.instances[0].ID(), DecodeInstanceID: dec.ID()}
	cs.watchNewHandoff(late)
	if cs.drainDone(dec) {
		t.Error("a pod with a handoff to it open is done")
	}
	late.TransferCompleteTime = 1
	if !cs.drainDone(dec) {
		t.Error("the handoff closed and nothing is in flight, yet the pod is not done")
	}
}

// A push-model pair (SGLang's disaggregation) on a draining decode pod finishes there as well
// (upstream already did so; this pins it beside the pull-model contract):
// both legs reached their engines at dispatch, and the pod outlives the pair's transfer.
func TestPDDrain_PushPairsFinishOnADrainingDecodePod(t *testing.T) {
	f := newPushFixture(2, 2, 1000, 1000)
	f.cfg.InstanceLifecycle = InstanceLifecycleConfig{DrainPolicy: string(DrainPolicyWait)}
	rs := pushRequests(40, 64, 8)
	for i, r := range rs {
		r.ArrivalTime = int64(i) * 100
	}
	h := pdDrainHarnessOf(f.cfg, rs)
	h.scaleDownAt(1_000, PoolRoleDecode)
	mustRun(t, h.cs)
	if len(h.drainedAt) != 1 {
		t.Fatalf("%d pods drained, want 1", len(h.drainedAt))
	}
	id := drainedPods(h.drainedAt)[0]
	open := 0
	for _, p := range h.touching(id) {
		if openAt(p, h.drainedAt[id]) {
			open++
		}
	}
	if open == 0 {
		t.Fatalf("no pair on %s was open at the drain: the scenario does not exercise the contract", id)
	}
	h.checkGracefulDrain(t)
	if c := h.cs.AggregatedMetrics().CompletedRequests; c != len(rs) {
		t.Errorf("completed = %d, want all %d", c, len(rs))
	}
}

// p2pFetcher is a peered engine for a p2p handoff (inference-sim#2439) whose decode side loads the
// prompt from the prefill pod by peer messages: a request carrying remote_prefiller params waits,
// outside the engine's queue, until the prefill pod's engine answers its fetch; a fetch it is sent
// it answers at once. A fetch to a pod that has stopped is dropped by the peer network, and the
// request then never runs.
type p2pFetcher struct {
	*enginetest.FIFO
	addr   string
	seq    uint64
	outbox []engine.PeerMessage
	held   map[string]engine.Request
	seen   map[string]bool // every request the engine was given
}

func (e *p2pFetcher) Add(r engine.Request, now engine.Time) error {
	e.seen[r.ID] = true
	var params struct {
		RemotePrefiller *struct {
			Host string `json:"remote_host"`
			Port int    `json:"remote_port"`
		} `json:"remote_prefiller"`
	}
	if raw := r.Tags[sim.KVTransferParamsTag]; raw != "" {
		if err := json.Unmarshal([]byte(raw), &params); err != nil {
			return err
		}
	}
	if params.RemotePrefiller == nil {
		return e.FIFO.Add(r, now)
	}
	e.held[r.ID] = r
	e.send(fmt.Sprintf("%s:%d", params.RemotePrefiller.Host, params.RemotePrefiller.Port), "fetch "+r.ID)
	return nil
}

func (e *p2pFetcher) send(to, payload string) {
	e.seq++
	e.outbox = append(e.outbox, engine.PeerMessage{From: e.addr, To: to, Seq: e.seq, Bytes: 64, Payload: []byte(payload)})
}

// Finish ends a request whether it waits for its prompt or is in the engine's queue.
func (e *p2pFetcher) Finish(id string, why engine.FinishReason, now engine.Time) error {
	delete(e.held, id)
	return e.FIFO.Finish(id, why, now)
}

func (e *p2pFetcher) PeerAddr() string { return e.addr }
func (e *p2pFetcher) Outbox() []engine.PeerMessage {
	o := e.outbox
	e.outbox = nil
	return o
}
func (e *p2pFetcher) Deliver(m engine.PeerMessage, now engine.Time) error {
	kind, id, _ := strings.Cut(string(m.Payload), " ")
	switch kind {
	case "fetch":
		e.send(m.From, "kv "+id)
	case "kv":
		r, ok := e.held[id]
		if !ok {
			return fmt.Errorf("kv for %s, which is not waiting", id)
		}
		delete(e.held, id)
		return e.FIFO.Add(r, now)
	}
	return nil
}

// p2pDrainConfig is a 2-prefill, 1-decode deployment of p2pFetcher engines, whose peer messages
// take latency ticks and whose steps take step ticks; the engines are returned by index as built.
func p2pDrainConfig(policy DrainPolicyName, latency, step int64) (DeploymentConfig, *[]*p2pFetcher) {
	engines := &[]*p2pFetcher{}
	cfg := newTestDisaggDeploymentConfig(3, 2, 1)
	cfg.InstanceLifecycle = InstanceLifecycleConfig{DrainPolicy: string(policy)}
	cfg.PeerEndpoint = testInstanceEndpoint
	cfg.PeerMessageLatency = latency
	cfg.NewEngine = func(index int, _ sim.InstanceConfig) (*sim.EngineDriver, error) {
		fifo, err := enginetest.NewFIFO(enginetest.FIFOConfig{MaxRunning: 8, TokenBudget: 4096, InFlight: 1, StepBaseUs: step})
		if err != nil {
			return nil, err
		}
		e := &p2pFetcher{FIFO: fifo, addr: fmt.Sprintf("pod%d:%d", index, 5700+index),
			held: map[string]engine.Request{}, seen: map[string]bool{}}
		for len(*engines) <= index {
			*engines = append(*engines, nil)
		}
		(*engines)[index] = e
		return sim.NewEngineDriver(e, sim.EngineDriverConfig{Horizon: 1 << 40}), nil
	}
	return cfg, engines
}

// A p2p handoff's decode loads the prompt from the prefill pod after the cluster's transfer has
// ended at its start: a prefill pod drained under WAIT stays until every decode it served has
// loaded its prompt (its first token), so no fetch to it is dropped and every request completes.
// Before, the handoff closed at the transfer's start, the prefill pod terminated once idle, and the
// fetches still on their way to it were dropped.
func TestPDDrain_P2PPrefillStaysUntilItsDecodesHaveTheirPrompt(t *testing.T) {
	const n = 12
	cfg, _ := p2pDrainConfig(DrainPolicyWait, 5_000, 200)
	reqs := newTestRequests(n)
	for i, r := range reqs {
		r.ArrivalTime = int64(i) * 500
	}
	h := pdDrainHarnessOf(cfg, reqs)
	h.scaleDownAt(3_000, PoolRolePrefill)
	mustRun(t, h.cs)
	id := drainedPods(h.drainedAt)
	if len(id) != 1 {
		t.Fatalf("%d pods drained, want 1", len(id))
	}
	pre := id[0]
	end, ok := h.terminatedAt[pre]
	if !ok {
		t.Fatalf("%s never terminated", pre)
	}
	served := 0
	for _, p := range h.touching(pre) {
		if !p.P2P {
			t.Fatalf("%s: not a p2p handoff; the fixture does not exercise the p2p path", p.ID)
		}
		if p.TransferCompleteTime > h.drainedAt[pre] {
			continue
		}
		served++
		if p.DecodeSubReq == nil || !p.DecodeSubReq.TTFTSet || p.DecodeSubReq.FirstTokenTime > end {
			t.Errorf("%s: prefill pod %s terminated at %d before its decode had the prompt", p.ID, pre, end)
		}
	}
	if served == 0 {
		t.Fatalf("no p2p handoff from %s had started its transfer by the drain at %d", pre, h.drainedAt[pre])
	}
	if d := h.cs.PeerStats().Dropped; d != 0 {
		t.Errorf("%d peer messages dropped, want none", d)
	}
	if c := h.cs.AggregatedMetrics().CompletedRequests; c != n {
		t.Errorf("completed = %d, want all %d", c, n)
	}
	h.checkGracefulDrain(t)
}

// Each parent must end once, even when one of its legs left a row.
func (h *pdDrainHarness) checkDrops(t *testing.T, reqs []*sim.Request, at int64, reason string) {
	t.Helper()
	for _, req := range reqs {
		fate, ok := h.cs.Fates().Fate(req.ID)
		if !ok || fate.Fate != sim.FateDropped || fate.Reason != reason || fate.At != at {
			t.Errorf("%s: fate %+v, want %s at %d", req.ID, fate, reason, at)
		}
	}
	if m := h.cs.AggregatedMetrics().Measured(); m.FailedRequests != len(reqs) || m.CancelledRequests != 0 {
		t.Errorf("failed %d, cancelled %d, want %d failures only", m.FailedRequests, m.CancelledRequests, len(reqs))
	}
	h.checkImmediateDrain(t)
}

// A prefill pod running its next batch has yet to report the previous
// handoff. Its peer can already have streamed the first token.
type busyPushPrefill struct{ *sgEngine }

func (busyPushPrefill) StepTime(engine.Batch) engine.Duration { return 300 }

func TestPDDrain_ImmediatePrefillAfterDecodeStarts(t *testing.T) {
	f := newPushFixture(1, 1, 1000, 1000)
	f.cfg.InstanceLifecycle = InstanceLifecycleConfig{DrainPolicy: string(DrainPolicyImmediate)}
	build := f.cfg.NewEngine
	f.cfg.NewEngine = func(index int, conf sim.InstanceConfig) (*sim.EngineDriver, error) {
		driver, err := build(index, conf)
		if err != nil || index != 0 {
			return driver, err
		}
		return sim.NewEngineDriver(busyPushPrefill{f.engines[0]}, sim.EngineDriverConfig{
			Horizon: conf.Horizon, Environment: driver.HostFacts().Environment,
		}), nil
	}
	reqs := pushRequests(2, 64, 3)
	reqs[1].ArrivalTime = 350
	h := pdDrainHarnessOf(f.cfg, reqs)
	const drainAt = 690
	h.scaleDownAt(drainAt, PoolRolePrefill)
	mustRun(t, h.cs)
	m := h.cs.AggregatedMetrics()
	id := reqs[0].ID
	if ttft, tokens := m.RequestTTFTs[id], m.Requests[id].EmittedOutputTokens(); ttft != 680 || tokens != 1 {
		t.Errorf("TTFT %v, emitted %d, want 680 and 1", ttft, tokens)
	}
	h.checkDrops(t, reqs, drainAt, sim.DropUnservable)
}

func TestPDDrain_ImmediatePushAdmissionTimeout(t *testing.T) {
	for _, role := range []PoolRole{PoolRolePrefill, PoolRoleDecode} {
		t.Run(role.String(), func(t *testing.T) {
			f := newPushFixture(1, 1, 1000, 1000)
			f.cfg.InstanceLifecycle = InstanceLifecycleConfig{DrainPolicy: string(DrainPolicyImmediate)}
			build := f.cfg.NewEngine
			f.cfg.NewEngine = func(index int, conf sim.InstanceConfig) (*sim.EngineDriver, error) {
				d, err := build(index, conf)
				if err != nil {
					return nil, err
				}
				return sim.NewEngineDriver(d.Engine(), sim.EngineDriverConfig{
					Horizon: conf.Horizon, QueueingTime: func(*sim.Request) int64 { return 10 },
				}), nil
			}
			reqs := pushRequests(1, 64, 3)
			reqs[0].Deadline, reqs[0].SessionID = 5, "session"
			h := pdDrainHarnessOf(f.cfg, reqs)
			timeouts := 0
			h.cs.sessionCallback = func(r *sim.Request, at int64) []*sim.Request {
				timeouts++
				if r.SessionID != "session" || r.ID != reqs[0].ID || r.State != sim.StateTimedOut || at != 8 {
					t.Errorf("unexpected session callback for %s (%q) in state %v at %d", r.ID, r.SessionID, r.State, at)
				}
				return nil
			}
			h.scaleDownAt(8, role)
			mustRun(t, h.cs)
			fate, ok := h.cs.Fates().Fate(reqs[0].ID)
			if !ok || fate.Fate != sim.FateTimedOut || fate.At != 8 || timeouts != 1 {
				t.Errorf("fate %+v, session timeouts %d, want one timeout at 8", fate, timeouts)
			}
			m := h.cs.AggregatedMetrics()
			if m.TimedOutRequests != 1 || m.DroppedUnservable != 0 || m.StillQueued != 0 {
				t.Errorf("timeouts %d, drops %d, queued %d", m.TimedOutRequests, m.DroppedUnservable, m.StillQueued)
			}
			if measured := m.Measured(); measured.FailedRequests != 1 || measured.CancelledRequests != 0 {
				t.Errorf("failed %d, cancelled %d, want one timeout only", measured.FailedRequests, measured.CancelledRequests)
			}
		})
	}
}

// The second pair arrives at the drain tick. The first can be in admission,
// writing KV, or already streaming. Neither can end a second time.
func TestPDDrain_ImmediatePushMixedAdmission(t *testing.T) {
	const firstToken = 500 // the step ends at 480 and output processing takes another 20 ticks
	for _, tc := range []struct {
		name string
		role PoolRole
		at   int64
	}{
		{"prefill admission", PoolRolePrefill, 0},
		{"decode admission", PoolRoleDecode, 0},
		{"prefill write", PoolRolePrefill, 200},
		{"before first token", PoolRoleDecode, firstToken - 1},
		{"at first token", PoolRoleDecode, firstToken},
		{"after first token", PoolRoleDecode, firstToken + 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			f := newPushFixture(1, 1, 1000, 1000)
			f.cfg.InstanceLifecycle = InstanceLifecycleConfig{DrainPolicy: string(DrainPolicyImmediate)}
			build := f.cfg.NewEngine
			f.cfg.NewEngine = func(index int, conf sim.InstanceConfig) (*sim.EngineDriver, error) {
				driver, err := build(index, conf)
				if err != nil {
					return nil, err
				}
				return sim.NewEngineDriver(driver.Engine(), sim.EngineDriverConfig{
					Horizon: conf.Horizon, Environment: driver.HostFacts().Environment, OutputTokenProcessingTime: 20,
				}), nil
			}
			reqs := pushRequests(2, 64, 3)
			reqs[1].ArrivalTime = tc.at
			reqs[0].SessionID = "session"
			h := pdDrainHarnessOf(f.cfg, reqs)
			drops := 0
			h.cs.sessionCallback = func(r *sim.Request, at int64) []*sim.Request {
				if r.SessionID == reqs[0].SessionID && r.ID == reqs[0].ID && r.State == sim.StateQueued && at == tc.at {
					drops++
				}
				return nil
			}
			h.scaleDownAt(tc.at, tc.role)
			logs := captureLogOutput(func() { mustRun(t, h.cs) })
			if drops != 1 {
				t.Errorf("session got %d drops, want one at %d", drops, tc.at)
			}
			if strings.Contains(logs, "bookkeeping bug") {
				t.Errorf("incorrect in-flight accounting: %s", logs)
			}
			wantTransfers := 0
			if tc.at != 0 {
				wantTransfers = 1
			}
			for _, e := range f.engines {
				if e.live() != 0 || len(e.reqSeen) != wantTransfers {
					t.Errorf("%s has %d live requests and saw %d, want none live and %d seen", e.PeerAddr(), e.live(), len(e.reqSeen), wantTransfers)
				}
			}
			if h.cs.transfersInitiated != wantTransfers || h.cs.transfersCompleted != wantTransfers {
				t.Errorf("transfers started %d, completed %d, want %d", h.cs.transfersInitiated, h.cs.transfersCompleted, wantTransfers)
			}
			m := h.cs.AggregatedMetrics()
			id := reqs[0].ID
			ttft, hasFirst := m.RequestTTFTs[id]
			emitted := m.Requests[id].EmittedOutputTokens()
			if tc.at < firstToken {
				if hasFirst || emitted != 0 {
					t.Errorf("before first token: TTFT %v, emitted %d", ttft, emitted)
				}
			} else if ttft != firstToken || emitted != 1 {
				t.Errorf("partial response: TTFT %v, emitted %d, want %d and 1", ttft, emitted, firstToken)
			}
			if _, ok := m.RequestE2Es[id]; ok {
				t.Error("unexpected completion latency for a dropped request")
			}
			h.checkDrops(t, reqs, tc.at, sim.DropUnservable)
		})
	}
}

// Check a request dispatched at the drain tick, while admission was still
// pending. Its parent ends at the drain, before a transfer can start.
func (h *pdDrainHarness) checkAdmissionDrop(t *testing.T, pre InstanceID, at int64) *ParentRequest {
	t.Helper()
	for _, p := range h.touching(pre) {
		if p.PrefillInstanceID != pre || p.PrefillEnqueueTime != at {
			continue
		}
		fate, ok := h.cs.Fates().Fate(p.ID)
		if !ok || fate.Fate != sim.FateDropped || fate.Reason != sim.DropUnservable || fate.At != at {
			t.Errorf("%s: fate %+v, want an unservable drop at %d", p.ID, fate, at)
		}
		if p.PrefillCompleteTime != 0 || p.TransferStartTime != 0 {
			t.Errorf("%s: prefilled at %d, transfer at %d after the drain at %d", p.ID, p.PrefillCompleteTime, p.TransferStartTime, at)
		}
		return p
	}
	t.Fatalf("no request reached %s at the drain tick %d", pre, at)
	return nil
}

// An admission ends at the drain. An earlier prefill whose KV the decode
// pod has yet to pull still drops when the pull starts.
func TestPDDrain_ImmediatePrefillDropsTheHandoffsWaitingOnIt(t *testing.T) {
	const (
		n       = 200
		gap     = 300
		drainAt = 134 * gap // an arrival instant: that request's prefill is in the admission pipeline
	)
	cfg := newTestDisaggDeploymentConfig(3, 2, 1)
	cfg.InstanceLifecycle = InstanceLifecycleConfig{DrainPolicy: string(DrainPolicyImmediate)}
	setPDPrice(&cfg, func(int64, plan.Endpoint, plan.Endpoint) int64 { return 20_000 })
	// Room for about two prompts' KV: the other handoffs wait on the decode pod for their pulls.
	editDecode(&cfg, func(c *simConfig) { c.TotalKVBlocks = 80 })
	reqs := testGenerateRequests(42, math.MaxInt64, 1/float64(gap), n, 0, 400, 50, 200, 600, 60, 10, 30, 100)
	h := pdDrainHarnessOf(cfg, reqs)
	h.scaleDownAt(drainAt, PoolRolePrefill)
	mustRun(t, h.cs)
	pre := drainedPods(h.drainedAt)[0]
	h.checkAdmissionDrop(t, pre, drainAt)
	atPull := 0
	for _, p := range h.touching(pre) {
		if p.PrefillInstanceID == pre && p.PrefillCompleteTime > 0 && p.PrefillCompleteTime <= drainAt &&
			p.TransferStartTime > drainAt && h.fate(t, p.ID) == sim.FateDropped {
			atPull++
		}
	}
	if atPull == 0 {
		t.Fatal("no handoff waited for decode KV across the drain")
	}
	h.checkImmediateDrain(t)
}

func TestPDDrain_ImmediateP2PPrefillDropsAtAdmission(t *testing.T) {
	const gap, drainAt = 500, 6 * 500 // arrivals every 500 µs, steps of 333: the drain is at an arrival
	cfg, engines := p2pDrainConfig(DrainPolicyImmediate, 1, 333)
	reqs := newTestRequests(12)
	for i, r := range reqs {
		r.ArrivalTime = int64(i) * gap
	}
	h := pdDrainHarnessOf(cfg, reqs)
	h.scaleDownAt(drainAt, PoolRolePrefill)
	mustRun(t, h.cs)
	pre := drainedPods(h.drainedAt)[0]
	p := h.checkAdmissionDrop(t, pre, drainAt)
	for _, e := range *engines {
		if e.seen[p.PrefillSubReqID] || e.seen[p.DecodeSubReqID] {
			t.Errorf("%s: an engine received a leg after the drain", p.ID)
		}
	}
	h.checkImmediateDrain(t)
}

// For a prefill drain, report the prefill at step start and schedule its
// handoff for step end. For a decode drain, use the usual step end and
// interrupt the 20 ticks of host work before the decode engine gets it.
func TestPDDrain_ImmediateP2PHandoff(t *testing.T) {
	const step = 333
	for _, tc := range []struct {
		role   PoolRole
		at     int64
		reason string
	}{
		{PoolRolePrefill, 100, sim.DropDecodeKV},
		{PoolRoleDecode, step + 10, sim.DropUnservable},
	} {
		t.Run(tc.role.String(), func(t *testing.T) {
			cfg, engines := p2pDrainConfig(DrainPolicyImmediate, 1, step)
			build := cfg.NewEngine
			cfg.NewEngine = func(index int, conf sim.InstanceConfig) (*sim.EngineDriver, error) {
				driver, err := build(index, conf)
				if err != nil {
					return nil, err
				}
				host := sim.EngineDriverConfig{Horizon: 1 << 40, ApplyAtStepStart: tc.role == PoolRolePrefill}
				if tc.role == PoolRoleDecode && index == 2 {
					host.QueueingTime = func(*sim.Request) int64 { return 20 }
				}
				return sim.NewEngineDriver(driver.Engine(), host), nil
			}
			reqs := newTestRequests(1)
			reqs[0].ArrivalTime = 0
			h := pdDrainHarnessOf(cfg, reqs)
			h.scaleDownAt(tc.at, tc.role)
			mustRun(t, h.cs)
			p := h.cs.parentRequests[reqs[0].ID]
			if !(*engines)[0].seen[p.PrefillSubReqID] || (*engines)[2].seen[p.DecodeSubReqID] {
				t.Error("expected the prefill engine alone to see the request")
			}
			if tc.role == PoolRoleDecode && p.DecodeEnqueueTime != step {
				t.Errorf("decode enqueued at %d, want %d", p.DecodeEnqueueTime, step)
			}
			h.checkDrops(t, reqs, max(step, tc.at), tc.reason)
		})
	}
}

// A request preempted before its first token and re-routed by REDIRECT leaves no per-request
// record on the instance it left: its scheduling delay is the destination's alone, so the
// cluster's merge of the instances' per-request maps finds no duplicate.
func TestScaleDown_RedirectedRequestKeepsOneSchedulingDelay(t *testing.T) {
	cfg := newTestDeploymentConfig(2)
	cfg.InstanceLifecycle = InstanceLifecycleConfig{DrainPolicy: string(DrainPolicyRedirect)}
	// Chunked prefills on a small KV pool: the engine preempts a request mid-prefill.
	editEngine(&cfg, func(c *simConfig) {
		c.BatchConfig = cengine.NewBatchConfig(4, 64, 0)
		c.TotalKVBlocks = 40
	})
	reqs := testGenerateRequests(42, 1<<62, 1, 8, 0, 300, 10, 280, 320, 20, 2, 10, 30)
	for _, r := range reqs {
		r.ArrivalTime = 0
	}
	cs := newTestCluster(cfg, NewSliceRequestSource(reqs), nil)
	for _, inst := range cs.instances {
		inst.Model, inst.gpu, inst.TPDegree = "m1", "A100", 1
		inst.State = sim.InstanceStateActive
	}
	src := cs.instances[0]
	const drainAt = 12_080 // just after the engine preempted request_2, before its first token
	cs.autoscaler = newTestPipeline(&countingCollector{}, &nopAnalyzer{}, &nopEngine{}, NewDirectActuator(cs))
	cs.schedule(&ScaleActuationEvent{At: drainAt, Decisions: []ScaleDecision{
		{ModelID: "m1", Variant: NewVariantSpec("A100", 1), Delta: -1}}}, &cs.autoscalerSender)
	mustRun(t, cs)

	var moved []*sim.Request
	for _, r := range reqs {
		if r.Redirected {
			moved = append(moved, r)
		}
	}
	preempted := false
	for _, r := range moved {
		if len(src.Metrics().RequestPreemptions[r.ID]) > 0 {
			preempted = true
		}
		holders := 0
		for _, inst := range cs.instances {
			if _, ok := inst.Metrics().RequestSchedulingDelays[r.ID]; ok {
				holders++
				if inst == src {
					t.Errorf("%s: its scheduling delay is still on %s, which it left", r.ID, src.ID())
				}
			}
			if _, ok := inst.Metrics().Requests[r.ID]; ok && inst == src {
				t.Errorf("%s: its request record is still on %s, which it left", r.ID, src.ID())
			}
		}
		if holders != 1 {
			t.Errorf("%s: %d instances hold a scheduling delay for it, want 1 (the destination)", r.ID, holders)
		}
	}
	if !preempted {
		t.Fatalf("no re-routed request had been preempted on %s (moved: %d): the test exercises nothing", src.ID(), len(moved))
	}
	if got := cs.AggregatedMetrics().CompletedRequests; got != len(reqs) {
		t.Errorf("completed = %d, want all %d", got, len(reqs))
	}
}

// redirectRun drains the oldest of instances instances, each running one sequence at a time, at
// drainAt under REDIRECT, with n requests arriving 1 µs apart from 0, and returns the cluster and
// the requests.
func redirectRun(t *testing.T, instances, n int, drainAt int64) (*ClusterSimulator, []*sim.Request) {
	t.Helper()
	cfg := newTestDeploymentConfig(instances)
	cfg.InstanceLifecycle = InstanceLifecycleConfig{DrainPolicy: string(DrainPolicyRedirect)}
	editEngine(&cfg, func(c *simConfig) { c.BatchConfig = cengine.NewBatchConfig(1, 2048, 0) })
	reqs := newTestRequests(n)
	for i, r := range reqs {
		r.ArrivalTime = int64(i)
	}
	cs := newTestCluster(cfg, NewSliceRequestSource(reqs), nil)
	for _, inst := range cs.instances {
		inst.Model, inst.gpu, inst.TPDegree = "m1", "A100", 1
		inst.State = sim.InstanceStateActive
	}
	cs.autoscaler = newTestPipeline(&countingCollector{}, &nopAnalyzer{}, &nopEngine{}, NewDirectActuator(cs))
	cs.schedule(&ScaleActuationEvent{At: drainAt, Decisions: []ScaleDecision{
		{ModelID: "m1", Variant: NewVariantSpec("A100", 1), Delta: -1}}}, &cs.autoscalerSender)
	mustRun(t, cs)
	return cs, reqs
}

// REDIRECT re-routes the queued requests in queue order (by arrival time, then ID),
// not in the order of their ID strings: re-injected at one instant onto an instance that runs one
// at a time, they finish in the order they arrived.
func TestScaleDown_RedirectReroutesInQueueOrder(t *testing.T) {
	cs, reqs := redirectRun(t, 2, 24, 5_000)
	var moved []*sim.Request
	for _, r := range reqs {
		if r.Redirected {
			moved = append(moved, r)
		}
	}
	tens := false
	for _, r := range moved {
		tens = tens || len(r.ID) > len("request_9")
	}
	if len(moved) < 2 || !tens {
		t.Fatalf("re-routed %d requests, none past request_9: the ID order and the queue order do not differ", len(moved))
	}
	done := cs.AggregatedMetrics().RequestCompletionTimes
	for i := 1; i < len(moved); i++ {
		a, b := moved[i-1], moved[i]
		if done[a.ID] > done[b.ID] {
			t.Errorf("%s (arrived %d) finished at %v, after %s (arrived %d) at %v", a.ID, a.ArrivalTime, done[a.ID], b.ID, b.ArrivalTime, done[b.ID])
		}
	}
}

// INV-6 for REDIRECT: two runs of the same drain re-route the same requests to the same instances
// and give every request the same latency.
func TestScaleDown_RedirectIsDeterministic(t *testing.T) {
	type outcome struct {
		inst string
		e2e  float64
	}
	run := func() map[string]outcome {
		cs, reqs := redirectRun(t, 3, 30, 3_000)
		moved := 0
		for _, r := range reqs {
			if r.Redirected {
				moved++
			}
		}
		if moved < 2 {
			t.Fatalf("re-routed %d requests, want at least 2", moved)
		}
		out := map[string]outcome{}
		for _, inst := range cs.instances {
			for id, e := range inst.Metrics().RequestE2Es {
				out[id] = outcome{string(inst.ID()), e}
			}
		}
		return out
	}
	first := run()
	for i := 0; i < 4; i++ {
		again := run()
		if len(again) != len(first) {
			t.Fatalf("run %d: %d requests completed, the first run %d", i+2, len(again), len(first))
		}
		for id, o := range first {
			if again[id] != o {
				t.Errorf("run %d: %s on %s with E2E %v, the first run on %s with %v", i+2, id, again[id].inst, again[id].e2e, o.inst, o.e2e)
			}
		}
	}
}

// latePairGateway is the fake gateway, except that it holds one request until at and then pairs
// it with the given pods whatever their state: a router that paired a pod after its drain began.
type latePairGateway struct {
	fakeGateway
	id   string
	at   int64
	pair Placement
}

func (g *latePairGateway) OnArrival(req *sim.Request) {
	if req.ID != g.id {
		g.fakeGateway.OnArrival(req)
		return
	}
	g.held++
	g.host.Schedule(g.at, PriorityGatewayRequest, false, func() {
		g.held--
		g.host.Dispatch(req, g.pair)
	})
}

// A handoff that a gateway opens to a pod already draining is still waited for: the pod stays
// until the late request's KV is on it and the request is served there. (The router takes a
// draining pod out of its endpoints, so only a gateway that ignores that reaches this path.)
func TestPDDrain_LatePairingToADrainingPodIsWaitedFor(t *testing.T) {
	cfg := newTestDisaggDeploymentConfig(2, 1, 1)
	cfg.InstanceLifecycle = InstanceLifecycleConfig{DrainPolicy: string(DrainPolicyWait)}
	setPDPrice(&cfg, func(int64, plan.Endpoint, plan.Endpoint) int64 { return 20_000 })
	long := holdTestRequest("long", 1, 0, 160, 40)
	late := holdTestRequest("late", 2, 0, 160, 4)
	h := pdDrainHarnessOf(cfg, []*sim.Request{long, late})
	dec := h.cs.instances[1]
	gw := &latePairGateway{fakeGateway: fakeGateway{disaggregate: true}, id: "late",
		pair: Placement{Prefill: h.cs.instances[0].ID(), Decode: dec.ID()}}
	h.cs.SetGateway(gw)
	const drainAt = 100
	h.scaleDownAt(drainAt, PoolRoleDecode)
	// Paired while "long" decodes on the draining pod, so the pod is still there; its prefill
	// ends after "long" does, so until then only the late handoff keeps the pod (the decode
	// engine holds the request from its prefill's end).
	gw.at = 62_500
	mustRun(t, h.cs)
	p := parentsByID(h.cs)
	if lg, lt := p["long"], p["late"]; lg == nil || lt == nil || lg.DecodeEnqueueTime > gw.at || lg.CompletionTime < gw.at ||
		lt.PrefillCompleteTime < lg.CompletionTime {
		t.Fatalf("fixture: \"long\" must be decoding on %s when \"late\" is paired at %d, and finish before \"late\"'s prefill does", dec.ID(), gw.at)
	}
	end, ok := h.terminatedAt[dec.ID()]
	if !ok || h.drainedAt[dec.ID()] != drainAt {
		t.Fatalf("%s: drained at %d, terminated %v", dec.ID(), h.drainedAt[dec.ID()], ok)
	}
	l := p["late"]
	if f := h.fate(t, "late"); f != sim.FateCompleted {
		t.Errorf("\"late\": fate %s, want completed on the draining pod", f)
	}
	if l.TransferCompleteTime == 0 || l.TransferCompleteTime > end {
		t.Errorf("%s terminated at %d with \"late\"'s handoff open (KV landed at %d)", dec.ID(), end, l.TransferCompleteTime)
	}
}

// An IMMEDIATE drain of a p2p prefill pod drops, at once and once each, the handoffs whose decode
// engine holds the request and still waits for its prompt from the pod: nothing will answer its
// fetch (vLLM's p2p tier would wait out its timeout and recompute).
func TestPDDrain_ImmediateP2PPrefillDropsTheDecodesLoadingFromIt(t *testing.T) {
	cfg, engines := p2pDrainConfig(DrainPolicyImmediate, 5_000, 200)
	reqs := newTestRequests(12)
	for i, r := range reqs {
		r.ArrivalTime = int64(i) * 500
	}
	h := pdDrainHarnessOf(cfg, reqs)
	const drainAt = 3_000
	h.scaleDownAt(drainAt, PoolRolePrefill)
	mustRun(t, h.cs)
	pre := drainedPods(h.drainedAt)[0]
	decode := (*engines)[2]
	loading := 0
	for _, p := range h.touching(pre) {
		if !decode.seen[p.DecodeSubReqID] || p.TransferCompleteTime > drainAt {
			continue
		}
		loading++ // its decode engine had it, waiting for the prompt, when the pod terminated
		if f := h.fate(t, p.ID); f != sim.FateDropped || p.CompletionTime != drainAt {
			t.Errorf("%s: fate %s at %d, want dropped at the drain %d", p.ID, f, p.CompletionTime, drainAt)
		}
	}
	if loading == 0 {
		t.Fatalf("no decode was loading its prompt from %s at the drain: the scenario does not exercise the case", pre)
	}
	if m := h.cs.AggregatedMetrics().Measured(); m.CancelledRequests != 0 {
		t.Errorf("cancelled %d requests, want none after the drain", m.CancelledRequests)
	}
	h.checkImmediateDrain(t)
}
