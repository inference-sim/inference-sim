// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Original to blis-vllm. The cases are vLLM's own drain_jobs tests,
// tests/v1/kv_offload/tiering/p2p/test_manager.py@3b3ffc97.

package tiering_test

import (
	"reflect"
	"sort"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/connector/tiering"
)

// hookControl runs hook before each poll of the wrapped control: the peer's traffic during a
// drain, which the oracle's transports deliver only between calls.
type hookControl struct {
	tiering.P2PControl
	hook func()
}

func (c *hookControl) Poll() []tiering.P2PConn {
	if c.hook != nil {
		c.hook()
	}
	return c.P2PControl.Poll()
}

// drainPeers is drain_peers (test_manager.py:3808@3b3ffc97): consumer A:1 and producer B:2 over
// one in-memory network, with real sessions.
type drainPeers struct {
	now                *float64
	net                *tiering.P2PNetwork
	consumer, producer *tiering.P2PTier
	cctl, pctl         *hookControl
	// csent records what the consumer sends on the connections it opens.
	csent *sentControl
}

func newDrainPeers() *drainPeers {
	now := 1000.0
	clock := func() float64 { return now }
	net := tiering.NewP2PNetwork()
	d := &drainPeers{now: &now, net: net}
	build := func(id string) (*tiering.P2PTier, *hookControl) {
		sc := &sentControl{P2PControl: net.Control(id)}
		if id == "A:1" {
			d.csent = sc
		}
		ctl := &hookControl{P2PControl: sc}
		return tiering.NewP2PTier(tiering.P2PConfig{Now: clock, LocalID: id, BlockBytes: 4096}, ctl,
			net.Data(id, 8, 4096, "fp")), ctl
	}
	d.consumer, d.cctl = build("A:1")
	d.producer, d.pctl = build("B:2")
	return d
}

func prefillerParams(id string) map[string]any {
	return map[string]any{"remote_prefiller": map[string]any{"kv_request_id": id, "remote_host": "B", "remote_port": 2}}
}

func decoderParams(id string) map[string]any {
	return map[string]any{"remote_decoder": map[string]any{"kv_request_id": id}}
}

// jobMeta is _job_metadata (test_manager.py:139-155@3b3ffc97): a job that is no promotion.
func jobMeta(id int, key string, chunk int, params map[string]any) *tiering.TransferJob {
	c := tiering.NewReqContext("test")
	c.Params = params
	return &tiering.TransferJob{ID: id, Req: c, Keys: []tiering.Key{tiering.Key(key)}, ChunkIDs: []int{chunk}}
}

// finished polls a tier, then runs the oracle's transport rule.
func (d *drainPeers) finished(t *tiering.P2PTier) []tiering.JobResult {
	out := t.FinishedJobs()
	d.net.RunAll()
	return out
}

func results(rs []tiering.JobResult) []tiering.JobResult {
	out := []tiering.JobResult{}
	for _, r := range rs {
		out = append(out, tiering.JobResult{ID: r.ID, Success: r.Success})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out
}

func wantResults(t *testing.T, what string, got []tiering.JobResult, want ...tiering.JobResult) {
	t.Helper()
	if want == nil {
		want = []tiering.JobResult{}
	}
	if g := results(got); !reflect.DeepEqual(g, want) {
		t.Fatalf("%s: got %+v, want %+v", what, g, want)
	}
}

func drain(t *testing.T, p *tiering.P2PTier) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("drain_jobs did not return: %v", r)
		}
	}()
	p.DrainJobs()
}

// TestP2PDrainFailsUnfetchedStoresAndRejectsLateFetch is
// test_drain_fails_unfetched_stores_and_rejects_late_fetch (test_manager.py:3909-3946@3b3ffc97):
// a reset releases every queued store pin, parked (unbound) or queued on the session (bound), and
// the id stays reaped, so a later fetch and a later store both fail.
func TestP2PDrainFailsUnfetchedStoresAndRejectsLateFetch(t *testing.T) {
	for _, bound := range []bool{false, true} {
		name := map[bool]string{false: "unbound", true: "bound"}[bound]
		t.Run(name, func(t *testing.T) {
			d := newDrainPeers()
			ctx := tiering.NewReqContext("test")
			ctx.Params = prefillerParams("req-1")
			d.consumer.OnNewRequest(ctx)
			d.net.RunAll()
			for range 3 {
				d.finished(d.consumer)
				d.finished(d.producer)
			}
			if bound {
				d.consumer.SubmitLoad(jobMeta(10, "first", 0, ctx.Params))
				d.net.RunAll()
				d.finished(d.producer)
				d.producer.SubmitStore(jobMeta(11, "first", 0, decoderParams("req-1")))
				d.net.RunAll()
				wantResults(t, "bound store", d.finished(d.producer), tiering.JobResult{ID: 11, Success: true})
				wantResults(t, "bound load", d.finished(d.consumer), tiering.JobResult{ID: 10, Success: true})
			}
			for _, id := range []int{20, 21} {
				d.producer.SubmitStore(jobMeta(id, "unfetched", id-20, decoderParams("req-1")))
				d.net.RunAll()
			}
			drain(t, d.producer)
			wantResults(t, "first drain", d.finished(d.producer),
				tiering.JobResult{ID: 20}, tiering.JobResult{ID: 21})
			drain(t, d.producer)
			wantResults(t, "second drain", d.finished(d.producer))

			d.consumer.SubmitLoad(jobMeta(30, "unfetched", 1, ctx.Params))
			d.net.RunAll()
			d.finished(d.producer)
			wantResults(t, "late fetch", d.finished(d.consumer), tiering.JobResult{ID: 30})
			d.producer.SubmitStore(jobMeta(31, "unfetched", 0, decoderParams("req-1")))
			d.net.RunAll()
			wantResults(t, "late store", d.finished(d.producer), tiering.JobResult{ID: 31})
		})
	}
}

// TestP2PDrainAbortsLoadFromSilentPeer is test_reset_cache_aborts_load_from_silent_peer
// (test_manager.py:3294-3380@3b3ffc97), at the tier: a decoder's drain does not wait on a fetch its
// prefiller never serves. It aborts the load, fails it at once with its release deferred, and
// returns once the peer's AbortAck arrives.
func TestP2PDrainAbortsLoadFromSilentPeer(t *testing.T) {
	d := newDrainPeers()
	ctx := tiering.NewReqContext("test")
	ctx.Params = prefillerParams("req-1")
	d.consumer.OnNewRequest(ctx)
	d.net.RunAll()
	for range 3 {
		d.finished(d.consumer)
		d.finished(d.producer)
	}
	d.consumer.SubmitLoad(jobMeta(7, "remote-block", 0, ctx.Params))
	d.net.RunAll()
	d.finished(d.producer)
	// The silent prefiller answers only the drain's AbortFetch, which it reads while the consumer
	// polls.
	d.cctl.hook = func() {
		d.net.Deliver()
		d.producer.FinishedJobs()
		d.net.Deliver()
	}
	drain(t, d.consumer)
	got := d.consumer.FinishedJobs()
	wantResults(t, "aborted load", got, tiering.JobResult{ID: 7})
	if got[0].DeferredRelease == nil || !got[0].DeferredRelease.IsSet() {
		t.Fatalf("the aborted load's release is %+v, want deferred and set by the AbortAck", got[0].DeferredRelease)
	}
}

// TestP2PDrainRejectsFetchArrivingMidPoll is test_drain_rejects_fetch_arriving_mid_poll
// (test_manager.py:3990-4030@3b3ffc97): a fetch that reaches the producer while it drains is not
// bound to the session. Its request is reaped, the consumer's load fails, and a later store for
// it fails; the WRITE already in flight still completes.
func TestP2PDrainRejectsFetchArrivingMidPoll(t *testing.T) {
	d := newDrainPeers()
	ctx := tiering.NewReqContext("active")
	ctx.Params = prefillerParams("active")
	d.consumer.OnNewRequest(ctx)
	d.net.RunAll()
	for range 3 {
		d.finished(d.consumer)
		d.finished(d.producer)
	}
	d.consumer.SubmitLoad(jobMeta(1, "active", 0, ctx.Params))
	d.net.RunAll()
	d.finished(d.producer)
	d.net.HoldWrites("B:2", true)
	d.producer.SubmitStore(jobMeta(2, "active", 0, decoderParams("active")))
	late := tiering.NewReqContext("late")
	late.Params = prefillerParams("late")
	d.consumer.OnNewRequest(late)
	polls := 0
	d.pctl.hook = func() {
		polls++
		if polls == 1 {
			d.consumer.SubmitLoad(jobMeta(3, "active", 1, late.Params))
			d.net.Deliver()
		}
	}
	drain(t, d.producer)
	d.pctl.hook = nil
	d.net.HoldWrites("B:2", false)
	d.net.RunAll()
	wantResults(t, "producer", d.finished(d.producer), tiering.JobResult{ID: 2, Success: true})
	wantResults(t, "consumer", d.finished(d.consumer), tiering.JobResult{ID: 1, Success: true}, tiering.JobResult{ID: 3})
	d.producer.SubmitStore(jobMeta(4, "active", 1, decoderParams("late")))
	d.net.RunAll()
	wantResults(t, "late store", d.finished(d.producer), tiering.JobResult{ID: 4})
}

// TestP2PDrainUnbindsFetchedIDs is drain_jobs's _kv_to_session.clear() (p2p/manager.py:778@3b3ffc97):
// after a reset no id stays bound to a session, so a store for an id whose round has ended is
// parked unbound (failed by the 60 s unbound-store timeout), not queued on the session (failed by
// the server's 30 s store timeout).
func TestP2PDrainUnbindsFetchedIDs(t *testing.T) {
	d := newDrainPeers()
	ctx := tiering.NewReqContext("test")
	ctx.Params = prefillerParams("req-1")
	d.consumer.OnNewRequest(ctx)
	d.net.RunAll()
	for range 3 {
		d.finished(d.consumer)
		d.finished(d.producer)
	}
	d.consumer.SubmitLoad(jobMeta(10, "first", 0, ctx.Params))
	d.net.RunAll()
	d.finished(d.producer)
	d.producer.SubmitStore(jobMeta(11, "first", 0, decoderParams("req-1")))
	d.net.RunAll()
	wantResults(t, "bound store", d.finished(d.producer), tiering.JobResult{ID: 11, Success: true})
	wantResults(t, "bound load", d.finished(d.consumer), tiering.JobResult{ID: 10, Success: true})
	drain(t, d.producer)
	wantResults(t, "drain", d.finished(d.producer))
	d.producer.SubmitStore(jobMeta(31, "second", 1, decoderParams("req-1")))
	d.net.RunAll()
	*d.now += 45
	wantResults(t, "store at 45 s", d.finished(d.producer))
	*d.now += 20
	wantResults(t, "store at 65 s", d.finished(d.producer), tiering.JobResult{ID: 31})
}

// drainParent is the producer's parent for a symmetric lookup: every key is a HIT, and the claim
// pins it at chunk 0 under job 1001 (FakeParent(stored={key: 0}), test_sessions.py@3b3ffc97).
type drainParent struct{}

func (drainParent) OnNewRequest(*tiering.ReqContext) tiering.Policy        { return tiering.ChunkLevel }
func (drainParent) Lookup(tiering.Key, *tiering.ReqContext) tiering.Lookup { return tiering.Hit }
func (drainParent) ClaimHits(keys []tiering.Key, c *tiering.ReqContext, _ bool) tiering.ClaimResult {
	return tiering.ClaimResult{Job: &tiering.TransferJob{ID: 1001, Req: c, Keys: keys, ChunkIDs: []int{0}}}
}
func (drainParent) OnRequestFinished(*tiering.ReqContext) {}
func (drainParent) OnDemand([]tiering.Key)                {}

// TestP2PDrainRejectsUnfetchedLookupRound is test_drain_rejects_unfetched_lookup_round_without_timeout
// (test_sessions.py:4513-4536@3b3ffc97), at the tier: a drain withdraws a symmetric lookup
// round's supply but keeps the round, so the peer's late fetch fails in one poll instead of
// reading the withdrawn chunk.
func TestP2PDrainRejectsUnfetchedLookupRound(t *testing.T) {
	d := newDrainPeers()
	ctx := tiering.NewReqContext("test")
	ctx.Params = map[string]any{"remote_kv_source": map[string]any{"kv_request_id": "sym", "remote_host": "B", "remote_port": 2}}
	d.consumer.OnNewRequest(ctx)
	d.net.RunAll()
	for range 3 {
		d.finished(d.consumer)
		d.finished(d.producer)
	}
	key := tiering.Key("lookup")
	if got := d.consumer.Lookup(key, ctx); got != tiering.Retry {
		t.Fatalf("the probe is %v, want RETRY", got)
	}
	d.consumer.OnScheduleEnd(tiering.ScheduleEnd{})
	d.net.RunAll()
	d.finished(d.producer)
	d.producer.ServeExternal(drainParent{})
	d.net.RunAll()
	d.finished(d.consumer)
	if got := d.consumer.Lookup(key, ctx); got != tiering.Hit {
		t.Fatalf("the probe is %v, want HIT", got)
	}
	drain(t, d.producer)
	wantResults(t, "drain", d.finished(d.producer), tiering.JobResult{ID: 1001})
	d.consumer.SubmitLoad(jobMeta(5, "lookup", 0, ctx.Params))
	d.net.RunAll()
	wantResults(t, "late fetch's store", d.finished(d.producer))
	wantResults(t, "late fetch", d.finished(d.consumer), tiering.JobResult{ID: 5})

	// The id is not reaped: the next lookup round is served (test_sessions.py:4538-4562).
	d.consumer.OnRequestFinished(ctx)
	d.net.RunAll()
	d.finished(d.producer)
	next := tiering.NewReqContext("test")
	next.Params = ctx.Params
	d.consumer.OnNewRequest(next)
	if got := d.consumer.Lookup(key, next); got != tiering.Retry {
		t.Fatalf("the next probe is %v, want RETRY", got)
	}
	d.consumer.OnScheduleEnd(tiering.ScheduleEnd{})
	d.net.RunAll()
	d.finished(d.producer)
	d.producer.ServeExternal(drainParent{})
	d.net.RunAll()
	d.finished(d.consumer)
	if got := d.consumer.Lookup(key, next); got != tiering.Hit {
		t.Fatalf("the next probe is %v, want HIT", got)
	}
	d.consumer.SubmitLoad(jobMeta(6, "lookup", 1, next.Params))
	d.net.RunAll()
	wantResults(t, "next fetch's WRITE", d.finished(d.producer))
	wantResults(t, "next fetch's store", d.finished(d.producer), tiering.JobResult{ID: 1001, Success: true})
	wantResults(t, "next fetch", d.finished(d.consumer), tiering.JobResult{ID: 6, Success: true})
}

// TestP2PDrainFinishesInflightRound is drain_stores's finishing flag (server.py:804@3b3ffc97): a
// round whose WRITE is in flight at the drain stays until the WRITE ends, and then finalizes
// with what it wrote. Demand no store met fails the peer's load then, not at the store timeout.
func TestP2PDrainFinishesInflightRound(t *testing.T) {
	d := newDrainPeers()
	ctx := tiering.NewReqContext("test")
	ctx.Params = prefillerParams("req-1")
	d.consumer.OnNewRequest(ctx)
	d.net.RunAll()
	for range 3 {
		d.finished(d.consumer)
		d.finished(d.producer)
	}
	load := jobMeta(1, "active", 0, ctx.Params)
	load.Keys, load.ChunkIDs = []tiering.Key{"active", "never"}, []int{0, 1}
	d.consumer.SubmitLoad(load)
	d.net.RunAll()
	d.finished(d.producer)
	d.net.HoldWrites("B:2", true)
	d.producer.SubmitStore(jobMeta(2, "active", 0, decoderParams("req-1")))
	d.net.RunAll()
	drain(t, d.producer)
	d.net.HoldWrites("B:2", false)
	wantResults(t, "producer", d.finished(d.producer), tiering.JobResult{ID: 2, Success: true})
	wantResults(t, "consumer", d.finished(d.consumer), tiering.JobResult{ID: 1})
}
