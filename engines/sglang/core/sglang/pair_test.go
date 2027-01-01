// Original to blis-sglang.

package sglang

import (
	"container/heap"
	"encoding/json"
	"fmt"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/enginetest"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"

	"github.com/inference-sim/inference-sim/engines/sglang/core/sched"
)

// A tiny host for a P/D pair: two engines, messages that take a fixed time to arrive, passes of a
// fixed length (flat pricer), and WRITEs that take a fixed time to land. It follows the contract's
// order at one instant: arrivals, messages, transfers, batch completions, then steps.

const (
	linkTime  = 300
	writeTime = 700
	kvToken   = 1000
)

type pairEvent struct {
	at, kind, seq int64
	run           func()
}

type pairQueue []*pairEvent

func (q pairQueue) Len() int { return len(q) }
func (q pairQueue) Less(i, j int) bool {
	if q[i].at != q[j].at {
		return q[i].at < q[j].at
	}
	if q[i].kind != q[j].kind {
		return q[i].kind < q[j].kind
	}
	return q[i].seq < q[j].seq
}
func (q pairQueue) Swap(i, j int) { q[i], q[j] = q[j], q[i] }
func (q *pairQueue) Push(x any)   { *q = append(*q, x.(*pairEvent)) }
func (q *pairQueue) Pop() any {
	o := *q
	x := o[len(o)-1]
	*q = o[:len(o)-1]
	return x
}

// pdEng is what the pair drives: one P/D node, a single scheduler or an attention-DP group.
type pdEng interface {
	engine.Engine
	engine.Peered
	engine.PeerPlaced
	SetPeerAddr(addr string) error
	PeerWriteBytes(t engine.Transfer) (int64, bool)
}

type node struct {
	e        pdEng
	addr     string
	inFlight int   // batches launched and not completed
	lastEnd  int64 // when the last launched batch ends: batches complete in launch order
	// fates counts the finishes of each request: SIM-7 wants exactly one.
	fates map[string][]engine.Finished
	// when is the instant of each finish, firstRun the first batch a request ran in.
	when     map[string]int64
	firstRun map[string]int64
}

type pair struct {
	t     *testing.T
	now   int64
	seq   int64
	q     pairQueue
	nodes map[string]*node
	// logs for the assertions
	msgs      []msgLog
	writes    []writeLog
	started   []engine.Transfer
	landed    map[engine.TransferID]int64
	onFinish  func(n *node, f engine.Finished)
	stepLimit int
	// accept is the drafts every verify pass accepts per request (Outcome.Accepted); passes counts the
	// passes each request ran in, by node.
	accept int
	passes map[string]int
}

type msgLog struct {
	at       int64
	from, to string
	kind     string
	room     int64
}

type writeLog struct {
	node          string
	started       int64
	rid           string
	id            engine.TransferID
	bytes         int64
	pages, tokens int
}

func (p *pair) at(t int64, kind int64, f func()) {
	p.seq++
	heap.Push(&p.q, &pairEvent{at: t, kind: kind, seq: p.seq, run: f})
}

const (
	kArrive = iota
	kMsg
	kTransfer
	kComplete
	kStep
)

// pdOverlap says whether the pair's engines run SGLang's default overlap loops.
var pdOverlap = false

func pdEngine(t *testing.T, mode string, page, tokens, rows, extra int) *Engine {
	t.Helper()
	return pdEngineWithBackend(t, mode, "nixl", page, tokens, rows, extra)
}

func pdEngineWithBackend(t *testing.T, mode, backend string, page, tokens, rows, extra int) *Engine {
	t.Helper()
	chunk := 64
	a := SchedArgs{PageSize: page, SchedulePolicy: "fcfs", MaxPrefillTokens: 16384, ChunkedPrefillSize: &chunk,
		DisableRadixCache: mode == "decode", DisableOverlapSchedule: !pdOverlap, ScheduleConservativeness: 1, DisaggregationMode: mode,
		PD: &PDArgs{NumReservedDecodeTokens: 4, DecodePollingInterval: 1, DecodeExtraSlots: extra, TransferBackend: backend, AllocationPolicy: "early"}}
	cfg, err := SchedConfig(a, Runtime{MaxTotalNumTokens: tokens, ReqPoolSize: rows, MaxRunningRequests: rows, ContextLen: 4096,
		EOSTokenIDs: []int64{100}, VocabSize: 1000}, DefaultEnv())
	if err != nil {
		t.Fatal(err)
	}
	e, err := New(cfg, flat{}, emptyList())
	if err != nil {
		t.Fatal(err)
	}
	e.SetKVBytesPerToken(kvToken)
	return e
}

func newPair(t *testing.T, pre, dec pdEng) *pair {
	p := &pair{t: t, nodes: map[string]*node{}, landed: map[engine.TransferID]int64{}, stepLimit: 100000}
	for addr, e := range map[string]pdEng{"p:1": pre, "d:1": dec} {
		if err := e.SetPeerAddr(addr); err != nil {
			t.Fatal(err)
		}
		p.nodes[addr] = &node{e: e, addr: addr, fates: map[string][]engine.Finished{}, when: map[string]int64{}, firstRun: map[string]int64{}}
	}
	for _, n := range p.nodes {
		for a := range p.nodes {
			if a != n.addr {
				if err := n.e.PlacePeer(a, plan.Endpoint{}); err != nil {
					t.Fatal(err)
				}
			}
		}
	}
	return p
}

func (p *pair) drain(n *node) {
	for _, m := range n.e.Outbox() {
		m := m
		var w struct {
			K string `json:"k"`
			R int64  `json:"r"`
		}
		if err := json.Unmarshal(m.Payload, &w); err != nil {
			p.t.Fatal(err)
		}
		p.at(p.now+linkTime, kMsg, func() {
			p.msgs = append(p.msgs, msgLog{p.now, m.From, m.To, w.K, w.R})
			if err := p.nodes[m.To].e.Deliver(m, p.now); err != nil {
				p.t.Fatalf("Deliver at %d: %v", p.now, err)
			}
			p.drain(p.nodes[m.To])
			p.kick(p.nodes[m.To])
		})
	}
}

func (p *pair) finish(n *node, f engine.Finished) {
	n.fates[f.ID] = append(n.fates[f.ID], f)
	n.when[f.ID] = p.now
	if p.onFinish != nil {
		p.onFinish(n, f)
	}
}

// kick steps the node while it has a free slot and its steps start work.
func (p *pair) kick(n *node) {
	for n.inFlight < n.e.InFlightLimit() {
		b, err := n.e.Schedule(p.now)
		if err != nil {
			p.t.Fatalf("%s Schedule at %d: %v", n.addr, p.now, err)
		}
		p.drain(n)
		for _, f := range b.Finished {
			p.finish(n, f)
		}
		for _, tr := range b.TransfersStarted {
			tr := tr
			bytes, ok := n.e.PeerWriteBytes(tr)
			if !ok {
				p.t.Fatalf("no bytes for WRITE %d", tr.ID)
			}
			p.started = append(p.started, tr)
			p.writes = append(p.writes, writeLog{n.addr, p.now, tr.Request, tr.ID, bytes, tr.Blocks, tr.Tokens})
			p.at(p.now+writeTime, kTransfer, func() {
				p.landed[tr.ID] = p.now
				if err := n.e.TransferDone(tr.ID, true, p.now); err != nil {
					p.t.Fatal(err)
				}
				p.drain(n)
				p.kick(n)
			})
		}
		if b.Empty() {
			if len(b.Finished) == 0 && len(b.TransfersStarted) == 0 {
				return
			}
			continue
		}
		n.inFlight++
		for _, r := range b.Reqs {
			if _, ok := n.firstRun[r.ID]; !ok {
				n.firstRun[r.ID] = p.now
			}
		}
		if p.passes == nil {
			p.passes = map[string]int{}
		}
		acc := map[string]int{}
		for _, r := range b.Reqs {
			p.passes[n.addr+" "+r.ID]++
			if p.accept > 0 {
				acc[r.ID] = p.accept
			}
		}
		id, dur := b.ID, n.e.StepTime(b)
		end := max(p.now+dur, n.lastEnd)
		n.lastEnd = end
		p.at(end, kComplete, func() {
			res, err := n.e.Complete(id, engine.Outcome{Accepted: acc}, p.now)
			if err != nil {
				p.t.Fatalf("%s Complete at %d: %v", n.addr, p.now, err)
			}
			n.inFlight--
			for _, f := range res.Finished {
				p.finish(n, f)
			}
			p.drain(n)
			p.kick(n)
		})
	}
}

// send dispatches a request's two legs at the instant the router does.
func (p *pair) send(at int64, id string, prompt, out, room int) {
	pr := make([]int32, prompt)
	for i := range pr {
		pr[i] = int32(200 + (int(id[0])*7+i)%700)
	}
	outs := make([]int32, out)
	for i := range outs {
		outs[i] = int32(300 + i)
	}
	p.at(at, kArrive, func() {
		pn, dn := p.nodes["p:1"], p.nodes["d:1"]
		tags := map[string]string{"ignore_eos": "true", TagBootstrapRoom: fmt.Sprint(room)}
		pre := engine.Request{ID: id + "/p", Prompt: pr, Output: outs, MaxOutputTokens: 1, ArrivalTime: at, RemoteDecode: true, Tags: tags}
		dtags := map[string]string{"ignore_eos": "true", TagBootstrapRoom: fmt.Sprint(room), TagBootstrapHost: "p:1"}
		dec := engine.Request{ID: id + "/d", Prompt: pr, Output: outs, MaxOutputTokens: out, ArrivalTime: at, RemotePrefill: true,
			Peer: &plan.Endpoint{}, Tags: dtags}
		for _, c := range []struct {
			n *node
			r engine.Request
		}{{pn, pre}, {dn, dec}} {
			if err := c.n.e.Add(c.r, p.now); err != nil {
				p.t.Fatalf("Add %s: %v", c.r.ID, err)
			}
			p.drain(c.n)
		}
		p.kick(pn)
		p.kick(dn)
	})
}

func (p *pair) run() { p.runUntil(nil) }

func (p *pair) runUntil(stop func() bool) {
	for n := 0; p.q.Len() > 0; n++ {
		if stop != nil && stop() {
			return
		}
		if n > p.stepLimit {
			p.t.Fatal("the pair did not settle")
		}
		ev := heap.Pop(&p.q).(*pairEvent)
		p.now = ev.at
		ev.run()
	}
}

func (p *pair) lastMsg(kind, to string, room int64) int64 {
	var at int64 = -1
	for _, m := range p.msgs {
		if m.kind == kind && m.to == to && m.room == room {
			at = m.at
		}
	}
	return at
}

// roomOf is the room send gave request i.
func roomOf(i int) int { return 500 + i }

// bothLoops runs f once with the normal loops and once with SGLang's default overlap loops.
func bothLoops(t *testing.T, f func(t *testing.T)) {
	for _, ov := range []bool{false, true} {
		name := "normal"
		if ov {
			name = "overlap"
		}
		t.Run(name, func(t *testing.T) {
			pdOverlap = ov
			defer func() { pdOverlap = false }()
			f(t)
		})
	}
}

func TestPairServesEveryRequestOnBothNodes(t *testing.T) {
	bothLoops(t, testPairServesEveryRequest)
}

func testPairServesEveryRequest(t *testing.T) {
	for _, page := range []int{1, 16} {
		t.Run(fmt.Sprintf("page%d", page), func(t *testing.T) {
			pre := pdEngine(t, "prefill", page, 4096, 8, 0)
			dec := pdEngine(t, "decode", page, 4096, 4, 4)
			p := newPair(t, pre, dec)
			prompts := []int{10, 150, 33, 97, 64, 5}
			for i, n := range prompts {
				p.send(int64(i)*400, fmt.Sprintf("r%d", i), n, 6, roomOf(i))
			}
			p.run()
			pn, dn := p.nodes["p:1"], p.nodes["d:1"]
			for i, plen := range prompts {
				id := fmt.Sprintf("r%d", i)
				pf, df := pn.fates[id+"/p"], dn.fates[id+"/d"]
				if len(pf) != 1 || len(df) != 1 {
					t.Fatalf("%s: %d fate(s) on the prefill node, %d on the decode node, want one each", id, len(pf), len(df))
				}
				if pf[0].Reason != engine.FinishLength || pf[0].OutputTokens != 0 {
					t.Errorf("%s prefill leg: %+v, want a length finish with no client output", id, pf[0])
				}
				if df[0].Reason != engine.FinishStop && df[0].Reason != engine.FinishLength || df[0].OutputTokens != 6 {
					t.Errorf("%s decode leg: %+v, want 6 output tokens", id, df[0])
				}
				// Bytes: the pages of the prompt, whole pages, at the KV bytes of a token.
				var pages, tokens int
				var bytes int64
				var last int64
				for _, w := range p.writes {
					if w.rid != id+"/p" {
						continue
					}
					pages += w.pages
					tokens += w.tokens
					bytes += w.bytes
					if want := int64(w.pages) * int64(page) * kvToken; w.bytes != want {
						t.Errorf("%s: a chunk of %d pages moved %d bytes, want %d", id, w.pages, w.bytes, want)
					}
					// The push waits for the handshake: no WRITE before METADATA reached the prefill node.
					if meta := p.lastMsg("metadata", "p:1", int64(roomOf(i))); meta < 0 || w.started < meta {
						t.Errorf("%s: WRITE started at %d, METADATA delivered at %d", id, w.started, meta)
					}
					last = max(last, p.landed[w.id])
				}
				if wantPages := (plen + page - 1) / page; pages != wantPages || bytes != int64(wantPages*page*kvToken) || tokens != plen {
					t.Errorf("%s: %d pages, %d tokens, %d bytes sent; want %d pages, %d tokens, %d bytes", id, pages, tokens, bytes, wantPages, plen, wantPages*page*kvToken)
				}
				// Prefill KV is released after the last WRITE landed, and decode starts after DONE.
				if pn.when[id+"/p"] < last {
					t.Errorf("%s: the prefill leg finished at %d, before its last WRITE landed at %d", id, pn.when[id+"/p"], last)
				}
				done := p.lastMsg("done", "d:1", int64(roomOf(i)))
				if done < 0 || dn.firstRun[id+"/d"] < done {
					t.Errorf("%s: the decode leg ran at %d, DONE delivered at %d", id, dn.firstRun[id+"/d"], done)
				}
				if done < last {
					t.Errorf("%s: DONE delivered at %d before the last WRITE landed at %d", id, done, last)
				}
			}
			if pre.Snapshot().Waiting != 0 || dec.Snapshot().Waiting != 0 || dec.Snapshot().Running != 0 {
				t.Errorf("the pair did not drain: %+v %+v", pre.Snapshot(), dec.Snapshot())
			}
		})
	}
}

// A prompt the decode node can never hold is dropped at its door with a named fate; the host ends the
// prefill leg, which finishes as an error too, and the rest of the set is unharmed.
func TestPairDropsPromptTooLongForDecode(t *testing.T) {
	bothLoops(t, testPairDropsPromptTooLong)
}

func testPairDropsPromptTooLong(t *testing.T) {
	pre := pdEngine(t, "prefill", 1, 4096, 8, 0)
	dec := pdEngine(t, "decode", 1, 256, 4, 0)
	p := newPair(t, pre, dec)
	p.onFinish = func(n *node, f engine.Finished) {
		if n.addr == "d:1" && f.Reason == engine.FinishError {
			id := f.ID[:len(f.ID)-2]
			p.at(p.now, kArrive, func() {
				if err := p.nodes["p:1"].e.Finish(id+"/p", engine.FinishAbort, p.now); err != nil {
					t.Fatal(err)
				}
				p.drain(p.nodes["p:1"])
				p.kick(p.nodes["p:1"])
			})
		}
	}
	p.send(0, "ok", 20, 4, 601)
	p.send(0, "big", 300, 4, 602)
	p.send(100, "ok2", 30, 4, 603)
	p.run()
	pn, dn := p.nodes["p:1"], p.nodes["d:1"]
	for _, id := range []string{"ok", "ok2"} {
		if f := dn.fates[id+"/d"]; len(f) != 1 || f[0].OutputTokens != 4 {
			t.Errorf("%s decode leg: %+v", id, f)
		}
		if f := pn.fates[id+"/p"]; len(f) != 1 {
			t.Errorf("%s prefill leg: %+v", id, f)
		}
	}
	if f := dn.fates["big/d"]; len(f) != 1 || f[0].Reason != engine.FinishError {
		t.Errorf("the too-long decode leg: %+v, want one error finish", f)
	}
	if f := pn.fates["big/p"]; len(f) != 1 || f[0].Reason != engine.FinishError {
		t.Errorf("the too-long prefill leg: %+v, want one error finish", f)
	}
	if pre.Snapshot().Waiting != 0 {
		t.Errorf("the prefill node still holds work: %+v", pre.Snapshot())
	}
}

func TestEngineRefusesWrongLegsAndUnplacedPeers(t *testing.T) {
	pre := pdEngine(t, "prefill", 1, 1024, 4, 0)
	r := engine.Request{ID: "x", Prompt: []int32{1, 2, 3}, Output: []int32{4}, MaxOutputTokens: 1}
	if err := pre.Add(r, 0); err == nil {
		t.Error("a prefill node served a request that is not a leg")
	}
	r.RemoteDecode, r.Tags = true, map[string]string{TagBootstrapRoom: "7"}
	if err := pre.Add(r, 0); err == nil {
		t.Error("a node with no peer address served a leg")
	}
	if err := pre.SetPeerAddr("p:1"); err != nil {
		t.Fatal(err)
	}
	r.Tags = nil
	if err := pre.Add(r, 0); err == nil {
		t.Error("a leg with no bootstrap room was served")
	}
	r.Tags = map[string]string{TagBootstrapRoom: "7"}
	if err := pre.Add(r, 0); err != nil {
		t.Fatal(err)
	}
	r.ID = "y"
	if err := pre.Add(r, 0); err == nil {
		t.Error("a room used twice was served")
	}
	// METADATA from a decode node nobody placed: the first WRITE is refused.
	meta, _ := json.Marshal(map[string]any{"k": "metadata", "r": 7, "p": 1, "a": 0})
	if err := pre.Deliver(engine.PeerMessage{From: "d:1", To: "p:1", Seq: 1, Bytes: 10, Payload: meta}, 1); err != nil {
		t.Fatal(err)
	}
	var err error
	for i := 0; i < 5 && err == nil; i++ {
		var b engine.Batch
		if b, err = pre.Schedule(int64(10 * (i + 1))); err == nil && !b.Empty() {
			_, err = pre.Complete(b.ID, engine.Outcome{}, int64(10*(i+1))+5)
		}
	}
	if err == nil {
		t.Error("a WRITE to an unplaced peer was started")
	}
}

var _ = sched.Config{}

// The substrate's peer conformance suite accepts the node: its messages are valid, numbered from 1, drained
// once, and the same for the same script; a stray address is refused.
func TestPeerNodeMeetsThePeerContract(t *testing.T) {
	msg := func(seq uint64, kind string, room int64) engine.PeerMessage {
		p, _ := json.Marshal(map[string]any{"k": kind, "r": room, "p": 2, "a": 1})
		return engine.PeerMessage{From: "d:1", To: "p:1", Seq: seq, Bytes: int64(len(p)), Payload: p}
	}
	script := []enginetest.PeerStep{{At: 1, Msg: msg(1, "route", 9)}, {At: 2, Msg: msg(2, "metadata", 9)}, {At: 3, Msg: msg(3, "route", 10)}}
	err := enginetest.CheckPeered(func() (engine.Engine, error) {
		e := pdEngine(t, "prefill", 16, 1024, 8, 0)
		return e, e.SetPeerAddr("p:1")
	}, script)
	if err != nil {
		t.Fatal(err)
	}
}

// An idle request costs the engine layer nothing per step: with many requests waiting for a peer that
// has not answered, a Schedule call does the work of the few it can change.
func BenchmarkScheduleWithIdleRequestsWaitingForTheirPeer(b *testing.B) {
	e := pdEngine(&testing.T{}, "decode", 16, 1<<20, 4096, 4096)
	if err := e.SetPeerAddr("d:1"); err != nil {
		b.Fatal(err)
	}
	for i := 0; i < 4000; i++ {
		r := engine.Request{ID: fmt.Sprint("r", i), Prompt: make([]int32, 32), Output: []int32{5, 6}, MaxOutputTokens: 2, RemotePrefill: true, Peer: &plan.Endpoint{},
			Tags: map[string]string{TagBootstrapRoom: fmt.Sprint(i + 1), TagBootstrapHost: "p:1"}}
		if err := e.Add(r, 0); err != nil {
			b.Fatal(err)
		}
	}
	e.Outbox()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := e.Schedule(int64(i)); err != nil {
			b.Fatal(err)
		}
	}
}

// An overlap node keeps two batches in flight, the other one: the engine's limit is what the loop's
// result queue allows (prefill.py:977-1133, decode.py:4108-4183@c4af57ff), and the pair completes
// the same requests either way.
func TestPairNodesKeepAsManyBatchesInFlightAsTheirLoopAllows(t *testing.T) {
	for _, tc := range []struct {
		overlap bool
		want    int
	}{{false, 1}, {true, 2}} {
		pdOverlap = tc.overlap
		for _, mode := range []string{"prefill", "decode"} {
			if got := pdEngine(t, mode, 16, 4096, 4, 4).InFlightLimit(); got != tc.want {
				t.Errorf("overlap %v, %s node: in-flight limit %d, want %d", tc.overlap, mode, got, tc.want)
			}
		}
	}
	pdOverlap = false
}

// An abort can arrive after a prefill is launched and before the host returns
// its result. Already-issued WRITEs may land, but a late result must not issue more.
func TestPairAbortDuringPrefill(t *testing.T) {
	bothLoops(t, func(t *testing.T) {
		for _, prompt := range []int{64, 128, 256} {
			t.Run(fmt.Sprintf("prompt-%d", prompt), func(t *testing.T) {
				pre := pdEngine(t, "prefill", 16, 4096, 8, 0)
				dec := pdEngine(t, "decode", 16, 4096, 4, 4)
				p := newPair(t, pre, dec)
				p.send(0, "a", prompt, 6, roomOf(0))
				p.runUntil(func() bool { return p.nodes["p:1"].inFlight > 0 })
				launched := pre.Snapshot()
				if launched.KVBlocksUsed == 0 || launched.InFlight != min(prompt/64, pre.InFlightLimit()) {
					t.Fatalf("prefill did not launch the expected chunks: %+v", launched)
				}
				passes, writes := p.passes["p:1 a/p"], len(p.writes)
				if err := dec.Finish("a/d", engine.FinishAbort, p.now); err != nil {
					t.Fatal(err)
				}
				if err := pre.Finish("a/p", engine.FinishAbort, p.now); err != nil {
					t.Fatal(err)
				}
				for _, addr := range []string{"p:1", "d:1"} {
					p.drain(p.nodes[addr])
					p.kick(p.nodes[addr])
				}
				if launched.InFlight == 2 {
					p.runUntil(func() bool { return p.nodes["p:1"].inFlight < 2 })
					if s := pre.Snapshot(); s.InFlight != 1 || s.KVBlocksUsed != launched.KVBlocksUsed {
						t.Errorf("prefill KV changed before the final result: %d blocks to %+v", launched.KVBlocksUsed, s)
					}
				}
				p.run()
				if got := p.passes["p:1 a/p"]; got != passes {
					t.Errorf("%d extra passes after abort", got-passes)
				}
				if len(p.writes) != writes {
					t.Errorf("WRITE count changed from %d to %d after abort", writes, len(p.writes))
				}
				if got := p.nodes["p:1"].fates["a/p"]; len(got) > 1 || len(got) == 1 && got[0].Reason != engine.FinishError {
					t.Errorf("prefill after abort: %+v", got)
				}
				if s := pre.Snapshot(); s.KVBlocksUsed != 0 || s.Waiting != 0 || s.InFlight != 0 || pre.pd.be.Pending() != 0 {
					t.Errorf("prefill did not drain: %+v, pending WRITEs %d", s, pre.pd.be.Pending())
				}
				if p.lastMsg("done", "d:1", int64(roomOf(0))) >= 0 {
					t.Error("cancelled prefill sent DONE")
				}
				p.send(p.now+1, "b", 64, 6, roomOf(0))
				p.run()
				if f := p.nodes["d:1"].fates["b/d"]; len(f) != 1 || f[0].OutputTokens != 6 {
					t.Errorf("next decode: %+v, want six tokens once", f)
				}
			})
		}
	})
}

// Admit the whole group before the next Schedule so their WRITEs contend
// for one worker. All metadata comes from the same decode endpoint.
func admittedPrefills(t *testing.T, backend string, length int, ids ...string) *Engine {
	t.Helper()
	pre := pdEngineWithBackend(t, "prefill", backend, 16, 4096, 8, 0)
	if err := pre.SetPeerAddr("p:1"); err != nil {
		t.Fatal(err)
	}
	if err := pre.PlacePeer("d:1", plan.Endpoint{}); err != nil {
		t.Fatal(err)
	}
	for i, id := range ids {
		prompt := make([]int32, length)
		prompt[0] = int32(i + 200)
		req := engine.Request{ID: id, Prompt: prompt, MaxOutputTokens: 1, Output: []int32{300},
			RemoteDecode: true, Tags: map[string]string{TagBootstrapRoom: fmt.Sprint(roomOf(i))}}
		if err := pre.Add(req, 0); err != nil {
			t.Fatal(err)
		}
	}
	for i := range ids {
		deliverPrefillMetadata(t, pre, roomOf(i), length/16, i, 1)
	}
	return pre
}

func deliverPrefillMetadata(t *testing.T, pre *Engine, room, pages, slot int, at engine.Time) {
	t.Helper()
	data, err := json.Marshal(map[string]any{"k": "metadata", "r": room, "p": pages, "a": slot})
	if err != nil {
		t.Fatal(err)
	}
	msg := engine.PeerMessage{From: "d:1", To: "p:1", Seq: uint64(slot + 1), Bytes: int64(len(data)), Payload: data}
	if err := pre.Deliver(msg, at); err != nil {
		t.Fatal(err)
	}
}

func TestPairAbortBetweenPrefillChunks(t *testing.T) {
	bothLoops(t, func(t *testing.T) {
		pre := admittedPrefills(t, "nixl", 256, "a")
		b, err := pre.Schedule(2)
		if err != nil || b.Empty() {
			t.Fatalf("first chunk: %v, %v", b, err)
		}
		if _, err := pre.Complete(b.ID, engine.Outcome{}, 3); err != nil {
			t.Fatal(err)
		}
		if err := pre.Finish("a", engine.FinishAbort, 4); err != nil {
			t.Fatal(err)
		}
		next, err := pre.Schedule(5)
		if err != nil || !next.Empty() || len(next.TransfersStarted) != 0 || len(pre.pd.rooms) != 0 {
			t.Fatalf("aborted chunk rescheduled: %+v, err=%v, rooms=%v", next, err, pre.pd.rooms)
		}
	})
}

// A failed WRITE promotes its successor before Schedule hands it to the host.
// If that successor is cancelled, the next request must still make progress.
func TestPairMooncakeAbortPromotedWrite(t *testing.T) {
	bothLoops(t, func(t *testing.T) {
		pre := admittedPrefills(t, "mooncake", 16, "a", "b", "c")
		b, err := pre.Schedule(2)
		if err != nil || b.Empty() {
			t.Fatalf("prefill: %v, %v", b, err)
		}
		if _, err := pre.Complete(b.ID, engine.Outcome{}, 3); err != nil {
			t.Fatal(err)
		}
		first, err := pre.Schedule(4)
		if err != nil || len(first.TransfersStarted) != 1 || first.TransfersStarted[0].Request != "a" {
			t.Fatalf("first WRITE: %+v, %v", first.TransfersStarted, err)
		}
		if err := pre.Finish("a", engine.FinishAbort, 5); err != nil {
			t.Fatal(err)
		}
		if err := pre.TransferDone(first.TransfersStarted[0].ID, false, 5); err != nil {
			t.Fatal(err)
		}
		if err := pre.Finish("b", engine.FinishAbort, 5); err != nil {
			t.Fatal(err)
		}
		next, err := pre.Schedule(6)
		if err != nil || len(next.TransfersStarted) != 1 || next.TransfersStarted[0].Request != "c" {
			t.Fatalf("expected only c to start, got %+v, %v", next.TransfersStarted, err)
		}
		if err := pre.TransferDone(next.TransfersStarted[0].ID, true, 7); err != nil {
			t.Fatal(err)
		}
		last, err := pre.Schedule(8)
		if err != nil || len(last.Finished) != 1 || last.Finished[0].ID != "c" || last.Finished[0].Reason != engine.FinishLength {
			t.Errorf("final request: %+v, %v", last.Finished, err)
		}
		if len(pre.pd.rooms) != 0 || pre.pd.be.Pending() != 0 || len(pre.pd.writes) != 0 {
			t.Error("resources still held after final WRITE")
		}
		checkFreshBootstrap(t, pre, roomOf(1))
	})
}

// A cancelled request in the waiting queue must release its bootstrap room.
func TestPairAbortWaitingForPrefill(t *testing.T) {
	bothLoops(t, func(t *testing.T) {
		pre := admittedPrefills(t, "nixl", 64, "a", "b")
		first, err := pre.Schedule(2)
		if err != nil || len(first.Reqs) != 1 || first.Reqs[0].ID != "a" {
			t.Fatalf("first prefill batch: %+v, %v", first, err)
		}
		if err := pre.Finish("b", engine.FinishAbort, 3); err != nil {
			t.Fatal(err)
		}
		if _, err := pre.Complete(first.ID, engine.Outcome{}, 4); err != nil {
			t.Fatal(err)
		}
		after, err := pre.Schedule(5)
		if err != nil || len(after.TransfersStarted) != 1 || after.TransfersStarted[0].Request != "a" {
			t.Fatalf("pending prefill after cancellation: %+v, %v", after, err)
		}
		if err := pre.TransferDone(after.TransfersStarted[0].ID, true, 6); err != nil {
			t.Fatal(err)
		}
		checkFreshBootstrap(t, pre, roomOf(1))
	})
}

func checkFreshBootstrap(t *testing.T, pre *Engine, room int) {
	t.Helper()
	// No metadata has arrived for the new request.
	d := engine.Request{ID: "d", Prompt: make([]int32, 16), Output: []int32{300}, MaxOutputTokens: 1,
		RemoteDecode: true, Tags: map[string]string{TagBootstrapRoom: fmt.Sprint(room)}}
	if err := pre.Add(d, 9); err != nil {
		t.Fatal(err)
	}
	if b, err := pre.Schedule(10); err != nil || !b.Empty() || len(b.TransfersStarted) != 0 {
		t.Fatalf("reused room started without new metadata: %+v, %v", b, err)
	}
	deliverPrefillMetadata(t, pre, room, 1, 3, 11)
	if b, err := pre.Schedule(12); err != nil || len(b.Reqs) != 1 || b.Reqs[0].ID != d.ID {
		t.Errorf("request did not start with fresh metadata: %+v, %v", b, err)
	}
}

// A failure can arrive after Complete queued the final WRITE and before
// Schedule has handed it to the host.
func TestPairWriteFailsBeforeFinalHandoff(t *testing.T) {
	bothLoops(t, func(t *testing.T) {
		pre := admittedPrefills(t, "nixl", 128, "a")
		first, err := pre.Schedule(2)
		if err != nil || first.Empty() {
			t.Fatalf("first chunk: %+v, %v", first, err)
		}
		if _, err := pre.Complete(first.ID, engine.Outcome{}, 3); err != nil {
			t.Fatal(err)
		}
		next, err := pre.Schedule(4)
		if err != nil || next.Empty() || len(next.TransfersStarted) != 1 || next.TransfersStarted[0].Request != "a" {
			t.Fatalf("first WRITE and second chunk: %+v, %v", next, err)
		}
		if _, err := pre.Complete(next.ID, engine.Outcome{}, 5); err != nil {
			t.Fatal(err)
		}
		if err := pre.TransferDone(next.TransfersStarted[0].ID, false, 6); err != nil {
			t.Fatal(err)
		}
		done, err := pre.Schedule(7)
		if err != nil || len(done.TransfersStarted) != 0 || len(done.Finished) != 1 || done.Finished[0].ID != "a" || done.Finished[0].Reason != engine.FinishError {
			t.Fatalf("failed prefill: transfers=%+v finished=%+v err=%v", done.TransfersStarted, done.Finished, err)
		}
		if len(pre.pd.rooms) != 0 || pre.pd.be.Pending() != 0 || len(pre.pd.writes) != 0 {
			t.Error("failed prefill retained resources")
		}
	})
}
