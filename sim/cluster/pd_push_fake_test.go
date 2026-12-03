package cluster

import (
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/internal/testutil"
	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/enginetest"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/units"
)

// sgEngine is a test-only engine shaped like the SGLang pair of ENGINE_HOST.md: it implements
// engine.Peered, PeerPlaced and Planned (and PeerWriteBytes) and the protocol of the two sides.
//
//	decode  Add:        ROUTE{room} to the prefill engine (the bootstrap host the request names)
//	prefill ROUTE:      ROUTE_REPLY to the sender
//	decode  ROUTE_REPLY: METADATA{room} to the prefill engine
//	prefill METADATA:   the request may run its forward pass (it is bootstrapped)
//	prefill forward:    writeChunks WRITEs to the decode engine, one engine.Transfer each
//	prefill WRITEs landed: DONE{room} to the decode engine, and the leg finishes (length, 0 tokens)
//	decode  DONE:       the request may run; its first step emits the first token
//
// It refuses what it cannot ever serve (a prompt over maxPrompt) and a request that is neither
// RemoteDecode nor RemotePrefill, as the real engine does for a colocated request.
type sgEngine struct {
	*enginetest.FIFO // Fields, Metrics, InFlightLimit
	addr             string
	maxPrompt        int
	writeChunks      int
	placed           map[string]plan.Endpoint

	reqs     map[string]*sgReq // by request id
	byRoom   map[string]*sgReq
	early    map[string][]string // messages that reached a room before its request
	outbox   []engine.PeerMessage
	seq      uint64
	nextID   engine.BatchID
	nextXfer engine.TransferID
	xfers    map[engine.TransferID]*sgReq
	inFlight []engine.Batch

	addedAt map[string]int64 // when each request reached Add
	tags    map[string]map[string]string
	reqSeen map[string]engine.Request
}

type sgReq struct {
	r        engine.Request
	room     string
	prefill  bool
	peerAddr string // prefill: the decode engine (from ROUTE); decode: the prefill engine
	ready    bool   // prefill: METADATA arrived
	computed bool
	running  bool
	writes   int // prefill: WRITEs still in flight
	started  bool
	finish   bool // prefill: leg to finish at the next Schedule
	gotDone  bool // decode
	out      int
	order    int
}

func newSGEngine(addr string, maxPrompt int) *sgEngine {
	f, err := enginetest.NewFIFO(enginetest.FIFOConfig{MaxRunning: 1, TokenBudget: 8, InFlight: 1, StepBaseUs: 50})
	if err != nil {
		panic(err)
	}
	return &sgEngine{FIFO: f, addr: addr, maxPrompt: maxPrompt, writeChunks: 2, placed: map[string]plan.Endpoint{},
		reqs: map[string]*sgReq{}, byRoom: map[string]*sgReq{}, early: map[string][]string{},
		xfers: map[engine.TransferID]*sgReq{}, addedAt: map[string]int64{}, reqSeen: map[string]engine.Request{}}
}

func (e *sgEngine) PeerAddr() string { return e.addr }
func (e *sgEngine) SetPeerAddr(a string) error {
	e.addr = a
	return nil
}
func (e *sgEngine) PlacePeer(addr string, at plan.Endpoint) error {
	e.placed[addr] = at
	return nil
}
func (e *sgEngine) Plan() plan.PoolPlan {
	return plan.PoolPlan{Hardware: "fake-chip", Layout: plan.Layout{Tensor: 1, RanksPerNode: 1, Nodes: 1}}
}
func (e *sgEngine) PeerWriteBytes(t engine.Transfer) (int64, bool) {
	return int64(t.Tokens) * 100, true
}
func (e *sgEngine) Outbox() []engine.PeerMessage {
	o := e.outbox
	e.outbox = nil
	return o
}
func (e *sgEngine) send(to, kind, room string) {
	e.seq++
	e.outbox = append(e.outbox, engine.PeerMessage{From: e.addr, To: to, Seq: e.seq, Bytes: 64, Payload: []byte(kind + " " + room)})
}

// live is how many requests the engine still holds.
func (e *sgEngine) live() int { return len(e.reqs) }

func (e *sgEngine) Add(r engine.Request, now engine.Time) error {
	if err := r.Validate(); err != nil {
		return err
	}
	if r.RemoteDecode == r.RemotePrefill {
		return fmt.Errorf("sgengine: request %s is colocated, and a prefill or decode pool serves only its own role", r.ID)
	}
	if len(r.Prompt) > e.maxPrompt {
		return fmt.Errorf("sgengine: request %s has %d prompt tokens, more than the %d this engine can ever hold", r.ID, len(r.Prompt), e.maxPrompt)
	}
	room := r.Tags["bootstrap_room"]
	q := &sgReq{r: r, room: room, prefill: r.RemoteDecode, order: len(e.addedAt)}
	e.reqs[r.ID], e.byRoom[room] = q, q
	e.addedAt[r.ID] = now
	e.reqSeen[r.ID] = r
	if !q.prefill {
		q.peerAddr = r.Tags["bootstrap_host"]
		e.send(q.peerAddr, "ROUTE", room)
	}
	for _, m := range e.early[room] {
		e.handle(q, m, q.peerAddr)
	}
	delete(e.early, room)
	return nil
}

func (e *sgEngine) handle(q *sgReq, kind, from string) {
	switch kind {
	case "ROUTE":
		q.peerAddr = from
		e.send(from, "ROUTE_REPLY", q.room)
	case "METADATA":
		q.ready = true
	case "ROUTE_REPLY":
		e.send(q.peerAddr, "METADATA", q.room)
	case "DONE":
		q.gotDone = true
	}
}

func (e *sgEngine) Deliver(m engine.PeerMessage, now engine.Time) error {
	if m.To != e.addr {
		return fmt.Errorf("sgengine: message for %s delivered to %s", m.To, e.addr)
	}
	kind, room, _ := strings.Cut(string(m.Payload), " ")
	q := e.byRoom[room]
	if q == nil {
		e.early[room] = append(e.early[room], kind)
		return nil
	}
	e.handle(q, kind, m.From)
	return nil
}

func (e *sgEngine) Schedule(now engine.Time) (engine.Batch, error) {
	if len(e.inFlight) > 0 {
		return engine.Batch{}, engine.ErrNoCapacity
	}
	var b engine.Batch
	for _, q := range e.sorted() {
		switch {
		case q.prefill && q.finish:
			b.Finished = append(b.Finished, engine.Finished{ID: q.r.ID, Reason: engine.FinishLength})
			e.drop(q)
		case q.prefill && q.computed && !q.started:
			q.started = true
			to := e.placed[q.peerAddr]
			for c := 0; c < e.writeChunks; c++ {
				e.nextXfer++
				e.xfers[e.nextXfer] = q
				q.writes++
				tokens := (len(q.r.Prompt) + e.writeChunks - 1) / e.writeChunks
				b.TransfersStarted = append(b.TransfersStarted, engine.Transfer{ID: e.nextXfer, Request: q.r.ID,
					Kind: engine.TransferStore, Tokens: tokens, Blocks: 1,
					Move: plan.Transfer{Tokens: units.Tokens(tokens), Kind: plan.TransferPeer, To: to}})
			}
		case q.prefill && q.ready && !q.computed && !q.running:
			q.running = true
			b.Reqs = append(b.Reqs, engine.Scheduled{ID: q.r.ID, Tokens: len(q.r.Prompt), PromptLen: len(q.r.Prompt)})
		case !q.prefill && q.gotDone && !q.running:
			q.running = true
			b.Reqs = append(b.Reqs, engine.Scheduled{ID: q.r.ID, Tokens: 1, Computed: len(q.r.Prompt) + q.out, PromptLen: len(q.r.Prompt)})
		}
	}
	if len(b.Reqs) > 0 {
		e.nextID++
		b.ID = e.nextID
		e.inFlight = append(e.inFlight, b)
	}
	return b, nil
}

func (e *sgEngine) sorted() []*sgReq {
	out := make([]*sgReq, 0, len(e.reqs))
	for _, q := range e.reqs {
		out = append(out, q)
	}
	for i := 1; i < len(out); i++ {
		for j := i; j > 0 && out[j].order < out[j-1].order; j-- {
			out[j], out[j-1] = out[j-1], out[j]
		}
	}
	return out
}

func (e *sgEngine) drop(q *sgReq) {
	delete(e.reqs, q.r.ID)
	delete(e.byRoom, q.room)
	for id, x := range e.xfers {
		if x == q {
			delete(e.xfers, id)
		}
	}
}

func (e *sgEngine) StepTime(engine.Batch) engine.Duration { return 100 }

func (e *sgEngine) Complete(id engine.BatchID, _ engine.Outcome, _ engine.Time) (engine.Result, error) {
	if len(e.inFlight) == 0 || e.inFlight[0].ID != id {
		return engine.Result{}, engine.ErrUnknownBatch
	}
	b := e.inFlight[0]
	e.inFlight = nil
	res := engine.Result{Emitted: map[string]int{}}
	for _, s := range b.Reqs {
		q := e.reqs[s.ID]
		if q == nil {
			continue
		}
		q.running = false
		if q.prefill {
			q.computed = true
			continue
		}
		q.out++
		res.Emitted[q.r.ID] = 1
		if q.out == 1 {
			res.FirstTokens = append(res.FirstTokens, q.r.ID)
		}
		if q.out >= len(q.r.Output) {
			res.Finished = append(res.Finished, engine.Finished{ID: q.r.ID, Reason: engine.FinishStop, OutputTokens: q.out})
			e.drop(q)
		}
	}
	return res, nil
}

func (e *sgEngine) TransferDone(id engine.TransferID, ok bool, _ engine.Time) error {
	q, found := e.xfers[id]
	if !found {
		return engine.ErrUnknownTransfer
	}
	delete(e.xfers, id)
	q.writes--
	if q.writes == 0 {
		e.send(q.peerAddr, "DONE", q.room)
		q.finish = true
	}
	return nil
}

func (e *sgEngine) Finish(id string, _ engine.FinishReason, _ engine.Time) error {
	if q := e.reqs[id]; q != nil {
		e.drop(q)
	}
	return nil
}

func (e *sgEngine) NextWake(engine.Time) (engine.Time, bool) { return 0, false }
func (e *sgEngine) Snapshot() engine.State {
	return engine.State{Waiting: len(e.reqs), InFlight: len(e.inFlight)}
}

// sgEnv prices a peer WRITE at writeTicks alone and refuses every other question by name.
type sgEnv struct {
	testutil.PullEnv
	writeTicks int64
}

func (w sgEnv) PeerWriteDemand(plan.PoolPlan, engine.Transfer, int64) (kernel.TransferDemand, error) {
	return kernel.TransferDemand{Floor: time.Duration(w.writeTicks) * time.Microsecond}, nil
}

// pushFixture is a push-model deployment of prefill and decode sgEngines.
type pushFixture struct {
	cfg     DeploymentConfig
	engines []*sgEngine // by instance index
}

func newPushFixture(prefill, decode int, maxPrefillPrompt, maxDecodePrompt int) *pushFixture {
	f := &pushFixture{cfg: newTestDisaggDeploymentConfig(prefill+decode, prefill, decode)}
	f.cfg.PDPush = true
	f.cfg.PeerMessageLatency = 20
	f.cfg.PeerEndpoint = testInstanceEndpoint
	f.cfg.NewEngine = func(index int, ic sim.InstanceConfig) (*sim.EngineDriver, error) {
		max := maxPrefillPrompt
		if index >= prefill {
			max = maxDecodePrompt
		}
		e := newSGEngine("sg:"+strconv.Itoa(1000), max)
		for len(f.engines) <= index {
			f.engines = append(f.engines, nil)
		}
		f.engines[index] = e
		return sim.NewEngineDriver(e, sim.EngineDriverConfig{Horizon: ic.Horizon,
			Environment: sgEnv{PullEnv: testutil.FixedPull(16, func(int64, plan.Endpoint, plan.Endpoint) int64 { return 1 }), writeTicks: 200}}), nil
	}
	return f
}
