package cmd

// blis estimate on an agentic replay (the InferenceX agentic scenario): the reduced form answers it
// without the instances' event loop. The workload side is the replay's own driver (the aiperf
// scenario's session trees, subagent fan-out, joins, barriers, idle caps and recycling), stepped on
// its own with each request served for the time the reduced form prices it, so the driver's rules
// are run's, not re-written; the engine side is the open-loop form at the rate the driver sends in
// its measured window, over the law of the prompts it sends: each the tokens it prefills and the
// prefix the engine holds in its prefix cache. The cache is priced from the session structure and
// the pool: a request's prefix is held when its session tree is resident, the part it shares with
// the tree's latest context of its stream (or, for a stream's first turn, the tree's latest context),
// in whole blocks and never the whole prompt (the engine recomputes the last token); the trees are
// resident least recently used first within the pool's tokens, as the engine's free-block queue
// evicts the blocks freed longest ago. The service law and the driver's stream are iterated to a
// fixed point: the stream depends on how fast requests return, and the prices on the stream.

import (
	"errors"
	"github.com/sirupsen/logrus"

	"container/heap"
	"container/list"
	"fmt"
	"math"
	"runtime/debug"
	"sort"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"

	sim "github.com/inference-sim/inference-sim/sim"
	simworkload "github.com/inference-sim/inference-sim/sim/workload"
)

// agenticLaw is the measured requests of an agentic stream, reduced to at most 16 buckets of equal
// count ordered by the tokens they prefill: each bucket's mean whole prompt and mean cached prefix.
type agenticLaw struct {
	buckets []agxBucket
	hit     float64 // the share of the measured prompt tokens the prefix cache held
	stats   simworkload.AgentXStats
}

type agxBucket struct{ prompt, cached float64 }

// agxRec is one request the driver sent: its prompt, the prefix the cache held, its output, and
// whether it is measured (a profiling request completed in the window).
type agxRec struct {
	prompt, cached, out int
	profile             bool
	doneUs              int64
}

// agxStreamCache is one stream's part of the prefix cache: the latest prompt it sent, the deepest
// recurrent state it published (a hybrid model's), and the tokens it alone holds (its context past
// what it shares with the prompt it branched from), the unit the pool evicts.
type agxStreamCache struct {
	tree   *agxTree
	name   string
	prompt simworkload.AgentXPromptShape
	state  int
	tokens int
	elem   *list.Element
}

// agxTree is one session tree's streams in the prefix cache (prompts share prefixes only within a
// tree instance).
type agxTree struct {
	streams map[string]*agxStreamCache
	latest  *agxStreamCache // the stream that sent the tree's latest prompt
}

// agxCache is the prefix cache as the session structure and the pool make it: the streams' contexts
// within the pool's tokens, the least recently used evicted first, as the engine's eviction takes the
// least recently used leaves (a stream's own context is its leaf; the prefix it shares stays with the
// stream it branched from).
type agxCache struct {
	capacity, block, used int
	// stateGrid, when positive, is a hybrid model's state grid (the engine's PrefixStateGrid): a hit
	// ends at the deepest recurrent state on the matched path, and a request publishes one at the last
	// grid point of its full-KV hit past it. Zero: every cached block is reusable.
	stateGrid int
	evictions int // streams evicted, for the log
	peak      int // the most tokens held at once, for the log
	trees     map[int]*agxTree
	lru       *list.List // front: most recently used
}

func newAgxCache(capacity, block, stateGrid int) *agxCache {
	return &agxCache{capacity: capacity, block: max(block, 1), stateGrid: stateGrid, trees: map[int]*agxTree{}, lru: list.New()}
}

// send returns the prefix the cache holds for a request of the given prompt shape and admits its
// prompt: the prefix it shares with its stream's last prompt, or for a stream's first turn (or a
// stream whose context was evicted) with its tree's latest prompt (a generated output is not the next
// prompt's assistant content, which is the recorded one, so it is never a hit), in whole blocks,
// never the whole prompt.
func (c *agxCache) send(req *sim.Request, shape simworkload.AgentXPromptShape) int {
	tag := req.Agentic
	if tag == nil {
		return 0
	}
	t := c.trees[tag.Tree]
	if t == nil {
		t = &agxTree{streams: map[string]*agxStreamCache{}}
		c.trees[tag.Tree] = t
	}
	sc, own := t.streams[tag.Stream]
	base := sc
	if !own {
		base = t.latest
	}
	full, cached, state := 0, 0, 0
	if base != nil {
		full = shape.CommonPrefix(base.prompt) / c.block * c.block
		full = min(full, max(shape.Len()-1, 0))
		cached = full
		if c.stateGrid > 0 {
			// The hit ends at the deepest state on the matched path: the state the stream (or the
			// stream it branches from) left, if it lies within the match.
			cached = 0
			if base.state <= full {
				cached = base.state
			}
		}
	}
	if c.stateGrid > 0 {
		// A finished request donates the state it last tracked, its prompt's end on the grid
		// (_select_finished_checkpoint, the prefill boundary a request tracks), which the next turn
		// of its stream, or a stream branching from it, can match.
		state = shape.Len() / c.stateGrid * c.stateGrid
	}
	if !own {
		sc = &agxStreamCache{tree: t, name: tag.Stream}
		t.streams[tag.Stream] = sc
	}
	sc.prompt, sc.state = shape, state
	t.latest = sc
	c.touch(sc, shape.Len()-full) // the tokens past the full-KV match are new to the tree
	return cached
}

// done adds a completed request's output to its stream's footprint (the engine keeps its blocks).
func (c *agxCache) done(req *sim.Request) {
	if req.Agentic == nil {
		return
	}
	if t := c.trees[req.Agentic.Tree]; t != nil {
		if sc, ok := t.streams[req.Agentic.Stream]; ok {
			c.touch(sc, len(req.OutputTokens))
		}
	}
}

// touch adds tokens to a stream, makes it the most recently used, and evicts the least recently used
// streams past the pool (never the one touched).
func (c *agxCache) touch(sc *agxStreamCache, add int) {
	sc.tokens += add
	c.used += add
	c.peak = max(c.peak, c.used)
	if sc.elem != nil {
		c.lru.MoveToFront(sc.elem)
	} else {
		sc.elem = c.lru.PushFront(sc)
	}
	for c.used > c.capacity && c.lru.Len() > 1 {
		back := c.lru.Back()
		v := back.Value.(*agxStreamCache)
		if v == sc {
			break
		}
		c.lru.Remove(back)
		c.evictions++
		c.used -= v.tokens
		delete(v.tree.streams, v.name)
		if v.tree.latest == v {
			v.tree.latest = nil
		}
	}
}

// agxEvent is a send coming due or a completion in the driver's stand-alone loop.
type agxEvent struct {
	at   int64
	seq  int64
	req  *sim.Request
	done bool
}

type agxQueue []agxEvent

func (q agxQueue) Len() int { return len(q) }
func (q agxQueue) Less(i, j int) bool {
	if q[i].at != q[j].at {
		return q[i].at < q[j].at
	}
	return q[i].seq < q[j].seq
}
func (q agxQueue) Swap(i, j int) { q[i], q[j] = q[j], q[i] }
func (q *agxQueue) Push(x any)   { *q = append(*q, x.(agxEvent)) }
func (q *agxQueue) Pop() any {
	old := *q
	x := old[len(old)-1]
	*q = old[:len(old)-1]
	return x
}

// agxPrefixReplay is an engine's own prefix cache driven through each request's cache calls (the
// SGLang engine's and the vLLM engine's sched.CacheReplay): admission with the prompt, the decode's
// progress, the finish. Lengths are tokens. Admit returns the prefix the cache held and the prompt's
// keys when they are its tokens (for the next prompt of the stream to be rendered from).
type agxPrefixReplay interface {
	// At sets the time, in microseconds, of the calls that follow.
	At(now int64)
	CanAdmit() bool
	Admit(id string, shape simworkload.AgentXPromptShape, out int, prev *simworkload.AgentXPrompt) (int, []int64, error)
	Decode(id string, committed int) error
	Finish(id string, shape simworkload.AgentXPromptShape, out int, keys []int64) error
}

// errAgxNoRoom is an engine cache that has no room to admit a request now.
var errAgxNoRoom = errors.New("no KV room to admit the request now")

// agxEngineReplay is the engine's own prefix cache as the estimate drives it, or false for an engine
// that offers none.
func agxEngineReplay(eng engine.Engine, rend *simworkload.AgentXRenderer) (agxPrefixReplay, bool, error) {
	if r, ok, err := sglangPrefixReplay(eng, rend); ok {
		return r, true, err
	}
	return vllmPrefixReplay(eng)
}

// agxLive is a request the replayed cache holds: admitted at start, done at end, its decode taken
// to run evenly between.
type agxLive struct {
	req         *sim.Request
	shape       simworkload.AgentXPromptShape
	start, end  int64
	prompt, out int
	keys        []int64 // the prompt's tokens, when the replay keys on tokens
	decoded     int     // the tokens it was last taken to
	cached      int     // the prefix the cache held at its admission
	first       int64   // when its first token is out
}

// agxPasses is the most passes of the fixed point between the driver's stream and the service law.
const agxPasses = 14

// agxSessionPasses is the most passes on the session model's cache, and agxReplayPasses the most on the
// engine's own cache after them.
const (
	agxSessionPasses = 9
	agxReplayPasses  = 4
)

// agxDecodeStride is the fewest tokens a live request's decode is advanced by between its admission
// and its finish: a KV block's worth, which is what the allocation grows by.
const agxDecodeStride = 256

// agxLaw is a service law of the fixed point: the time to first token by the tokens a request
// prefills, and the time per output token.
type agxLaw struct {
	ttft func(newTok float64) float64
	tpot float64
}

// towards is the mean log ratio of law n to l (over the prefill lengths xs, and the time per output
// token): positive when n is the slower.
func (l agxLaw) towards(n agxLaw, xs []float64) float64 {
	var s float64
	for _, x := range xs {
		s += math.Log(math.Max(n.ttft(x), 1e-9) / math.Max(l.ttft(x), 1e-9))
	}
	return s/float64(max(len(xs), 1)) + math.Log(math.Max(n.tpot, 1e-12)/math.Max(l.tpot, 1e-12))
}

// mean is the geometric mean of two laws.
func (l agxLaw) mean(o agxLaw) (func(float64) float64, float64) {
	a, b := l.ttft, o.ttft
	return func(x float64) float64 { return math.Sqrt(a(x) * b(x)) }, math.Sqrt(l.tpot * o.tpot)
}

// agxStreamKey names a stream of a session tree; an empty stream names the tree.
type agxStreamKey struct {
	tree   int
	stream string
}

// agxWait is a sent request waiting for a request row of the replayed cache.
type agxWait struct {
	req   *sim.Request
	shape simworkload.AgentXPromptShape
	sent  int64
}

// agxStreamOf steps a fresh driver of the replay on its own: each request it sends is served for
// service(prompt, cached, output) microseconds; it returns the requests and the measured window. The
// prefix each request finds is the replayed engine cache's (rp), or, with none, the session model's
// (cache).
func (a *agentXRun) agxStreamOf(service func(prompt, cached, out int) int64, cache *agxCache, rp agxPrefixReplay) ([]agxRec, int64, int64, simworkload.AgentXStats, int, error) {
	cfg := a.cfg
	cfg.LengthsOnly = true // the prompts' lengths and shared prefixes, not their tokens
	drv, err := simworkload.NewAgentXReplay(a.corpus, cfg)
	if err != nil {
		return nil, 0, 0, simworkload.AgentXStats{}, 0, err
	}
	horizon := int64(math.MaxInt64)
	drv.BindHorizon(func(h int64) { horizon = h })
	q := &agxQueue{}
	var seq int64
	push := func(reqs []*sim.Request, done bool, at func(*sim.Request) int64) {
		for _, r := range reqs {
			seq++
			heap.Push(q, agxEvent{at: at(r), seq: seq, req: r, done: done})
		}
	}
	arrival := func(r *sim.Request) int64 { return r.ArrivalTime }
	push(drv.Start(), false, arrival)
	var recs []agxRec
	idx := map[*sim.Request]int{}
	inFlight, peak := 0, 0
	now := int64(0)
	var live []*agxLive
	lastPrompt := map[agxStreamKey]*simworkload.AgentXPrompt{}
	var waiting []agxWait
	// progress takes every live request's decode to where it is at now.
	// progress takes every live request's decode to where it is at now, in strides of
	// agxDecodeStride tokens (the KV a decode takes grows by blocks).
	// Its prefill runs evenly from its admission to its first token, its decode from there to its
	// end.
	progress := func() error {
		for _, l := range live {
			var c int
			switch {
			case now < l.first && l.first > l.start:
				c = l.cached + int(int64(l.prompt-l.cached)*(now-l.start)/(l.first-l.start))
			case l.end > l.first:
				c = l.prompt + int(int64(l.out)*min(now-l.first, l.end-l.first)/(l.end-l.first))
			default:
				c = l.prompt + l.out
			}
			if c < l.decoded+agxDecodeStride {
				continue
			}
			if err := rp.Decode(l.req.ID, c); err != nil {
				return err
			}
			l.decoded = c
		}
		return nil
	}
	admit := func(r *sim.Request, shape simworkload.AgentXPromptShape, sent int64) error {
		cached := 0
		var keys []int64
		if rp != nil {
			rp.At(now)
			if err := progress(); err != nil {
				return err
			}
			// A prompt is rendered from its stream's last (or its tree's latest) prompt.
			var prev *simworkload.AgentXPrompt
			t := r.Agentic
			if t != nil {
				if prev = lastPrompt[agxStreamKey{t.Tree, t.Stream}]; prev == nil {
					prev = lastPrompt[agxStreamKey{t.Tree, ""}]
				}
			}
			c, k, err := rp.Admit(r.ID, shape, len(r.OutputTokens), prev)
			if err != nil {
				return err // errAgxNoRoom included: the request waits
			}
			cached, keys = c, k
			if t != nil && keys != nil {
				p := &simworkload.AgentXPrompt{Shape: shape, Tokens: keys}
				lastPrompt[agxStreamKey{t.Tree, t.Stream}], lastPrompt[agxStreamKey{t.Tree, ""}] = p, p
			}
		} else {
			cached = cache.send(r, shape)
		}
		idx[r] = len(recs)
		recs = append(recs, agxRec{prompt: shape.Len(), cached: cached, out: len(r.OutputTokens),
			profile: r.Phase == sim.PhaseProfile, doneUs: -1})
		svc := max(service(len(r.InputTokens), cached, len(r.OutputTokens)), 1)
		end := max(sent+svc, now+1)
		if rp != nil {
			ttft := max(service(len(r.InputTokens), cached, 1), 0)
			first := min(now+ttft, end)
			live = append(live, &agxLive{req: r, shape: shape, start: now, end: end, first: first, prompt: shape.Len(),
				out: len(r.OutputTokens), keys: keys, decoded: cached, cached: cached})
		}
		seq++
		heap.Push(q, agxEvent{at: end, seq: seq, req: r, done: true})
		return nil
	}
	// admitWaiting admits the waiting requests in the order they were sent while the engine has a
	// row and the KV for them; a request the engine has no KV for waits for a finish, unless none is
	// running (it never fits).
	admitWaiting := func() error {
		for len(waiting) > 0 && rp.CanAdmit() {
			w := waiting[0]
			err := admit(w.req, w.shape, w.sent)
			if errors.Is(err, errAgxNoRoom) && len(live) > 0 {
				return nil
			}
			if err != nil {
				return err
			}
			waiting = waiting[1:]
		}
		return nil
	}
	fail := func(err error) ([]agxRec, int64, int64, simworkload.AgentXStats, int, error) {
		return nil, 0, 0, simworkload.AgentXStats{}, 0, err
	}
	for q.Len() > 0 {
		e := heap.Pop(q).(agxEvent)
		if e.at > horizon {
			break
		}
		now = e.at
		if !e.done {
			ok, more := drv.Gate(e.req, now)
			push(more, false, arrival)
			if !ok {
				continue
			}
			shape, ok := drv.Shape(e.req)
			if !ok {
				return fail(fmt.Errorf("the driver states no prompt shape for %s", e.req.ID))
			}
			inFlight++
			peak = max(peak, inFlight)
			if rp != nil {
				waiting = append(waiting, agxWait{req: e.req, shape: shape, sent: now})
				if err := admitWaiting(); err != nil {
					return fail(err)
				}
				continue
			}
			if err := admit(e.req, shape, now); err != nil {
				return fail(err)
			}
			continue
		}
		e.req.State = sim.StateCompleted
		inFlight--
		if rp != nil {
			if err := progress(); err != nil {
				return fail(err)
			}
			for k, l := range live {
				if l.req == e.req {
					if err := rp.Finish(l.req.ID, l.shape, l.out, l.keys); err != nil {
						return fail(err)
					}
					live = append(live[:k], live[k+1:]...)
					break
				}
			}
			if err := admitWaiting(); err != nil {
				return fail(err)
			}
		} else {
			cache.done(e.req)
		}
		if i, ok := idx[e.req]; ok {
			recs[i].doneUs = now
		}
		push(drv.OnComplete(e.req, now), false, arrival)
	}
	drv.Finish(now)
	ps, pe := drv.Window()
	return recs, ps, pe, drv.Stats(), peak, nil
}

// estimateAgentic answers an agentic replay by the reduced form and writes the Result, or returns
// why the reduced form does not answer it.
func (s *replaySession) estimateAgentic(d deployFacts) string {
	constantLoad := s.agx.spec != nil && s.agx.spec.Load != nil
	// A disaggregated pair holds the prompts' prefix cache on its prefill node, and its service law is the pair form's.
	node := 0
	if d.isPair() {
		if why := d.pairBlocker(); why != "" {
			return why
		}
		pre, _ := d.pairNodes()
		if len(pre) == 0 {
			return "a disaggregated deployment without both a prefill and a decode instance"
		}
		node = pre[0]
	} else if why := d.blocker(); why != "" {
		return why
	}
	drv := d.cs.Instances()[node].Driver()
	if drv == nil {
		return "an instance with no engine"
	}
	hf := drv.HostFacts()
	block := int(hf.Plan.PageTokens)
	if block <= 0 {
		block = 16
	}
	pool := int(d.cs.Instances()[node].TotalKvCapacityTokens())
	stateGrid, stateSlots := 0, 0 // a hybrid model's recurrent-state grid and slots, as the engine states them
	if g, ok := drv.Engine().(interface {
		PrefixStateGrid() int
		PrefixStateSlots() int
	}); ok {
		stateGrid, stateSlots = g.PrefixStateGrid(), g.PrefixStateSlots()
	}
	logrus.Infof("estimate: agentic prefix cache: pool %d tokens, block %d, state grid %d, state slots %d", pool, block, stateGrid, stateSlots)
	// The first service law: each prompt token prefilled at the rate of a few thousand a second and
	// each output token at a decode step of a few tens of milliseconds; the fixed point corrects it.
	ttftOf := func(newTok float64) float64 { return 0.05 + newTok/20000 }
	tpot := 0.02
	var a *reducedAnswer
	var w *reducedWorkload
	var lawOf *agenticLaw
	var grid *[2][]float64
	var win float64
	var measured int
	prev, prevHit := -1.0, 0.0
	var hist []float64 // the measured requests of each pass
	bracketing := false
	var fast, slow agxLaw // the latest laws on the fast and the slow side of the fixed point
	// replaying is the passes that drive the engine's own cache; replayed counts them.
	replaying, replayed := false, 0
	sessionHit := 0.0 // the session model's hit share when the engine's cache took over
	// the session model's settled pass, kept for the engine's cache to confirm
	var settledA *reducedAnswer
	var settledWin float64
	var settledMeasured int
	rend := simworkload.NewAgentXRenderer()
	if _, ok, _ := agxEngineReplay(drv.Engine(), rend); ok {
		// The engine's cache allocates for every request it holds: the collector runs, less often
		// than the timed form's.
		restoreGC()
		debug.SetGCPercent(400)
	}
	for iter := 0; iter < agxPasses; iter++ {
		svc := func(prompt, cached, out int) int64 {
			return int64(1e6 * (ttftOf(float64(prompt-cached)) + float64(max(out-1, 0))*tpot))
		}
		cache := newAgxCache(pool, block, stateGrid)
		var rp agxPrefixReplay
		// The session model's cache answers the passes until the fixed point settles on it; the
		// passes after drive the engine's own cache from that law, which costs as much as the
		// engine's block work, until the fixed point settles again.
		if replaying {
			r, ok, err := agxEngineReplay(drv.Engine(), rend)
			if err != nil {
				return "an agentic replay whose engine cache the estimate cannot replay: " + err.Error()
			}
			if ok {
				rp = r
			}
		}
		recs, ps, pe, stats, peak, err := s.agx.agxStreamOf(svc, cache, rp)
		logrus.Infof("estimate: agentic pass %d: %d sends, cache peak %d tokens, %d streams evicted, engine cache replayed %v", iter, len(recs), cache.peak, cache.evictions, rp != nil)
		if err != nil {
			return "an agentic replay its driver refuses: " + err.Error()
		}
		var m []agxRec
		for _, r := range recs {
			if r.profile && r.doneUs >= 0 && r.doneUs <= pe {
				m = append(m, r)
			}
		}
		if (len(m) == 0 || pe <= ps) && fast.ttft != nil {
			// A law so slow that no request completes in the window is the slow side of a swing: it and
			// the fastest-side law bracket the fixed point, which the passes bisect from here.
			slow, bracketing = agxLaw{ttftOf, tpot}, true
			ttftOf, tpot = fast.mean(slow)
			logrus.Infof("estimate: agentic pass %d: no measured request, the law bisected", iter)
			continue
		}
		if len(m) == 0 || pe <= ps {
			return "an agentic replay with no measured request"
		}
		win = float64(pe-ps) / 1e6
		measured = len(m)
		lawOf = agenticLawOf(m)
		lawOf.stats = stats
		w = &reducedWorkload{requests: len(m), clients: 1, generated: len(recs), agentic: lawOf, maxRunning: max(peak, 1),
			open: &openArrivals{rate: float64(len(m)) / win, scv: 1, span: win}}
		prompts, outs := make([]int, len(m)), make([]int, len(m))
		for i, r := range m {
			prompts[i], outs[i] = max(r.prompt, 1), max(r.out, 1)
		}
		w.setLaws(simworkload.LawOfSamples(prompts), simworkload.LawOfSamples(outs))
		var fresh float64
		for _, b := range lawOf.buckets {
			fresh += math.Max(b.prompt-b.cached, 1) / float64(len(lawOf.buckets))
		}
		w.probePrompt, w.budgetGrid = fresh, grid
		var why string
		if a, why = d.reduce(w); why != "" {
			return why
		}
		grid = w.budgetGrid // the engine's prefill rule, read once for the replay's prompts
		// the next service law: the form's time to first token by the tokens a request prefills
		// (piecewise linear through the buckets) and its time per output token
		xs, ys := make([]float64, len(lawOf.buckets)), make([]float64, len(lawOf.buckets))
		for i, b := range lawOf.buckets {
			xs[i], ys[i] = math.Max(b.prompt-b.cached, 1), a.byLength[i]
		}
		next := func(newTok float64) float64 { return interpolate(xs, ys, newTok) }
		// Near saturation the stream and the law chase each other: a slow law sends few requests, whose
		// law is fast, which sends many. A law is on the fast side of the fixed point when the law its
		// stream implies is slower, else on the slow side. Once the measured requests swing both ways by
		// more than half, the latest law of each side brackets the fixed point and each later pass is
		// priced on their geometric mean (a bisection in the law's logarithm); a loop that does not swing
		// takes each new law as it is.
		cur := agxLaw{ttftOf, tpot}
		if cur.towards(agxLaw{next, a.res.TPOTMean}, xs) > 0 {
			fast = cur
		} else {
			slow = cur
		}
		hist = append(hist, float64(measured))
		if n := len(hist); n >= 3 && (hist[n-1]-hist[n-2])*(hist[n-2]-hist[n-3]) < 0 &&
			math.Abs(math.Log(hist[n-1]/hist[n-2])) > math.Log(1.5) {
			bracketing = true
		}
		switch {
		case bracketing && fast.ttft != nil && slow.ttft != nil:
			ttftOf, tpot = fast.mean(slow)
		case constantLoad:
			// aiperf's constant load recycles a session as soon as one ends, so a faster law sends more requests and the
			// load they bring slows it: the stream answers the law with a gain above one, and the plain iteration swings
			// (310, 1,856, 8 measured requests on the catalog's constant-load preset). Each pass is priced on the geometric
			// mean of the law and the one its stream implies (a relaxed iteration), which settles a gain below three.
			ttftOf, tpot = cur.mean(agxLaw{next, a.res.TPOTMean})
		default:
			ttftOf, tpot = next, a.res.TPOTMean
		}
		logrus.Infof("estimate: agentic pass %d: %d measured, hit share %.4f, TPOT %.2f ms", iter, measured, lawOf.hit, 1000*a.res.TPOTMean)
		settled := prev > 0 && math.Abs(float64(measured)/prev-1) < 0.01 && (!replaying || math.Abs(lawOf.hit-prevHit) < 0.01)
		prev, prevHit = float64(measured), lawOf.hit
		if rp != nil {
			replayed++
		}
		engineCache := rp != nil || replaying
		if !replaying && (settled || iter >= agxSessionPasses-1) {
			if _, ok, _ := agxEngineReplay(drv.Engine(), rend); ok {
				// The session model has settled: the engine's cache takes over.
				replaying, hist, bracketing, sessionHit = true, nil, false, lawOf.hit
				fast, slow = agxLaw{}, agxLaw{}
				settledA, settledWin, settledMeasured = a, win, measured
				continue
			}
		}
		// One pass on the engine's cache is enough when its hit share is within a point of the session
		// model's and its measured requests within two percent: the engine's cache confirms the session
		// model's, and the settled pass's answer stands. A larger shift moves the law, and the passes go
		// on until they settle.
		// The settled pass's answer stands, its stream unmoved by the engine's hits.
		if replayed == 1 && math.Abs(lawOf.hit-sessionHit) < 0.01 && math.Abs(float64(measured)/float64(settledMeasured)-1) < 0.02 {
			a, win = settledA, settledWin
			break
		}
		if (settled && (!engineCache || replayed >= 1)) || replayed >= agxReplayPasses {
			break
		}
	}
	// The window is the driver's (aiperf's profiling phase), not the open loop's span and drain.
	a.res.Duration = win
	d.emitReduced(a, emitContext{frame: replayFrameGenerator(s.agx), run: replayRunControls(s.agx, s.traceData, s.allRequests, d.cs.Horizon()),
		cap: len(s.allRequests)})
	return ""
}

// agenticLawOf reduces the measured requests to 16 buckets of equal count by the tokens they
// prefill, and the share of their prompt tokens the cache held.
func agenticLawOf(m []agxRec) *agenticLaw {
	s := append([]agxRec(nil), m...)
	sort.Slice(s, func(i, j int) bool {
		a, b := s[i].prompt-s[i].cached, s[j].prompt-s[j].cached
		if a != b {
			return a < b
		}
		return s[i].prompt < s[j].prompt
	})
	k := min(16, len(s))
	g := &agenticLaw{}
	var tot, hit float64
	for b := 0; b < k; b++ {
		lo, hi := b*len(s)/k, (b+1)*len(s)/k
		var p, c float64
		for _, r := range s[lo:hi] {
			p += float64(r.prompt)
			c += float64(r.cached)
		}
		n := float64(hi - lo)
		g.buckets = append(g.buckets, agxBucket{prompt: p / n, cached: c / n})
		tot += p
		hit += c
	}
	if tot > 0 {
		g.hit = hit / tot
	}
	return g
}
