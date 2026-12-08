// Original to blis-sglang.

// Package sglang is the engine.Engine of SGLang v0.5.23: core/sched's scheduler and core/cache's
// radix cache behind the contract a simulator drives (blis-substrate contracts/engine/engine.go).
//
// A simulator calls Add when a request arrives, Schedule when it may start a pass, and Complete
// when the pass has ended. Schedule is the part of one iteration of SGLang's event loop that forms
// and launches a batch; Complete is the part that processes its result. With InFlightLimit 1 the
// two follow each other, as in event_loop_normal; with overlap scheduling on, InFlightLimit is 2 and
// the simulator launches the next pass before it completes the last, as event_loop_overlap does
// (managers/scheduler.py:2026-2134@297e54fd). The tokens a request samples are its assigned Output.
//
// What the port does not model is refused by name when a request or a configuration asks for it
// (SGL-6): the engine never runs it as something else.
package sglang

import (
	"errors"
	"fmt"
	"math"
	"strconv"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/fields"
	"github.com/inference-sim/inference-sim/substrate/contracts/units"

	"github.com/inference-sim/inference-sim/engines/sglang/core/cache"
	"github.com/inference-sim/inference-sim/engines/sglang/core/disagg"
	"github.com/inference-sim/inference-sim/engines/sglang/core/hicache"
	"github.com/inference-sim/inference-sim/engines/sglang/core/metrics"
	"github.com/inference-sim/inference-sim/engines/sglang/core/sched"
)

// Pricer prices a batch: how long its forward pass takes. The engine decides what runs; the cost
// model decides how long it takes (X3).
type Pricer interface {
	StepTime(b engine.Batch) engine.Duration
}

// noBudget is the max_new_tokens of a client that sets none: the scheduler clamps it to the context.
const noBudget = 1 << 30

// Engine is an SGLang scheduler as an engine.Engine.
type Engine struct {
	sc *sched.Scheduler
	// tier is the host tier (HiCache) attached to the radix cache, or nil; loadEnd is when the
	// load-back each launched pass waits on completes.
	tier    *hicache.Tier
	loadEnd map[engine.BatchID]engine.Time
	// stepDur is the duration StepTime gave each pass that waits for a load, and deviceFree when the
	// device is free of the passes priced so far (kept only with a host tier).
	stepDur    map[engine.BatchID]engine.Duration
	deviceFree engine.Time
	// hits are the prompt tokens the prefill passes found cached on each tier, and computed.
	hits   TierHits
	cfg    sched.Config
	pricer Pricer
	list   fields.FieldList
	col    *metrics.Collector

	// host is the host work the engine states in its plan (SetHost): the queue requests wait in
	// before the scheduler sees them, and the identity of the code that does that work.
	host plan.HostPlan
	// facts are the host facts the engine states (SetHostFacts); the host reads them once, at Adopt.
	facts engine.HostFacts
	// drafting is how the engine drafts and verifies (SetDrafting); the zero value for an engine that
	// does not speculate.
	drafting engine.DraftSpec

	nextBatch engine.BatchID
	inFlight  []*flight
	seen      map[string]bool // requests whose first admission was already reported
	scripts   map[string]*scripted
	pendingEv []engine.KVEvent
	now       engine.Time

	// pd is the peer machinery of a node whose disaggregation_mode is prefill or decode (engine_pd.go);
	// nil for a colocated engine.
	pd *peerNode
}

type scripted struct {
	budgetEnds bool // the client's budget, not the script, ends the request
	promptLen  int
}

type flight struct {
	id engine.BatchID
	l  *sched.Launched
	// step is the launch of a P/D node's pass (engine_pd.go); the zero value for a colocated engine.
	step sched.PDStep
}

// New builds the engine over a scheduler configuration. The scheduler's pool, request rows and
// radix cache are built from cfg as SGLang's Scheduler.__init__ builds them.
func New(cfg sched.Config, pricer Pricer, list fields.FieldList) (*Engine, error) {
	if pricer == nil {
		return nil, errors.New("sglang: an engine needs a pricer")
	}
	if cfg.DisableOverlapAfterPrefill {
		return nil, errors.New("sglang: SGLANG_DISABLE_OVERLAP_AFTER_PREFILL is not modelled by the engine: SGLang processes the last result before forming the next batch, which the contract's Schedule and Complete cannot express (inference-sim/inference-sim#2451)")
	}
	if len(cfg.EOSTokenIDs) == 0 {
		return nil, errors.New("sglang: the model has no end-of-sequence token, which the engine ends a request with")
	}
	var opts []sched.Option
	var pd *peerNode
	if m := cfg.DisaggregationMode; m == "prefill" || m == "decode" {
		transfer := ""
		if cfg.PD != nil {
			transfer = cfg.PD.TransferBackend
		}
		pd = newPeerNode(m, transfer)
		opts = append(opts, sched.WithBackend(pd.be))
	}
	sc, tier, err := build(cfg, 0, opts...)
	if err != nil {
		return nil, err
	}
	return &Engine{sc: sc, tier: tier, cfg: cfg, pricer: pricer, list: list, col: metrics.New(cfg),
		seen: map[string]bool{}, scripts: map[string]*scripted{}, pd: pd, loadEnd: map[engine.BatchID]engine.Time{}, stepDur: map[engine.BatchID]engine.Duration{}}, nil
}

// Build is the scheduler a configuration describes, over the cache framework's own allocator,
// request pool and radix cache.
//
// A decode node's request pool is the decode pool, whose rows beyond the running set are
// disaggregation_decode_extra_slots (kv_cache_configurator.py:1628-1760@c4af57ff). A P/D node
// takes its transfer backend as an option (sched.WithBackend).
func Build(cfg sched.Config, sampled int64, opts ...sched.Option) (*sched.Scheduler, error) {
	sc, _, err := build(cfg, sampled, opts...)
	return sc, err
}

// build is Build, and the host tier it attached when the configuration has one.
func build(cfg sched.Config, sampled int64, opts ...sched.Option) (*sched.Scheduler, *hicache.Tier, error) {
	var alloc cache.Allocator
	if cfg.PageSize == 1 {
		alloc = cache.NewTokenAllocator(cfg.MaxTotalNumTokens, nil, cfg.NeedSort)
	} else {
		alloc = cache.NewPagedAllocator(cfg.MaxTotalNumTokens, cfg.PageSize, nil, cfg.NeedSort)
	}
	var pool cache.ReqToTokenPool = cache.NewRequestPool(cfg.ReqPoolSize, cfg.MaxContextLen)
	if cfg.DisaggregationMode == "decode" && cfg.PD != nil {
		pool = disagg.NewDecodeRequestPool(cfg.ReqPoolSize, cfg.MaxContextLen, cfg.PD.ExtraSlots)
	}
	policy := cfg.RadixEvictionPolicy
	if policy == "" {
		policy = "lru"
	}
	rc := cache.RadixConfig{PageSize: cfg.PageSize, Disable: cfg.Disable, EvictionPolicy: policy, IsEagle: cfg.SpecNumDraftTokens > 0,
		KVCacheEvents: cfg.EnableKVEvents, DynamoFormat: cfg.KVEventsDynamo}
	treePool := pool
	if m := cfg.Mamba; m != nil {
		// A hybrid model's request pool holds the state slots, and the radix cache keeps states in the
		// same slots (HybridReqToTokenPool, memory_pool.py:1355-1880; the state component of the tree).
		hp := cache.NewHybridRequestPool(cfg.ReqPoolSize, m.MambaSize, cfg.MaxContextLen, m.ExtraBuffer, m.Lazy, cfg.EnableOverlap)
		pool, treePool = hp, hp.RequestPool
		rc.Mamba = &cache.MambaTreeConfig{CheckpointInterval: m.TreeSlotInterval, PathStateCap: m.PathStateCap,
			CheckpointsLevel: m.CheckpointsLevel, Pool: hp}
	}
	tree, err := cache.NewRadixCache(rc, alloc, treePool)
	if err != nil {
		return nil, nil, err
	}
	if cfg.HiCache && cfg.Host != nil {
		// init_hicache: the host tier attaches to the radix cache, which the scheduler then drives
		// through the tier (unified_radix_cache.py:550-677@c4af57ff).
		tier, err := hicache.NewTier(tree, alloc, *cfg.Host)
		if err != nil {
			return nil, nil, err
		}
		sc, err := sched.New(cfg, tier, alloc, pool, sampled, opts...)
		return sc, tier, err
	}
	sc, err := sched.New(cfg, tree, alloc, pool, sampled, opts...)
	return sc, nil, err
}

func (e *Engine) clock(now engine.Time) {
	e.now = max(e.now, now)
	if e.tier != nil {
		// Simulated microseconds to the host tier's seconds: the copies that finish by now are done.
		e.tier.SetNow(float64(e.now) / 1e6)
	}
}

// Add queues a request. A request the port does not model is refused by name and leaves no trace.
func (e *Engine) Add(r engine.Request, now engine.Time) error {
	e.clock(now)
	if err := r.Validate(); err != nil {
		return err
	}
	switch {
	case r.Adapter != "":
		return fmt.Errorf("sglang: LoRA adapters are not modelled (inference-sim/inference-sim#2457): request %s names %q", r.ID, r.Adapter)
	case len(r.Output) == 0:
		return fmt.Errorf("sglang: request %s has no assigned output", r.ID)
	}
	leg, err := e.checkLeg(r)
	if err != nil {
		return err
	}
	if _, dup := e.scripts[r.ID]; dup {
		return fmt.Errorf("sglang: request %s is already in the engine", r.ID)
	}
	// The assigned output is what the model samples. SGLang stops a request at the model's
	// end-of-sequence token unless the client sets ignore_eos (Tags["ignore_eos"]="true", as a
	// fixed-length benchmark does): the last token of the output is then that token, so the request
	// ends where the output ends and the scheduler plans for it as it plans for any request that may
	// stop early. The client's budget (max_new_tokens) ends it otherwise.
	ignoreEOS := r.Tags["ignore_eos"] == "true"
	prompt := r.Prompt
	maxBudget := r.MaxOutputTokens
	// TokenizerManager._validate_one_request (managers/tokenizer_manager.py:1331-1372@297e54fd),
	// the front of the server a client's request passes before the scheduler: an input at or past the
	// context length, or an input and output budget past it, is an error to the client, or is cut
	// under --allow-auto-truncate. The EAGLE family counts the draft slots of the output in the
	// input (compute_num_reserved_tokens, managers/utils.py:484-500@297e54fd); an input that is cut
	// drops them from the count, as the source does.
	if e.cfg.ContextLen > 0 {
		in := len(prompt) + e.numReservedTokens()
		if in >= e.cfg.ContextLen {
			if !e.cfg.AllowAutoTruncate {
				return fmt.Errorf("sglang: The input (%d tokens) is longer than the model's context length (%d tokens)", in, e.cfg.ContextLen)
			}
			prompt = prompt[:e.cfg.ContextLen]
			in = len(prompt)
		}
		if maxBudget > 0 && maxBudget+in > e.cfg.ContextLen {
			if !e.cfg.AllowAutoTruncate {
				return fmt.Errorf("sglang: Requested token count exceeds the model's maximum context length of %d tokens. You requested a total of %d tokens: %d tokens from the input messages and %d tokens for the completion. Please reduce the number of tokens in the input messages or the completion to fit within the limit",
					e.cfg.ContextLen, maxBudget+in, in, maxBudget)
			}
			maxBudget = max(0, e.cfg.ContextLen-in)
			if maxBudget == 0 {
				return fmt.Errorf("sglang: request %s: nothing is left of the context after its input", r.ID)
			}
		}
	}
	n, budgetEnds := len(r.Output), false
	maxNew := noBudget
	if maxBudget > 0 {
		maxNew = maxBudget
		if maxBudget < n {
			n, budgetEnds = maxBudget, true
		}
	}
	script := widen(r.Output[:n])
	if ignoreEOS {
		maxNew = min(maxNew, n)
	} else if !budgetEnds && !r.RemoteDecode {
		// A prefill leg's one token is the request's first, not its last: the decode leg decides where the output ends.
		script[n-1] = e.cfg.EOSTokenIDs[0]
	}
	a := sched.Arrival{RID: r.ID, Prompt: widen(prompt), MaxNewTokens: maxNew, IgnoreEOS: ignoreEOS, Script: script, CacheSalt: r.CacheSalt}
	if e.cfg.EnablePriorityScheduling {
		p := r.Priority
		if !e.cfg.ScheduleLowPriorityValuesFirst {
			p = -p
		}
		a.Priority = &p
	}
	if leg != nil {
		a.BootstrapRoom = &leg.room
		leg.expect()
	}
	err = e.sc.Enqueue(a)
	if leg != nil {
		leg.done()
	}
	if err != nil {
		return err
	}
	e.scripts[r.ID] = &scripted{budgetEnds: budgetEnds, promptLen: len(prompt)}
	e.collect()
	return nil
}

func widen(xs []int32) []int64 {
	out := make([]int64, len(xs))
	for i, x := range xs {
		out[i] = int64(x)
	}
	return out
}

// numReservedTokens is compute_num_reserved_tokens: max(topk*num_steps, num_draft_tokens) for the
// EAGLE family, which is num_draft_tokens at top-k 1, and none without speculation.
func (e *Engine) numReservedTokens() int {
	return max(e.cfg.SpecNumSteps, e.cfg.SpecNumDraftTokens)
}

// InFlightLimit is 1 in the normal loop and 2 under overlap scheduling. Under pipeline parallelism it is
// pp_size: event_loop_pp keeps one batch in flight per micro-batch (core/sched pp.go).
func (e *Engine) InFlightLimit() int {
	if e.cfg.PPSize > 1 {
		return e.cfg.PPSize
	}
	if e.cfg.EnableOverlap {
		return 2
	}
	return 1
}

// Schedule forms and launches the next pass.
func (e *Engine) Schedule(now engine.Time) (engine.Batch, error) {
	e.clock(now)
	if len(e.inFlight) >= e.InFlightLimit() || e.sc.PPBlocked() {
		// A pipeline-parallel loop waiting on the next micro-batch's result launches nothing until it
		// has been processed (event_loop_pp's blocking receive, core/sched pp.go).
		return engine.Batch{}, engine.ErrNoCapacity
	}
	if e.pd != nil {
		return e.schedulePD()
	}
	l, err := e.sc.Launch()
	if err != nil {
		return engine.Batch{}, err
	}
	reports, preempted := e.sc.TakeReports()
	e.col.Observe(reports)
	e.pendingEv = append(e.pendingEv, kvEvents(reports)...)
	b := engine.Batch{Preempted: preempted}
	for _, id := range e.sc.TakeAborted() {
		b.Finished = append(b.Finished, engine.Finished{ID: id, Reason: engine.FinishAbort})
		delete(e.scripts, id)
	}
	if l == nil {
		return b, nil
	}
	e.nextBatch++
	b.ID = e.nextBatch
	b.Reqs = e.scheduled(l.Forward)
	if p := l.Prefill; p != nil {
		e.hits.Device += p.LogDeviceHitTokens
		e.hits.Host += p.LogHostHitTokens
		e.hits.Computed += p.LogInputTokens
	}
	if l.HostLoad != nil && e.tier != nil {
		// The forward pass consumes the KV the batch's admissions load back layer by layer, so it
		// cannot end before the load does (the layer counter's wait_until, cache_controller.py:102-105).
		e.loadEnd[b.ID] = engine.Time(math.Ceil(e.tier.Controller().LoadFinishAt(*l.HostLoad) * 1e6))
	}
	e.inFlight = append(e.inFlight, &flight{id: b.ID, l: l})
	return b, nil
}

// scheduled is the requests a forward pass runs, as the contract states them.
func (e *Engine) scheduled(f sched.Forward) []engine.Scheduled {
	var out []engine.Scheduled
	for i, rid := range f.RIDs {
		s := engine.Scheduled{ID: rid}
		switch {
		case (f.Mode == sched.Extend || f.Mode == sched.Mixed) && i < len(f.ExtendSeqLens):
			s.Tokens, s.Computed = f.ExtendSeqLens[i], f.ExtendPrefixLen[i]
		default:
			// A verify pass feeds the pending token and the drafts after it, over the committed
			// context.
			s.Tokens, s.Computed = max(e.cfg.SpecNumDraftTokens, 1), f.SeqLens[i]-1
			if e.cfg.SpecNumDraftTokens > 0 {
				s.Computed = f.SeqLens[i]
			}
			s.Drafts = max(e.cfg.SpecNumDraftTokens-1, 0)
		}
		s.PromptLen = e.scripts[rid].promptLen
		if !e.seen[rid] {
			e.seen[rid] = true
			s.PrefixLookup = !e.cfg.Disable
			s.CachedTokens = s.Computed
		}
		out = append(out, s)
	}
	return out
}

// StepTime prices a batch that runs requests. A pass that consumes a load-back from the host tier
// cannot end before the load does (the layer counter's wait_until, cache_controller.py:102-105@c4af57ff):
// the load was submitted when the batch was formed, so it ran beside the pass before it, and only what
// is left of it when this pass starts is waited for. The pass starts when the device is free, which
// the engine tracks as the simulator does (a pass starts when the one before it ends).
func (e *Engine) StepTime(b engine.Batch) engine.Duration {
	base := max(e.pricer.StepTime(b), 1)
	if e.tier == nil || b.ID == 0 {
		return base
	}
	if d, done := e.stepDur[b.ID]; done {
		return d
	}
	start := max(e.now, e.deviceFree)
	d := base
	if end, waits := e.loadEnd[b.ID]; waits {
		d = max(base, end-start)
	}
	e.stepDur[b.ID] = d
	e.deviceFree = start + d
	return d
}

// TierHits are the prompt tokens the prefill passes served from each cache tier and computed:
// every prompt token is one of the three (device_hit, host_hit and input of SGLang's
// sglang:prefill_effective_tokens_total, which the metrics report when they are on).
type TierHits struct{ Device, Host, Computed int }

// HostUse is the host pool's slots in use and its slots on a rank; false when the engine has no host tier.
func (e *Engine) HostUse() (used, size int, ok bool) {
	if e.tier == nil {
		return 0, 0, false
	}
	return e.tier.HostUsed(), e.tier.HostSize(), true
}

// TierHits is what the passes scheduled so far served from each tier.
func (e *Engine) TierHits() TierHits { return e.hits }

// Complete processes the result of the oldest launched pass. Outcome.Accepted is how many of the
// drafts each request's verify accepted; the scheduler bounds it by the drafts the pass carried.
func (e *Engine) Complete(id engine.BatchID, o engine.Outcome, end engine.Time) (engine.Result, error) {
	e.clock(end)
	if len(e.inFlight) == 0 {
		return engine.Result{}, engine.ErrUnknownBatch
	}
	if e.inFlight[0].id != id {
		for _, f := range e.inFlight {
			if f.id == id {
				return engine.Result{}, engine.ErrOutOfOrder
			}
		}
		return engine.Result{}, engine.ErrUnknownBatch
	}
	f := e.inFlight[0]
	if e.pd != nil {
		return e.completePD(f, o.Accepted)
	}
	c, err := e.sc.Complete(f.l, o.Accepted)
	if err != nil {
		return engine.Result{}, err
	}
	e.inFlight = e.inFlight[1:]
	delete(e.loadEnd, f.id)
	delete(e.stepDur, f.id)
	reports, _ := e.sc.TakeReports()
	e.col.Observe(reports)
	res := engine.Result{Emitted: c.Emitted, FirstTokens: c.FirstTokens, KVEvents: append(e.pendingEv, kvEvents(reports)...)}
	e.pendingEv = nil
	for _, fin := range c.Finished {
		reason := engine.FinishLength
		switch {
		case fin.Reason == "abort":
			reason = engine.FinishAbort
		case (fin.ScriptEnded || fin.Reason == "matched_token") && !e.scripts[fin.ID].budgetEnds:
			reason = engine.FinishStop
		}
		res.Finished = append(res.Finished, engine.Finished{ID: fin.ID, Reason: reason, OutputTokens: fin.Output})
		delete(e.scripts, fin.ID)
	}
	return res, nil
}

// kvEvents turns the events the reports carry into the contract's, one per block.
func kvEvents(reports []sched.Report) []engine.KVEvent {
	var out []engine.KVEvent
	for _, r := range reports {
		for _, ev := range r.Events {
			tier := ""
			if ev.Medium != "" && ev.Medium != "GPU" {
				tier = ev.Medium
			}
			switch ev.Type {
			case "BlockStored":
				parent := ""
				if ev.ParentBlockHash != nil {
					parent = strconv.FormatInt(*ev.ParentBlockHash, 10)
				}
				for i, h := range ev.BlockHashes {
					lo, hi := i*ev.BlockSize, min((i+1)*ev.BlockSize, len(ev.TokenIDs))
					toks := make([]int32, 0, hi-lo)
					for _, t := range ev.TokenIDs[lo:hi] {
						toks = append(toks, int32(t))
					}
					hs := strconv.FormatInt(h, 10)
					out = append(out, engine.KVEvent{Hash: hs, Parent: parent, Tokens: toks, Tier: tier})
					parent = hs
				}
			case "BlockRemoved":
				for _, h := range ev.BlockHashes {
					out = append(out, engine.KVEvent{Removed: true, Hash: strconv.FormatInt(h, 10), Tier: tier})
				}
			case "AllBlocksCleared":
				// A cleared cache is reported by the removal of its blocks.
			}
		}
	}
	return out
}

// SetHost states the host work the engine's plan reports: the code identity that keys the host
// coefficients, and the queue requests wait in before the scheduler sees them. The host that builds the engine states it from the pool's lowering
// (lower.HostPlan).
func (e *Engine) SetHost(h plan.HostPlan) { e.host = h }

// SetHostFacts states the facts the plan has no field for: the request bound, the stream interval,
// the series the engine publishes, the roles it serves and the values it records. The host that
// builds the engine resolves them from the pool's ServerArgs (sglangengine).
func (e *Engine) SetHostFacts(h engine.HostFacts) { e.facts = h }

// HostFacts implements engine.Hosted.
func (e *Engine) HostFacts() engine.HostFacts { return e.facts }

var _ engine.Hosted = (*Engine)(nil)

// SetDrafting states how the engine drafts and verifies, in the acceptance registry's words.
func (e *Engine) SetDrafting(d engine.DraftSpec) { e.drafting = d }

// Drafting implements engine.Drafting. It states nothing for an engine that does not speculate
// (its plan drafts no tokens).
func (e *Engine) Drafting() engine.DraftSpec { return e.drafting }

var _ engine.Drafting = (*Engine)(nil)

// Plan implements engine.Planned. It states what the engine resolved of the pool that the host
// adopts: the most requests and tokens a step schedules, the longest sequence it admits and the KV
// page, all as the scheduler runs them, beside its host work (plan.HostPlan). A colocated engine starts no
// transfer, so it states no layers or transfer links.
func (e *Engine) Plan() plan.PoolPlan {
	c := e.cfg
	// The tokens one step schedules: a prefill chunk (chunked_prefill_size) or, with chunking off,
	// the prefill budget (max_prefill_tokens); a decode step schedules one token per request.
	budget := c.MaxPrefillTokens
	if c.ChunkedPrefillSize != nil && *c.ChunkedPrefillSize > 0 {
		budget = min(budget, *c.ChunkedPrefillSize)
		if budget <= 0 {
			budget = *c.ChunkedPrefillSize
		}
	}
	// The tokens drafted a step: the verify width less the verified token, else the chain's steps.
	drafted := c.SpecNumSteps
	if c.SpecNumDraftTokens > 1 {
		drafted = c.SpecNumDraftTokens - 1
	}
	if c.SpecNumDraftTokens == 0 {
		drafted = 0
	}
	p := plan.PoolPlan{
		Drafts:     plan.DraftPolicy{Chain: drafted},
		Host:       e.host,
		Batch:      plan.BatchLimits{Requests: c.MaxRunningRequests, Tokens: units.Tokens(max(budget, c.MaxRunningRequests))},
		MaxContext: units.Tokens(c.ContextLen),
		PageTokens: units.Tokens(c.PageSize),
	}
	// A P/D node also states the nodes of its pool and their network, once the host gave them
	// (SetPoolPlacement): the plan its transfers are priced against.
	if e.pd != nil {
		p.Layout.Nodes, p.Fabric = e.pd.nodes, e.pd.fabric
	}
	return p
}

var _ engine.Planned = (*Engine)(nil)

// TransferDone reports a KV write of a P/D node landed (engine_pd.go); a colocated engine starts no
// transfer.
func (e *Engine) TransferDone(id engine.TransferID, ok bool, now engine.Time) error {
	e.clock(now)
	if e.pd != nil {
		return e.transferDonePD(id, ok)
	}
	return fmt.Errorf("sglang: unknown transfer %d: the engine starts none", id)
}

// Finish ends a request the engine did not decide.
func (e *Engine) Finish(id string, _ engine.FinishReason, now engine.Time) error {
	e.clock(now)
	if _, ok := e.scripts[id]; !ok {
		return nil
	}
	if e.pd != nil {
		e.finishPD(id)
		return nil
	}
	e.sc.Finish(id)
	delete(e.scripts, id)
	return nil
}

// NextWake: nothing changes without an input.
func (e *Engine) NextWake(engine.Time) (engine.Time, bool) { return 0, false }

// Metrics returns the engine's sglang:* series when it runs with --enable-metrics.
func (e *Engine) Metrics(now engine.Time) engine.Metrics {
	if !e.cfg.EnableMetrics {
		return engine.Metrics{At: now}
	}
	out := engine.Metrics{At: now}
	idx := map[string]int{}
	for _, s := range e.col.Series() {
		i, ok := idx[s.Name]
		if !ok {
			kind := engine.Gauge
			if len(s.Name) > 6 && s.Name[len(s.Name)-6:] == "_total" {
				kind = engine.Counter
			}
			out.Families = append(out.Families, engine.Family{Name: s.Name, Kind: kind})
			i = len(out.Families) - 1
			idx[s.Name] = i
		}
		out.Families[i].Samples = append(out.Families[i].Samples, engine.Sample{Name: s.Name, Labels: s.Labels, Value: s.Value})
	}
	return out
}

// Snapshot is the engine's state for a router.
func (e *Engine) Snapshot() engine.State {
	total, used := e.sc.Pool()
	ps := e.cfg.PageSize
	return engine.State{Waiting: e.sc.Waiting() + e.sc.PDQueued(), Running: e.sc.Running(), InFlight: len(e.inFlight),
		KVBlocksTotal: int64(total / ps), KVBlocksUsed: int64((used + ps - 1) / ps), KVBlockSize: ps}
}

// Fields is the field list of the release the engine models.
func (e *Engine) Fields() fields.FieldList { return e.list }
