package sim

import (
	"errors"
	"fmt"
	"math"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// NewPrefillRule is the engine's prefill rule (engine.PrefillRule), read by running its scheduler:
// each question builds a fresh stub twin (engine.StubTwin), brings `decoding` requests into decode
// under the run's own EngineDriver, adds the waiting prompts, and reports the next step that carries
// them. The answers are the scheduler's own, whatever its budget, chunk, admission and mixing rules.
func NewPrefillRule(e engine.Engine) (engine.PrefillRule, error) {
	if _, ok := e.(engine.StubTwin); !ok {
		return nil, errors.New("the engine builds no stub twin, so its prefill rule cannot be read")
	}
	return &prefillRule{e: e.(engine.StubTwin)}, nil
}

type prefillRule struct{ e engine.StubTwin }

// probeSteps bounds the events a probe runs before it concludes the engine never forms the step.
const probeSteps = 100000

// recorder is an engine that remembers the batches its scheduler formed since it was armed.
type recorder struct {
	engine.Engine
	armed   bool
	batches []engine.Batch
	// inflight counts the batches formed and not yet completed, and most its high-water mark.
	inflight, most int
}

func (r *recorder) Complete(id engine.BatchID, o engine.Outcome, end engine.Time) (engine.Result, error) {
	r.inflight--
	return r.Engine.Complete(id, o, end)
}

func (r *recorder) Schedule(now engine.Time) (engine.Batch, error) {
	b, err := r.Engine.Schedule(now)
	if err == nil && !b.Empty() {
		r.inflight++
		r.most = max(r.most, r.inflight)
	}
	if r.armed && err == nil && !b.Empty() {
		r.batches = append(r.batches, b)
	}
	return b, err
}

// probe returns the first batch formed after `waiting` is added to an engine whose `decoding` requests
// are in decode and that holds a waiting request, with the ids of the decoding requests.
func (p *prefillRule) probe(decoding int, waiting []int) (engine.Batch, map[string]bool, error) {
	twin, err := p.e.StubTwin()
	if err != nil {
		return engine.Batch{}, nil, err
	}
	rec := &recorder{Engine: twin}
	d := NewEngineDriver(rec, EngineDriverConfig{Horizon: 1 << 60})
	dec := map[string]bool{}
	emitting := 0
	d.OnFirstToken = func(r *Request, _ int64) {
		if dec[r.ID] {
			emitting++
		}
	}
	mk := func(id string, i, prompt, output int) *Request {
		in := make([]TokenID, prompt)
		for j := range in {
			in[j] = summaryToken(i, j)
		}
		out := make([]TokenID, output)
		for j := range out {
			out[j] = summaryToken(i, prompt+j)
		}
		return &Request{ID: id, InputTokens: in, OutputTokens: out}
	}
	for i := 0; i < decoding; i++ {
		id := fmt.Sprintf("decode-%d", i)
		dec[id] = true
		d.InjectArrival(mk(id, i, 16, 256))
	}
	steps := 0
	for emitting < decoding || (decoding > 0 && twin.Snapshot().Running < decoding) {
		if !d.HasPendingEvents() || steps > probeSteps {
			return engine.Batch{}, nil, fmt.Errorf("the engine does not bring %d requests into decode", decoding)
		}
		d.ProcessNextEvent()
		steps++
	}
	rec.armed = true
	ids := map[string]bool{}
	for i, n := range waiting {
		id := fmt.Sprintf("wait-%d", i)
		ids[id] = true
		d.InjectArrival(mk(id, decoding+i, n, 64))
	}
	for steps = 0; ; steps++ {
		if !d.HasPendingEvents() || steps > probeSteps {
			return engine.Batch{}, nil, errors.New("the engine forms no step for the waiting prompts")
		}
		d.ProcessNextEvent()
		for _, b := range rec.batches {
			for _, s := range b.Reqs {
				if ids[s.ID] {
					return b, dec, nil
				}
			}
		}
	}
}

// PrefillTokens implements engine.PrefillRule.
func (p *prefillRule) PrefillTokens(decoding int, waiting []int) (int, error) {
	if len(waiting) == 0 {
		return 0, nil
	}
	b, _, err := p.probe(decoding, waiting)
	if err != nil {
		return 0, err
	}
	n := 0
	for _, s := range b.Reqs {
		if len(s.ID) > 5 && s.ID[:5] == "wait-" {
			n += s.Tokens
		}
	}
	return n, nil
}

// MixesDecode implements engine.PrefillRule.
func (p *prefillRule) MixesDecode() (bool, error) {
	b, dec, err := p.probe(2, []int{64})
	if err != nil {
		return false, err
	}
	for _, s := range b.Reqs {
		if dec[s.ID] {
			return true, nil
		}
	}
	return false, nil
}

// NewStepPricer is the engine's step price (engine.StepPricer), read by running its scheduler on a
// priced twin: `decoding` requests are brought into decode at the given context, a prefix of the
// prefill's prior context is cached by a primer request, and the first step that carries the prompt (or,
// with no prompt, the next decode step) is priced by the twin's own StepTime.
func NewStepPricer(e engine.Engine) (engine.StepPricer, error) {
	pt, ok := e.(engine.PricedTwin)
	if !ok {
		return nil, errors.New("the engine builds no priced twin, so its step price cannot be read")
	}
	// A data-parallel group prices a step by the ranks its requests sit on, which the engine's own
	// scheduler decides: it is always asked of the scheduler.
	_, group := e.(engine.RankReducer)
	return &stepPricer{e: pt, noDirect: group}, nil
}

type stepPricer struct {
	e engine.PricedTwin
	// After a step has been formed by the scheduler, the twin that priced it prices the shapes
	// asked later directly (StepTime is a pure function of the batch), from the shape of what the
	// scheduler formed: a decode's tokens and drafts, the prompts' prefix lookup.
	twin                   engine.Engine
	decTokens, decDrafts   int
	haveDecode, havePrompt bool
	// longest is the longest prompt (prior context and tokens) the scheduler has formed a step for:
	// a longer one is asked of the scheduler, which refuses what the engine's context cannot hold.
	longest  int
	noDirect bool
}

// decodeWarmup is how many tokens a decoding request has sampled when the probe step forms: the prompt
// is shortened by this much so that its context is the one asked for.
const decodeWarmup = 4

// StepSeconds implements engine.StepPricer.
func (p *stepPricer) StepSeconds(decoding, decodeContext, prefillTokens, prefillContext int) (float64, error) {
	return p.StepSecondsPacked(decoding, decodeContext, min(prefillTokens, 1), prefillTokens, prefillContext)
}

// StepSecondsPacked implements engine.StepPricer.
func (p *stepPricer) StepSecondsPacked(decoding, decodeContext, prompts, promptTokens, priorContext int) (float64, error) {
	// The decoding requests are prefilled one after another before the last is in decode, so the first must not finish meanwhile:
	// a long context prefilled in small chunks keeps them waiting as many steps as its tokens take, which the output they are given
	// must outlast. It starts at what a chunk of 512 tokens needs and grows when the twin says the requests did not stay.
	out := 256 + min(decoding*decodeContext/512, max(decodeContext/2, 0))
	calibrate := false
	together := 0 // the most requests the longest output so far held in decode together
	for {
		v, err := p.stepSecondsPacked(decoding, decodeContext, prompts, promptTokens, priorContext, out, calibrate)
		var short *errCachedShort
		if errors.As(err, &short) && !calibrate {
			// The cache held less of the prompt's prefix than asked: the twin is asked again with a lone
			// request of the prompt's shape first, whose prefill says how much of a cached prefix the engine
			// computes again (a hit taken in whole blocks of its own size, a block it drops, a window it
			// replays).
			calibrate = true
			continue
		}
		// Only a request that finished before the last was in decode is cured by a longer output, and only while a longer output
		// brings more requests into decode together. A step the engine cannot hold at once (its request bound, or a KV pool the
		// contexts fill, say) is not cured: each longer output builds as many requests again, up to 131072 tokens each, to
		// fail the same way (an InferenceX replay of 8192 clients built 15 GB of probes).
		var outlasted *errOutlasted
		if err == nil || out >= 1<<17 || !errors.As(err, &outlasted) || outlasted.together <= together {
			return v, err
		}
		together = outlasted.together
		out *= 8
	}
}

// errOutlasted is a probe whose decoding requests did not all stay: some finished before the last one was in decode.
type errOutlasted struct {
	cause    error
	together int // the most requests the probe had running at once
}

func (e *errOutlasted) Error() string { return e.cause.Error() }
func (e *errOutlasted) Unwrap() error { return e.cause }

// errCachedShort is a probe step whose prompts the engine prefilled more of than asked, as if its cache
// held less of their prefix.
type errCachedShort struct{ got, asked int }

func (e *errCachedShort) Error() string {
	return fmt.Sprintf("the engine scheduled %d prompt tokens, not the %d asked for (a prompt longer than the engine's context length, which it cuts or refuses; a prefix its cache does not hold; a chunk that cuts the prompts): ask for the tokens as more, shorter prompts", e.got, e.asked)
}

// stepSecondsPacked forms the step asked on the priced twin and prices it. With calibrate, a lone request of the prompts'
// shape is prefilled after the primers and before the decoding requests: the prompt tokens the engine schedules for it are
// what it computes of such a prompt (the asked tokens and the part of the cached prefix it computes again), and the probe's
// prompts may take as many.
func (p *stepPricer) stepSecondsPacked(decoding, decodeContext, prompts, promptTokens, priorContext, decodeOut int, calibrate bool) (float64, error) {
	prefillContext, prefillTokens := priorContext, promptTokens
	if decoding < 0 || decodeContext < 0 || prompts < 0 || promptTokens < 0 || priorContext < 0 || (prompts == 0) != (promptTokens == 0) {
		return 0, errors.New("a step shape has a negative count, or prompts without tokens")
	}
	if decoding == 0 && prompts == 0 {
		return 0, errors.New("a step with no decoding request and no prompt is not a step")
	}
	if !p.noDirect && p.twin != nil && (decoding == 0 || p.haveDecode) && (prompts == 0 || p.havePrompt) && (prompts == 0 || priorContext+promptTokens <= p.longest) {
		return p.direct(decoding, decodeContext, prompts, promptTokens, priorContext), nil
	}
	twin, err := p.e.PricedTwin()
	if err != nil {
		return 0, err
	}
	// A step that holds more tokens than the engine's KV pool cannot be formed: the twin would spend its probe budget bringing
	// the requests into decode before it said so.
	if s := twin.Snapshot(); s.KVBlocksTotal > 0 && s.KVBlockSize > 0 {
		pool := float64(s.KVBlocksTotal) * float64(s.KVBlockSize)
		if need := float64(decoding*decodeContext + prompts*(priorContext+promptTokens)); need > 0.95*pool {
			return 0, fmt.Errorf("a step of %d decoding requests at a context of %d with %d prompts holds %.0f tokens, more than the KV pool of %.0f tokens allows", decoding, decodeContext, prompts, need, pool)
		}
	}
	rec := &recorder{Engine: twin}
	d := NewEngineDriver(rec, EngineDriverConfig{Horizon: 1 << 60})
	dec := map[string]bool{}
	emitting := 0
	d.OnFirstToken = func(r *Request, _ int64) {
		if dec[r.ID] {
			emitting++
		}
	}
	// mk is a request whose first `shared` prompt tokens are those of seed `prefixSeed` and the rest those of
	// seed, so requests with one prefixSeed share a prefix.
	mk := func(id string, prefixSeed, seed, shared, prompt, output int) *Request {
		in := make([]TokenID, prompt)
		for j := range in {
			if j < shared {
				in[j] = summaryToken(prefixSeed, j)
			} else {
				in[j] = summaryToken(seed, j)
			}
		}
		out := make([]TokenID, output)
		for j := range out {
			out[j] = summaryToken(seed, prompt+j)
		}
		return &Request{ID: id, InputTokens: in, OutputTokens: out}
	}
	run := func(until func() bool, what string) error {
		for steps := 0; !until(); steps++ {
			if !d.HasPendingEvents() || steps > probeSteps {
				return fmt.Errorf("the engine does not %s", what)
			}
			d.ProcessNextEvent()
		}
		return nil
	}
	if prefillTokens > 0 && prefillContext > 0 {
		// A primer with the prefix of the prompt, finished before the decodes start, leaves its blocks in the
		// engine's cache without ageing them.
		// A data-parallel group keeps a prefix cache on each rank, and deals the probes to the ranks: one primer a rank leaves the
		// prefix on every one.
		primers := 1
		if ro, ok := twin.(engine.RankObserver); ok {
			primers = ro.DPRanks()
		}
		for i := 0; i < primers; i++ {
			d.InjectArrival(mk(fmt.Sprintf("primer-%d", i), decoding, decoding, prefillContext, prefillContext, 1))
		}
		done := d.Metrics.CompletedRequests
		if err := run(func() bool { return d.Metrics.CompletedRequests >= done+primers }, "finish the primers that cache the prompt's prefix"); err != nil {
			return 0, err
		}
	}
	// lone is the prompt tokens the engine schedules, in the first step that has it, for a lone prompt of the probes' shape.
	lone := prefillTokens
	if calibrate && prefillTokens > 0 && prefillContext > 0 {
		rec.armed = true
		d.InjectArrival(mk("calibrate", decoding, decoding+1+prompts, prefillContext, prefillContext+prefillTokens, 1))
		done := d.Metrics.CompletedRequests
		got := -1
		if err := run(func() bool {
			for _, b := range rec.batches {
				for _, s := range b.Reqs {
					if s.ID == "calibrate" && got < 0 {
						got = s.Tokens
					}
				}
			}
			return d.Metrics.CompletedRequests > done || d.Metrics.DroppedUnservable > 0
		}, "prefill a lone prompt of the probes' shape"); err != nil {
			return 0, err
		}
		rec.armed, rec.batches = false, nil
		lone = max(lone, got)
	}
	for i := 0; i < decoding; i++ {
		id := fmt.Sprintf("decode-%d", i)
		dec[id] = true
		d.InjectArrival(mk(id, i, i, 0, max(decodeContext-decodeWarmup, 16), decodeOut))
	}
	finishedBefore, together := d.Metrics.CompletedRequests, 0
	if err := run(func() bool {
		r := twin.Snapshot().Running
		together = max(together, r)
		return emitting >= decoding && r >= decoding
	}, fmt.Sprintf("bring %d requests into decode", decoding)); err != nil {
		if d.Metrics.CompletedRequests > finishedBefore {
			return 0, &errOutlasted{cause: err, together: together}
		}
		return 0, err
	}
	rec.armed = true
	targets := map[string]bool{}
	if prompts > 0 {
		for i := 0; i < prompts; i++ {
			id := fmt.Sprintf("probe-%d", i)
			targets[id] = true
			d.InjectArrival(mk(id, decoding, decoding+1+i, prefillContext, prefillContext+prefillTokens, 8))
		}
	}
	var found *engine.Batch
	err = run(func() bool {
		if d.Metrics.DroppedUnservable > 0 {
			return true
		}
		for i := range rec.batches {
			b := rec.batches[i]
			for _, s := range b.Reqs {
				if (len(targets) > 0 && targets[s.ID]) || (len(targets) == 0 && dec[s.ID]) {
					found = &b
					return true
				}
			}
		}
		return false
	}, "form the step asked for")
	if err != nil {
		return 0, err
	}
	if d.Metrics.DroppedUnservable > 0 {
		return 0, fmt.Errorf("the engine refuses a prompt of %d tokens (its context length is shorter): pack the tokens in more prompts", prefillContext+prefillTokens+8)
	}
	got := 0
	for _, s := range found.Reqs {
		if targets[s.ID] {
			got += s.Tokens
		}
	}
	if prompts > 0 && (got < prompts*prefillTokens/2 || got > 2*prompts*lone+256) {
		return 0, &errCachedShort{got: got, asked: prompts * prefillTokens}
	}
	p.twin = twin
	for _, s := range found.Reqs {
		if dec[s.ID] {
			p.decTokens, p.decDrafts, p.haveDecode = s.Tokens, s.Drafts, true
		} else if targets[s.ID] {
			p.havePrompt = true
		}
	}
	if prompts > 0 {
		p.longest = max(p.longest, priorContext+promptTokens)
	}
	return float64(twin.StepTime(*found)) / 1e6, nil
}

// direct prices the shape asked on the twin that priced an earlier step, without forming it by the
// scheduler: `decoding` requests at the context asked and `prompts` prompts of promptTokens each
// after priorContext cached tokens.
func (p *stepPricer) direct(decoding, decodeContext, prompts, promptTokens, priorContext int) float64 {
	b := engine.Batch{}
	for i := 0; i < decoding; i++ {
		b.Reqs = append(b.Reqs, engine.Scheduled{ID: fmt.Sprintf("decode-%d", i), Tokens: p.decTokens, Computed: decodeContext,
			PromptLen: max(decodeContext-decodeWarmup, 16), Drafts: p.decDrafts})
	}
	for i := 0; i < prompts; i++ {
		b.Reqs = append(b.Reqs, engine.Scheduled{ID: fmt.Sprintf("probe-%d", i), Tokens: promptTokens, Computed: priorContext,
			PromptLen: priorContext + promptTokens, CachedTokens: priorContext, PrefixLookup: true})
	}
	return float64(p.twin.StepTime(b)) / 1e6
}

// InFlight implements engine.PrefillRule: the most batches the scheduler has formed and not completed while
// two requests decode on a stub twin.
func (p *prefillRule) InFlight() (int, error) {
	twin, err := p.e.StubTwin()
	if err != nil {
		return 0, err
	}
	rec := &recorder{Engine: twin}
	d := NewEngineDriver(rec, EngineDriverConfig{Horizon: 1 << 60})
	for i := 0; i < 2; i++ {
		in := make([]TokenID, 16)
		for j := range in {
			in[j] = summaryToken(i, j)
		}
		out := make([]TokenID, 256)
		for j := range out {
			out[j] = summaryToken(i, 16+j)
		}
		d.InjectArrival(&Request{ID: fmt.Sprintf("decode-%d", i), InputTokens: in, OutputTokens: out})
	}
	for steps := 0; d.HasPendingEvents() && steps < 40; steps++ {
		d.ProcessNextEvent()
	}
	return max(rec.most, 1), nil
}

// ChunksPrompts implements engine.PrefillRule: a prompt is doubled until the engine carries fewer than half its
// tokens or refuses it, which leaves the longest prompt it carried whole; then two prompts of that length (or of
// three quarters and five eighths of it) are offered with nothing decoding. A step that carries strictly between
// one and two prompts' tokens has taken the part of the second that fits; carrying one (the second does not fit
// whole and is left) or two (both fit) says it does not chunk, or does not need to.
func (p *prefillRule) ChunksPrompts() (bool, error) {
	whole := 0
	for n := 64; n <= 1<<16; n *= 2 {
		got, err := p.PrefillTokens(0, []int{n})
		if err != nil || got < n/2 {
			break
		}
		if got < n {
			whole = got
			break
		}
		whole = n
	}
	if whole == 0 {
		return false, errors.New("the engine carries no prompt whole: its packing cannot be read")
	}
	for _, num := range []int{8, 6, 5} {
		n := whole * num / 8
		got, err := p.PrefillTokens(0, []int{n, n})
		if err != nil {
			return false, err
		}
		if got > n+n/8 && got < 2*n-n/8 {
			return true, nil
		}
	}
	return false, nil
}

// PromptsToFill is a list of waiting prompts of the given length that fills any step of the engine, for the question of how many
// prompt tokens a step carries: enough to use up the token budget of one rank, times the ranks a data-parallel group deals them to
// (each rank takes its own budget's worth), and two more, at most 64.
func PromptsToFill(e engine.Engine, tokenBudget, promptLen float64) []int {
	ranks := 1.0
	if ro, ok := e.(engine.RankObserver); ok {
		ranks = float64(ro.DPRanks())
	}
	n := int(math.Min(64, math.Ceil(ranks*tokenBudget/math.Max(promptLen, 1))+2))
	out := make([]int, n)
	for i := range out {
		out[i] = int(math.Round(promptLen))
	}
	return out
}
