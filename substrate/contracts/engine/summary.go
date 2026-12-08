package engine

import (
	"fmt"
	"strconv"
	"strings"
)

// StubTwin is implemented by an engine that can build a fresh engine of its own configuration priced
// at one fixed step time, for a simulator that wants to know how the engine schedules a load without
// pricing it: the engine's own Add, Schedule and Complete decide who runs, who waits and who is
// preempted, and with a closed loop, no client delay and a constant step price those decisions do
// not depend on the price. It is optional, in the way Pipelined and Planned are.
//
// The twin carries no state of the engine it was built from, produces no KV events and starts no
// transfer. An engine that cannot say so (a disaggregated role, a KV connector or offload tier, a
// data-parallel group) returns an error naming why, and the caller uses another form.
type StubTwin interface {
	StubTwin() (Engine, error)
}

// ClosedLoad is a closed loop of Clients that each send a request, wait for its response and send
// the next at once, until Requests have been sent in all. Request i has the prompt and output
// lengths PromptTokens[i % len] and OutputTokens[i % len]: the caller states the lengths as
// deterministic quantiles of its distribution, so the load is the same on every call. Prompts
// share no prefix with one another.
type ClosedLoad struct {
	Clients      int
	Requests     int
	PromptTokens []int
	OutputTokens []int
	// Acceptance is the mean fraction of its drafts the target accepts, in [0, 1], for an engine that
	// speculates: the run's own input (engine.Outcome.Accepted), which the loop hands the engine at
	// each verifying step. Zero accepts none, and is right for an engine that does not speculate.
	Acceptance float64
	// Host is the host work a request meets on its way through the API server, in microseconds, which
	// delays a client's next request after a response and the response's tokens: with any of it set the
	// schedule depends on how long steps take, so the loop is run on a PricedTwin (the engine's own
	// pricing) instead of a stub, and the delays are part of the load's identity.
	Host HostDelays
}

// HostDelays are the host's per-request and per-token work around the engine, as sim.EngineDriverConfig
// states them: QueueingUs before a request reaches the engine, OutputTokenUs after each token it emits,
// PostDecodeUs once when it completes. All zero is the zero-delay loop.
type HostDelays struct {
	QueueingUs, OutputTokenUs, PostDecodeUs int64
}

// Zero reports whether every delay is zero.
func (h HostDelays) Zero() bool { return h == HostDelays{} }

// PricedTwin is implemented by an engine that can build a fresh engine of its own configuration with
// the pricing it has now (its kernel), for a closed load with host delays, whose schedule depends on
// step times. The refusals of StubTwin apply.
type PricedTwin interface {
	PricedTwin() (Engine, error)
}

// Validate reports a load that cannot be run, naming the field.
func (l ClosedLoad) Validate() error {
	switch {
	case l.Clients < 1:
		return fmt.Errorf("engine: closed load has %d clients, want at least 1", l.Clients)
	case l.Requests < l.Clients:
		return fmt.Errorf("engine: closed load sends %d requests for %d clients, want at least one each", l.Requests, l.Clients)
	case l.Host.QueueingUs < 0 || l.Host.OutputTokenUs < 0 || l.Host.PostDecodeUs < 0:
		return fmt.Errorf("engine: closed load has a negative host delay %+v", l.Host)
	case !(l.Acceptance >= 0 && l.Acceptance <= 1):
		return fmt.Errorf("engine: closed load has acceptance %v, want a fraction in [0, 1]", l.Acceptance)
	case len(l.PromptTokens) == 0 || len(l.OutputTokens) == 0:
		return fmt.Errorf("engine: closed load states no prompt or no output lengths")
	}
	for _, n := range l.PromptTokens {
		if n < 1 {
			return fmt.Errorf("engine: closed load has a prompt of %d tokens, want at least 1", n)
		}
	}
	for _, n := range l.OutputTokens {
		if n < 1 {
			return fmt.Errorf("engine: closed load has an output of %d tokens, want at least 1", n)
		}
	}
	return nil
}

// Key is a string that is equal for two loads exactly when they are the same load, for a caller that
// keeps summaries by load.
func (l ClosedLoad) Key() string {
	var b strings.Builder
	b.WriteString(strconv.Itoa(l.Clients))
	b.WriteByte(':')
	b.WriteString(strconv.Itoa(l.Requests))
	b.WriteByte('~')
	b.WriteString(strconv.FormatFloat(l.Acceptance, 'g', -1, 64))
	fmt.Fprintf(&b, "+%d,%d,%d", l.Host.QueueingUs, l.Host.OutputTokenUs, l.Host.PostDecodeUs)
	for _, s := range [][]int{l.PromptTokens, l.OutputTokens} {
		b.WriteByte('|')
		for i, n := range s {
			if i > 0 {
				b.WriteByte(',')
			}
			b.WriteString(strconv.Itoa(n))
		}
	}
	return b.String()
}

// ScheduleSummary is how an engine schedules a ClosedLoad, measured over the steps after the first
// generation of requests has completed and before the last request is sent, so that every client is
// at the engine throughout.
//
// Running is therefore the most requests the engine admits at once when every client is at it, which
// is the bound an estimate of the engine needs. It is not the mean running set of a run that has
// delays before the engine or between a response and the next request: with those, fewer clients are
// at the engine and the running set is smaller. Do not feed it a mean taken with delay.
type ScheduleSummary struct {
	// Running is the mean number of requests the engine runs, decoding and prefilling, after a step
	// is scheduled.
	Running float64
	// Waiting is the mean number of requests that wait for admission after a step is scheduled.
	Waiting float64
	// PreemptionsPer is the preemptions the engine made per request completed in the window.
	PreemptionsPer float64
	// Steps is the scheduled steps the means are over, and Completed the requests completed in the
	// window; both are zero for a closed-form summary.
	Steps, Completed int
	// ClosedForm is set when the engine stated the summary without running it (ClosedFormSummary).
	ClosedForm bool
	// Ranks are the summary of each rank of a data-parallel group, whose Running, Waiting and
	// PreemptionsPer above are the group's totals (the sum over ranks; PreemptionsPer is the group's
	// preemptions per request the group completed, so the ranks' own add up to it). Nil for an engine
	// that is not a group. Imbalance is the mean over the window's steps of the busiest rank's running
	// set over the mean rank's (1 when the balancer keeps the ranks even, or for a closed form).
	Ranks     []RankSummary
	Imbalance float64
	// Reduction names how a group's summary was obtained from fewer ranks than it has, empty when every
	// rank was run: "one rank x ranks" is a summary of one rank with its share of the clients, replicated
	// (RankReducer states why that is exact).
	Reduction string
	// Declined says why the engine's closed form declined, for a summary that ran the engine instead; empty
	// for a closed form, or when the engine does not say (ClosedFormRefusal).
	Declined string
}

// RankSummary is one rank of a data-parallel group in a ScheduleSummary.
type RankSummary struct {
	Running, Waiting, PreemptionsPer float64
}

// RankObserver is implemented by an engine that is a data-parallel group: it states how many ranks it
// has, each rank's routing state, and the preemptions each rank has made, so a summary can report the
// ranks beside the group.
type RankObserver interface {
	DPRanks() int
	RankSnapshot(rank int) State
	RankPreemptions() []int
}

// ClosedFormSummary is implemented by an engine that can say, without running anything, that none of
// its own caps binds a ClosedLoad: it returns the summary (with ClosedForm set) and true. It is
// sufficient and conservative: true is a proof that the pool and the token budget hold every running
// request, so the engine runs min(Clients, its request bound) and preempts nothing; false only means
// the engine has to be run to know. Running is then the bound itself, which a run's mean reaches
// within the lag of a re-entering client.
type ClosedFormSummary interface {
	ClosedFormSummary(l ClosedLoad) (ScheduleSummary, bool)
}

// PrefillRule answers, from the engine's own scheduler, how many prompt tokens a step carries: the
// question a queueing model of the engine asks instead of assuming a token-budget rule.
//
// PrefillTokens is the prompt tokens in the step the engine forms next when `decoding` requests are
// in decode and the prompts waiting have the given lengths (in the order they arrived), 0 when the
// step carries only decode. MixesDecode is whether a step that carries prompt tokens also carries the
// decoding requests (a scheduler with chunked prefill mixes them; one without mixed chunking runs
// prefill and decode as separate steps). Both are measured on a stub twin of the engine
// (StubTwin), so they are the scheduler's own rules (budget, chunk size, admission and cache hits),
// and a caller keeps the answers it uses.
type PrefillRule interface {
	PrefillTokens(decoding int, waiting []int) (int, error)
	MixesDecode() (bool, error)
	// InFlight is how many batches the scheduler forms before the first one completes (one when it forms the
	// next step only when the last has ended; two under asynchronous scheduling, which forms the step after
	// the one in flight while it runs). A request that arrives during a step then joins the step after next.
	InFlight() (int, error)
	// ChunksPrompts is whether a step that cannot hold the whole of the next waiting prompt takes the part of
	// it that fits (chunked prefill) and continues it in the next step, or leaves it for a step that holds it.
	ChunksPrompts() (bool, error)
}

// StepPricer answers, from the engine's own pricing, how long the step it forms takes: the question a
// queueing model of the engine asks instead of rebuilding the engine's cost model.
//
// StepSeconds is the time of the first step the engine forms when `decoding` requests with
// `decodeContext` tokens of context each are in decode and one prompt of `prefillTokens` new tokens
// with `prefillContext` tokens of prior context (a prefix the engine's cache holds) is scheduled beside
// them. prefillTokens 0 is the decode-only step; for an engine that does not mix prefill with decode,
// the step with prefill tokens is the prefill-only step. Both contexts are met to within the engine's
// block granularity (a prefix is cached in whole blocks; a decode's context is a few tokens beyond
// its prompt), which the answer's use must tolerate. It is measured on a priced twin of the engine
// (PricedTwin), so the engine's padding, stages and kernel are its own, and a caller keeps the answers
// it uses.
type StepPricer interface {
	StepSeconds(decoding, decodeContext, prefillTokens, prefillContext int) (float64, error)
	// StepSecondsPacked is the same step with `prompts` prompts of promptTokens new tokens each, each
	// with priorContext tokens of prior context: the step an engine packs when several prompts wait. A
	// prompt longer than the engine's context length is refused, so a step of many tokens is asked for
	// as several prompts.
	StepSecondsPacked(decoding, decodeContext, prompts, promptTokens, priorContext int) (float64, error)
}

// RankReducer is implemented by a data-parallel group that can prove its ranks run identical schedules
// under a closed load, so that one rank with its share of the clients stands for the group. RankTwin
// returns a stub twin of one rank and the number of ranks the group has, or an error naming why the load
// or the group is not symmetric (and the whole group must be run). The argument is the implementation's.
type RankReducer interface {
	RankTwin(l ClosedLoad) (twin Engine, ranks int, err error)
}

// ReducedFormLimit is implemented by an engine that knows a load on which the reduced queueing form is
// not validated against its own scheduler: ReducedFormRefusal returns why, or the empty string when the
// form may answer. A data-parallel group states one: its ranks finish a request in the same step, so
// prompts reach the group in bursts of a rank each, which the form's one-by-one arrivals do not model.
type ReducedFormLimit interface {
	ReducedFormRefusal(l ClosedLoad) string
}

// ShapePriced is implemented by an engine whose StepTime is a pure function of the shapes of the batch's
// requests (the tokens each runs, the context it has computed, its prompt length): no scheduler, cache or
// in-flight state enters the price. A model that makes up a step of such shapes may price it by StepTime
// without running the scheduler, which is far cheaper than asking a twin (StepPricer). An engine whose price
// reads state the shapes do not carry (a data-parallel group's ranks, a graph bucket chosen by the scheduler)
// does not implement it.
type ShapePriced interface {
	PricedByShape() bool
}

// ClosedFormRefusal is implemented by an engine that can say why its ClosedFormSummary declined a load.
type ClosedFormRefusal interface {
	ClosedFormRefusal(l ClosedLoad) string
}

// PrefixCaching is implemented by an engine that states whether it keeps the KV of a finished request's prompt for a later
// request with the same prefix, from its resolved configuration (the flag a run reads): a repeated prompt then prefills only what
// the cache does not hold. An engine that does not state it is not asked to price a prefix hit.
type PrefixCaching interface {
	PrefixCaching() bool
}
