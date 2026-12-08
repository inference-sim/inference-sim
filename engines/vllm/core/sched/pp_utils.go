// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/core/sched/pp_utils.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/v1/core/sched/prefill_utils.py (WaitingPrefillEstimator).

package sched

// ppMicrobatchCap is PPMicrobatchCap (pp_utils.py:13-68@3b3ffc97, 249e652909): it caps each PP
// step's token budget at the uncached prefill backlog / pp_size (at least min_tokens) plus the
// running decode tokens, so a light prefill load is split into chunks that fill every stage.
type ppMicrobatchCap struct {
	pp, minTokens int
}

// newPPMicrobatchCap is PPMicrobatchCap.create (pp_utils.py:23-36@3b3ffc97): nil without PP, with
// pp_microbatch_min_tokens 0, with chunked prefill off, or with the Mamba block-aligned split
// (prefills not freely chunked). No request here carries multimodal input, so
// disable_chunked_mm_input never applies.
func newPPMicrobatchCap(cfg Config, mambaSplit bool) *ppMicrobatchCap {
	if cfg.PipelineParallelSize <= 1 || cfg.PPMicrobatchMinTokens == 0 || !cfg.EnableChunkedPrefill || mambaSplit {
		return nil
	}
	return &ppMicrobatchCap{pp: cfg.PipelineParallelSize, minTokens: cfg.PPMicrobatchMinTokens}
}

// apply is PPMicrobatchCap.apply (pp_utils.py:38-68@3b3ffc97).
func (c *ppMicrobatchCap) apply(s *Scheduler, budget int) int {
	// The waiting queues in vLLM's order: kv_holding_waiting, then waiting. A request parked on an
	// asynchronous KV load (async_kv_waiting) stays in waiting here, so it is counted there.
	queues := []*queue{&s.holding, &s.waiting}
	prefill := 0
	for r := range s.inflight {
		if r.Status == Running {
			prefill += max(0, r.NumTokens()-r.NumComputed)
		}
	}
	if prefill == 0 && s.holding.len() == 0 && s.waiting.len() == 0 {
		return budget // No prefill to split.
	}
	decode := 0
	for _, r := range s.running {
		if r.NumComputed >= len(r.Prompt) && !r.needsNoMoreSteps() {
			decode += 1 + len(r.SpecTokens)
		}
	}
waiting:
	for _, q := range queues {
		for _, r := range q.items {
			if prefill >= budget*c.pp {
				break waiting // cap already at the full budget
			}
			prefill += s.numPrefillTokens(r)
		}
	}
	// num_prefill_lookahead: the MTP lookahead reservation must leave a token.
	capTokens := max(c.minTokens, s.cfg.Spec.PrefillLookahead, (prefill+c.pp-1)/c.pp)
	return min(budget, capTokens+decode)
}

// prefillProbe is WaitingPrefillEstimator._cached_tokens' entry for a request (prefill_utils.py:
// 20-21@3b3ffc97): (num_tokens, prefix-cache hit, probed cached prefix), valid while set.
type prefillProbe struct {
	numTokens, numCached, prefix int
	set                          bool
}

// numPrefillTokens is WaitingPrefillEstimator.num_prefill_tokens (prefill_utils.py:23-31@3b3ffc97):
// the tokens a waiting request has left to prefill, those not already computed (a KV connector's
// load, resumed without a lookup), or else not prefix-cached; SWA bounded replay recomputes the
// last window of a hit.
func (s *Scheduler) numPrefillTokens(r *Request) int {
	done := r.NumComputed
	if done == 0 {
		done = max(0, s.numCachedTokens(r)-s.KV.PrefixReplayTokens())
	}
	return max(0, r.NumTokens()-done)
}

// numCachedTokens is WaitingPrefillEstimator._num_cached_tokens (prefill_utils.py:33-45@3b3ffc97):
// get_num_cached_tokens, redone only when num_tokens changes (preemption) or more of the
// request's prefix has been cached since.
func (s *Scheduler) numCachedTokens(r *Request) int {
	n := r.NumTokens()
	if p := r.prefillProbe; p.set && p.numTokens == n {
		if s.KV.ExtendCachedPrefix(r.hashes, n, p.prefix) == p.prefix {
			return p.numCached
		}
	}
	numCached := s.KV.NumCachedTokens(r.hashes, n)
	prefix := s.KV.ExtendCachedPrefix(r.hashes, n, numCached)
	r.prefillProbe = prefillProbe{numTokens: n, numCached: numCached, prefix: prefix, set: true}
	return numCached
}
