// Original to blis-sglang.

package sched

import "fmt"

// UnboundFor reports whether a closed loop of clients, each holding a request of at most peakTokens
// tokens (prompt and output), is bound by nothing but the request bound: it returns the running set that
// bound allows, and true. False means a cap might bind, or the engine has a rule this test does not model,
// and the scheduler has to be run to know. It is sufficient and conservative.
//
// The bound is the smallest of the clients, max_running_requests (through the micro-batch size) and the
// request rows. The pool must hold every running request's peak context, page-rounded, plus the
// admission's own estimate of what each running request will still decode (the PrefillAdder reserves
// min(max_new_tokens - decoded, clip_max_new_tokens) x new_token_ratio of each), plus one more request's
// prompt, so that no admission is refused for tokens and no decode batch retracts.
func (s *Scheduler) UnboundFor(clients, peakTokens, maxPrompt int) (running int, ok bool) {
	running, why := s.UnboundWhy(clients, peakTokens, maxPrompt)
	return running, why == ""
}

// UnboundWhy is UnboundFor that says what it declines on: the empty string is "bound by nothing".
func (s *Scheduler) UnboundWhy(clients, peakTokens, maxPrompt int) (running int, why string) {
	c := s.cfg
	if clients < 1 || peakTokens < 1 || maxPrompt < 1 {
		return 0, "the load has no clients or no tokens"
	}
	for _, d := range []struct {
		declined bool
		why      string
	}{
		{c.DisaggregationMode == "prefill" || c.DisaggregationMode == "decode", "the node is part of a disaggregated pair"}, // "null" and "" are colocated
		{c.HiCache, "a hierarchical cache is on"},
		{c.Mamba != nil && c.SpecNumDraftTokens > 0, "recurrent state with speculative decoding"},
		{c.PPSize > 1, "pipeline parallelism"},
		{c.EnablePriorityScheduling || c.EnablePriorityPreemption, "priority scheduling"},
		{c.PrefillMaxRequests != nil, "a bound on the requests one prefill batch admits (prefill_max_requests)"},
		{c.MaxQueuedRequests != nil, "a bound on the waiting queue (max_queued_requests)"},
		{c.DisableOverlapAfterPrefill, "SGLANG_DISABLE_OVERLAP_AFTER_PREFILL"},
		{c.PrefillDecodeInterval > 1, "a prefill-decode interval above 1"},
	} {
		if d.declined {
			return 0, d.why
		}
	}
	running = min(clients, c.PPMaxMicroBatchSize, c.ReqPoolSize)
	if c.MaxRunningRequests > 0 {
		running = min(running, c.MaxRunningRequests)
	}
	if running < 1 {
		return 0, fmt.Sprintf("the request bound leaves no running request (pp micro-batch %d, request rows %d, max_running_requests %d)", c.PPMaxMicroBatchSize, c.ReqPoolSize, c.MaxRunningRequests)
	}
	if peakTokens > c.MaxContextLen || maxPrompt > c.MaxContextLen {
		return 0, fmt.Sprintf("a request of %d tokens (prompt %d) exceeds the context length %d", peakTokens, maxPrompt, c.MaxContextLen)
	}
	if c.MaxReqLen > 0 && peakTokens > c.MaxReqLen {
		return 0, fmt.Sprintf("a request of %d tokens exceeds max_req_len %d", peakTokens, c.MaxReqLen)
	}
	// Recurrent state: a request takes one state slot and, with the extra buffer, its tracking and ping-pong
	// slots, and its checkpoints in the radix tree may hold up to PathStateCap more; the pool must hold
	// every running request's worst case and one more, or a request cannot be admitted (and SGLang fails
	// to allocate a request slot). The state pool is separate from the token pool below.
	if m := c.Mamba; m != nil {
		perRequest := 1 + m.InitialTrackingSlots + m.PingPongSize + m.PathStateCap
		if need := (running + 1) * perRequest; need > m.MambaSize {
			return 0, fmt.Sprintf("the recurrent-state pool of %d slots does not hold %d requests of up to %d slots each (%d)", m.MambaSize, running+1, perRequest, need)
		}
	}
	// Tokens: a request holds its peak context rounded up to a page, with one page of slack; the
	// admission reserves the clipped decode budget of every running request on top.
	ps := max(c.PageSize, 1)
	held := (peakTokens+ps-1)/ps*ps + ps
	reserve := c.ClipMaxNewTokens
	if reserve <= 0 {
		reserve = 4096
	}
	reserve = min(reserve, c.MaxContextLen)
	if need := (running + 1) * (held + reserve); need > c.MaxTotalNumTokens {
		return 0, fmt.Sprintf("the pool of %d tokens does not hold %d requests of %d tokens (page-rounded, plus a page) and the admission's decode reserve of %d each (%d tokens)", c.MaxTotalNumTokens, running+1, held, reserve, need)
	}
	return running, ""
}
