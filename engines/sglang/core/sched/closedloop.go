// Original to blis-sglang.

package sched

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
	c := s.cfg
	if clients < 1 || peakTokens < 1 || maxPrompt < 1 {
		return 0, false
	}
	if c.DisaggregationMode != "" || c.HiCache || c.Mamba != nil || c.PPSize > 1 || c.EnablePriorityScheduling ||
		c.EnablePriorityPreemption || c.PrefillMaxRequests != nil || c.MaxQueuedRequests != nil ||
		c.DisableOverlapAfterPrefill || c.PrefillDecodeInterval > 1 {
		return 0, false
	}
	running = min(clients, c.PPMaxMicroBatchSize, c.ReqPoolSize)
	if c.MaxRunningRequests > 0 {
		running = min(running, c.MaxRunningRequests)
	}
	if running < 1 || peakTokens > c.MaxContextLen || maxPrompt > c.MaxContextLen {
		return 0, false
	}
	if c.MaxReqLen > 0 && peakTokens > c.MaxReqLen {
		return 0, false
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
	if (running+1)*(held+reserve) > c.MaxTotalNumTokens {
		return 0, false
	}
	return running, true
}
