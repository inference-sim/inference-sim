// Original to blis-vllm. UnboundFor has no upstream counterpart: it states when none of the
// scheduler's own caps can bind a closed load, which a simulator uses to skip running the scheduler.

package sched

import "github.com/inference-sim/inference-sim/engines/vllm/core/kv"

// UnboundFor reports whether a closed loop of clients, each holding a request of at most peakTokens
// tokens (prompt and output) whose prompt is at most maxPrompt tokens, is bound by nothing but the
// request bound: it returns the running set that bound allows, and true. False means a cap might bind
// (or the engine has a rule this test does not model), and the scheduler has to be run to know.
//
// The test is sufficient, not necessary, and conservative. It holds when every one of the running
// requests (and the one admission looks at) can hold its peak context in every KV group at once with
// room to spare, so no allocation fails and nothing is preempted or deferred for blocks; and when the
// token budget leaves room for every running request's decode tokens and a prompt chunk, so a waiting
// request is always admitted as soon as a slot frees.
func (s *Scheduler) UnboundFor(clients, peakTokens, maxPrompt int) (running int, ok bool) {
	c := s.cfg
	if clients < 1 || peakTokens < 1 || maxPrompt < 1 || peakTokens > c.MaxModelLen {
		return 0, false
	}
	if c.KVTransfer || s.connector != nil || c.MaxLoRAs > 0 || c.DCP > 1 || c.LocalPrefillInterval > 1 ||
		c.UseV2ModelRunner && c.DecodeStagger > 1 {
		return 0, false
	}
	running = min(clients, s.maxActive())
	perStep := running * (1 + c.Spec.NumTokens)
	if perStep+running*c.Spec.DraftSlots >= c.MaxNumBatchedTokens || perStep >= s.maxScheduled() {
		return 0, false
	}
	if !c.EnableChunkedPrefill && maxPrompt+perStep > s.maxScheduled() {
		return 0, false
	}
	// Blocks: a request holds its peak context, the drafter's lookahead slots and the tokens of the
	// steps in flight (at most two), rounded up to a block, plus one block of slack, in every group.
	slack := c.Spec.Lookahead + c.Spec.NumTokens + 2
	perRequest := 0
	for g := 0; g < s.KV.NumGroups(); g++ {
		if s.KV.GroupKind(g) == kv.Mamba {
			return 0, false
		}
		perRequest += cdiv(peakTokens+slack, s.KV.GroupBlockSize(g)) + 1
	}
	wm := int(c.Watermark * float64(c.NumBlocks))
	if (running+1)*perRequest+wm+1 > s.KV.Pool.NumBlocks()-1 {
		return 0, false
	}
	return running, true
}
