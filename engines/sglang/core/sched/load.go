// Original to blis-sglang.

package sched

// Load is the rank's load as its scheduler publishes it for DP balancing: the requests it holds
// (running and waiting, num_running_reqs + num_waiting_reqs) and the tokens (num_total_tokens): the KV
// tokens in use, the sequence lengths of the waiting requests, and the part of a chunked request's
// prompt that is not yet in the pool (scheduler_components/load_inquirer.py get_loads@c4af57ff).
func (s *Scheduler) Load() (reqs, tokens int) {
	_, used := s.Pool()
	tokens = used
	for _, r := range s.waiting {
		tokens += r.InputLen()
	}
	if r := s.chunkedReq; r != nil {
		// The part of the prompt not yet held: its length less what is cached or allocated, whichever is more
		// (held = max(prefix_len, kv_allocated_len), load_inquirer.py:146-149@c4af57ff). The pool's used
		// tokens already count the chunk allocated.
		held := max(r.C.PrefixLen, r.C.KV.KVAllocatedLen)
		tokens += max(0, r.InputLen()-held)
	}
	return s.Running() + s.Waiting(), tokens
}
