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
		tokens += max(0, r.InputLen()-r.C.PrefixLen)
	}
	return s.Running() + s.Waiting(), tokens
}
