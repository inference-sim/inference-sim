// Original to blis-sglang.

package sched

// CacheReplay drives the scheduler's own tree cache, allocator and request pool through the cache
// calls each request makes over its life, one request at a time and with no step loop, for a caller
// that prices a workload's prefix-cache hits without running the scheduler (blis estimate's agentic
// form). The calls are the scheduler's, in its order: at admission the match of the prompt
// (init_next_round_input, with the copy of a matched recurrent state), the lock on the matched node,
// the extends of the prefill, chunk by chunk (prepare_for_extend: rows, state slots, KV, the extend's
// tracked state), the chunk stash and the checkpoint after the last chunk (checkpoint_kv_cache);
// over the decode, the KV it takes and the states tracked at each multiple of the track grid
// (_mamba_prefix_cache_update and its speculative form); at the end, release_kv_cache with the
// finished checkpoint, which inserts the sequence up to the state the request donates.
//
// The scheduler it drives may count in units of several tokens (blis estimate's page keys): every
// length CacheReplay takes or returns is in tokens, and unit converts.
//
// What the replay does not reproduce is the batch: each request is admitted alone (add_one_req
// under the pools as they are and the running requests' reserve), so its chunks are what the adder
// gives one request (in a batch shared with other requests a chunk may be less), and its decode is
// taken in strides (Decode) rather than step by step.

import (
	"errors"
	"fmt"
	"slices"

	"github.com/inference-sim/inference-sim/engines/sglang/core/cache"
)

// CacheReplay is the replay over one scheduler.
type CacheReplay struct {
	s    *Scheduler
	unit int
	// trackGrid is the decode's track grid in tokens; eagle says the tree is keyed on bigrams in the
	// engine (a matched prefix is one token shorter than the tokens it covers).
	trackGrid int
	eagle     bool
	reqs      map[string]*replayReq
	// running is the admitted requests, whose decode the adder reserves room for.
	running *Batch
}

type replayReq struct {
	r *Req
	// prompt is the prompt's tokens; tracked the last decode boundary tracked, in tokens.
	prompt, tracked int
}

// NewCacheReplay is the replay over s, whose lengths are units of unit tokens. trackGrid is the
// engine's mamba_track_grid in tokens (0 for a model with no recurrent state); eagle is the engine's
// bigram keying.
func NewCacheReplay(s *Scheduler, unit, trackGrid int, eagle bool) (*CacheReplay, error) {
	if s.hybrid != nil && s.cfg.Mamba.Lazy {
		return nil, fmt.Errorf("sched: the cache replay does not model lazy state tracking")
	}
	if s.pd != nil {
		return nil, fmt.Errorf("sched: the cache replay does not model a P/D node")
	}
	return &CacheReplay{s: s, unit: max(unit, 1), trackGrid: trackGrid, eagle: eagle, reqs: map[string]*replayReq{}, running: &Batch{}}, nil
}

// CanAdmit says a request row is free.
func (c *CacheReplay) CanAdmit() bool { return c.s.pool.AvailableSize() > 0 }

// Running is the requests admitted and not finished.
func (c *CacheReplay) Running() int { return len(c.reqs) }

// ErrNoRoom is an admission the pools have no room for now (the adder's NoToken).
var ErrNoRoom = errors.New("no room to admit the request")

// Admit admits a request and runs its prefill's cache calls: prompt is its page keys (the last page
// partial when the prompt's tokens are not a whole number of units), promptTokens its length, out
// the tokens it will generate; the replay keeps prompt, which the caller must not change. It returns
// the prefix the cache held at admission, in tokens, or ErrNoRoom when the adder admits no prefill
// now (the caller retries once a request has finished).
func (c *CacheReplay) Admit(id string, prompt []int64, promptTokens, out int) (cached int, err error) {
	defer func() {
		if p := recover(); p != nil {
			err = fmt.Errorf("sched: the cache replay of %s: %v", id, p)
		}
	}()
	if _, dup := c.reqs[id]; dup {
		return 0, fmt.Errorf("sched: request %s is already admitted", id)
	}
	if !c.CanAdmit() {
		return 0, fmt.Errorf("sched: no free request row for %s: %w", id, ErrNoRoom)
	}
	s := c.s
	r := &Req{MaxNewTokens: max((out+c.unit-1)/c.unit, 1), IgnoreEOS: true, MetadataBufferIndex: -1}
	r.C = cache.Req{ID: id, OriginInputIDs: prompt} // the replay owns prompt from here on
	s.initReqMaxNewTokens(r)                        // the budget the memory allows, as _handle_generate_request clips it
	if s.hybrid != nil {
		s.hybrid.Mamba.AllocGroupBegin(1)
	}
	s.initNextRoundInput(r, true)
	if s.hybrid != nil {
		s.hybrid.Mamba.AllocGroupEnd()
	}
	cached = r.C.PrefixLen * c.unit
	if c.eagle && cached > 0 {
		cached--
	}
	cached = min(cached, max(promptTokens-1, 0))
	// add_one_req under the pools as they are (the running requests' reserve included), then the
	// extends: the adder sizes each chunk.
	a := s.newAdder(c.running, 0)
	a.addOneReq(r, false)
	if !slices.Contains(a.canRunList, r) {
		s.dropUnadmittedMatch(r)
		return 0, fmt.Errorf("sched: %s: %w", id, ErrNoRoom)
	}
	chunked := a.newChunkedReq == r
	for {
		b := &Batch{Reqs: []*Req{r}}
		if chunked {
			b.ChunkedReq = r
		}
		b.PrepareForExtend(s)
		if !chunked {
			break
		}
		// stash_chunked_request, then the next round's input: no new match for a chunked request,
		// and its fill ids, which only a generated token changes, stay as they are.
		s.stashChunkedRequest(r)
		a = s.newAdder(c.running, 0)
		if a.addChunkedReq(r) != r {
			chunked = false
		} else if !slices.Contains(a.canRunList, r) {
			panic("a chunked prefill found no KV for its next chunk")
		}
	}
	// process_batch_result_prefill: the first output token, then the checkpoint of the prompt.
	r.C.OutputIDs = append(r.C.OutputIDs, s.sampledToken)
	s.checkpointKVCache(r)
	c.reqs[id] = &replayReq{r: r, prompt: promptTokens, tracked: promptTokens}
	c.running.Reqs = append(c.running.Reqs, r)
	return cached, nil
}

// Decode runs a running request's decode up to committed tokens of prompt and output: the KV it takes
// and the states tracked at each multiple of the track grid it passes.
func (c *CacheReplay) Decode(id string, committed int) (err error) {
	defer func() {
		if p := recover(); p != nil {
			err = fmt.Errorf("sched: the cache replay of %s: %v", id, p)
		}
	}()
	q, ok := c.reqs[id]
	if !ok {
		return fmt.Errorf("sched: request %s is not running", id)
	}
	c.decodeTo(q, committed)
	return nil
}

func (c *CacheReplay) decodeTo(q *replayReq, committed int) {
	s, r := c.s, q.r
	units := (committed + c.unit - 1) / c.unit
	if need := units - r.C.KV.KVAllocatedLen; need > 0 {
		out := s.allocTokenSlots(need)
		s.pool.Write(*r.C.KV.ReqPoolIdx, r.C.KV.KVAllocatedLen, out)
		r.C.KV.KVAllocatedLen = units
	}
	r.C.KV.KVCommittedLen = max(r.C.KV.KVCommittedLen, units)
	if s.hybrid == nil || !s.cfg.Mamba.ExtraBuffer || c.trackGrid <= 0 {
		return
	}
	// A decode pass tracks the state at each multiple of the track grid the sequence reaches
	// (_mamba_prefix_cache_update, and mambaSpecResult under speculation: the boundary below the
	// last committed position), into the next ping-pong entry.
	for b := (q.tracked/c.trackGrid + 1) * c.trackGrid; b <= committed-1; b += c.trackGrid {
		m := r.C.KV.Mamba
		if m == nil || m.PingPongBuffer == nil || m.NextTrackIdx == nil {
			break
		}
		idx := *m.NextTrackIdx
		s.advance(r, cache.TrackingAdvance{HasBoundary: true, Boundary: b / c.unit, LastPosition: posp(idx), PreservePrevious: true})
		s.advance(r, cache.TrackingAdvance{NextPosition: posp(s.hybrid.PingPongOtherIdx(idx))})
		q.tracked = b
	}
}

// Finish ends a running request: its decode runs to the end of seq (the page keys of its prompt
// followed by its output, seqTokens long), and release_kv_cache inserts it.
func (c *CacheReplay) Finish(id string, seq []int64, seqTokens int) (err error) {
	defer func() {
		if p := recover(); p != nil {
			err = fmt.Errorf("sched: the cache replay of %s: %v", id, p)
		}
	}()
	q, ok := c.reqs[id]
	if !ok {
		return fmt.Errorf("sched: request %s is not running", id)
	}
	delete(c.reqs, id)
	if k := slices.Index(c.running.Reqs, q.r); k >= 0 {
		c.running.Reqs = slices.Delete(c.running.Reqs, k, k+1)
	}
	c.decodeTo(q, seqTokens)
	r := q.r
	pp := (q.prompt + c.unit - 1) / c.unit
	if len(seq) < pp {
		return fmt.Errorf("sched: request %s ends with %d pages, fewer than its prompt's %d", id, len(seq), pp)
	}
	// The page the prompt ends in holds the first output tokens too: the sequence's keys replace the
	// prompt's from here on.
	r.C.OriginInputIDs, r.C.OutputIDs = seq[:pp:pp], seq[pp:]
	r.C.KV.KVCommittedLen = min(r.C.KV.KVCommittedLen, len(seq))
	r.FinishedReason, r.C.Finished = "length", true
	s := c.s
	s.alloc.FreeGroupBegin()
	s.releaseKVCache(r, true)
	s.alloc.FreeGroupEnd()
	return nil
}
