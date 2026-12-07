// Original to blis-vllm.

package sched

// CacheReplay drives a fresh scheduler's own KV cache manager (prefix lookup, the block pool, every
// KV cache group's tables: full, sliding-window, compressed, Mamba) through the calls each request
// makes over its life, one request at a time and with no step loop, for a caller that prices
// prefix-cache hits without running the scheduler (blis estimate's agentic form). The calls are
// the scheduler's, in its order: at admission the prefix lookup (get_computed_blocks), the bounded
// replay of a hit's last window and the drop of a hit no longer than it, and allocate_slots with
// the hit (which caches what the step computes); over the decode, allocate_slots for the tokens it
// grows by (which caches each block it fills and retires the blocks a sliding window leaves
// behind); at the end, free.
//
// The block hashes are the caller's: one per hash block of the request's tokens (prompt then
// output), equal for two blocks exactly when vLLM's hashes would be (their tokens, the tokens
// before them and, with a hash lookahead, the tokens after them). The manager reads no token.
//
// What the replay does not reproduce is the batch: a prefill is one step (in the scheduler it may
// be chunked, sharing the token budget with other requests), a decode is taken in strides, and a
// request that finds no room is not preempted: Admit or Decode reports it.

import (
	"errors"
	"fmt"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
)

// ErrNoRoom is an admission the KV pool has no room for now.
var ErrNoRoom = errors.New("no KV room to admit the request")

// CacheReplay is the replay over one scheduler's KV manager.
type CacheReplay struct {
	s    *Scheduler
	reqs map[string]*vllmReplayReq
	// Refused counts the allocations that found no room (Admit's and Decode's).
	Refused int
}

type vllmReplayReq struct {
	hashes           []kv.BlockHash
	prompt, computed int
	boundary         int
}

// NewCacheReplay is the replay over a scheduler built from cfg with no KV transfer.
func NewCacheReplay(cfg Config) (*CacheReplay, error) {
	if cfg.KVTransfer {
		return nil, fmt.Errorf("sched: the cache replay does not model a KV connector")
	}
	cfg.KVEvents = false
	s, err := New(cfg)
	if err != nil {
		return nil, err
	}
	return &CacheReplay{s: s, reqs: map[string]*vllmReplayReq{}}, nil
}

// HashBlockTokens is the tokens one block hash covers, and Lookahead the tokens after a block its
// hash also covers.
func (c *CacheReplay) HashBlockTokens() int { return c.s.KV.HashBlockSize() }
func (c *CacheReplay) Lookahead() int       { return c.s.hashLookahead }

// CanAdmit says the running set has room (max_num_seqs, or max_num_active_seqs).
func (c *CacheReplay) CanAdmit() bool { return len(c.reqs) < c.s.maxActive() }

func (c *CacheReplay) hashesUpTo(q *vllmReplayReq, tokens int) []kv.BlockHash {
	n := 0
	if b := c.HashBlockTokens(); tokens >= b+c.Lookahead() {
		n = (tokens - c.Lookahead()) / b
	}
	return q.hashes[:min(n, len(q.hashes))]
}

// Admit admits a request whose tokens' block keys are keys (prompt then output, as far as they are
// whole blocks), promptTokens long, and runs the first step of its prefill (Decode runs the rest).
// It returns the tokens of the prompt the request takes from the cache and does not compute: the
// prefix the cache held, less the window a bounded replay recomputes.
func (c *CacheReplay) Admit(id string, keys []int64, promptTokens int) (int, error) {
	return c.AdmitScheduled(id, keys, promptTokens, -1)
}

// AdmitScheduled is Admit with the first step's tokens stated: first tokens past the hit (at most
// the rest of the prompt), or, when first is negative, a step's budget.
func (c *CacheReplay) AdmitScheduled(id string, keys []int64, promptTokens, first int) (int, error) {
	if _, dup := c.reqs[id]; dup {
		return 0, fmt.Errorf("sched: request %s is already admitted", id)
	}
	q := &vllmReplayReq{prompt: promptTokens}
	var prev uint64
	for _, k := range keys {
		// The chain: a block's hash names its prefix, as vLLM's parent hash does.
		prev = prev*0x9e3779b97f4a7c15 ^ uint64(k)
		prev ^= prev >> 29
		b := make(kv.BlockHash, 8)
		for i := range b {
			b[i] = byte(prev >> (8 * i))
		}
		q.hashes = append(q.hashes, b)
	}
	s, m := c.s, c.s.KV
	m.NewStepStarts()
	hashes := c.hashesUpTo(q, promptTokens)
	hit, newLocal, boundary := m.ComputedBlocksWithBoundary(hashes, promptTokens)
	numComputed := newLocal
	if replay := m.PrefixReplayTokens(); 0 < numComputed && numComputed <= replay {
		// A hit no longer than the replayed window is recomputed in full and dropped (:1047-1066).
		hit, newLocal, numComputed = nil, 0, 0
	}
	q.boundary = boundary
	run := kv.StoredRun{NumPromptTokens: promptTokens, SharedPrefixBoundary: boundary}
	// The prefill runs in chunks of the step's token budget, the first adopting the hit.
	// A fresh admission recomputes its hit's last window (_mark_prefix_replay, :1117-1124): those
	// tokens are scheduled again in blocks the hit already holds.
	replayed := 0
	if w := m.PrefixReplayTokens(); w > 0 && numComputed > 0 {
		replayed = min(w, numComputed)
		numComputed -= replayed
	}
	if first < 0 {
		first = c.chunk()
	}
	first = min(promptTokens-numComputed, first)
	if !m.Allocate(id, kv.Alloc{Computed: 0, New: max(first-replayed, 0), Lookahead: s.cfg.Spec.Lookahead, NewComputed: hit,
		NumNewComputed: newLocal, Hashes: hashes, NumTokens: promptTokens, Waiting: true, HasScheduled: len(c.reqs) > 0,
		FullSequenceMustFit: s.cfg.ReserveFullSequence, Run: run, PrefillEnd: promptTokens}) {
		c.Refused++
		return 0, fmt.Errorf("sched: request %s: %w", id, ErrNoRoom)
	}
	c.releaseCheckpoints()
	q.computed = numComputed + first
	c.reqs[id] = q
	return numComputed, nil
}

// releaseCheckpoints frees the step's detached Mamba prefill checkpoints, as schedule() does once
// the step is built (scheduler.py:1843-1854@3b3ffc97; no step is in flight here).
func (c *CacheReplay) releaseCheckpoints() {
	if ckpts := c.s.KV.TakeMambaPrefillCheckpoints(); len(ckpts) > 0 {
		c.s.KV.Pool.Free(ckpts)
	}
}

// chunk is the most tokens one step computes for a request.
func (c *CacheReplay) chunk() int {
	n := c.s.cfg.MaxNumBatchedTokens
	if t := c.s.cfg.LongPrefillTokenThreshold; t > 0 {
		n = min(n, t)
	}
	return max(n, 1)
}

// advance takes a running request to target computed tokens, numTokens of it known, a step's budget
// at a time; a step that finds no room leaves the request where it is.
func (c *CacheReplay) advance(id string, q *vllmReplayReq, target, numTokens int) error {
	s, m := c.s, c.s.KV
	run := kv.StoredRun{NumPromptTokens: q.prompt, SharedPrefixBoundary: q.boundary}
	for q.computed < target {
		n := min(target-q.computed, c.chunk())
		m.NewStepStarts()
		if !m.Allocate(id, kv.Alloc{Computed: q.computed, New: n, Lookahead: s.cfg.Spec.Lookahead,
			Hashes: c.hashesUpTo(q, numTokens), NumTokens: numTokens, HasScheduled: true, Run: run,
			PrefillEnd: max(q.prompt, numTokens-1)}) {
			// The scheduler would preempt; the replay leaves the request where it is.
			c.Refused++
			return nil
		}
		c.releaseCheckpoints()
		q.computed += n
	}
	return nil
}

// Decode takes a running request up to committed computed tokens: the rest of its prefill, then
// its decode.
func (c *CacheReplay) Decode(id string, committed int) error {
	q, ok := c.reqs[id]
	if !ok {
		return fmt.Errorf("sched: request %s is not running", id)
	}
	return c.advance(id, q, committed, max(committed, q.prompt))
}

// Finish ends a running request at seqTokens computed tokens (its prompt and output less the last
// sampled token, whose KV is never written) and frees its blocks.
func (c *CacheReplay) Finish(id string, seqTokens int) error {
	if err := c.Decode(id, seqTokens); err != nil {
		return err
	}
	q := c.reqs[id]
	// The request finished normally: its blocks are freed with what cache_blocks_on_free reads
	// (single_type_kv_cache_manager.py:2658-2688@3b3ffc97).
	c.s.KV.FreeRequest(id, kv.FreeInfo{NumComputed: seqTokens, Hashes: c.hashesUpTo(q, max(seqTokens+1, q.prompt)), Finished: true,
		Run: kv.StoredRun{NumPromptTokens: q.prompt, SharedPrefixBoundary: q.boundary}})
	delete(c.reqs, id)
	return nil
}

// Running is the requests the replay holds, and KVUsage the share of the KV pool's blocks in use:
// what a rank publishes to a data-parallel coordinator.
func (c *CacheReplay) Running() int     { return len(c.reqs) }
func (c *CacheReplay) KVUsage() float64 { return c.s.KV.Pool.Usage() }
