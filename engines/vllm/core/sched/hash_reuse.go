// Original to blis-vllm.

package sched

import "github.com/inference-sim/inference-sim/engines/vllm/core/kv"

// A request's block hashes chain over its tokens: the hash of block i is a function of the chain's
// root, the previous block's hash, the block's tokens, the block's extra keys and, with lookahead,
// the tokens after it. So two requests with the same keys and the same leading tokens have the
// same hashes for every block those tokens fill. An agentic session resends its whole history
// every turn, so a new request usually begins with the tokens of a request that finished, and
// hashing its prompt again repeats work the scheduler has done (measured: 90% to 94% of the block
// hashes of agentic replays are repeats).
//
// prefixReuse keeps the tokens and hashes of recently finished requests, within a byte budget.
// When a request is added it takes, from the stored request that shares the longest token prefix
// with it, the hashes of the whole blocks that prefix fills; updateHashes then continues from
// there. Exactness: a stored hash is used only for a block whose tokens (and, with lookahead, the
// lookahead tokens) are equal, token by token, to the stored request's, under equal keys, so the
// hash is the one the request would compute itself. Nothing is looked up by a hash or a
// fingerprint, so a collision cannot select a wrong chain. Nothing invalidates a stored entry:
// the hashes are a pure function of the tokens it holds, and it is never changed after it is
// stored. The store belongs to one Scheduler and holds at most reuseBudgetBytes, so memory is
// bounded whatever the run's length; when full, the oldest entries are dropped, which changes
// how often a hash is recomputed and nothing else.
type prefixReuse struct {
	ring  []reused
	bytes int
	// attempts and wins count, over the last window of requests added while the store held
	// something, those requests and the ones that took at least half of their blocks from it;
	// finished counts the requests offered to remember. They decide whether storing is worth its
	// copy (see remember).
	attempts, wins, finished int
}

type reused struct {
	toks    []int64 // the request's prompt then its output, copied so no larger array is kept alive
	nPrompt int
	hashes  []kv.BlockHash
	root    kv.BlockHash
	keys    kv.BlockKeys
}

// A workload whose requests share no history (independent prompts) gains nothing from the store
// and pays for the copy and, because Go keeps a heap about twice its live size, for twice the
// memory it keeps. The store therefore starts in probing mode: one finished request in
// probeEvery is stored and at most probeEntries are kept. A workload whose requests extend one
// another is found by the probes: each probe stored is matched by a successor, so the win rate
// over a window is about 1 in probeEvery, above the 1 in winFloor that switches the store to
// full mode, where every finished request is stored up to the budget. It drops back to probing
// when the win rate over a window falls below that floor. The rule reads only the request stream,
// so it is the same on every run of a scenario; it changes how often a hash is recomputed and
// nothing else.
const (
	probeEvery   = 16
	probeEntries = 2
	winFloor     = 32 // full mode while wins * winFloor >= attempts over the window
	windowReqs   = 128
)

// full is whether the store is in full mode.
func (p *prefixReuse) full() bool { return p.attempts > 0 && p.wins*winFloor >= p.attempts }

// reuseBudgetBytes bounds what a Scheduler keeps: 32 MiB, the tokens at 8 bytes and each stored
// hash at its 32 bytes, the slice header it is held by and the allocator's rounding. Each engine
// instance and each data-parallel rank has its own Scheduler, so the bound is per scheduler.
const reuseBudgetBytes = 32 << 20

const (
	tokenBytes = 8
	hashBytes  = 32 + 24 + 24
)

func (e *reused) size() int { return tokenBytes*len(e.toks) + hashBytes*len(e.hashes) }

func sameKeys(a, b kv.BlockKeys) bool {
	if a.CacheSalt != b.CacheSalt || (a.Seed == nil) != (b.Seed == nil) || (a.Seed != nil && *a.Seed != *b.Seed) || len(a.Extra) != len(b.Extra) {
		return false
	}
	for i := range a.Extra {
		if len(a.Extra[i]) != len(b.Extra[i]) {
			return false
		}
		for j := range a.Extra[i] {
			if a.Extra[i][j] != b.Extra[i][j] {
				return false
			}
		}
	}
	return true
}

// remember stores a finished request's tokens and hashes, dropping the oldest entries past the
// budget. A request larger than a quarter of the budget is not stored.
func (p *prefixReuse) remember(r *Request) {
	p.finished++
	if !p.full() && (p.finished-1)%probeEvery != 0 {
		return
	}
	e := reused{nPrompt: len(r.Prompt), hashes: r.hashes[:len(r.hashes):len(r.hashes)], root: r.root, keys: r.Keys}
	if len(e.hashes) == 0 || tokenBytes*(len(r.Prompt)+len(r.Output))+hashBytes*len(e.hashes) > reuseBudgetBytes/4 {
		return
	}
	e.toks = make([]int64, 0, len(r.Prompt)+len(r.Output))
	e.toks = append(append(e.toks, r.Prompt...), r.Output...)
	p.ring = append(p.ring, e)
	p.bytes += e.size()
	for (p.bytes > reuseBudgetBytes || !p.full() && len(p.ring) > probeEntries) && len(p.ring) > 1 {
		p.bytes -= p.ring[0].size()
		p.ring[0] = reused{}
		p.ring = p.ring[1:]
	}
}

func commonPrefix(a, b []int64) int {
	n := min(len(a), len(b))
	for i := 0; i < n; i++ {
		if a[i] != b[i] {
			return i
		}
	}
	return n
}

// seed starts r's hash chain from the stored request that shares the longest token prefix with
// it, for the whole blocks that prefix fills. A block's hash with lookahead also covers the
// lookahead tokens after it, so those must lie inside the shared prefix too.
func (p *prefixReuse) seed(r *Request, blockSize, lookahead int) {
	if !memoOn || len(r.hashes) != 0 || len(p.ring) == 0 || len(r.Prompt) < blockSize {
		return
	}
	best, bestBlocks := -1, 0
	for i := len(p.ring) - 1; i >= 0; i-- {
		c := &p.ring[i]
		if len(c.hashes) <= bestBlocks || !sameKeys(c.keys, r.Keys) {
			continue // cannot beat the best so far, or hashes under other keys
		}
		l := commonPrefix(r.Prompt, c.toks)
		m := 0
		if l >= lookahead {
			m = (l - lookahead) / blockSize
		}
		if m = min(m, len(c.hashes)); m > bestBlocks {
			best, bestBlocks = i, m
		}
	}
	if p.attempts >= windowReqs {
		p.attempts, p.wins = 0, 0
	}
	p.attempts++
	if best < 0 {
		return
	}
	if 2*bestBlocks*blockSize >= len(r.Prompt) {
		p.wins++
	}
	c := &p.ring[best]
	r.hashes = c.hashes[:bestBlocks:bestBlocks]
	r.root = c.root
	// A session's next turn extends this request and, once finished, holds every token it does.
	// When most of it was matched it is replaced by its successor rather than kept beside it.
	if 2*bestBlocks*blockSize >= c.nPrompt {
		p.bytes -= c.size()
		// shift the later entries down and clear the vacated last slot: left in place it would keep
		// the dropped entry's tokens reachable until a later append overwrote it
		copy(p.ring[best:], p.ring[best+1:])
		p.ring[len(p.ring)-1] = reused{}
		p.ring = p.ring[:len(p.ring)-1]
	}
}
