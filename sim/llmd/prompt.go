package llmd

import (
	"container/list"
	"fmt"
	"slices"

	embed "github.com/llm-d/llm-d-router/blisembed"

	"github.com/inference-sim/inference-sim/sim"
)

// promptCanon gives each simulated prompt the token values the router sees.
//
// BLIS token values are placeholders: what a workload models is the prompts' lengths and which
// prompts share a prefix. A replayed trace reproduces exactly that (INV-13), but draws new
// placeholder values, while the router reads the prompt's content (its prefix-cache hashes, its
// size). So the router is shown canonical values instead. Each block is identified by its
// prefix chain and gets fixed canonical tokens the first time it is seen. Cutting at every
// precise producer's block boundary preserves shared prefixes even within an engine page.
//
// Chains an engine reports cached (KV events) are kept as long as it caches them; the others are
// remembered in a least-recently-used set bounded by capacity. Eviction depends only on the
// sequence of prompts and events, so it is the same in a run and its replay.
type promptCanon struct {
	seed      uint64
	blockSize int // tokens per canonical chain
	capacity  int
	next      uint64 // canonical id of the next new chain
	chains    map[string]*chain
	lru       *list.List             // the unpinned chains, most recent first
	pages     map[string]*pinnedPage // only when a page spans several canonical blocks

	// memos remember, per session, the last prompt canonicalSession saw, so the next prompt of the
	// session reuses the chain hashes of the blocks it shares with it (see canonicalSession).
	memos      map[string]*canonMemo
	memoLRU    *list.List // the memos, most recently used first
	memoTokens int        // tokens held by the memos
	memoCap    int        // bound on memoTokens
}

// defaultMemoCap bounds the tokens the per-session memos hold (about 8 bytes each for the prompt
// and its canonical form).
const defaultMemoCap = 8 << 20

// chain is one prefix chain's canonical id. A chain an engine reports cached (pins > 0, from its
// KV events) is out of the LRU: forgetting it would show the router new tokens for a block the
// router has indexed under the old ones.
type chain struct {
	id   uint64
	pins int
	elem *list.Element // nil while pinned
	dead bool          // forgotten by trim: the key now names a fresh chain, with a fresh id
}

func newPromptCanon(seed int64, defaultSize, capacity int, indexes ...embed.PrefixIndex) *promptCanon {
	// Each producer's key size divides every publishing engine's page
	// (checkEngineSignals), even when the pages differ between pools.
	// Cut at their greatest common divisor to preserve all key boundaries.
	blockSize := 0
	for _, index := range indexes {
		for n := index.BlockSize; n > 0; {
			blockSize, n = n, blockSize%n
		}
	}
	if blockSize == 0 {
		blockSize = max(defaultSize, 1)
	}
	return &promptCanon{
		seed: uint64(seed), blockSize: blockSize, capacity: max(capacity, 1),
		chains: map[string]*chain{}, lru: list.New(),
		memos: map[string]*canonMemo{}, memoLRU: list.New(), memoCap: defaultMemoCap,
	}
}

// canonical returns the router's view of prompt. It records the prompt's chains, so it must be
// called once per request, in the order requests reach the router.
func (c *promptCanon) canonical(prompt []sim.TokenID) []uint32 { return c.canonicalUnder("", prompt) }

// canonicalUnder is canonical for a prompt whose blocks an engine keys with extra keys: root is
// identityRoot of those keys, the chain's start, so the same tokens under another adapter or
// salt name another chain, as they name another block in the engine's prefix cache.
func (c *promptCanon) canonicalUnder(root string, prompt []sim.TokenID) []uint32 {
	out := make([]uint32, len(prompt))
	chain := root
	for start := 0; start < len(prompt); start += c.blockSize {
		end := min(start+c.blockSize, len(prompt))
		chain = hashBlock(chain, prompt[start:end])
		c.writeBlock(out[start:end], chain)
	}
	return out
}

// A pinnedPage holds the canonical chains of one engine hash until its last
// removal reaches the router. Stores on other pods or tiers can share the page.
type pinnedPage struct {
	keys []string
	refs int
}

func (c *promptCanon) pinBlock(e sim.KVEvent, pageSize int) error {
	if pageSize == c.blockSize {
		c.pin(e.Hash)
		return nil
	}
	if c.pages == nil {
		c.pages = make(map[string]*pinnedPage)
	}
	page := c.pages[e.Hash]
	if page == nil {
		page = &pinnedPage{}
	}
	// Duplicate stores and location-only tier updates share the original pins.
	if len(page.keys) == 0 && len(e.Tokens) > 0 {
		// Continue from the last canonical block of the parent page, just as
		// canonicalUnder did when the router saw the request.
		var key string
		if e.Parent == "" {
			key = identityRoot(e.LoRAName, e.ExtraKeys)
		} else {
			parent := c.pages[e.Parent]
			if parent == nil || len(parent.keys) == 0 {
				return fmt.Errorf("cannot reconstruct the prefix of block %s without tokens for parent %s", e.Hash, e.Parent)
			}
			key = parent.keys[len(parent.keys)-1]
		}
		page.keys = make([]string, 0, len(e.Tokens)/c.blockSize)
		for block := range slices.Chunk(e.Tokens, c.blockSize) {
			key = hashBlock(key, block)
			page.keys = append(page.keys, key)
			c.pin(key)
		}
	}
	page.refs++
	c.pages[e.Hash] = page
	return nil
}

func (c *promptCanon) unpinBlock(hash string) {
	page := c.pages[hash]
	if page == nil {
		c.unpin(hash)
		return
	}
	page.refs--
	if page.refs == 0 {
		for _, key := range page.keys {
			c.unpin(key)
		}
		delete(c.pages, hash)
	}
}

// canonicalBlock returns the router's tokens for the n-token block an engine's prefix cache keys
// as blockHash: the tokens the router was shown for that block, or new canonical tokens for a block
// no prompt contained (one an engine filled while decoding).
func (c *promptCanon) canonicalBlock(blockHash string, n int) []uint32 {
	out := make([]uint32, n)
	if page := c.pages[blockHash]; page != nil {
		for i, key := range page.keys {
			start := i * c.blockSize
			c.writeBlock(out[start:min(start+c.blockSize, n)], key)
		}
	} else {
		c.writeBlock(out, blockHash)
	}
	return out
}

func (c *promptCanon) writeBlock(out []uint32, key string) {
	id := c.chainID(key)
	for i := range out {
		out[i] = c.token(id, i)
	}
}

func (c *promptCanon) chainID(key string) uint64 { return c.lookup(key).id }

// lookup finds chain key, recording a use of it, or creates it.
func (c *promptCanon) lookup(key string) *chain {
	if ch, ok := c.chains[key]; ok {
		c.touch(ch)
		return ch
	}
	ch := &chain{id: c.next}
	c.next++
	c.chains[key] = ch
	ch.elem = c.lru.PushFront(key)
	c.trim()
	return ch
}

// touch records a use of a live chain: an unpinned one becomes the most recent.
func (c *promptCanon) touch(ch *chain) {
	if ch.elem != nil {
		c.lru.MoveToFront(ch.elem)
	}
}

// pin keeps chain key while an engine caches the block it names (a stored KV event).
func (c *promptCanon) pin(key string) {
	c.chainID(key)
	ch := c.chains[key]
	ch.pins++
	if ch.elem != nil {
		c.lru.Remove(ch.elem)
		ch.elem = nil
	}
}

// unpin releases one pin of chain key (a removed KV event, or a cleared engine).
func (c *promptCanon) unpin(key string) {
	ch, ok := c.chains[key]
	if !ok || ch.pins == 0 {
		return
	}
	ch.pins--
	if ch.pins == 0 {
		ch.elem = c.lru.PushFront(key)
		c.trim()
	}
}

// trim forgets the least recently used unpinned chains beyond capacity.
func (c *promptCanon) trim() {
	for c.lru.Len() > c.capacity {
		oldest := c.lru.Back()
		c.lru.Remove(oldest)
		key := oldest.Value.(string)
		c.chains[key].dead = true
		delete(c.chains, key)
	}
}

// token is the canonical value at offset i of the block with canonical id, drawn uniformly from
// the same range as BLIS's placeholder tokens.
func (c *promptCanon) token(id uint64, i int) uint32 {
	x := c.seed ^ (id*0x9e3779b97f4a7c15 + uint64(i)*0xbf58476d1ce4e5b9)
	x ^= x >> 30
	x *= 0xbf58476d1ce4e5b9
	x ^= x >> 27
	x *= 0x94d049bb133111eb
	x ^= x >> 31
	return uint32(x % sim.MaxTokenID)
}
