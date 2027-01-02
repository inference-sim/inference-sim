package llmd

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"sort"

	embed "github.com/llm-d/llm-d-router/blisembed"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/cluster"
)

// KV events: the simulated engines publish their prefix caches' changes as vLLM does, and the
// router indexes them (embed.Router.IngestKVEvents), exactly as it would vLLM's events over ZMQ.
//
//   - An engine records a stored block when a block hash enters its prefix cache and a removed
//     block when one leaves (engines/vllm/core/kv), so the router's index holds the engine's own set of cached
//     blocks, full prefill and decode blocks alike.
//   - It publishes them at the end of each step, as vLLM does; the router receives them
//     Options.KVEventDelayUs later, in order, per engine.
//   - Each event carries the block's tokens as the router saw them (promptCanon), so the router's
//     keys, recomputed from those tokens, are its keys for the same prompts.

// subscribeKVEvents makes inst publish its KV events to the router, when its configuration
// consumes them.
func (g *Gateway) subscribeKVEvents(inst *cluster.InstanceSimulator) {
	if !g.router.WantsKVEvents() {
		return
	}
	pageSize := g.enginePageSize(inst)
	g.kvHeld[inst.ID()] = map[string]int{}
	g.kvChains[inst.ID()] = map[string]*engineChain{}
	inst.SetKVEventSink(func(at int64, events []sim.KVEvent) {
		held := g.kvHeld[inst.ID()]
		if held == nil {
			return // the router has cleared the pod: nothing it publishes is delivered
		}
		events = chainEvents(g.kvChains[inst.ID()], events)
		// Pin each chain the engine stores, at publication: its canonical tokens must not change
		// while the router may still index the block (promptCanon). A removal unpins only when
		// the router receives it (deliverKVEvents).
		for _, e := range events {
			if !e.Removed && !e.Cleared {
				if err := g.canon.pinBlock(e, pageSize); err != nil {
					g.host.Abort(fmt.Errorf("llm-d router: KV events of %s: %w", inst.ID(), err))
					return
				}
				held[e.Hash]++
			}
		}
		// The router receives an engine's batches in the order the engine published them, as over
		// vLLM's ordered event stream: a batch is delivered no earlier than the one before it (a
		// step can be timed to end before the previous one's end when it starts on an engine that
		// looked idle), so a block's store never reaches the router ahead of its parent's.
		g.host.Schedule(g.kvDeliveryTime(inst.ID(), at), PriorityKVEvents, true, func() { g.deliverKVEvents(inst, at, pageSize, events) })
	})
}

// engineChain is the prefix chain an engine-keyed block hash names, and how many of the engine's
// stores hold it. stores counts every holder (GPU and offload-tier), for the mapping's lifetime.
// pinned counts, per tier (the router indexes a tier's blocks apart, "" the GPU cache), the stores
// published to the router on that tier — fewer than stores when a location-only tier store rode a
// hash whose chain was not yet known. A removal publishes on its own tier only while that tier has a
// published store to undo, so the router's per-tier index and the canonicalizer's pins both balance
// even though a removal does not name the individual store it undoes.
type engineChain struct {
	chain  string
	stores int
	pinned map[string]int
}

// pin and unpin track, per tier, the published stores of an engineChain. unpin reports whether a
// removal on that tier has a published store to undo.
func (c *engineChain) pin(tier string) {
	if c.pinned == nil {
		c.pinned = map[string]int{}
	}
	c.pinned[tier]++
}

func (c *engineChain) unpin(tier string) bool {
	if c.pinned[tier] == 0 {
		return false
	}
	c.pinned[tier]--
	return true
}

// chainEvents rewrites events an engine keys in its own form into BLIS's prefix chains. An engine
// whose prefix cache keys blocks as BLIS does (the compatibility engines: SHA-256 chain hashes in
// hex) is passed through. The vLLM engine keys a block by its own 64-bit hash, published in decimal;
// its stored block's chain is BLIS's hash of its parent's chain and its tokens. It names one
// engine page even when promptCanon splits the page into smaller keys. Removals resolve
// through the chains of the stores they undo; the mapping is dropped once no store holds it.
func chainEvents(chains map[string]*engineChain, events []sim.KVEvent) []sim.KVEvent {
	if len(events) == 0 || isChainHash(events[0].Hash) {
		return events
	}
	out := make([]sim.KVEvent, 0, len(events))
	for _, e := range events {
		if e.Cleared {
			if e.Tier == "" {
				clear(chains)
			}
			out = append(out, sim.KVEvent{Cleared: true, Tier: e.Tier})
			continue
		}
		parent := ""
		if c := chains[e.Parent]; c != nil {
			parent = c.chain
		} else if e.Parent != "" && !e.Removed {
			panic(fmt.Sprintf("llmd: the engine stored block %s under parent %s, which it has not published", e.Hash, e.Parent))
		}
		c := chains[e.Hash]
		if e.Removed {
			if c == nil {
				// A tier removal whose hash was never mapped (its store rode no GPU block, so it was
				// never held) has nothing to undo. A GPU removal (Tier "") of an unpublished block is a bug.
				if e.Tier != "" {
					continue
				}
				panic(fmt.Sprintf("llmd: the engine removed block %s, which it has not published", e.Hash))
			}
			c.stores--
			// Undo a published store on this removal's own tier; a tier with no published store of the
			// chain (an unmapped placeholder, or the GPU side of a block only ever offloaded) has
			// nothing to unindex and must not consume another tier's pin.
			pub := c.unpin(e.Tier)
			if c.stores == 0 {
				delete(chains, e.Hash)
			}
			if pub {
				out = append(out, sim.KVEvent{Removed: true, Hash: c.chain, Tier: e.Tier, GroupIdx: e.GroupIdx})
			}
			continue
		}
		if e.Tier != "" {
			// An offload tier's store (CPU, storage) is location-only: it carries no tokens, so it
			// cannot name a chain. Its block's chain is the one the GPU store already named; the tier
			// store rides that mapping and is published only once the chain is known. For a hash with
			// no chain yet — the GPU block was evicted, or the block returned from a tier that
			// published no store (a silent fs/obj, or p2p) — it holds the mapping so its own removal
			// stays balanced, but publishes nothing and never invents a chain from no tokens: that
			// chain is hashBlock(identityRoot, nil), one bogus value shared by every such block, which
			// a later GPU store would otherwise reuse. The pinned router drops it the same way
			// (handleDeviceTierUpdate skips a store whose key resolves to nothing).
			if c == nil {
				chains[e.Hash] = &engineChain{stores: 1}
				continue
			}
			c.stores++
			if c.chain == "" {
				continue
			}
			c.pin(e.Tier)
			kept := e
			kept.Hash = c.chain
			out = append(out, kept)
			continue
		}
		// A GPU store names its chain from its tokens, under the extra keys the engine folded into its
		// first block (the adapter, a cache salt); later blocks inherit them through their parent. It
		// sets the chain, overwriting any placeholder a location-only store left for the hash.
		root := parent
		if e.Parent == "" {
			root = identityRoot(e.LoRAName, e.ExtraKeys)
		}
		chain := hashBlock(root, e.Tokens)
		if c == nil {
			c = &engineChain{}
			chains[e.Hash] = c
		}
		c.chain = chain
		c.stores++
		c.pin("") // the GPU cache tier
		kept := e
		kept.Hash, kept.Parent = chain, parent
		out = append(out, kept)
	}
	return out
}

// isChainHash reports whether h is a BLIS prefix-chain hash: a SHA-256 digest in hex.
func isChainHash(h string) bool {
	if len(h) != 2*sha256.Size {
		return false
	}
	_, err := hex.DecodeString(h)
	return err == nil
}

// kvDeliveryTime is when the router receives what instance id publishes at time at: after the
// delivery delay, and no earlier than anything it published before (subscribeKVEvents).
func (g *Gateway) kvDeliveryTime(id cluster.InstanceID, at int64) int64 {
	t := max(at+g.opts.KVEventDelayUs, g.kvLastDelivery[id])
	g.kvLastDelivery[id] = t
	return t
}

// deliverKVEvents hands one engine step's events to the router.
func (g *Gateway) deliverKVEvents(inst *cluster.InstanceSimulator, at int64, pageSize int, events []sim.KVEvent) {
	ep, ok := g.endpoints[inst.ID()]
	if !ok || ep.kvCleared {
		return
	}
	if g.observe != nil {
		g.observe("kvdeliver", fmt.Sprintf("%s %d", inst.ID(), at))
		for _, e := range events {
			g.observe("kvevent", fmt.Sprintf("%s %q %s %v", inst.ID(), e.Tier, e.Hash, e.Removed))
		}
	}
	batch := g.kvEventBatch(at, pageSize, events)
	held := g.kvHeld[inst.ID()]
	for _, e := range events {
		if e.Removed && held[e.Hash] > 0 {
			// A chain no store holds any more leaves the instance's holdings, so they stay the
			// engine's cached set rather than every chain it ever published.
			if held[e.Hash]--; held[e.Hash] == 0 {
				delete(held, e.Hash)
			}
			g.canon.unpinBlock(e.Hash)
		}
	}
	if err := g.router.IngestKVEvents(g.ctx, ep.ep.Address(), g.servedModel(inst), batch); err != nil {
		g.host.Abort(fmt.Errorf("llm-d router: KV events of %s: %w", inst.ID(), err))
		return
	}
	g.rt.co.settle()
}

// clearKVEvents tells the router that inst's prefix cache is gone (its pod was removed), and
// releases every chain the instance still pins: removals delivered after the clear are dropped.
func (g *Gateway) clearKVEvents(ep *endpoint) {
	ep.kvCleared = true
	held := g.kvHeld[ep.inst.ID()]
	keys := make([]string, 0, len(held))
	for h := range held {
		keys = append(keys, h)
	}
	sort.Strings(keys)
	for _, h := range keys {
		for ; held[h] > 0; held[h]-- {
			g.canon.unpinBlock(h)
		}
	}
	delete(g.kvHeld, ep.inst.ID())
	delete(g.kvChains, ep.inst.ID())
	if g.observe != nil {
		g.observe("kvclear", string(ep.inst.ID()))
	}
	if err := g.router.ClearKVEvents(g.ctx, ep.ep.Address()); err != nil {
		g.host.Abort(fmt.Errorf("llm-d router: clearing the KV events of %s: %w", ep.inst.ID(), err))
		return
	}
	g.rt.co.settle()
}

// kvEventBatch converts one step's events into vLLM's event batch, in order: a run of GPU stores
// that chain (each block's parent is the previous one) becomes one BlockStored with the blocks'
// canonical tokens; a run of CPU stores one location-only BlockStored (Tier "cpu", no tokens, as
// vLLM's offloading events); a run of removals on one tier one BlockRemoved.
func (g *Gateway) kvEventBatch(at int64, pageSize int, events []sim.KVEvent) embed.KVBatch {
	batch := embed.KVBatch{Timestamp: toTime(at), Engine: embed.EngineVLLM}
	var stored *embed.BlockStored
	var removed *embed.BlockRemoved
	last, runTier := "", ""
	var runID sim.KVEvent // the first block of the stored run being built
	flush := func() {
		if stored != nil {
			batch.Events = append(batch.Events, *stored)
			stored = nil
		}
		if removed != nil {
			batch.Events = append(batch.Events, *removed)
			removed = nil
		}
	}
	for _, e := range events {
		if e.Cleared {
			flush()
			batch.Events = append(batch.Events, embed.AllBlocksCleared{Tier: e.Tier})
			continue
		}
		if e.Removed {
			if stored != nil || (removed != nil && (runTier != e.Tier || !intPtrEq(removed.GroupIdx, e.GroupIdx))) {
				flush()
			}
			if removed == nil {
				// The router counts a grouped store apart from an ungrouped one, so a removal must name the
				// group the store did, or the block stays indexed after the engine has evicted it.
				removed = &embed.BlockRemoved{Tier: e.Tier, GroupIdx: e.GroupIdx}
				runTier = e.Tier
			}
			removed.Hashes = append(removed.Hashes, engineKey(e.Hash))
			continue
		}
		gpu := e.Tier == ""
		if removed != nil || (stored != nil && (runTier != e.Tier || (gpu && e.Parent != last) || !sameIdentity(runID, e))) {
			flush()
		}
		if stored == nil {
			stored = &embed.BlockStored{BlockSize: pageSize, Tier: e.Tier,
				LoRAID: e.LoRAID, LoRAName: e.LoRAName, CacheSalt: e.CacheSalt, GroupIdx: e.GroupIdx,
				SpecKind: embed.KVCacheSpecKind(e.SpecKind), SlidingWindow: e.SlidingWindow}
			runID = e
			runTier = e.Tier
			if gpu && e.Parent != "" {
				stored.Parent = engineKey(e.Parent)
			}
		}
		stored.Hashes = append(stored.Hashes, engineKey(e.Hash))
		if e.ExtraKeys != nil && stored.ExtraKeys == nil {
			stored.ExtraKeys = make([][]any, len(stored.Hashes)-1, len(stored.Hashes))
		}
		if stored.ExtraKeys != nil {
			stored.ExtraKeys = append(stored.ExtraKeys, e.ExtraKeys)
		}
		if gpu {
			stored.Tokens = append(stored.Tokens, g.canon.canonicalBlock(e.Hash, len(e.Tokens))...)
		}
		last = e.Hash
	}
	flush()
	return batch
}

// engineKey is the 64-bit block hash an engine would publish for a BLIS block hash (the first 8
// bytes of its SHA-256). Zero is vLLM's "no parent", so a hash that truncates to zero is moved off
// it; the router only needs engine keys to be consistent with each other.
func engineKey(h string) uint64 {
	b, err := hex.DecodeString(h)
	if err != nil || len(b) < 8 {
		panic(fmt.Sprintf("llmd: block hash %q is not a SHA-256 hex digest", h))
	}
	if k := binary.BigEndian.Uint64(b[:8]); k != 0 {
		return k
	}
	return 1
}

// sameIdentity reports whether event e continues a stored run that began with event first: one
// BlockStored names one adapter, salt, group and kind, so a block of another starts a new run.
func sameIdentity(first, e sim.KVEvent) bool {
	return first.LoRAName == e.LoRAName && first.CacheSalt == e.CacheSalt && first.SpecKind == e.SpecKind &&
		intPtrEq(first.LoRAID, e.LoRAID) && intPtrEq(first.GroupIdx, e.GroupIdx) && intPtrEq(first.SlidingWindow, e.SlidingWindow)
}

func intPtrEq(a, b *int) bool { return a == nil && b == nil || a != nil && b != nil && *a == *b }
