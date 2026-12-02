package model

import (
	"fmt"
	"sort"
)

// EachNode calls fn for every node the graph declares, with its path in the document:
// the embedding, every layer kind's nodes, the head, and the speculator's embedding and
// heads. A layer
// kind is visited once however many times the stack uses it.
func (g *Graph) EachNode(fn func(at string, n Node)) {
	g.eachNode(func(at string, n *Node) { fn(at, *n) })
}

func (g *Graph) eachNodePtr(fn func(n *Node)) {
	g.eachNode(func(_ string, n *Node) { fn(n) })
}

func (g *Graph) eachNode(fn func(at string, n *Node)) {
	list := func(prefix string, ns []Node) {
		for i := range ns {
			fn(fmt.Sprintf("%s[%d]", prefix, i), &ns[i])
		}
	}
	list("embedding", g.Embedding)
	for i := range g.LayerKinds {
		list(fmt.Sprintf("layer_kinds[%d].nodes", i), g.LayerKinds[i].Nodes)
	}
	list("head", g.Head)
	if g.Speculator != nil {
		list("speculator.embedding", g.Speculator.Embedding)
		list("speculator.head", g.Speculator.Head)
		list("speculator.sequential_head", g.Speculator.SequentialHead)
	}
}

// WindowRing is one window a request can hold a ring of in some graph: a stated window cache's
// window and its own page size in tokens (zero for the engine's), or the window of a sliding-window
// attention node whose cache is inferred (block zero).
type WindowRing struct{ Window, Block int }

// WindowRings lists the rings the graphs state, once each, ordered by window and then block. An
// engine states how many pages a request holds in each of them; the graph states which rings
// exist and no more.
func WindowRings(graphs ...*Graph) []WindowRing {
	seen := map[WindowRing]bool{}
	var out []WindowRing
	add := func(r WindowRing) {
		if r.Window > 0 && !seen[r] {
			seen[r] = true
			out = append(out, r)
		}
	}
	for _, g := range graphs {
		if g == nil {
			continue
		}
		g.EachNode(func(_ string, n Node) {
			if n.Op != OpAttention {
				return
			}
			add(WindowRing{Window: n.Window})
			for _, c := range n.Caches {
				if c.Kind == CacheWindow {
					add(WindowRing{Window: c.Window, Block: c.BlockSize})
				}
			}
		})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Window != out[j].Window {
			return out[i].Window < out[j].Window
		}
		return out[i].Block < out[j].Block
	})
	return out
}
