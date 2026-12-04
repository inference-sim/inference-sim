// Original to blis-vllm.

package lowering

import (
	"sort"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// windowHolds states how many pages one request holds in each window ring of the model, by the
// rules of this release's KV manager (WindowPagesPerRequest): the pages of a decoding request,
// and the pages reserved at admission, which count the most tokens in flight at once (the
// concurrent batches times max_num_batched_tokens, vllm/config/vllm.py:592-613). The cost model
// prices these pages and applies no rule of its own to them (SUB-6, X3).
func windowHolds(in Input, p *plan.PoolPlan, pp int, paging []plan.CachePaging, graphs ...*model.Graph) []plan.WindowHold {
	rings := windowRings(paging, graphs...)
	if len(rings) == 0 {
		return nil
	}
	maxLen := int(p.MaxContext)
	engineBlock := int(p.PageTokens)
	batches := max(pp, 1)
	if p.InFlight > 1 {
		batches++
	}
	maxInFlight := batches * int(p.Batch.Tokens)
	spec, retained := max(p.Drafts.Chain, 0), int(p.Drafts.RetainedTokens)
	out := make([]plan.WindowHold, 0, len(rings))
	for _, r := range rings {
		c := model.Cache{Kind: model.CacheWindow, Window: r.Window, BlockSize: r.Block}
		pages := func(inFlight, extra int) int {
			return in.Rules.WindowPagesPerRequest(c, engineBlock, inFlight, extra, maxLen)
		}
		out = append(out, plan.WindowHold{Window: r.Window, Block: r.Block,
			Steady:    pages(1+spec, 0),
			Admission: pages(maxInFlight, 0), AdmissionRetained: pages(maxInFlight, retained)})
	}
	return out
}

// windowRings are the rings the graphs name (model.WindowRings), and each window cache's ring at the
// page the engine gives it: a ring is held in pages, and a cache the backends page differently holds
// the same window in another number of them.
func windowRings(paging []plan.CachePaging, graphs ...*model.Graph) []model.WindowRing {
	rings := model.WindowRings(graphs...)
	have := map[model.WindowRing]bool{}
	for _, r := range rings {
		have[r] = true
	}
	block := map[string]int{}
	for _, c := range paging {
		block[c.Cache] = c.BlockSize
	}
	for _, g := range graphs {
		if g == nil {
			continue
		}
		g.EachNode(func(_ string, n model.Node) {
			for _, c := range n.Caches {
				if c.Kind != model.CacheWindow || c.Window <= 0 || block[c.Name] <= 0 {
					continue
				}
				r := model.WindowRing{Window: c.Window, Block: block[c.Name]}
				if !have[r] {
					have[r] = true
					rings = append(rings, r)
				}
			}
		})
	}
	sort.Slice(rings, func(i, j int) bool {
		if rings[i].Window != rings[j].Window {
			return rings[i].Window < rings[j].Window
		}
		return rings[i].Block < rings[j].Block
	})
	return rings
}
