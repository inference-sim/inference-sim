// Original to blis-vllm.

package lowering

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// pagingRules is the optional question to the rules: the page this release's attention backends
// give an owned cache of an architecture on a chip of a capability family.
type pagingRules interface {
	Paging(architecture string, family int, cache string) (blockSize, pageAlignment int, ok bool)
}

// cachePaging states the page of each owned cache the model's graphs name that the engine's backends
// fix the page of (SUB-15). The graphs are the target's and the drafter checkpoint's, each as the
// chip's capability family states it; the backends' rule is asked by the graph's architecture.
func cachePaging(rules enginefacts.EngineRules, family int, graphs ...*model.Graph) ([]plan.CachePaging, error) {
	pr, ok := rules.(pagingRules)
	if !ok {
		return nil, nil
	}
	var out []plan.CachePaging
	seen := map[string]plan.CachePaging{}
	for _, g := range graphs {
		if g == nil {
			continue
		}
		var err error
		g.EachNode(func(_ string, n model.Node) {
			for _, c := range n.Caches {
				if !c.Owned {
					continue
				}
				b, a, ok := pr.Paging(g.Global.Architecture, family, c.Name)
				if !ok {
					continue
				}
				p := plan.CachePaging{Cache: c.Name, BlockSize: b, PageAlignment: a}
				if old, dup := seen[c.Name]; dup {
					if old != p {
						err = fmt.Errorf("the cache %q is paged %+v by one graph of the pool and %+v by another", c.Name, old, p)
					}
					continue
				}
				seen[c.Name] = p
				out = append(out, p)
			}
		})
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}
