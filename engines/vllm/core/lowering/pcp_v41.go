// Original to blis-vllm.
// Cache-input exchanges follow vllm/models/deepseek_v41/attention.py:995-1023,
// :1185-1186 and compressor.py:168-200, :397-401@3b3ffc97.
// Tail keys are metadata, shared by backend/spec/head-count groups
// (vllm/v1/worker/gpu/attn_utils.py:238-269@3b3ffc97), not per-layer FP32 rows.
package lowering

import (
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

func v41PrefillExchanges(g *model.Graph, eng vllmsettings.Settings) []plan.PrefillExchange {
	var out []plan.PrefillExchange
	for _, kind := range g.LayerKinds {
		e := plan.PrefillExchange{LayerKind: kind.ID, SegmentLimit: 2 * eng.MaxNumSeqs}
		for _, n := range kind.Nodes {
			switch n.Role {
			case "q_rope_kv_insert":
				e.TokenBytes = append(e.TokenBytes, 512*2)
			case "compressor_fused_wkv_wgate":
				e.TokenBytes = append(e.TokenBytes, 512*2)
				for _, a := range kind.Nodes {
					for _, cache := range a.Caches {
						if cache.Owned && cache.Kind == model.CacheState {
							e.TailBytes = append(e.TailBytes, n.N*4)
						}
					}
				}
			}
		}
		out = append(out, e)
	}
	return out
}

// Metadata builders are shared by layers with the same backend/cache spec.
// SWA gathers positions; ratio-2 main attention and indexer each gather their
// own int64 slot mapping (sparse_mla.py:87-94, :224-241 and
// v1/attention/backends/mla/indexer.py:1565-1569@3b3ffc97).
func v41PrefillMetadata(g *model.Graph) []int {
	bytes := []int{8}
	for _, kind := range g.LayerKinds {
		for _, n := range kind.Nodes {
			for _, c := range n.Caches {
				if c.Owned && c.Kind == model.CacheKV && c.TokensPerEntry > 1 {
					return append(bytes, 8, 8)
				}
			}
		}
	}
	return bytes
}

// The specialized price covers the non-speculative synchronous prefill path.
// Other accepted layouts retain their existing plan until their execution is audited.
func v41PCPPriceSupported(p deployment.Parallelism, e vllmsettings.Settings, backend string) bool {
	return p.PCP > 1 && p.PP <= 1 && p.DP <= 1 && p.DCP <= 1 && p.EnableExpertParallel &&
		!e.Speculating() && e.EnforceEager && e.AsyncScheduling != nil && !*e.AsyncScheduling &&
		e.EnablePrefixCaching != nil && !*e.EnablePrefixCaching &&
		(backend == "allgather_reducescatter" || backend == "deepep_high_throughput")
}
