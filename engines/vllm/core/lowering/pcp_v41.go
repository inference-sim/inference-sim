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

// v41PCPExpertsGathered reports whether the routed expert pool receives the prefill rows of
// every context rank. That follows the PARALLEL LAYOUT ALONE: the MoE dispatch gathers over
// the PCP group whenever the experts are sharded over pcp x tp
// (vllm/distributed/device_communicators/all2all.py:66-76,
// vllm/model_executor/layers/fused_moe/config.py:1182-1190@3b3ffc97).
//
// It takes no engine settings, and that is the point rather than an omission. enforce_eager,
// async_scheduling and enable_prefix_caching are read by no vLLM code on this path, and the
// kernel already models what they do change: a captured step's launch count is discounted by
// graph mode (Kernel.modeHost), and async scheduling is the host overlap the lowering resolves
// separately. Nor does the drafter gate it: a prompt-prefill step under fixed-length DSpark
// gathers exactly what a non-speculative one gathers. Gating on any of them left a deployment
// that states none of them -- the default -- on the generic plan, whose routed experts see the
// local rows only, under-priced by the PCP width, so identical layouts priced up to 1.9x apart
// for a reason the engine does not have.
//
// Whether the compressor's own exchanges can be priced exactly is a separate question, decided
// at the call site: see lower.
func v41PCPExpertsGathered(p deployment.Parallelism, backend string) bool {
	return p.PCP > 1 && p.PP <= 1 && p.DP <= 1 && p.DCP <= 1 && p.EnableExpertParallel &&
		(backend == "allgather_reducescatter" || backend == "deepep_high_throughput")
}
