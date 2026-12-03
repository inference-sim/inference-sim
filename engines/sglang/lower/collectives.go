// Original to blis-sglang.

package lower

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	"github.com/inference-sim/inference-sim/engines/sglang/config"
)

// emits reports whether SGLang runs a collective whose graph node states condition c, on a pool
// of tp_size tensor-parallel and dp_size data-parallel ranks. The graph names the question and the
// engine answers it (SUB-15); the cost model prices only the collectives the plan says run
// (plan.CollectivePlan.Runs).
//
// This lowering refuses expert parallelism (Args), so no expert group is wider than one rank, and
// it models neither the model's own sequence parallelism nor a sequence-parallel MoE input, so
// neither holds. The MoE then dispatches across the data-parallel ranks whenever there are
// several, as the cost model has always priced it, and a tensor-parallel MoE with one rank
// dispatches nothing.
func emits(tp, dp int, c emitCondition) (bool, error) {
	switch c {
	case "":
		return true, nil
	case emitTensorParallel, emitTensorParallelUnlessSequenceParallelMoE,
		emitTensorParallelUnlessSequenceParallel, emitTensorParallelWithoutExpertParallel:
		return tp > 1, nil
	case emitExpertParallel:
		return dp > 1, nil
	case emitSequenceParallel, emitExpertParallelWithoutDispatch:
		return false, nil
	}
	return false, fmt.Errorf("the graph states the condition %q, which this engine's lowering "+
		"has no answer for; dropping the node or keeping it would invent a cost", c)
}

// collectiveRuns states, for every collective node of the model (its layer kinds, head,
// embedding and the speculator's embedding and head), whether SGLang runs it. The condition of each
// is the engine's own rule (sharding.emitCondition).
func collectiveRuns(a *config.ServerArgs, g *model.Graph) ([]plan.CollectiveRun, error) {
	// The data-parallel ranks, one scheduler each: dp_size replicas times attn_dp_size attention groups
	// (num_dp_ranks_of, runtime_context.py).
	tp, dp := max(a.TpSize, 1), max(ParallelOf(a).NumDPRanks, 1)
	s := shardingOf(g)
	var runs []plan.CollectiveRun
	section := func(name, class string, nodes []model.Node) error {
		layerMoE := layerRunsRoutedExperts(nodes)
		for _, n := range nodes {
			if !n.Op.Collective() {
				continue
			}
			c, err := s.emitCondition(class, layerMoE, n)
			if err != nil {
				return fmt.Errorf("%s %s %q: %w", name, n.Op, n.Role, err)
			}
			r, err := emits(tp, dp, c)
			if err != nil {
				return fmt.Errorf("%s %s %q: %w", name, n.Op, n.Role, err)
			}
			r = attentionDPRuns(a, class, n, r)
			runs = append(runs, plan.CollectiveRun{Section: name, Op: string(n.Op), Role: n.Role, Runs: r})
		}
		return nil
	}
	for _, lk := range g.LayerKinds {
		if err := section(plan.LayerSection(lk.ID), "layer", lk.Nodes); err != nil {
			return nil, err
		}
	}
	parts := []struct {
		name, class string
		nodes       []model.Node
	}{{plan.SectionHead, "head", g.Head}, {plan.SectionEmbedding, "embedding", g.Embedding}}
	if sp := g.Speculator; sp != nil {
		parts = append(parts, struct {
			name, class string
			nodes       []model.Node
		}{plan.SectionDraftEmbedding, "speculator.embedding", sp.Embedding}, struct {
			name, class string
			nodes       []model.Node
		}{plan.SectionDraftHead, "speculator.head", sp.Head}, struct {
			name, class string
			nodes       []model.Node
		}{plan.SectionDraftSeqHead, "speculator.sequential_head", sp.SequentialHead})
	}
	for _, p := range parts {
		if err := section(p.name, p.class, p.nodes); err != nil {
			return nil, err
		}
	}
	return runs, nil
}

// attentionDPRuns corrects whether a collective runs when attention is data parallel (attn_dp_size > 1), where
// the tensor-parallel word of the graph no longer says. DeepSeek-V4's rules for it, on the layout this
// lowering reaches (no all-to-all backend, so the standard dispatcher: every rank of the tensor-parallel group
// holds the gathered tokens of every attention-DP rank):
//   - the attention output's all-reduce runs over the attention tensor-parallel group, so only when it spans
//     more than one rank (_project_wo_b, deepseek_v4.py:3191-3214);
//   - the embedding is not tensor-parallel (VocabParallelEmbedding enable_tp = not is_dp_attention_enabled(),
//     :3938-3944; the NextN embedding too, deepseek_v4_nextn.py:69-74), so its all-reduce does not run;
//   - the MoE input is gathered over the attention-DP ranks and its output returned by reduce-scatterv when
//     tp == attn_dp == ep (should_use_dp_reduce_scatterv, layers/moe/utils.py:821-845), replacing the all-reduce
//     and dp_scatter; any other width keeps that all-reduce (the gather and the return are the dispatch the
//     expert-parallel node prices);
//   - the logits processor gathers the final hidden states across the DP ranks before the head
//     (dp_gather_replicate, logits_processor.py:1526) unless the head runs over attention TP alone
//     (enable_dp_lm_head, :530).
//
// Collectives of no other kind change.
func attentionDPRuns(a *config.ServerArgs, class string, n model.Node, runs bool) bool {
	p := ParallelOf(a)
	if !p.AttnDPEnabled {
		return runs
	}
	switch {
	case class == "layer" && n.Op == model.OpAllReduce && n.Role == "attn_out":
		return p.AttnTPSize > 1
	case class == "layer" && n.Op == model.OpAllReduce && n.Role == "mlp_out":
		return p.TPSize > 1 && !dpReduceScatterv(a)
	case n.Op == model.OpAllReduce && (n.Role == "embed_out" || n.Role == "mtp_embed_out"):
		return false
	case class == "head" && n.Op == model.OpAllGather && n.Role == "head_in":
		return !a.EnableDpLmHead
	}
	return runs
}

// dpReduceScatterv is should_use_dp_reduce_scatterv (layers/moe/utils.py:821-845@c4af57ff) for the standard
// dispatcher: DP attention with expert parallelism over exactly the attention-DP ranks.
func dpReduceScatterv(a *config.ServerArgs) bool {
	p := ParallelOf(a)
	return a2aBackend(a) == "none" && p.AttnDPEnabled && p.AttnDPSize > 1 &&
		p.TPSize == p.AttnDPSize && a.EpSize == p.AttnDPSize
}

// moeGroup states the group an MoE layer's dispatch and combine span, and whether they run. With
// expert parallelism on (which this lowering allows only without data parallelism) the experts
// are whole on each rank of the tensor-parallel group, whose tokens every rank already holds, so
// nothing is dispatched. With it off, the MoE shares its experts across the data-parallel ranks
// when there are several, and dispatches across tp x dp ranks; with one it dispatches nothing.
// This lowering models no sequence-parallel MoE input, and states no dispatch kernel, so the
// dispatch is never the routed point-to-point form.
func moeGroup(a *config.ServerArgs) (width int, dispatches bool) {
	tp, dp := max(a.TpSize, 1), max(a.DpSize, 1)
	switch {
	case a.EpSize > 1 && ParallelOf(a).AttnDPEnabled:
		// Expert parallelism beside attention data parallelism: the ranks of the group hold different
		// tokens, which the standard dispatcher gathers before the experts and reduce-scatters after.
		return a.EpSize, true
	case a.EpSize > 1:
		return tp, false
	case dp > 1:
		return tp * dp, true
	}
	return 1, false
}

// swaEvictionInterval is SGLANG_SWA_EVICTION_INTERVAL's default (environ.py:820@c4af57ff), the decode steps
// between two retirements of the window rows that fell out of a request's window.
const swaEvictionInterval = 128

// windowHolds states the pages a request holds in each window ring of the model.
//
// A DeepSeek-V4 model's sliding-window cache is the SWA pool of DeepSeekV4TokenToKVPool, sized in cap mode
// whenever max_running_requests and a chunk size are set and no --swa-full-tokens-ratio is stated
// (DSV4PoolConfigurator._resolve_swa_cap_tokens, model_executor/pool_configurator.py:1500-1523@c4af57ff):
// SGLang reserves for each running request the worst case the scheduler holds live
// (compute_swa_request_cap, :1068-1102): the window, the rows retired once per eviction interval of
// draft-token steps, and the page that aligns the eviction point, plus what one decode allocation reaches
// (one page, or get_decode_reach(page) under speculation). That many tokens, in pages, is what a decoding
// request holds; it is also the most the engine admits one to, since the pool is sized to exactly that.
// Every other model SGLang serves here has no window ring (the cost model refuses a graph that states one
// and prices an inferred ring at nothing), so it states none.
func windowHolds(a *config.ServerArgs, g *model.Graph) []plan.WindowHold {
	var out []plan.WindowHold
	page := 1
	if a.PageSize != nil {
		page = max(*a.PageSize, 1)
	}
	for _, r := range model.WindowRings(g) {
		h := plan.WindowHold{Window: r.Window, Block: r.Block}
		if isDeepseekV4(g) {
			draft := 1
			decodeAlloc := page
			if a.SpeculativeNumDraftTokens != nil && a.SpeculativeAlgorithm != nil {
				draft = max(*a.SpeculativeNumDraftTokens, 1)
				steps := 0
				if a.SpeculativeNumSteps != nil {
					steps = *a.SpeculativeNumSteps
				}
				decodeAlloc = 2*max(steps, draft) + page - 1
			}
			perRequest := r.Window + swaEvictionInterval*draft + page + decodeAlloc
			pages := (perRequest + page - 1) / page
			h.Steady, h.Admission, h.AdmissionRetained = pages, pages, pages
		}
		out = append(out, h)
	}
	return out
}

func isDeepseekV4(g *model.Graph) bool {
	return g.Global.Architecture == "DeepseekV4ForCausalLM" || g.Global.Architecture == "DeepseekV41ForCausalLM"
}

// nodeLayouts states how the engine divides each node of the model across the tensor-parallel
// ranks (sharding.tpLayout), for the nodes it states a layout for.
func nodeLayouts(g *model.Graph) []plan.NodeLayout {
	s := shardingOf(g)
	var out []plan.NodeLayout
	section := func(name string, nodes []model.Node) {
		for i, n := range nodes {
			if n.Op.Collective() {
				continue
			}
			if l := s.tpLayout(n); l != "" {
				out = append(out, plan.NodeLayout{Section: name, Position: i, Op: string(n.Op), TP: l})
			}
		}
	}
	for _, lk := range g.LayerKinds {
		section(plan.LayerSection(lk.ID), lk.Nodes)
	}
	section(plan.SectionHead, g.Head)
	section(plan.SectionEmbedding, g.Embedding)
	if sp := g.Speculator; sp != nil {
		section(plan.SectionDraftEmbedding, sp.Embedding)
		section(plan.SectionDraftHead, sp.Head)
		section(plan.SectionDraftSeqHead, sp.SequentialHead)
	}
	return out
}
