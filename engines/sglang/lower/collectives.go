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
	tp, dp := max(a.TpSize, 1), max(a.DpSize, 1)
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
