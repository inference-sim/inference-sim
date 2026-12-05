// Original to blis-sglang.

package lower

import (
	"fmt"

	blissglang "github.com/inference-sim/inference-sim/engines/sglang"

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
	// The attention group's tensor width and the number of groups: with attention data parallelism
	// tp_size spans every group (ParallelOf).
	p := ParallelOf(a)
	tp, dp := max(p.AttnTPSize, 1), max(a.DpSize, p.AttnDPSize, 1)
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
// expert parallelism on and one attention group, the experts are whole on each rank of the
// tensor-parallel group, whose tokens every rank already holds, so nothing is dispatched. With
// attention data parallelism the MoE input is gathered across every group (require_mlp_tp_gather)
// and its output scattered back, whether the experts are sharded by tensor parallelism or by
// expert parallelism, so the layer runs a gather and a scatter across all tp_size ranks. With one
// group and expert parallelism off nothing is dispatched. This lowering states no routed
// point-to-point dispatch.
func moeGroup(a *config.ServerArgs) (width int, dispatches bool) {
	p := ParallelOf(a)
	switch {
	case p.AttnDPSize > 1:
		return max(a.TpSize, 1), true
	case a.DpSize > 1:
		return max(a.TpSize, 1) * a.DpSize, true
	case a.EpSize > 1:
		return max(a.TpSize, 1), false
	}
	return 1, false
}

// windowHolds states the pages a request holds in each window ring of the model: the DeepSeek-V4 pool's
// sliding-window slots, which the scheduler evicts periodically (blissglang.SWAPagesPerRequest). The
// pool is sized in the engine with its own SWA allocator, which this lowering prices as bounded rings
// held beside the token pool (inference-sim/inference-sim#2359 tracks the allocator itself).
func windowHolds(g *model.Graph, page, draft, writeLen int) []plan.WindowHold {
	var out []plan.WindowHold
	for _, r := range model.WindowRings(g) {
		pages := blissglang.SWAPagesPerRequest(r.Window, page, draft, writeLen)
		out = append(out, plan.WindowHold{Window: r.Window, Block: r.Block, Steady: pages, Admission: pages, AdmissionRetained: pages})
	}
	return out
}

// nodeLayouts states how the engine divides each node of the model across the tensor-parallel
// ranks (sharding.tpLayout), for the nodes it states a layout for.
func nodeLayouts(g *model.Graph, worldHead bool) []plan.NodeLayout {
	s := shardingOf(g)
	var out []plan.NodeLayout
	section := func(name string, nodes []model.Node) {
		for i, n := range nodes {
			if n.Op.Collective() {
				continue
			}
			l := s.tpLayout(n)
			if worldHead && name == plan.SectionHead && n.Op == model.OpGEMM && n.Role == "lm_head" {
				l = plan.TPColumnWorld
			}
			if l != "" {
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
