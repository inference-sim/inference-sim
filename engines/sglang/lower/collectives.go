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
// is the engine's own rule (sharding.emitCondition). A separate drafter checkpoint (draft, nil for none)
// joins as the cost model grafts it: its layer kinds under plan.DraftKindPrefix and its speculator as the
// pool's, each node under the rules of the drafter's own architecture.
func collectiveRuns(a *config.ServerArgs, g, draft *model.Graph) ([]plan.CollectiveRun, error) {
	// The attention group's tensor width and the number of groups: with attention data parallelism
	// tp_size spans every group (ParallelOf).
	p := ParallelOf(a)
	tp, dp := max(p.AttnTPSize, 1), max(a.DpSize, p.AttnDPSize, 1)
	var runs []plan.CollectiveRun
	err := eachSection(g, draft, func(s sharding, name, class string, nodes []model.Node) error {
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
	})
	if err != nil {
		return nil, err
	}
	return runs, nil
}

// eachSection calls fn for each section of the model as the plan names it, with the sharding rules that hold
// for it and its class in those rules: the target's layer kinds, head and embedding, then the speculator's
// embedding and heads. With a separate drafter (draft non-nil) the drafter's layer kinds follow the target's,
// named under plan.DraftKindPrefix, and its speculator is the pool's, all under the drafter's own rules.
func eachSection(g, draft *model.Graph, fn func(s sharding, name, class string, nodes []model.Node) error) error {
	s := shardingOf(g)
	for _, lk := range g.LayerKinds {
		if err := fn(s, plan.LayerSection(lk.ID), "layer", lk.Nodes); err != nil {
			return err
		}
	}
	if err := fn(s, plan.SectionHead, "head", g.Head); err != nil {
		return err
	}
	if err := fn(s, plan.SectionEmbedding, "embedding", g.Embedding); err != nil {
		return err
	}
	sp := g.Speculator
	if draft != nil {
		s, sp = shardingOf(draft), draft.Speculator
		for _, lk := range draft.LayerKinds {
			if err := fn(s, plan.LayerSection(plan.DraftKindPrefix+lk.ID), "layer", lk.Nodes); err != nil {
				return err
			}
		}
	}
	if sp == nil {
		return nil
	}
	for _, part := range []struct {
		name, class string
		nodes       []model.Node
	}{{plan.SectionDraftEmbedding, "speculator.embedding", sp.Embedding}, {plan.SectionDraftHead, "speculator.head", sp.Head},
		{plan.SectionDraftSeqHead, "speculator.sequential_head", sp.SequentialHead}} {
		if err := fn(s, part.name, part.class, part.nodes); err != nil {
			return err
		}
	}
	return nil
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
// held beside the token pool (the allocator itself is not ported).
func windowHolds(g *model.Graph, page, draft int) []plan.WindowHold {
	var out []plan.WindowHold
	for _, r := range model.WindowRings(g) {
		pages := blissglang.SWAPagesPerRequest(r.Window, page, draft)
		out = append(out, plan.WindowHold{Window: r.Window, Block: r.Block, Steady: pages, Admission: pages, AdmissionRetained: pages})
	}
	return out
}

// nodeLayouts states how the engine divides each node of the model across the tensor-parallel
// ranks (sharding.tpLayout), for the nodes it states a layout for.
func nodeLayouts(g, draft *model.Graph, worldHead bool) []plan.NodeLayout {
	var out []plan.NodeLayout
	_ = eachSection(g, draft, func(s sharding, name, _ string, nodes []model.Node) error {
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
		return nil
	})
	return out
}
