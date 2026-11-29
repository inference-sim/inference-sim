// Original to blis-vllm.

package lowering

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// emits reports whether the engine runs a collective whose graph node states condition c under
// this layout. The graph names the question and the engine answers it: which collectives vLLM's
// layers launch is the engine's lowering of the model (SUB-15), and the cost model prices only
// the ones the plan says run (plan.CollectivePlan.Runs). The answers were carried over from
// blis-substrate's layout resolution, which evaluated these words in the cost model.
func (l layout) emits(c model.EmitCondition) (bool, error) {
	switch c {
	case model.EmitAlways:
		return true, nil
	case model.EmitTensorParallel:
		return l.TP > 1, nil
	case model.EmitExpertParallel:
		// The MoE dispatch and combine: the engine runs them only where moeDispatches says.
		return l.moeDispatches(), nil
	case model.EmitTensorParallelUnlessSequenceParallelMoE:
		return l.TP > 1 && !l.SequenceParallelMoE, nil
	case model.EmitSequenceParallel:
		return l.ModelSequenceParallel, nil
	case model.EmitTensorParallelUnlessSequenceParallel:
		return l.TP > 1 && !l.ModelSequenceParallel, nil
	case model.EmitTensorParallelWithoutExpertParallel:
		// The experts are sharded by tensor parallelism only while expert parallelism is off;
		// under it every expert is whole on one rank (FusedMoEParallelConfig.make,
		// vllm/model_executor/layers/fused_moe/config.py: ep_size = tp_size, tp_size = 1).
		return l.TP > 1 && l.ExpertWidth <= 1, nil
	case model.EmitExpertParallelWithoutDispatch:
		// Expert parallelism over a group that holds every token: no all-to-all moves them, so
		// each rank's partial expert output is all-reduced across the tensor-parallel group.
		return l.ExpertWidth > 1 && l.TP > 1 && !l.moeDispatches(), nil
	}
	return false, fmt.Errorf("the graph states the condition %q, which this engine's lowering "+
		"has no answer for; dropping the node or keeping it would invent a cost", c)
}

// sections calls fn for each part of the model whose nodes the engine states something about: the
// target graph's layer kinds, head and embedding, the drafter checkpoint's layer kinds under
// plan.DraftKindPrefix, and the speculator's embedding and heads. Each is named as the plan names
// it (plan.LayerSection and the plan.Section words), with its class for the engine's rules and the
// graph's sharding that owns it: the target's (s), or the one the speculator and the drafter's kinds
// belong to (ds), which is the target's unless a drafter checkpoint is grafted on.
func sections(s, ds sharding, g *model.Graph, sp *model.Speculator, draftKinds []model.LayerKind,
	targetKinds []model.LayerKind, fn func(name, class string, owner sharding, nodes []model.Node) error) error {
	for _, lk := range targetKinds {
		if err := fn(plan.LayerSection(lk.ID), "layer", s, lk.Nodes); err != nil {
			return err
		}
	}
	for _, lk := range draftKinds {
		if err := fn(plan.LayerSection(plan.DraftKindPrefix+lk.ID), "layer", ds, lk.Nodes); err != nil {
			return err
		}
	}
	if err := fn(plan.SectionHead, "head", s, g.Head); err != nil {
		return err
	}
	if err := fn(plan.SectionEmbedding, "embedding", s, g.Embedding); err != nil {
		return err
	}
	if sp != nil {
		for _, p := range []struct {
			name, class string
			nodes       []model.Node
		}{{plan.SectionDraftEmbedding, "speculator.embedding", sp.Embedding},
			{plan.SectionDraftHead, "speculator.head", sp.Head},
			{plan.SectionDraftSeqHead, "speculator.sequential_head", sp.SequentialHead}} {
			if err := fn(p.name, p.class, ds, p.nodes); err != nil {
				return err
			}
		}
	}
	return nil
}

// collectiveRuns states, for every collective node of the model, whether the engine runs it. The
// condition of each collective is the engine's own rule (sharding.emitCondition). A drafter that is a
// checkpoint of its own joins under plan.DraftKindPrefix, as the cost model grafts it, and the
// target's own speculator-only kinds leave with the speculator it replaces.
func collectiveRuns(lay layout, s, ds sharding, g *model.Graph, sp *model.Speculator, draftKinds []model.LayerKind,
	targetKinds []model.LayerKind) ([]plan.CollectiveRun, error) {
	var runs []plan.CollectiveRun
	err := sections(s, ds, g, sp, draftKinds, targetKinds, func(name, class string, owner sharding, nodes []model.Node) error {
		layerMoE := layerRunsRoutedExperts(nodes)
		for _, n := range nodes {
			if !n.Op.Collective() {
				continue
			}
			c, err := owner.emitCondition(class, layerMoE, n)
			if err != nil {
				return fmt.Errorf("%s %s %q: %w", name, n.Op, n.Role, err)
			}
			r, err := lay.emits(c)
			if err != nil {
				return fmt.Errorf("%s %s %q: %w", name, n.Op, n.Role, err)
			}
			runs = append(runs, plan.CollectiveRun{Section: name, Op: string(n.Op), Role: n.Role, Runs: r})
		}
		return nil
	})
	return runs, err
}

// nodeLayouts states how the engine divides each node of the model across the tensor-parallel
// ranks (sharding.tpLayout), for the nodes it states a layout for.
func nodeLayouts(s, ds sharding, g *model.Graph, sp *model.Speculator, draftKinds []model.LayerKind,
	targetKinds []model.LayerKind) []plan.NodeLayout {
	var out []plan.NodeLayout
	_ = sections(s, ds, g, sp, draftKinds, targetKinds, func(name, _ string, owner sharding, nodes []model.Node) error {
		nth := map[string]int{}
		for _, n := range nodes {
			key := string(n.Op) + "/" + n.Role
			i := nth[key]
			nth[key]++
			if n.Op.Collective() {
				continue
			}
			if l := owner.tpLayout(n); l != "" {
				out = append(out, plan.NodeLayout{Section: name, Op: string(n.Op), Role: n.Role, Index: i, TP: string(l)})
			}
		}
		return nil
	})
	return out
}
