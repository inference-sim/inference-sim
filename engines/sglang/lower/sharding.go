// Original to blis-sglang.

package lower

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// How SGLang shards a model across tensor-parallel ranks, and which collectives its layers run,
// are the engine's lowering of the model (SUB-15), not facts of the checkpoint. The rules are
// decoderTP and collectiveEmit (sharding_tables.go), for the architectures this lowering serves.

type sharding struct {
	arch     string
	modelMoE bool // some layer of the model runs routed experts
}

func shardingOf(g *model.Graph) sharding {
	s := sharding{arch: g.Global.Architecture}
	g.EachNode(func(_ string, n model.Node) { s.modelMoE = s.modelMoE || runsRoutedExperts(n) })
	return s
}

func runsRoutedExperts(n model.Node) bool { return n.Op == model.OpGroupedGEMM && !n.IsSharedExpert() }

func layerRunsRoutedExperts(nodes []model.Node) bool {
	for _, n := range nodes {
		if runsRoutedExperts(n) {
			return true
		}
	}
	return false
}

// tpLayout is how the engine shards a node of the decoder, "" where the graph states none and the
// consumer infers it.
func (s sharding) tpLayout(n model.Node) plan.TPLayout {
	key := string(n.Op) + "/" + n.Role
	if v, ok := decoderTPByArch[s.arch][key]; ok {
		return v
	}
	return decoderTP[key]
}

// emitCondition is the condition under which a collective of the model exists, from where it sits
// (section: "layer", "embedding", "head" or a speculator part), whether its layer runs routed
// experts, and its op and role.
func (s sharding) emitCondition(section string, layerMoE bool, n model.Node) (emitCondition, error) {
	key := fmt.Sprintf("%s|%t|%t|%s|%s", section, layerMoE, s.modelMoE, n.Op, n.Role)
	if v, ok := collectiveEmitByArch[s.arch][key]; ok {
		return v, nil
	}
	if v, ok := collectiveEmit[key]; ok {
		return v, nil
	}
	return "", fmt.Errorf("this engine's lowering has no rule for the %s %q of %s (%s)", n.Op, n.Role, s.arch, section)
}

// emitCondition names the layout under which a collective of a layer exists. It is the engine's own
// vocabulary (SUB-15): the graph states no condition, and the rules (collectiveEmit) say which one
// holds for each collective.
type emitCondition string

const (
	emitTensorParallel                          emitCondition = "tensor_parallel"
	emitExpertParallel                          emitCondition = "expert_parallel"
	emitTensorParallelUnlessSequenceParallelMoE emitCondition = "tensor_parallel_unless_sp_moe"
	emitSequenceParallel                        emitCondition = "sequence_parallel"
	emitTensorParallelUnlessSequenceParallel    emitCondition = "tensor_parallel_unless_sequence_parallel"
	emitTensorParallelWithoutExpertParallel     emitCondition = "tensor_parallel_without_expert_parallel"
	emitExpertParallelWithoutDispatch           emitCondition = "expert_parallel_without_dispatch"
)
