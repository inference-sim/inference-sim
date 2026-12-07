// Original to blis-vllm.

package lowering

import (
	"fmt"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// How vLLM shards a model across tensor-parallel ranks, and which collectives its layers run,
// are the engine's lowering of the model (SUB-15), not facts of the checkpoint. The rules are
// decoderTP, collectiveEmit and their tables (sharding_tables.go).

// ownSequenceParallel is the optional question to the rules: does this release have a rule for the
// sequence parallelism an architecture's own code decides.
type ownSequenceParallel interface {
	OwnsSequenceParallel(architecture string) bool
}

// sharding answers for one model graph.
type sharding struct {
	arch     string
	own      bool // the architecture's own code decides sequence parallelism in this release
	modelMoE bool // some layer of the model runs routed experts
	// quantization is the method the deployment states (--quantization), lower-cased; "" when it
	// states none.
	quantization string
	// checkpoint is the method the checkpoint itself declares (graph global.quant_method), lower-cased;
	// vLLM takes it when the deployment states none.
	checkpoint string
}

// method is the quantization method the engine builds: the one the deployment states, else the
// checkpoint's own (ModelConfig._verify_quantization, vllm/config/model.py:1383-1462@v0.33.0).
func (s sharding) method() string {
	if s.quantization != "" {
		return s.quantization
	}
	return s.checkpoint
}

// shardingOf reads the facts the rules need from a graph and the engine's rules.
func shardingOf(rules enginefacts.EngineRules, g *model.Graph) sharding {
	s := sharding{arch: g.Global.Architecture, checkpoint: strings.ToLower(g.Global.QuantMethod)}
	if o, ok := rules.(ownSequenceParallel); ok {
		s.own = o.OwnsSequenceParallel(s.arch)
	}
	g.EachNode(func(_ string, n model.Node) {
		s.modelMoE = s.modelMoE || runsRoutedExperts(n)
	})
	return s
}

func runsRoutedExperts(n model.Node) bool { return n.Op == model.OpGroupedGEMM && !n.IsSharedExpert() }

// tpLayout is how the engine shards a node of the decoder: the layout vLLM's model code gives its
// module, "" where the graph states none and the consumer infers it.
func (s sharding) tpLayout(n model.Node) plan.TPLayout {
	// A Qwen3.5 DeltaNet layer's packed in_proj_ba is replicated rather than split where vLLM builds an
	// AutoAWQ, AutoGPTQ or INC quantization config on CUDA, whose quantized linears cannot be split
	// that way (maybe_disable_tp, vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:853-871
	// at v0.33.0 4ba787ec9959).
	if n.Op == model.OpGEMM && n.Role == "recurrent_in_proj_ba" && gdnBAReplicatedMethods[s.method()] {
		return plan.TPReplicated
	}
	key := string(n.Op) + "/" + n.Role
	if v, ok := decoderTPByArch[s.arch][key]; ok {
		return v
	}
	return decoderTP[key]
}

// encoderTPLayout is the same for a node of a tower the engine shards by tensor parallelism. A tower
// the model code builds replicated is replicated whole (EncoderReplicated), which the consumer
// reads from an absent layout.
func (s sharding) encoderTPLayout(n model.EncoderNode) plan.TPLayout {
	key := "encoder:" + string(n.Op) + "/" + n.Role
	if v, ok := decoderTPByArch[s.arch][key]; ok {
		return v
	}
	return decoderTP[key]
}

// emitCondition is the condition under which a collective of the model exists, from where it sits
// (section: "layer", "embedding", "head" or a speculator part), whether its layer runs routed
// experts, and its op and role.
func (s sharding) emitCondition(section string, layerMoE bool, n model.Node) (emitCondition, error) {
	// Rules that cannot say whether the architecture owns its sequence parallelism (they are not this
	// release's pack) leave the question open: the other answer's rule applies, as a graph that named
	// its condition once did.
	for _, own := range []bool{s.own, !s.own} {
		key := fmt.Sprintf("%s|%t|%t|%s|%s|%t", section, layerMoE, s.modelMoE, n.Op, n.Role, own)
		if v, ok := collectiveEmitByArch[s.arch][key]; ok {
			return v, nil
		}
		if v, ok := collectiveEmit[key]; ok {
			return v, nil
		}
	}
	return "", fmt.Errorf("this engine's lowering has no rule for the %s %q of %s (%s)",
		n.Op, n.Role, strings.TrimSpace(s.arch), section)
}

// layerRunsRoutedExperts is whether a layer kind's nodes run routed experts.
func layerRunsRoutedExperts(nodes []model.Node) bool {
	for _, n := range nodes {
		if runsRoutedExperts(n) {
			return true
		}
	}
	return false
}

// towerLayouts states how the engine divides each node of the model's priced image tower, for the
// nodes it states a layout for. A tower the model code builds replicated states none: every node is
// replicated.
func (s sharding) towerLayouts(g *model.Graph) []plan.NodeLayout {
	t, ok := g.ImageTower()
	if !ok || t.Parallel == model.EncoderReplicated {
		return nil
	}
	var out []plan.NodeLayout
	section := func(name string, nodes []model.EncoderNode) {
		for i, n := range nodes {
			if l := s.encoderTPLayout(n); l != "" {
				out = append(out, plan.NodeLayout{Section: name, Position: i, Op: string(n.Op), TP: l})
			}
		}
	}
	section("embedding", t.Embedding)
	for _, lk := range t.LayerKinds {
		section("layer:"+lk.ID, lk.Nodes)
	}
	section("projector", t.Projector)
	return out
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
	emitTensorParallelWithExpertParallel        emitCondition = "tensor_parallel_with_expert_parallel"
)

// gdnBAReplicatedMethods are the quantization methods for which vLLM builds AutoAWQConfig,
// AutoGPTQConfig or INCConfig on CUDA. The method is the one the deployment states or, when it states
// none, the one the checkpoint declares (graph global.quant_method).
var gdnBAReplicatedMethods = map[string]bool{"awq": true, "gptq": true, "auto-round": true, "inc": true}
