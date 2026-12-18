// Original to blis-vllm.

package lowering

import (
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/units"
)

// The bounds vLLM 3b3ffc97 compares a step's tokens with before it splits Muse Spark's MoE
// pooler and unpooler: _SHARDED_PROJECTION_MAX_TOKENS and _MULTI_NODE_SHARDED_UNPOOLER_MIN_TOKENS
// (vllm/models/muse_spark/nvidia/model.py:173, :178@3b3ffc97).
const (
	museShardedProjectionMaxTokens  units.Tokens = 256
	museMultiNodeShardedUnpoolerMin units.Tokens = 32
)

// museSparkArchitectures are the architectures vLLM builds with MuseSparkModel (MuseSparkForCausalLM
// and MuseSparkForConditionalGeneration, vllm/config/vllm.py:133-134@3b3ffc97; c3a347a548 renamed
// MuseSpark1xForCausalLM).
var museSparkArchitectures = map[string]bool{
	"MuseSparkForCausalLM":              true,
	"MuseSparkForConditionalGeneration": true,
}

// decodeShards is the replicated GEMMs of the model whose output columns the engine splits over
// the tensor-parallel ranks and all-gathers, and the steps it does so for. A Muse Spark layer
// takes this path when it computes on replicated tokens (use_tep_optimizations,
// model.py:565-582@3b3ffc97): a part of compute capability 10 or later, tensor parallelism above
// one, no data parallelism, no sequence parallelism and no mega-MoE. Its MoE pooler then splits
// for a step of at most 256 tokens (shards_pooler, _can_shard_projection, :707-714) and its
// unpooler for the same, from 32 tokens where the tensor-parallel group spans hosts
// (shards_unpooler, min_sharded_unpooler_tokens, :593-597, :716-721). Batch invariance, which
// would turn it off, has no deployment field. The host test is vLLM's tp_group_spans_nodes
// (vllm/models/muse_spark/nvidia/ops/mnnvl_fusions.py:20-23@3b3ffc97): a group
// over two trays of one NVLink rack spans hosts though its gather never leaves NVLink. No other
// architecture splits a replicated projection.
func decodeShards(arch string, family int, lay layout, fusedMoE bool) []plan.DecodeShard {
	if !museSparkArchitectures[arch] || family < 10 || lay.TP <= 1 || lay.DP > 1 ||
		lay.SequenceParallelMoE || lay.ModelSequenceParallel || fusedMoE {
		return nil
	}
	unpoolerFrom := units.Tokens(1)
	if lay.GPUsPerNode > 0 && lay.TP > lay.GPUsPerNode {
		unpoolerFrom = museMultiNodeShardedUnpoolerMin
	}
	return []plan.DecodeShard{
		{Role: "routed_expert_down_proj", FromTokens: 1, ToTokens: museShardedProjectionMaxTokens},
		{Role: "routed_expert_up_proj", FromTokens: unpoolerFrom, ToTokens: museShardedProjectionMaxTokens},
	}
}
