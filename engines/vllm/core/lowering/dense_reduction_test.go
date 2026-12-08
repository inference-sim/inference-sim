package lowering

import (
	"os"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
)

// A dense layer's MLP output is reduced by plain tensor parallelism, whatever the engine does to
// an MoE's input. Whether the MoE input is sequence-parallel is decided by
// ParallelConfig.use_sequence_parallel_moe (vllm/config/parallel.py:990-1009@3b3ffc97; the pin
// adds mooncake_ep), and only MoE code reads it: FusedMoE's is_sequence_parallel
// (vllm/model_executor/models/qwen3_moe.py:156@3b3ffc97 and the other MoE models). A dense MLP is
// LlamaMLP's (and Qwen's, Mistral's) RowParallelLinear down_proj with reduce_results=True
// (vllm/model_executor/models/llama.py:91-110@3b3ffc97), which all-reduces whenever tp > 1
// (vllm/model_executor/layers/linear.py:1887@3b3ffc97). So under expert parallelism with tp > 1 and
// dp > 1, where the engine does make an MoE's input sequence-parallel, every dense layer of every
// dense catalog model still runs its tensor-parallel all-reduce.
func TestADenseLayersMLPOutputIsReducedWhateverTheEngineDoesToAnMoE(t *testing.T) {
	ents, err := os.ReadDir("../../../../substrate/catalog/models")
	if err != nil {
		t.Fatal(err)
	}
	checked := 0
	for _, e := range ents {
		g, err := data.Model(e.Name())
		if err != nil {
			continue
		}
		moe := false
		g.EachNode(func(_ string, n model.Node) {
			moe = moe || (n.Op == model.OpGroupedGEMM && !n.IsSharedExpert())
		})
		if moe {
			continue
		}
		l, err := tryLower(t, where{e.Name(), "h200", "tp: 2, pp: 1, dp: 2, enable_expert_parallel: true"},
			vllmsettings.Settings{})
		if err != nil {
			continue // a model this engine refuses has no collective to check
		}
		if !l.Plan.Collectives.SequenceParallelMoE {
			t.Fatalf("%s: the case does not make an MoE input sequence-parallel, so it proves nothing", e.Name())
		}
		for _, r := range l.Plan.Collectives.Runs {
			if r.Op == string(model.OpAllReduce) && r.Role == "mlp_out" && !r.Runs {
				t.Errorf("%s: %s's %s all-reduce does not run under sequence-parallel MoE, but a dense layer's "+
					"MLP output is reduced by tensor parallelism whatever the engine does to an MoE",
					e.Name(), r.Section, r.Role)
			}
		}
		checked++
	}
	if checked == 0 {
		t.Fatal("no dense catalog model was lowered")
	}
}
