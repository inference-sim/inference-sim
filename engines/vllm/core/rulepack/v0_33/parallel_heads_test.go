// Original to blis-vllm.

package v0_33

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
)

// ModelConfig.verify_with_parallel_config (vllm/config/model.py:1634-1656@0fda86a35419) refuses a
// tensor width that does not divide the model's total attention heads, and expert parallelism on a
// model with no routed experts, each with its own message. The pack refuses the same layouts with
// those messages, and stays silent on the nearest layouts vLLM starts.
func TestTheEngineRefusesATensorWidthThatSplitsAHeadAndExpertParallelismWithoutExperts(t *testing.T) {
	heads24 := moe224Graph()
	heads24.LayerKinds[0].Nodes[0].NumQHeads, heads24.LayerKinds[0].Nodes[0].NumKVHeads = 24, 4
	dense := moe224Graph()
	var nodes []model.Node
	for _, n := range dense.LayerKinds[0].Nodes {
		if n.Op != model.OpGroupedGEMM {
			nodes = append(nodes, n)
		}
	}
	dense.LayerKinds[0].Nodes = nodes
	cases := []struct {
		name  string
		g     *model.Graph
		pl    deployment.Parallelism
		rule  string
		fires bool
		msg   string
	}{
		{"24 heads at tp 16", heads24, deployment.Parallelism{TP: 16, PP: 1, DP: 1}, "tp-divides-attention-heads", true,
			"Total number of attention heads (24) must be divisible by tensor parallel size (16)."},
		{"24 heads at tp 8", heads24, deployment.Parallelism{TP: 8, PP: 1, DP: 1}, "tp-divides-attention-heads", false, ""},
		{"24 heads at tp 4", heads24, deployment.Parallelism{TP: 4, PP: 1, DP: 1}, "tp-divides-attention-heads", false, ""},
		{"a dense model with expert parallelism", dense, deployment.Parallelism{TP: 1, PP: 1, DP: 1, EnableExpertParallel: true},
			"expert-parallelism-needs-experts", true, "Number of experts in the model must be greater than 0 when expert parallelism is enabled."},
		{"a dense model without it", dense, deployment.Parallelism{TP: 1, PP: 1, DP: 1}, "expert-parallelism-needs-experts", false, ""},
		{"a MoE model with expert parallelism", moe224Graph(), deployment.Parallelism{TP: 8, PP: 1, DP: 1, EnableExpertParallel: true},
			"expert-parallelism-needs-experts", false, ""},
	}
	for _, c := range cases {
		p := run(t, dep(colocated(c.pl, engineconfig.Engine{})), c.g)
		if got := fired(p, c.rule); got != c.fires {
			t.Errorf("%s: %s fired %v, vLLM refuses it %v", c.name, c.rule, got, c.fires)
			continue
		}
		if c.fires && !strings.Contains(p.Error(), c.msg) {
			t.Errorf("%s: the refusal does not state vLLM's message %q:\n%s", c.name, c.msg, p.Error())
		}
	}
}
