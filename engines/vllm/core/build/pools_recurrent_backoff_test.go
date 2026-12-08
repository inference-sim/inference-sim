// Original to blis-vllm.

package build

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// No P/D deployment of a model with recurrent (Mamba) layers opens whose decode pool backs NIXL's
// prefill off more prompt tokens than its prefill pool. Such a pair would reach the branch of
// _get_remote_prefill_token_count where the prefiller's state sits past the decoder's cut, so the
// decoder loads nothing of remote_num_tokens and recomputes the prompt
// (nixl/base_scheduler.py:542-552@3b3ffc97; a full local hit stays RUNNING,
// nixl/pull_scheduler.py:147-181@3b3ffc97). core/connector/nixl computes that count, but the host
// models no remote prefill that starts without a pull, and the run would stall. The backoff
// differs only when the pools' speculative configurations do (a three-token MTP drafter over
// Nemotron-3's two-layer MTP stack is multi-module and backs off 2; a one-token one backs off the
// Mamba floor, 1), and then the pools' Mamba state pages differ, so their block sizes do, and the
// block-size agreement refuses the pair. If this test fails because such a pair opens, the host
// must model the recompute first.
func TestARecurrentModelsPoolsThatBackOffDifferentlyDoNotOpen(t *testing.T) {
	const mtp1 = "      speculative_config: {method: mtp, num_speculative_tokens: 1}\n"
	const mtp3 = "      speculative_config: {method: mtp, num_speculative_tokens: 3}\n"
	for _, c := range []struct {
		name            string
		prefill, decode string
		refused         bool
	}{
		{"the decode pool drafts three tokens, the prefill pool one", mtp1, mtp3, true},
		{"the decode pool drafts three tokens, the prefill pool none", "", mtp3, true},
		{"both draft alike", mtp3, mtp3, false},
		{"neither drafts", "", "", false},
	} {
		t.Run(c.name, func(t *testing.T) {
			repos := vendoredRepos(t)
			dir := t.TempDir()
			engine := func(spec string) string {
				return "    engine:\n      block_size: 16\n      max_num_seqs: 64\n      max_num_batched_tokens: 8192\n" +
					"      max_model_len: 32768\n      enable_prefix_caching: false\n      gpu_memory_utilization: 0.9\n" + spec
			}
			body := "kind: Scenario\nname: variant\nengine: {kind: vllm}\nmodel: nemotron-3.5-lightning-30b-a3b-bf16\n" +
				"coefficients: [cost-model-primitives, cost-model-collectives, cost-model-host-overheads, cost-model-attention, cost-model-recurrent, cost-model-memory, cost-model-fabric]\n" +
				"cluster:\n  hardware: h100\n  fabric: roce-200g\n  nodes: 2\n  gpus_per_node: 8\n---\n" +
				"kind: Deployment\nname: variant\npools:\n" +
				"  - role: prefill\n    nodes: 1\n    parallel: {tp: 2, pp: 1, dp: 1}\n" + engine(c.prefill) +
				"  - role: decode\n    nodes: 1\n    parallel: {tp: 2, pp: 1, dp: 1}\n" + engine(c.decode) +
				"pd_transfer:\n  connector: NixlConnector\n"
			if err := os.WriteFile(filepath.Join(dir, "variant.yaml"), []byte(body), 0o644); err != nil {
				t.Fatal(err)
			}
			repos.Scenarios = dir
			_, _, err := OpenPools("variant.yaml", repos, true, Topology{NumInstances: 2, Prefill: 1, Decode: 1})
			switch {
			case c.refused && (err == nil || !strings.Contains(err.Error(), "the pools must agree")):
				t.Fatalf("opened or refused for another reason: %v", err)
			case !c.refused && err != nil:
				t.Fatalf("refused: %v", err)
			}
		})
	}
}
