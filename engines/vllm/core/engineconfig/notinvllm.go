// Original to blis-vllm.

package engineconfig

import (
	"fmt"

	"gopkg.in/yaml.v3"
)

// NotInVLLMIssue tracks the settings of the Ergo recipe's dedicated image that vLLM does not have
// at the pin.
const NotInVLLMIssue = "https://github.com/inference-sim/inference-sim/issues/2889"

// notInVLLM are settings the Ergo recipe passes (recipes/models/Amazon-FMR/Ergo.yaml@3b3ffc97) that
// vLLM 3b3ffc97 does not have: a grep over the whole tree hits only the recipe. They belong to the
// image vllm/vllm-openai:amazon-fmr-ergo, which is ahead of main. Each is refused by name rather than
// by the strict decoder's generic message, so a reader of the refusal learns why.
var notInVLLM = map[string]string{
	// vLLM's CLI has no such flag; open vLLM PR 72024 adds it.
	"draft_kv_pool": "--draft-kv-pool is not a vLLM 3b3ffc97 flag (open vLLM PR 72024 gives the DFlash/DSpark " +
		"drafter's KV its own block pool); on the pin the drafter's layers share the target's KV groups",
	// Nor this one, which tunes the pool --draft-kv-pool adds (vllm/config/cache.py:427@6cec31a2).
	"draft_kv_pool_cache_fraction": "--draft-kv-pool-cache-fraction is not a vLLM 3b3ffc97 flag (open vLLM PR 72024 " +
		"adds it with --draft-kv-pool; name vllm_build: pr-72024 to run that build)",
	// AttentionConfig is a @config dataclass with extra="forbid" (vllm/config/attention.py:36-37,
	// vllm/config/utils.py:72@3b3ffc97), built as AttentionConfig(**dict) (engine/arg_utils.py:889-890),
	// so vLLM refuses these keys at start-up.
	"attention_config.flashinfer_balanced_decode": "attention_config.flashinfer_balanced_decode is not a field of " +
		"vLLM 3b3ffc97's AttentionConfig (vllm/config/attention.py), which forbids unknown keys (vllm/config/utils.py:72)",
	"attention_config.flash_attn_balanced_decode": "attention_config.flash_attn_balanced_decode is not a field of " +
		"vLLM 3b3ffc97's AttentionConfig (vllm/config/attention.py), which forbids unknown keys (vllm/config/utils.py:72)",
	// No reader anywhere in vllm/ at the pin.
	"env.VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS": "VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS is read nowhere in vLLM " +
		"3b3ffc97 (vllm/envs.py has no such variable); the fused all-gather into wqkv it sets belongs to the " +
		"dedicated Ergo image",
}

// refuseNotInVLLM refuses a block that states a setting of notInVLLM, naming it and the tracking issue,
// unless the block's vllm_build takes that setting (Build.Keys).
func refuseNotInVLLM(n *yaml.Node) error {
	n = resolveAliases(n, 0)
	if n == nil || n.Kind != yaml.MappingNode {
		return nil
	}
	build := ""
	for i := 0; i+1 < len(n.Content); i += 2 {
		if n.Content[i].Value == "vllm_build" {
			build = n.Content[i+1].Value
		}
	}
	if err := checkBuild(build); err != nil {
		return err
	}
	for i := 0; i+1 < len(n.Content); i += 2 {
		k, v := n.Content[i], n.Content[i+1]
		if takesKey(build, k.Value) {
			continue
		}
		if why, ok := notInVLLM[k.Value]; ok {
			return fmt.Errorf("line %d: %s (%s)", k.Line, why, NotInVLLMIssue)
		}
		if v.Kind != yaml.MappingNode || (k.Value != "attention_config" && k.Value != "env") {
			continue
		}
		for j := 0; j+1 < len(v.Content); j += 2 {
			if why, ok := notInVLLM[k.Value+"."+v.Content[j].Value]; ok {
				return fmt.Errorf("line %d: %s (%s)", v.Content[j].Line, why, NotInVLLMIssue)
			}
		}
	}
	return nil
}
