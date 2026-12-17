// Original to blis-vllm.

package vllm

import (
	"strings"
	"testing"
)

// Three DP and NIXL settings of vLLM 3b3ffc97 change what BLIS models and are refused by name
// (fields.json marks the engine-block ones not_modelled; inference-sim/inference-sim#2889):
//
//   - enable_prefill_hold turns on PrefillHold, whose collect_dp_state is not None
//     (vllm/v1/core/sched/scheduler.py:443-445, 3417-3418@3b3ffc97), so every DP rank syncs its
//     state every step instead of every dp_sync_interval steps
//     (_has_global_unfinished_reqs, vllm/v1/engine/core.py:2974-3004@3b3ffc97) and prefills are
//     held across ranks; core.Wave.Sync models the interval only. Its two knobs act only under it
//     (vllm/config/scheduler.py:252-274@3b3ffc97).
//   - kv_connector_extra_config.mamba_checkpoint_backoff widens NIXL's prefill backoff to the last
//     Mamba prefix-cache checkpoint (_num_prefill_backoff_tokens,
//     nixl/base_scheduler.py:182-190, 479-500@3b3ffc97); core/connector/nixl models it off.
//   - kv_buffer_device (cpu) makes NIXL stage through a host buffer and read every scheduled request,
//     resumed ones among scheduled_new_reqs (use_host_buffer, nixl/base_scheduler.py:94-99; _build_save_meta, :591-626@3b3ffc97);
//     the pull scheduler BLIS models reads none.
//
// The strict decoder refuses each key, naming it, so no run reaches the unmodelled path.
func TestUnmodelledDPAndNixlSettingsAreRefusedByName(t *testing.T) {
	for _, c := range []struct{ block, key string }{
		{"enable_prefill_hold: true\n", "enable_prefill_hold"},
		{"prefill_hold_ttft_weight: 2.0\n", "prefill_hold_ttft_weight"},
		{"prefill_hold_max_wait: 2.0\n", "prefill_hold_max_wait"},
		{"kv_transfer: {connector: NixlConnector, kv_role: kv_consumer, kv_connector_extra_config: {mamba_checkpoint_backoff: true}}\n",
			"mamba_checkpoint_backoff"},
		{"kv_transfer: {connector: NixlConnector, kv_role: kv_producer, kv_buffer_device: cpu}\n", "kv_buffer_device"},
	} {
		_, err := build(t, c.block)()
		if err == nil || !strings.Contains(err.Error(), c.key) {
			t.Errorf("%q: %v, want a refusal naming %s", c.block, err, c.key)
		}
	}
}
