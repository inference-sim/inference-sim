// Original to blis-vllm.

package vllm

import (
	"strings"
	"testing"
)

// sync_load_budget_bytes is a kv_connector_extra_config key of the OffloadingConnector at the pin
// (offloading/state.py:108, 244-246@3b3ffc97). A positive budget loads a hit synchronously inside
// the step (_reserve_sync_load, offloading/scheduler.py:1195-1218@3b3ffc97), which the engine does
// not model, so it is refused by name; 0, vLLM's default, is the asynchronous load and builds.
func TestSyncLoadBudgetIsRefusedByNameAndZeroBuilds(t *testing.T) {
	direct := func(v string) string {
		return strings.Replace(cpuTier, "bytes_per_block: 4096}", "bytes_per_block: 4096, sync_load_budget_bytes: "+v+"}", 1)
	}
	child := func(v string) string {
		return strings.Replace(multiBlock(nixlFirst), "cpu_bytes_to_use: 819200", "cpu_bytes_to_use: 819200, sync_load_budget_bytes: "+v, 1)
	}
	for _, c := range []struct{ name, extra string }{{"kv_offload", direct("")}, {"MultiConnector child", child("")}} {
		if _, err := build(t, strings.Replace(c.extra, "sync_load_budget_bytes: ", "sync_load_budget_bytes: 0", 1))(); err != nil {
			t.Errorf("%s: sync_load_budget_bytes 0 (vLLM's default) refused: %v", c.name, err)
		}
		_, err := build(t, strings.Replace(c.extra, "sync_load_budget_bytes: ", "sync_load_budget_bytes: 1048576", 1))()
		if err == nil || !strings.Contains(err.Error(), "sync_load_budget_bytes") || !strings.Contains(err.Error(), "_reserve_sync_load") {
			t.Errorf("%s: sync_load_budget_bytes 1048576: %v, want refused by name", c.name, err)
		}
	}
}
