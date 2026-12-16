// Original to blis-vllm.

package vllm

import (
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/connector/offloading"
)

// TestOffloadTierName: the router keys a block's tier by the vLLM medium, lowercased. vLLM 3b3ffc97
// publishes CPU for the CPU tier and STORAGE for a storage tier (fs, obj), so the engine names them
// "cpu" and "storage" (not "shared_storage", which no vLLM medium at this commit produces). #3085.
func TestOffloadTierName(t *testing.T) {
	for _, c := range []struct {
		medium offloading.Medium
		want   string
	}{
		{offloading.MediumCPU, "cpu"},
		{offloading.MediumStorage, "storage"},
		{offloading.Medium(""), ""},
	} {
		if got := offloadTierName(c.medium); got != c.want {
			t.Errorf("offloadTierName(%q) = %q, want %q", c.medium, got, c.want)
		}
	}
}
