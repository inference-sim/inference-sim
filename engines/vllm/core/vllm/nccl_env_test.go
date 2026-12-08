// Original to blis-vllm.

package vllm

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
)

// The GB200 Ergo presets' NCCL variables are taken at the values that keep NCCL's collectives on the
// paths the registry's sweeps measure, or whose transfer the lowering states (core/lowering ncclNotes);
// 0 for cuMem or multi-node NVLink is refused by name.
func TestTheEngineTakesTheRecipesNCCLSettings(t *testing.T) {
	recipe := map[string]string{"NCCL_NVLS_ENABLE": "0", "NCCL_MNNVL_ENABLE": "1", "NCCL_CUMEM_ENABLE": "1"}
	if err := refuseUnmodelled(engineconfig.Engine{Env: recipe}); err != nil {
		t.Errorf("the recipe's NCCL settings are refused: %v", err)
	}
	for k, v := range map[string]string{"NCCL_MNNVL_ENABLE": "0", "NCCL_CUMEM_ENABLE": "0", "NCCL_NVLS_ENABLE": "3"} {
		err := refuseUnmodelled(engineconfig.Engine{Env: map[string]string{k: v}})
		if err == nil || !strings.Contains(err.Error(), k) {
			t.Errorf("%s=%s: %v, want a refusal naming it", k, v, err)
		}
	}
}

// VLLM_ENGINE_READY_TIMEOUT_S is proven inert (oracle/inertness/VLLM_ENGINE_READY_TIMEOUT_S.json): it
// bounds only start-up waits, so the engine takes the recipe's 1800.
func TestTheEngineTakesTheEngineReadyTimeout(t *testing.T) {
	if err := refuseUnmodelled(engineconfig.Engine{Env: map[string]string{"VLLM_ENGINE_READY_TIMEOUT_S": "1800"}}); err != nil {
		t.Errorf("VLLM_ENGINE_READY_TIMEOUT_S is refused although proven inert: %v", err)
	}
}
