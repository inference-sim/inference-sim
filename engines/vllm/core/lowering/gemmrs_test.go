// Original to blis-vllm.

package lowering

import (
	"reflect"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
)

// VLLM_ENABLE_GEMM_RS, which the Ergo recipe states, is read by no Ergo code at the pin: Ergo's plan is
// the same with and without it. A model whose code reads it (MiniMax-M3) is refused, as its fused
// GEMM + reduce-scatter is not priced.
func TestGEMMRSChangesNothingForErgoAndIsRefusedWhereRead(t *testing.T) {
	at := where{"ergo", "gb200-nvl72", "tp: 4, pp: 1, dp: 2, enable_expert_parallel: true"}
	with := lowered(t, at, vllmsettings.Settings{GEMMRS: "1"})
	without := lowered(t, at, vllmsettings.Settings{})
	if !reflect.DeepEqual(with, without) {
		t.Error("Ergo's plan changes with VLLM_ENABLE_GEMM_RS, which its code does not read")
	}
	m3 := where{"minimax-m3", "h200", "tp: 4, pp: 1, dp: 1, enable_expert_parallel: true"}
	if _, err := tryLower(t, m3, vllmsettings.Settings{GEMMRS: "1"}); err == nil || !strings.Contains(err.Error(), "VLLM_ENABLE_GEMM_RS") {
		t.Errorf("minimax-m3 with VLLM_ENABLE_GEMM_RS: %v, want a refusal", err)
	}
}
