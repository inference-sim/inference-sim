// Original to blis-vllm.

package lowering

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
)

// The GB200 Ergo presets set NCCL_NVLS_ENABLE=0, NCCL_MNNVL_ENABLE=1 and NCCL_CUMEM_ENABLE=1
// (recipes/models/Amazon-FMR/Ergo.yaml@3b3ffc97). No coefficient is keyed by an NCCL setting, so the
// plan states the transfer: NVLS off for the collectives that run on NCCL, and multi-node NVLink
// forced on the single-tray tensor-parallel group. NCCL's defaults state nothing.
func TestTheNCCLSettingsStateTheirTransfer(t *testing.T) {
	at := where{"ergo", "gb200-nvl72", "tp: 4, pp: 1, dp: 2, enable_expert_parallel: true"}
	for _, c := range []struct {
		name      string
		s         vllmsettings.Settings
		nvls, mnn bool
	}{
		{"recipe", vllmsettings.Settings{NCCLNVLSEnable: "0", NCCLMNNVLEnable: "1"}, true, true},
		{"defaults", vllmsettings.Settings{NCCLNVLSEnable: "2", NCCLMNNVLEnable: "2"}, false, false},
		{"unstated", vllmsettings.Settings{}, false, false},
	} {
		l := lowered(t, at, c.s)
		n, ok := noted(l, "nccl_nvls")
		if ok != c.nvls {
			t.Errorf("%s: nccl_nvls noted %t, want %t", c.name, ok, c.nvls)
		}
		if ok && !strings.Contains(n, "8 ranks") {
			t.Errorf("%s: the NVLS note does not name the expert group of 8: %s", c.name, n)
		}
		if _, ok := noted(l, "nccl_mnnvl"); ok != c.mnn {
			t.Errorf("%s: nccl_mnnvl noted %t, want %t", c.name, ok, c.mnn)
		}
	}
}
