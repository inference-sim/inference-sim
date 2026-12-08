package registry

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"
)

// The vLLM host_admission_per_request entry for b200, b300, h100 and h200 was fitted on points of the host
// path at CodeID 1226cbf6d263 (vLLM 0fda86a35419). At vLLM 3b3ffc977c2a the path is c8c35a81ddb3, which
// changed in 7 of 14 functions and has no measured point, so the entry keyed there is a transfer: it must
// not say it was calibrated on that code (inference-sim#2890 review).
func TestHostAdmissionAtThePinIsATransferFromTheFittedCode(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "..", "registry", "coefficients", "cost-model-host-overheads.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	var s coefficient.Set
	if err := yaml.Unmarshal(raw, &s); err != nil {
		t.Fatal(err)
	}
	const pinHost = "c8c35a81ddb3f773886ae571ba101e2e66235ae8ef70994edc07aa7a01bd94d7"
	found := false
	for _, e := range s.Coefficients {
		if e.Name != "host_admission_per_request" || !slices.Contains(e.CodeIDs, pinHost) ||
			!slices.Equal(e.Scope.Hardware, []string{"b200", "b300", "h100", "h200"}) || !slices.Equal(e.Scope.HostCPU, []string{"x86"}) {
			continue
		}
		found = true
		if e.Method != vocab.MethodTransferred || e.Fitted {
			t.Errorf("method %q fitted %v: want transferred, not fitted (no point was measured at %s)", e.Method, e.Fitted, pinHost[:12])
		}
		if !strings.Contains(e.TransferredFrom, "1226cbf6d263") {
			t.Errorf("transferred_from %q: want the fitted CodeID 1226cbf6d263", e.TransferredFrom)
		}
	}
	if !found {
		t.Fatal("no host_admission_per_request entry for b200, b300, h100, h200 on x86 at the pin's host CodeID")
	}
}
