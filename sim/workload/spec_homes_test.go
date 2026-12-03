package workload

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// SIM-19: a field of the frame document written in a workload specification is refused, naming
// the document it belongs in. The simulator's loader says what the contracts' loader says.
func TestLoadWorkloadSpec_AFrameFieldIsSentToTheFrameDocument(t *testing.T) {
	path := filepath.Join(t.TempDir(), "spec.yaml")
	body := "version: \"2\"\nseed: 1\naggregate_rate: 1\nnum_requests: 3\nreplications: {count: 5}\nclients: []\n"
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	_, err := LoadWorkloadSpec(path)
	if err == nil || !strings.Contains(err.Error(), "replications belongs in the frame document") {
		t.Errorf("want replications sent to the frame document, got %v", err)
	}
}
