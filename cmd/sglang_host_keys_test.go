package cmd

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// The host-side coefficient files a run prices an SGLang pool from are keyed by the code identity of
// the engine's host path. These tests state the registry's host_admission_per_request twice, once
// for each engine's code, and read the SGLang run's time to first token.
const (
	vllmHostCodeID   = "1226cbf6d263677d0a3a56d37b914386fc4cd9b945eccdf96b038c6b0299d521"
	sglangHostCodeID = "633f073b5ee057417583d09b720db20df2545a8ff841c478d713743fc6bbe40a"
)

// registrySplitAdmission copies the test registry with host_admission_per_request stated apart for
// the two engines' host code: vllmUS for vLLM's and sglangUS for SGLang's. It returns the copy.
func registrySplitAdmission(t *testing.T, vllmUS, sglangUS float64) string {
	t.Helper()
	src := testRegistryDir()
	dst := t.TempDir()
	err := filepath.WalkDir(src, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, _ := filepath.Rel(src, p)
		if d.IsDir() {
			return os.MkdirAll(filepath.Join(dst, rel), 0o755)
		}
		b, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		return os.WriteFile(filepath.Join(dst, rel), b, 0o644)
	})
	if err != nil {
		t.Fatal(err)
	}
	f := filepath.Join(dst, "coefficients", "cost-model-host-overheads.yaml")
	b, err := os.ReadFile(f)
	if err != nil {
		t.Fatal(err)
	}
	both := fmt.Sprintf("code_ids: [%s, %s]", vllmHostCodeID, sglangHostCodeID)
	head := "  - host_admission_per_request:\n      value: 40000.0\n"
	i := strings.Index(string(b), head)
	if i < 0 {
		t.Fatal("the registry no longer states host_admission_per_request first with 40000 us")
	}
	j := strings.Index(string(b)[i+len(head):], "\n  - ") + i + len(head)
	block := string(b)[i:j]
	if !strings.Contains(block, both) {
		t.Fatal("host_admission_per_request is not keyed by both engines' host code")
	}
	mk := func(us float64, id string) string {
		x := strings.Replace(block, "value: 40000.0", fmt.Sprintf("value: %f", us), 1)
		return strings.Replace(x, both, "code_ids: ["+id+"]", 1)
	}
	out := string(b)[:i] + mk(vllmUS, vllmHostCodeID) + "\n" + mk(sglangUS, sglangHostCodeID) + string(b)[j:]
	if err := os.WriteFile(f, []byte(out), 0o644); err != nil {
		t.Fatal(err)
	}
	return dst
}

// sglangTTFTMean runs the SGLang scenario at one request at a time against registry and returns the
// mean time to first token in ms.
func sglangTTFTMean(t *testing.T, registry string) float64 {
	t.Helper()
	dir, err := filepath.Abs(filepath.Join("..", "testdata", "kernel", "sglang"))
	if err != nil {
		t.Fatal(err)
	}
	args := []string{"run", "--scenarios", dir, "--scenario", "deepseek-r1-h200-fp8-sglang-tp8.yaml",
		"--rate", "0.2", "--num-requests", "3", "--seed", "1",
		"--catalog", testCatalogDir(), "--registry", registry, "--defaults-filepath", "../defaults.yaml"}
	cmd := exec.Command(os.Args[0], "-test.run=^TestKernelCLILeg$")
	cmd.Env = append(os.Environ(), kernelCLIArgsEnv+"="+strings.Join(args, "\x1f"))
	var out, errBuf bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &errBuf
	if err := cmd.Run(); err != nil {
		t.Fatalf("the run failed: %v\n%s", err, lastLines(errBuf.String(), 5))
	}
	var doc struct {
		Metrics map[string]struct {
			Value float64 `json:"value"`
		} `json:"metrics"`
	}
	if err := json.Unmarshal(out.Bytes(), &doc); err != nil {
		t.Fatalf("the Result is not JSON: %v", err)
	}
	return doc.Metrics["ttft_mean_ms"].Value
}

// An SGLang pool is priced from SGLang's own host entries: raising only the entry keyed by SGLang's
// host code raises its time to first token by the difference, and raising only the entry keyed by
// vLLM's host code leaves it unchanged. Before the pool stated its host plan, the admission demand
// came from the vLLM twin kernel, so the two entries were read the wrong way round.
func TestSGLangAdmissionReadsSGLangKeyedHostEntries(t *testing.T) {
	base := sglangTTFTMean(t, registrySplitAdmission(t, 40000, 40000))
	sglangUp := sglangTTFTMean(t, registrySplitAdmission(t, 40000, 100000))
	vllmUp := sglangTTFTMean(t, registrySplitAdmission(t, 200000, 40000))
	if d := sglangUp - base; d < 59 || d > 61 {
		t.Errorf("raising SGLang's admission delay by 60 ms moved its TTFT by %.2f ms, want 60", d)
	}
	if vllmUp != base {
		t.Errorf("raising vLLM's admission delay moved SGLang's TTFT from %.3f to %.3f ms", base, vllmUp)
	}
}
