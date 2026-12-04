package cmd

import (
	"bytes"
	"encoding/json"
	"fmt"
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
// the two engines' host code: vllmUS for vLLM's entry and sglangUS for SGLang's entry on the parts
// without a measurement of their own. It returns the copy.
func registrySplitAdmission(t *testing.T, vllmUS, sglangUS float64) string {
	t.Helper()
	src := testRegistryDir()
	dst := t.TempDir()
	if err := os.CopyFS(dst, os.DirFS(src)); err != nil {
		t.Fatal(err)
	}
	f := filepath.Join(dst, "coefficients", "cost-model-host-overheads.yaml")
	b, err := os.ReadFile(f)
	if err != nil {
		t.Fatal(err)
	}
	text := string(b)
	for _, e := range []struct {
		id string
		us float64
	}{{vllmHostCodeID, vllmUS}, {sglangHostCodeID, sglangUS}} {
		i := strings.Index(text, "host_admission_per_request:\n      value: 40000.0\n")
		for i >= 0 && !strings.Contains(text[i:i+strings.Index(text[i:], "\n  - ")], "code_ids: ["+e.id+"]") {
			j := strings.Index(text[i+1:], "host_admission_per_request:\n      value: 40000.0\n")
			if j < 0 {
				i = -1
				break
			}
			i += 1 + j
		}
		if i < 0 {
			t.Fatalf("the registry states no host_admission_per_request of 40000 us for code %s", e.id[:8])
		}
		text = text[:i] + strings.Replace(text[i:], "value: 40000.0", fmt.Sprintf("value: %f", e.us), 1)
	}
	if err := os.WriteFile(f, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	return dst
}

// sglangTTFTMean runs the SGLang DeepSeek-R1 scenario on chip (h200 or b200) at one request at a time
// against registry and returns the mean time to first token in ms.
func sglangTTFTMean(t *testing.T, chip, registry string) float64 {
	t.Helper()
	src, err := os.ReadFile(filepath.Join("..", "testdata", "kernel", "sglang", "deepseek-r1-h200-fp8-sglang-tp8.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	name := "deepseek-r1-" + chip + "-fp8-sglang-tp8.yaml"
	if err := os.WriteFile(filepath.Join(dir, name), []byte(strings.ReplaceAll(string(src), "h200", chip)), 0o644); err != nil {
		t.Fatal(err)
	}
	args := []string{"run", "--scenarios", dir, "--scenario", name,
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
	base := sglangTTFTMean(t, "h200", registrySplitAdmission(t, 40000, 40000))
	sglangUp := sglangTTFTMean(t, "h200", registrySplitAdmission(t, 40000, 100000))
	vllmUp := sglangTTFTMean(t, "h200", registrySplitAdmission(t, 200000, 40000))
	if d := sglangUp - base; d < 59 || d > 61 {
		t.Errorf("raising SGLang's admission delay by 60 ms moved its TTFT by %.2f ms, want 60", d)
	}
	if vllmUp != base {
		t.Errorf("raising vLLM's admission delay moved SGLang's TTFT from %.3f to %.3f ms", base, vllmUp)
	}
}

// The registry states SGLang's admission delay on a B200 host apart from vLLM's: it was measured at
// concurrency 1 on fit-role points, and the B200's host adds about 66 ms to the part-wide 40 ms that the
// same image on a B300 does not. Lowering the entry by 16.5 ms (inside its interval) lowers the time to first
// token of an SGLang pool on a B200 by the difference, and leaves the same pool on an H200 unchanged.
func TestSGLangAdmissionOnB200IsItsOwnMeasuredDelay(t *testing.T) {
	committed := testRegistryDir()
	f := filepath.Join(committed, "coefficients", "cost-model-host-overheads.yaml")
	b, err := os.ReadFile(f)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(b), "value: 106500.0") {
		t.Fatal("the registry no longer states SGLang's B200 admission delay as 106500 us")
	}
	back := t.TempDir()
	if err := os.CopyFS(back, os.DirFS(committed)); err != nil {
		t.Fatal(err)
	}
	g := filepath.Join(back, "coefficients", "cost-model-host-overheads.yaml")
	if err := os.WriteFile(g, []byte(strings.Replace(string(b), "value: 106500.0", "value: 90000.0", 1)), 0o644); err != nil {
		t.Fatal(err)
	}
	if d := sglangTTFTMean(t, "b200", committed) - sglangTTFTMean(t, "b200", back); d < 16 || d > 17 {
		t.Errorf("lowering SGLang's B200 entry by 16.5 ms moved TTFT by %.2f ms", d)
	}
	if a, c := sglangTTFTMean(t, "h200", committed), sglangTTFTMean(t, "h200", back); a != c {
		t.Errorf("SGLang's B200 entry moved an H200 pool's TTFT from %.3f to %.3f ms", c, a)
	}
}
