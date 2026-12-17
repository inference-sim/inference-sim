package cmd

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"

	blissglang "github.com/inference-sim/inference-sim/engines/sglang"
	blisvllm "github.com/inference-sim/inference-sim/engines/vllm"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
)

// The host-side coefficient files a run prices an SGLang pool from are keyed by the code identity of
// the engine's host path. These tests state the registry's host_admission_per_request twice, once
// for each engine's code, and read the SGLang run's time to first token. Each identity is the one
// the pinned engine's code_paths.json gives its host path, so a pin that re-keys the registry
// re-keys these tests with it.
var (
	vllmHostCodeID   = blisvllm.CodeIDOf(coefficient.CodePathHost)
	sglangHostCodeID = blissglang.CodeIDOf(coefficient.CodePathHost)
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
	// The part-wide entry of each engine's host code: the host_admission_per_request entry that names
	// the code and states no hardware list short of the whole catalog (SGLang's B200 entry names its part).
	ciLine := regexp.MustCompile(`(?m)^      ci95: \[[^\n]*\]\n`)
	entry := regexp.MustCompile(`host_admission_per_request:\n      value: ([0-9.]+)\n`)
	for _, e := range []struct {
		id string
		us float64
	}{{vllmHostCodeID, vllmUS}, {sglangHostCodeID, sglangUS}} {
		done := false
		for _, m := range entry.FindAllStringSubmatchIndex(text, -1) {
			end := len(text)
			if k := strings.Index(text[m[1]:], "\n  - "); k >= 0 {
				end = m[1] + k
			}
			block := text[m[0]:end]
			if !strings.Contains(block, "code_ids: ["+e.id+"]") || strings.Contains(block, "scope: {hardware: [b200]") || strings.Contains(block, "model: [") {
				continue
			}
			// A value moved outside the measured interval is a probe, not a measurement: drop the interval.
			block = strings.Replace(block, fmt.Sprintf("value: %s\n", text[m[2]:m[3]]), fmt.Sprintf("value: %f\n", e.us), 1)
			block = ciLine.ReplaceAllString(block, "")
			text = text[:m[0]] + block + text[end:]
			done = true
			break
		}
		if !done {
			t.Fatalf("the registry states no part-wide host_admission_per_request for code %s", e.id[:8])
		}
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

// vllmTTFTMean runs the vLLM MiniMax-M2.5 h200 scenario one request at a time against registry and
// returns the mean time to first token in ms.
func vllmTTFTMean(t *testing.T, registry string) float64 {
	t.Helper()
	src, err := os.ReadFile(filepath.Join("..", "testdata", "kernel", "minimax-m25-h200-tp8.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "minimax-m25-h200-tp8.yaml"), src, 0o644); err != nil {
		t.Fatal(err)
	}
	args := []string{"run", "--scenarios", dir, "--scenario", "minimax-m25-h200-tp8.yaml",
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

// registryAdmissionUS is the part-wide host_admission_per_request the shipped registry states for the engine's host code
// (the entry that names the code and no part, model or CPU narrower than the whole catalog), in microseconds.
func registryAdmissionUS(t *testing.T, codeID string) float64 {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(testRegistryDir(), "coefficients", "cost-model-host-overheads.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	text := string(b)
	entry := regexp.MustCompile(`host_admission_per_request:\n      value: ([0-9.]+)\n`)
	for _, m := range entry.FindAllStringSubmatchIndex(text, -1) {
		end := len(text)
		if k := strings.Index(text[m[1]:], "\n  - "); k >= 0 {
			end = m[1] + k
		}
		block := text[m[0]:end]
		if strings.Contains(block, "code_ids: ["+codeID+"]") && !strings.Contains(block, "scope: {hardware: [b200]") && !strings.Contains(block, "model: [") {
			v, err := strconv.ParseFloat(text[m[2]:m[3]], 64)
			if err != nil {
				t.Fatal(err)
			}
			return v
		}
	}
	t.Fatalf("the registry states no part-wide host_admission_per_request for code %s", codeID[:8])
	return 0
}

// An unqueued vLLM request waits for the host path before the engine sees it, and the wait is the registry's
// host_admission_per_request: the delay a pool adds is its shipped TTFT less its TTFT with the entry near zero. The
// shortest time to first token among the fit-role InferenceX points at concurrency 1 is 33 ms (a 1,024-token
// prompt, mean of the run), so no admission wait that is part of one can exceed it; the old assumed 40 ms did.
func TestVLLMAdmissionWaitIsTheRegistryEntryAndWithinTheShortestMeasuredTTFT(t *testing.T) {
	want := registryAdmissionUS(t, vllmHostCodeID) / 1e3
	shipped := vllmTTFTMean(t, testRegistryDir())
	zero := vllmTTFTMean(t, registrySplitAdmission(t, 0.001, 40000))
	if d := shipped - zero; d < want-0.5 || d > want+0.5 {
		t.Errorf("an unqueued vLLM request waits %.2f ms for admission; the registry entry states %.2f ms", d, want)
	}
	if want >= 33 {
		t.Errorf("the registry's vLLM admission wait is %.1f ms, not below the shortest measured time to first token of a fit-role point at concurrency 1 (33 ms)", want)
	}
}
