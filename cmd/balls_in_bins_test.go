package cmd

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// With no routing profile an expert-parallel group is priced at the expectation of uniform routing
// (inference-sim#2309), the default, so the expert-parallel run is slower than the same scenario
// pinned to even loading (routing.value token_imbalance 1); on a tensor-parallel scenario (no expert
// ranks) the pin changes nothing.
func TestBallsInBinsIsTheExpertParallelDefault(t *testing.T) {
	src, _ := filepath.Abs(filepath.Join("..", "testdata", "kernel"))
	dir := t.TempDir()
	pinned := func(name string) string {
		b, err := os.ReadFile(filepath.Join(src, name))
		if err != nil {
			t.Fatal(err)
		}
		out := strings.Replace(string(b), "\nmodel: ", "\nrouting:\n  value: {token_imbalance: 1}\nmodel: ", 1)
		if out == string(b) {
			t.Fatalf("%s has no model line to put the pin before", name)
		}
		pin := "pinned-" + name
		if err := os.WriteFile(filepath.Join(dir, pin), []byte(out), 0o644); err != nil {
			t.Fatal(err)
		}
		return pin
	}
	tput := func(root, scenario string) float64 {
		stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", root, "--scenario", scenario, "--rate", "40", "--num-requests", "40",
			"--prompt-tokens", "256", "--output-tokens", "64", "--seed", "3", "--horizon", dpParityHorizon)
		if err != nil {
			t.Fatalf("%s: %v\n%s", scenario, err, lastLines(stderr, 3))
		}
		figs, _ := resultDoc(t, stdout)["metrics"].(map[string]any)
		f, _ := figs["output_tok_s"].(map[string]any)
		v, _ := f["value"].(float64)
		if v <= 0 {
			t.Fatalf("%s: no throughput", scenario)
		}
		return v
	}
	const ep, tp = "minimax-m25-h200-ep8.yaml", "minimax-m25-h200-tp8.yaml"
	epDefault, epEven := tput(src, ep), tput(dir, pinned(ep))
	tpDefault, tpEven := tput(src, tp), tput(dir, pinned(tp))
	if !(epDefault < epEven) {
		t.Errorf("expert-parallel throughput by default %.2f, pinned even %.2f: want lower", epDefault, epEven)
	}
	if tpDefault != tpEven {
		t.Errorf("tensor-parallel throughput changed with the pin: %.4f vs %.4f", tpDefault, tpEven)
	}
}
