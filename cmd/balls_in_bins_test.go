package cmd

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// A scenario that pins routing.estimate: balls_in_bins prices an expert-parallel group that has no
// routing profile at the expectation of uniform routing (inference-sim#2309), so the expert-parallel
// run is slower; the same pin on a tensor-parallel scenario (no expert ranks) changes nothing, and
// without the pin the expert-parallel run is the release's.
func TestBallsInBinsPinSlowsExpertParallelOnly(t *testing.T) {
	src, _ := filepath.Abs(filepath.Join("..", "testdata", "kernel"))
	dir := t.TempDir()
	pinned := func(name string) string {
		b, err := os.ReadFile(filepath.Join(src, name))
		if err != nil {
			t.Fatal(err)
		}
		out := strings.Replace(string(b), "\nmodel: ", "\nrouting:\n  estimate: balls_in_bins\nmodel: ", 1)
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
	epOff, epOn := tput(src, ep), tput(dir, pinned(ep))
	tpOff, tpOn := tput(src, tp), tput(dir, pinned(tp))
	if !(epOn < epOff) {
		t.Errorf("expert-parallel throughput with the pin %.2f, without %.2f: want lower", epOn, epOff)
	}
	if tpOn != tpOff {
		t.Errorf("tensor-parallel throughput changed with the pin: %.4f vs %.4f", tpOn, tpOff)
	}
}
