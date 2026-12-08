package cmd

// Estimate answers an agentic replay under aiperf's constant load (sessions recycled to hold it) by the reduced form,
// with run's event loop replaced by a stub that panics, and within the contract's bounds of replay.

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
)

// agenticLegArgs is the replay command line of an agentic preset at a concurrency, on the model the contract uses.
func agenticLegArgs(t *testing.T, preset string, concurrency int, scenariosDir, scenario string) []string {
	t.Helper()
	spec := filepath.Join(t.TempDir(), preset+".yaml")
	doc := fmt.Sprintf("workload: %s\nconcurrency: %d\nbenchmark_duration_s: 900\n", preset, concurrency)
	if err := os.WriteFile(spec, []byte(doc), 0o644); err != nil {
		t.Fatal(err)
	}
	scen := "inferencex-agentx-mvp"
	if strings.Contains(preset, "constant-load") {
		scen = "aiperf-constant-load"
	}
	return []string{"--scenarios", scenariosDir, "--scenario", scenario, "--workload-spec", spec,
		"--speculative-acceptance-rate", "0.502", "--agentic-scenario", scen, "--corpus", agentXSlice,
		"--corpus-sha256", agentXSliceSHA(t), "--benchmark-duration", "900s", "--max-context-length", "max_model_len"}
}

// Under constant load the driver recycles a session as soon as its last turn returns, so the load it holds is a
// property of the loop, not of the engine; the reduced form follows that loop on the engine's step price, with the
// engine's event loop stubbed out, and states the figures replay does within the contract's bounds. The cases are the
// catalog's constant-load presets at the contract's concurrency and the uncapped one at a lower and a higher one.
func TestEstimateAnswersAnAgenticConstantLoadReplayByTheReducedFormWithinTheContractBounds(t *testing.T) {
	if testing.Short() {
		t.Skip("each case runs replay and estimate")
	}
	cases := []struct {
		preset      string
		concurrency int
	}{
		{"agentx-constant-load-256k", 3},
		{"agentx-constant-load-uncapped", 3},
		{"agentx-constant-load-uncapped", 1},
		{"agentx-constant-load-uncapped", 6},
	}
	for _, c := range cases {
		t.Run(fmt.Sprintf("%s/c%d", c.preset, c.concurrency), func(t *testing.T) {
			args := agenticLegArgs(t, c.preset, c.concurrency, "../testdata/scenarios", "deepseek-v4.1-flash-h100-tp8-dspark5.yaml")
			runOut, runErr, err := blisLeg(t, "replay", args...)
			if err != nil {
				t.Fatalf("replay refuses the case: %s", fatalCause(runErr))
			}
			estOut, estErr, err := estimateLegStubbed(t, args)
			if err != nil {
				t.Fatalf("estimate did not answer without the event loop: %s\n%s", fatalCause(estErr), lastLines(estErr, 4))
			}
			est, run := parseResult(t, estOut), parseResult(t, runOut)
			if ev := est.Evaluator; ev == nil || ev.Form != result.FormReduced || !strings.Contains(ev.Regime, "agentic") {
				t.Fatalf("want the reduced form of an agentic replay, got %+v", est.Evaluator)
			}
			for id, tol := range contractBounds {
				a, b := run.Metrics[id].Value, est.Metrics[id].Value
				if !(a > 0) || !(b > 0) {
					t.Errorf("%s is not stated by both (replay %v, estimate %v)", id, a, b)
				} else if d := math.Abs(b/a - 1); d > tol {
					t.Errorf("%s is %.4g by estimate and %.4g by replay: %.1f percent apart, bound %.0f", id, b, a, 100*d, 100*tol)
				}
			}
		})
	}
}

// An agentic replay the reduced form cannot answer names the gap its cause falls into, as any other input does: a replay
// of a deployment with a KV offload tier is the offload gap, not an agentic one.
func TestAnAgenticReplayWithAKVOffloadTierNamesTheOffloadGap(t *testing.T) {
	if testing.Short() {
		t.Skip("the case runs replay and estimate")
	}
	src, err := os.ReadFile("../testdata/scenarios/deepseek-v4.1-flash-h100-tp8-dspark5.yaml")
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	doc := strings.Replace(string(src), "cost-model-memory]", "cost-model-memory, cost-model-offload-tiers]", 1) + "\noffload:\n  connector: OffloadingConnector\n  spec: TieringOffloadingSpec\n  eviction_policy: lru\n  tiers:\n" +
		"    - tier: cpu_dram\n      bytes: 549755813888\n"
	if err := os.WriteFile(filepath.Join(dir, "offload.yaml"), []byte(doc), 0o644); err != nil {
		t.Fatal(err)
	}
	args := agenticLegArgs(t, "agentx-mvp", 3, dir, "offload.yaml")
	if _, runErr, err := blisLeg(t, "replay", args...); err != nil {
		t.Fatalf("replay refuses the case: %s", fatalCause(runErr))
	}
	out, errOut, err := blisLeg(t, "estimate", args...)
	if err != nil {
		t.Fatalf("replay answers and estimate refuses: %s", fatalCause(errOut))
	}
	ev := parseResult(t, out).Evaluator
	if ev == nil || ev.Form == result.FormReduced {
		t.Fatalf("a reduced form answered a KV offload tier: %+v", ev)
	}
	if g := openGapNamed(errOut); g != gapKVOffload || !strings.Contains(ev.Path, "open gap "+gapKVOffload) {
		t.Errorf("want the open gap %s (stderr names %q, path %q)", gapKVOffload, g, ev.Path)
	}
}
