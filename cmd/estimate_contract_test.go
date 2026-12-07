package cmd

// The estimate contract (design §8.12, goal ZF): estimate has exactly run's and replay's coverage, by
// design. For every workload preset in the catalog (substrate/catalog/workloads), on each engine and a
// representative set of models and chips:
//
//   - where run (or replay) answers, estimate answers by a reduced form, with run's event loop replaced by
//     a stub that panics if it is called, so no answer can come from a fallback; its headline figures are
//     run's within the reduced form's registered bounds;
//   - where run refuses, estimate refuses with the same cause.
//
// The only exception is an open gap (estimate_gaps.go): a regime with no reduced form yet, which estimate names
// rather than answer wrongly. The test registers the gap each case falls into and reports it in its log, never
// skipping it silently; a gap that closes, or a case that falls into a gap not registered for it, fails. There are
// no parity gaps: a reduced answer outside the bounds fails. Every preset here is one engine instance; the router
// and autoscaler gaps concern only multi-instance deployments, which are out of this matrix's scope.
// The matrix is keyed on the catalog's preset files, so a preset added to the catalog joins it.

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/internal/substratedata"
	"github.com/inference-sim/inference-sim/sim/cluster"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
)

// estimateLoopStubEnv, set in an estimate leg's environment, replaces run's event loop with a stub that panics.
const estimateLoopStubEnv = "BLIS_ESTIMATE_EVENT_LOOP_STUB"

// estimateLoopStubPanic is the stub's panic text.
const estimateLoopStubPanic = "estimate called run's event loop"

func init() {
	if os.Getenv(estimateLoopStubEnv) != "" {
		clusterEventLoop = func(*cluster.ClusterSimulator) error { panic(estimateLoopStubPanic) }
	}
}

// contractBounds are the reduced form's registered bounds against same-binary run or replay in the contract matrix:
// the relative difference of each headline figure.
var contractBounds = map[string]float64{"ttft_mean_ms": 0.35, "tpot_mean_ms": 0.15, "output_tok_s": 0.15}

// contractModel is one representative engine, model and chip of the matrix.
type contractModel struct{ engine, scenarios, scenario string }

var contractModels = []contractModel{
	{"vllm", "", "gpt-oss-120b-h100-fp4-vllm-tp2.yaml"},           // MoE, FP4, H100
	{"vllm", "", "llama-3.1-70b-instruct-b200-fp8-vllm-tp2.yaml"}, // dense, FP8, B200
	{"vllm", "", "deepseek-v4-pro-b200-fp4-vllm-tp8.yaml"},        // compressed attention MoE, B200
	{"sglang", "", "qwen3.5-397b-a17b-b200-fp8-sglang-tp4.yaml"},  // hybrid recurrent MoE, B200
	{"sglang", "", "deepseek-v3-h200-fp8-sglang-tp8.yaml"},        // MLA MoE, H200
	{"sglang", "", "glm-5-h200-fp8-sglang-tp8.yaml"},              // sparse-attention MoE, H200
}

// contractAgenticModels are the models the agentic presets run on: contexts long enough for the corpus slice.
var contractAgenticModels = []contractModel{
	{"vllm", "../testdata/scenarios", "deepseek-v4.1-flash-h100-tp8-dspark5.yaml"},
}

// contractExpectedGaps are the open gaps each case falls into today, by case name; a case not listed must answer by a
// reduced form. The list shrinks as gaps close, and is then empty.
var contractExpectedGaps = map[string]string{
	"agentx-constant-load-256k/vllm/deepseek-v4.1-flash-h100-tp8-dspark5":     "agentic",
	"agentx-constant-load-uncapped/vllm/deepseek-v4.1-flash-h100-tp8-dspark5": "agentic",
	"chatbot/sglang/deepseek-v3-h200-fp8-sglang-tp8/open":                     "open-loop-transient",
	"chatbot/vllm/deepseek-v4-pro-b200-fp4-vllm-tp8/open":                     "open-loop-transient",
	"chatbot/vllm/llama-3.1-70b-instruct-b200-fp8-vllm-tp2/open":              "open-loop-transient",
	"contentgen/sglang/deepseek-v3-h200-fp8-sglang-tp8/open":                  "open-loop-transient",
	"contentgen/sglang/qwen3.5-397b-a17b-b200-fp8-sglang-tp4/open":            "open-loop-transient",
	"contentgen/vllm/deepseek-v4-pro-b200-fp4-vllm-tp8/open":                  "open-loop-transient",
	"contentgen/vllm/gpt-oss-120b-h100-fp4-vllm-tp2/open":                     "open-loop-transient",
	"contentgen/vllm/llama-3.1-70b-instruct-b200-fp8-vllm-tp2/open":           "open-loop-transient",
	"multidoc/sglang/deepseek-v3-h200-fp8-sglang-tp8/open":                    "deadline",
	"multidoc/sglang/qwen3.5-397b-a17b-b200-fp8-sglang-tp4/open":              "open-loop-transient",
	"multidoc/vllm/deepseek-v4-pro-b200-fp4-vllm-tp8/open":                    "deadline",
	"multidoc/vllm/gpt-oss-120b-h100-fp4-vllm-tp2/open":                       "open-loop-transient",
	"multidoc/vllm/llama-3.1-70b-instruct-b200-fp8-vllm-tp2/open":             "open-loop-transient",
	"sharegpt/sglang/deepseek-v3-h200-fp8-sglang-tp8/open":                    "open-loop-transient",
	"sharegpt/vllm/deepseek-v4-pro-b200-fp4-vllm-tp8/open":                    "open-loop-transient",
	"sharegpt/vllm/llama-3.1-70b-instruct-b200-fp8-vllm-tp2/open":             "open-loop-transient",
	"summarization/sglang/deepseek-v3-h200-fp8-sglang-tp8/open":               "open-loop-transient",
	"summarization/sglang/qwen3.5-397b-a17b-b200-fp8-sglang-tp4/open":         "open-loop-transient",
	"summarization/vllm/deepseek-v4-pro-b200-fp4-vllm-tp8/open":               "open-loop-transient",
	"summarization/vllm/gpt-oss-120b-h100-fp4-vllm-tp2/open":                  "open-loop-transient",
	"summarization/vllm/llama-3.1-70b-instruct-b200-fp8-vllm-tp2/open":        "open-loop-transient",
}

// presetKind says how a catalog preset is invoked: a length shape (--workload), a client protocol (a workload
// specification naming it) or an agentic replay (a workload specification naming it, over a corpus).
func presetKind(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, l := range strings.Split(string(b), "\n") {
		switch {
		case strings.HasPrefix(l, "protocol:"):
			return "protocol"
		case strings.HasPrefix(l, "replay:"):
			return "agentic"
		}
	}
	return "shape"
}

type contractCase struct {
	name, verb string
	args       []string
}

func contractCases(t *testing.T) []contractCase {
	t.Helper()
	root, err := substratedata.Dir()
	if err != nil {
		t.Fatal(err)
	}
	files, err := filepath.Glob(filepath.Join(root, "catalog", "workloads", "*.yaml"))
	if err != nil || len(files) == 0 {
		t.Fatalf("no catalog workload presets: %v", err)
	}
	sort.Strings(files)
	dir := t.TempDir()
	var out []contractCase
	for _, f := range files {
		preset := strings.TrimSuffix(filepath.Base(f), ".yaml")
		kind := presetKind(t, f)
		models := contractModels
		if kind == "agentic" {
			models = contractAgenticModels
		}
		for _, m := range models {
			base := []string{"--scenario", m.scenario}
			if m.scenarios != "" {
				base = append([]string{"--scenarios", m.scenarios}, base...)
			}
			name := fmt.Sprintf("%s/%s/%s", preset, m.engine, strings.TrimSuffix(m.scenario, ".yaml"))
			switch kind {
			case "shape":
				out = append(out,
					contractCase{name + "/closed", "run", append(append([]string{}, base...), "--workload", preset, "--concurrency", "8", "--num-requests", "64", "--seed", "3")},
					contractCase{name + "/open", "run", append(append([]string{}, base...), "--workload", preset, "--rate", "4", "--num-requests", "64", "--seed", "3")})
			case "protocol":
				spec := filepath.Join(dir, preset+".yaml")
				doc := fmt.Sprintf("version: \"2\"\nseed: 3\nprotocol: %s\nnum_requests: 64\nclients:\n  - id: c\n    concurrency: 8\n"+
					"    input_distribution: {type: constant, params: {value: 1024}}\n    output_distribution: {type: constant, params: {value: 256}}\n", preset)
				if err := os.WriteFile(spec, []byte(doc), 0o644); err != nil {
					t.Fatal(err)
				}
				out = append(out, contractCase{name, "run", append(append([]string{}, base...), "--workload-spec", spec)})
			case "agentic":
				spec := filepath.Join(dir, preset+".yaml")
				if err := os.WriteFile(spec, []byte("workload: "+preset+"\nconcurrency: 3\nbenchmark_duration_s: 900\n"), 0o644); err != nil {
					t.Fatal(err)
				}
				scen := "inferencex-agentx-mvp"
				if strings.Contains(preset, "constant-load") {
					scen = "aiperf-constant-load"
				}
				out = append(out, contractCase{name, "replay", append(append([]string{}, base...), "--workload-spec", spec,
					"--speculative-acceptance-rate", "0.502", "--agentic-scenario", scen, "--corpus", agentXSlice,
					"--corpus-sha256", agentXSliceSHA(t), "--benchmark-duration", "900s", "--max-context-length", "max_model_len")})
			}
		}
	}
	return out
}

// estimateLegStubbed runs `blis estimate` with run's event loop replaced by the panicking stub, in that leg alone.
func estimateLegStubbed(t *testing.T, args []string) (string, string, error) {
	t.Helper()
	return blisLegEnv(t, []string{estimateLoopStubEnv + "=1"}, "estimate", args...)
}

// openGapNamed is the open gap an estimate's stderr names (its warning), or "".
func openGapNamed(stderr string) string {
	const mark = "estimate: open gap "
	i := strings.Index(stderr, mark)
	if i < 0 {
		return ""
	}
	rest := stderr[i+len(mark):]
	if j := strings.IndexAny(rest, " \""); j >= 0 {
		return rest[:j]
	}
	return rest
}

// The contract: whatever run or replay answers, estimate answers by a reduced form without run's event loop; what run
// refuses, estimate refuses with the same cause.
func TestEstimateAnswersWhatRunAnswersByTheReducedForm(t *testing.T) {
	if testing.Short() {
		t.Skip("the estimate contract matrix runs every catalog preset on each engine")
	}
	var gaps []string
	for _, c := range contractCases(t) {
		runOut, runErr, e1 := blisLeg(t, c.verb, c.args...)
		estOut, estErr, e2 := estimateLegStubbed(t, c.args)
		wantGap := contractExpectedGaps[c.name]
		switch {
		case e1 != nil:
			if e2 == nil {
				t.Errorf("%s: %s refused (%s) and estimate answered", c.name, c.verb, fatalCause(runErr))
			} else if a, b := fatalCause(runErr), fatalCause(estErr); a != b {
				t.Errorf("%s: the causes differ\n%s: %s\nestimate: %s", c.name, c.verb, a, b)
			}
			continue
		case strings.Contains(estErr, estimateLoopStubPanic):
			if g := openGapNamed(estErr); g != "" && g == wantGap {
				gaps = append(gaps, c.name+": "+g)
				continue
			} else if g != "" {
				t.Errorf("%s: estimate fell into the open gap %s, which is not registered for this case (registered: %q)", c.name, g, wantGap)
				continue
			}
			t.Errorf("%s: estimate called run's event loop (a fallback):\n%s", c.name, lastLines(estErr, 4))
			continue
		case e2 != nil:
			t.Errorf("%s: %s answers and estimate refused: %s", c.name, c.verb, fatalCause(estErr))
			continue
		}
		if wantGap != "" {
			t.Errorf("%s: the open gap %s is registered for this case, but estimate answered it by the reduced form: remove it", c.name, wantGap)
		}
		est, run := parseResult(t, estOut), parseResult(t, runOut)
		if ev := est.Evaluator; ev == nil || ev.Form != result.FormReduced {
			t.Errorf("%s: want the reduced form, got %+v", c.name, est.Evaluator)
			continue
		}
		// No parity gap is registered: a wrong fast answer fails here. A regime the form cannot answer right names its cause
		// (an open gap) instead of answering.
		for _, id := range []string{"ttft_mean_ms", "tpot_mean_ms", "output_tok_s"} {
			tol := contractBounds[id]
			a, okA := run.Metrics[id]
			b, okB := est.Metrics[id]
			if !okA || !okB || a.Value <= 0 {
				t.Errorf("%s: %s is not stated by both (%s %v, estimate %v)", c.name, id, c.verb, okA, okB)
				continue
			}
			if math.Abs(b.Value/a.Value-1) > tol {
				t.Errorf("%s: %s is %.4g by estimate and %.4g by %s (more than %.0f percent apart)", c.name, id, b.Value, a.Value, c.verb, 100*tol)
			}
		}
	}
	for _, g := range gaps {
		t.Logf("open gap: %s", g)
	}
}
