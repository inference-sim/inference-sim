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
	// A speculating engine's short open loop: the trajectory form is 12 to 31 percent off in time per output token there.
	"short-open/readme-example":  gapOpenLoopTransient,
	"short-closed/16-clients-16": gapClosedLoopShort,
	"short-closed/64-clients-8":  gapClosedLoopShort,
	"short-closed/16-clients-47": gapClosedLoopShort,
	"horizon/16-clients-3s":      gapHorizon,
}

// contractShortLoops are loops too short for the steady form, each beside the answer the contract requires: a reduced answer in
// bounds (the trajectory form, for an open loop) or its named gap. The scenario directories are relative to this package.
func contractShortLoops() []contractCase {
	gpt := []string{"--scenarios", "../testdata/bytegate/scenarios", "--scenario", "gpt-oss-120b-h100-fp4-vllm-tp2.yaml"}
	with := func(base []string, rest ...string) []string { return append(append([]string{}, base...), rest...) }
	return []contractCase{
		{"short-open/gpt-oss-rate10-n64", "run", with(gpt, "--rate", "10", "--num-requests", "64", "--seed", "3")},
		{"short-open/gpt-oss-rate10-n100", "run", with(gpt, "--rate", "10", "--num-requests", "100", "--seed", "3")},
		{"short-open/readme-example", "run", []string{"--scenarios", "../examplescenarios", "--scenario", "deepseek-v4.1-flash-h100-tp8-dspark5.yaml",
			"--rate", "10", "--num-requests", "100"}},
		{"short-closed/16-clients-16", "run", with(gpt, "--concurrency", "16", "--num-requests", "16", "--seed", "3")},
		{"short-closed/64-clients-8", "run", with(gpt, "--concurrency", "64", "--num-requests", "8", "--seed", "3")},
		{"short-closed/16-clients-47", "run", with(gpt, "--concurrency", "16", "--num-requests", "47", "--seed", "3")},
		{"short-closed/16-clients-48", "run", with(gpt, "--concurrency", "16", "--num-requests", "48", "--seed", "3")},
		{"horizon/16-clients-3s", "run", with(gpt, "--concurrency", "16", "--num-requests", "160", "--horizon", "3000000", "--seed", "3")},
		{"horizon/16-clients-8s", "run", with(gpt, "--concurrency", "16", "--num-requests", "160", "--horizon", "8000000", "--seed", "3")},
	}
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
	for _, c := range append(contractCases(t), contractShortLoops()...) {
		c := c
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			// Each leg already re-execs into its own OS subprocess (blisLegEnv) with its own
			// captured stdout/stderr; the scenario/catalog/registry directories it reads are
			// shared but read-only, and contractCases already wrote every case's spec file
			// before any subtest started. So the run leg and the estimate leg below, and every
			// case alongside this one, are independent.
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
				return
			case strings.Contains(estErr, estimateLoopStubPanic):
				if g := openGapNamed(estErr); g != "" && g == wantGap {
					t.Logf("open gap: %s: %s", c.name, g)
					return
				} else if g != "" {
					t.Errorf("%s: estimate fell into the open gap %s, which is not registered for this case (registered: %q)", c.name, g, wantGap)
					return
				}
				t.Errorf("%s: estimate called run's event loop (a fallback):\n%s", c.name, lastLines(estErr, 4))
				return
			case e2 != nil:
				t.Errorf("%s: %s answers and estimate refused: %s", c.name, c.verb, fatalCause(estErr))
				return
			}
			if wantGap != "" {
				t.Errorf("%s: the open gap %s is registered for this case, but estimate answered it by the reduced form: remove it", c.name, wantGap)
			}
			checkReducedWithinBounds(t, c, runOut, estOut)
		})
	}
}

// checkReducedWithinBounds fails the test unless estimate's Result states the reduced form and its headline figures are run's (or
// replay's) within the registered bounds. No parity gap is registered: a wrong fast answer fails here. A regime the form cannot
// answer right names its cause (an open gap) instead of answering.
func checkReducedWithinBounds(t *testing.T, c contractCase, runOut, estOut string) {
	t.Helper()
	for _, e := range reducedBoundsErrors(t, c, runOut, estOut) {
		t.Error(e)
	}
}

// reducedBoundsErrors says how a case's estimate fails the contract: not answered by the reduced form, a headline figure
// missing from either Result, or a figure outside its bound against run. Nothing when the case holds.
func reducedBoundsErrors(t *testing.T, c contractCase, runOut, estOut string) []string {
	t.Helper()
	est, run := parseResult(t, estOut), parseResult(t, runOut)
	if ev := est.Evaluator; ev == nil || ev.Form != result.FormReduced {
		return []string{fmt.Sprintf("%s: want the reduced form, got %+v", c.name, est.Evaluator)}
	}
	var errs []string
	for _, id := range []string{"ttft_mean_ms", "tpot_mean_ms", "output_tok_s"} {
		tol := contractBounds[id]
		a, okA := run.Metrics[id]
		b, okB := est.Metrics[id]
		if !okA || !okB || a.Value <= 0 {
			errs = append(errs, fmt.Sprintf("%s: %s is not stated by both (%s %v, estimate %v)", c.name, id, c.verb, okA, okB))
			continue
		}
		if math.Abs(b.Value/a.Value-1) > tol {
			errs = append(errs, fmt.Sprintf("%s: %s is %.4g by estimate and %.4g by %s (more than %.0f percent apart)", c.name, id, b.Value, a.Value, c.verb, 100*tol))
		}
	}
	return errs
}

// estimateOutOfBoundsFile lists the contract cases known to answer outside contractBounds, with each one's measured error
// and cause. It may only shrink (internal/ratchetcheck holds it to the pull request's base).
const estimateOutOfBoundsFile = "testdata/estimate-out-of-bounds.list"

func readEstimateOutOfBounds(t *testing.T) map[string]bool {
	t.Helper()
	b, err := os.ReadFile(estimateOutOfBoundsFile)
	if err != nil {
		t.Fatal(err)
	}
	out := map[string]bool{}
	for _, line := range strings.Split(string(b), "\n") {
		if line = strings.TrimSpace(line); line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		key, _, _ := strings.Cut(line, " # ")
		out[strings.TrimSpace(key)] = true
	}
	return out
}

// The README's estimate example (a speculating compressed-attention model whose 8192-token budget holds a dozen prompts a step)
// answers a closed loop by the reduced form, within the bounds against run at each client count from 8 to 128, except the cases
// estimateOutOfBoundsFile lists with their measured error and cause. The prefill path takes the prompts waiting together, so a
// prompt queues only behind load beyond the path's packed capacity, and a step carries the chunks that arrive in it at the price
// the engine gives a step of that many. A case outside the bounds and not listed fails; a listed case back inside fails until its
// line is deleted.
func TestEstimateClosedLoopsOnTheReadmeScenarioAreWithinBounds(t *testing.T) {
	if testing.Short() {
		t.Skip("runs run and estimate on a scenario")
	}
	listed := readEstimateOutOfBounds(t)
	base := []string{"--scenarios", "../examplescenarios", "--scenario", "deepseek-v4.1-flash-h100-tp8-dspark5.yaml"}
	for _, k := range []struct{ clients, requests string }{{"1", "50"}, {"2", "100"}, {"4", "200"}, {"8", "400"}, {"16", "800"}, {"32", "1600"}, {"64", "640"}, {"128", "6400"}} {
		c := contractCase{"readme-closed/" + k.clients + "-clients", "run", append(append([]string{}, base...), "--concurrency", k.clients, "--num-requests", k.requests)}
		runOut, runErr, err := blisLeg(t, c.verb, c.args...)
		if err != nil {
			t.Fatalf("%s: run refused: %s", c.name, fatalCause(runErr))
		}
		estOut, estErr, err := estimateLegStubbed(t, c.args)
		if err != nil {
			t.Fatalf("%s: estimate failed: %s", c.name, fatalCause(estErr))
		}
		errs := reducedBoundsErrors(t, c, runOut, estOut)
		switch {
		case len(errs) > 0 && !listed[c.name]:
			for _, e := range errs {
				t.Error(e)
			}
		case len(errs) > 0:
			t.Logf("%s: listed in %s: %s", c.name, estimateOutOfBoundsFile, strings.Join(errs, "; "))
		case listed[c.name]:
			t.Errorf("%s is listed in %s but is now within the bounds; delete its line", c.name, estimateOutOfBoundsFile)
		}
	}
}

// writeCauseTrace writes a trace of n rows (header and data files) for the workload-input cases below: row(i) gives the
// columns request_id..status in the order of the data file's header, less the leading request_id.
func writeCauseTrace(t *testing.T, n int, row func(i int) string) (header, data string) {
	t.Helper()
	dir := t.TempDir()
	var b strings.Builder
	b.WriteString("request_id,client_id,tenant_id,slo_class,session_id,round_index,prefix_group,prefix_length,streaming,input_tokens,output_tokens," +
		"text_tokens,image_tokens,audio_tokens,video_tokens,reason_ratio,model,deadline_us,arrival_time_us,first_chunk_time_us,last_chunk_time_us,status,think_time_us\n")
	for i := 0; i < n; i++ {
		fmt.Fprintf(&b, "%d,%s\n", i, row(i))
	}
	header, data = filepath.Join(dir, "t.yaml"), filepath.Join(dir, "t.csv")
	if err := os.WriteFile(header, []byte("trace_version: 4\ntime_unit: microseconds\nmode: generated\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(data, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	return header, data
}

// A workload input that run or replay answers is never refused by estimate: the reduced form answers it, or the input
// falls into a named open gap (the event loop answers it, and the Result's evaluator path names the gap). The inputs
// here reach the reduced path's workload branches: a prefix, think time, a shared prefix, sessions with rounds, a deadline
// no later than the arrival, and multimodal input. Each is a regime run answers that estimate has no reduced form for yet,
// so each names its open gap; a case that gains a reduced form must leave this table.
func TestEstimateNeverRefusesAWorkloadInputRunAnswers(t *testing.T) {
	if testing.Short() {
		t.Skip("each case runs run or replay and estimate")
	}
	gen := func(extra ...string) []string {
		return append([]string{"--scenario", estDenseScenario, "--num-requests", "20", "--seed", "3"}, extra...)
	}
	traceArgs := func(n int, row func(int) string, extra ...string) []string {
		h, d := writeCauseTrace(t, n, row)
		return append([]string{"--scenario", estDenseScenario, "--trace-header", h, "--trace-data", d}, extra...)
	}
	// request_id is the row's first column; client..status follow, with the columns the case sets.
	plain := func(i int, session string, round int, group string, plen, in int, mm string, deadline, arrival int64, think string) string {
		return fmt.Sprintf("bench,,,%s,%d,%s,%d,true,%d,64,%s,0,,%d,%d,0,0,ok,%s", session, round, group, plen, in, mm, deadline, arrival, think)
	}
	accH, accD := writeAccumulateCorpus(t)
	cases := []struct {
		name, verb, gap string
		args            []string
	}{
		{"sessions that accumulate their context at recorded arrivals", "replay", gapSessionAccumulate,
			[]string{"--scenario", estDenseScenario, "--trace-header", accH, "--trace-data", accD, "--session-mode", "fixed-accumulate"}},
		{"a prefix, closed loop", "run", gapClientFeatures, gen("--concurrency", "8", "--prefix-tokens", "2048")},
		{"a prefix, open loop", "run", gapClientFeatures, gen("--rate", "8", "--prefix-tokens", "2048")},
		{"think time", "run", gapThinkTime, gen("--concurrency", "8", "--think-time-ms", "50")},
		{"a shared-prefix trace", "replay", gapSharedPrefix, traceArgs(20, func(i int) string {
			return plain(i, fmt.Sprintf("s%d", i), 0, "g", 128, 512, "0,0,0,0", 0, 0, "")
		}, "--session-mode", "fixed")},
		{"a trace of sessions with rounds", "replay", gapSessionRounds, traceArgs(24, func(i int) string {
			return plain(i, fmt.Sprintf("s%d", i/3), i%3, "", 0, 512, "0,0,0,0", 0, 0, "")
		}, "--session-mode", "closed-loop", "--concurrent-sessions", "4")},
		{"a trace whose deadline is its arrival", "replay", gapExpiredDeadline, traceArgs(20, func(i int) string {
			return plain(i, fmt.Sprintf("s%d", i), 0, "", 0, 512, "0,0,0,0", 1000, 1000, "")
		}, "--session-mode", "fixed")},
		{"a multimodal trace", "replay", gapMultimodal, traceArgs(20, func(i int) string {
			return plain(i, fmt.Sprintf("s%d", i), 0, "", 0, 512, "256,256,0,0", 0, 0, "")
		}, "--session-mode", "fixed")},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if _, runErr, err := blisLeg(t, c.verb, c.args...); err != nil {
				t.Fatalf("the case is not one %s answers (%s)", c.verb, fatalCause(runErr))
			}
			out, errOut, err := blisLeg(t, "estimate", c.args...)
			if err != nil {
				t.Fatalf("%s answers and estimate refuses: %s", c.verb, fatalCause(errOut))
			}
			ev := parseResult(t, out).Evaluator
			if ev == nil {
				t.Fatal("the Result states no evaluator")
			}
			if ev.Form == result.FormReduced {
				t.Fatalf("a reduced form now answers this input: remove its open gap %s from this case", c.gap)
			}
			if g := openGapNamed(errOut); g != c.gap || !strings.Contains(ev.Path, "open gap "+c.gap) {
				t.Errorf("want the open gap %s (stderr %q, path %q)", c.gap, openGapNamed(errOut), ev.Path)
			}
		})
	}
}

// A short open loop the trajectory form answers states that form's own running set and names the form in its path: the steady
// solution's running set (which the trajectory never reaches) and its fixed-point path would misdescribe the answer.
func TestEstimateShortOpenLoopStatesTheTrajectoryItAnswersBy(t *testing.T) {
	if testing.Short() {
		t.Skip("runs estimate on a scenario")
	}
	args := []string{"--scenarios", "../testdata/bytegate/scenarios", "--scenario", estDenseScenario, "--rate", "10", "--num-requests", "64", "--seed", "3"}
	ev := legResult(t, "estimate", args).Evaluator
	if ev == nil || ev.Form != result.FormReduced {
		t.Fatalf("want the reduced form, got %+v", ev)
	}
	if !strings.Contains(ev.Path, "trajectory form") || strings.Contains(ev.Path, "fixed point of Little's law") {
		t.Errorf("the path does not name the trajectory form: %q", ev.Path)
	}
	// 64 requests cannot hold more than 64 in service; the steady solution at this rate holds about 112.
	if run := ev.Summary["running"]; !(run > 0 && run < 64) {
		t.Errorf("running %.1f: want the trajectory's own running set, fewer than the 64 requests", run)
	}
}
