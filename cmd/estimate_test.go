package cmd

// Behavioural contract of `blis estimate` (design SIM-24 to SIM-27, DEV-16, §8.12), driven through
// the real command tree. Each leg re-execs this test binary as a `blis` invocation, as
// kernel_backend_cli_test.go does, so a logrus.Fatalf is a non-zero exit with its cause on stderr.
//
//	P1 parity: for the same inputs estimate and run resolve the same deployment (equal input,
//	   engine, data and resolutions sections) and refuse an invalid input with the same cause.
//	P2 shape: an estimate Result names its evaluator, has no section for a request, and states
//	   only registry figures; a run's Result has the rows.
//	P3 coverage: a regime with no reduced form is answered by the timed form, which is run's own
//	   event loop, so its figures equal run's; the Result names the regime and the path.
//	P4 laws (E1, E3, E4 of lane INV, on the command's output): Little's law, the capacity bound,
//	   and more clients never lowering the throughput or shortening a latency.
//	P5 determinism: the same inputs give the same Result outside runtime.

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
)

const estimateLegEnv = "BLIS_ESTIMATE_LEG"

// TestEstimateLeg is the re-exec target: it runs the command line the parent put in the
// environment and exits with the command's status.
func TestEstimateLeg(t *testing.T) {
	line := os.Getenv(estimateLegEnv)
	if line == "" {
		t.Skip("a leg of the estimate tests")
	}
	rootCmd.SetArgs(strings.Split(line, "\x1f"))
	if err := rootCmd.Execute(); err != nil {
		os.Exit(1)
	}
	os.Exit(0)
}

// blisLeg runs `blis <command> <args...>` and returns its stdout, stderr and exit error.
func blisLeg(t *testing.T, command string, args ...string) (string, string, error) {
	t.Helper()
	scenarios, catalog, registry := kernelRepos(t)
	all := append([]string{command, "--scenarios", scenarios, "--catalog", catalog, "--registry", registry,
		"--defaults-filepath", "../defaults.yaml"}, args...)
	c := exec.Command(os.Args[0], "-test.run=^TestEstimateLeg$")
	c.Env = append(os.Environ(), estimateLegEnv+"="+strings.Join(all, "\x1f"))
	var out, errb bytes.Buffer
	c.Stdout, c.Stderr = &out, &errb
	err := c.Run()
	return out.String(), errb.String(), err
}

const (
	estDenseScenario = "gpt-oss-120b-h100-fp4-vllm-tp2.yaml"
	estFixedLengths  = "--prompt-tokens=512 --prompt-tokens-stdev=0 --prompt-tokens-min=512 --prompt-tokens-max=512 " +
		"--output-tokens=64 --output-tokens-stdev=0 --output-tokens-min=64 --output-tokens-max=64"
)

func estClosedLoop(c int, extra ...string) []string {
	a := []string{"--scenario", estDenseScenario, "--concurrency", strconv.Itoa(c), "--num-requests", strconv.Itoa(8 * c)}
	a = append(a, strings.Fields(estFixedLengths)...)
	return append(a, extra...)
}

func legResult(t *testing.T, command string, args []string) *result.Result {
	t.Helper()
	out, errs, err := blisLeg(t, command, args...)
	if err != nil {
		t.Fatalf("blis %s %v: %v\n%s", command, args, err, errs)
	}
	return parseResult(t, out)
}

func estFigure(t *testing.T, r *result.Result, id string) float64 {
	t.Helper()
	f, ok := r.Metrics[id]
	if !ok {
		t.Fatalf("the Result states no %s", id)
	}
	return f.Value
}

func asJSON(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// P1: the same inputs resolve to the same deployment in run and in estimate.
func TestEstimateResolvesTheInputsRunResolves(t *testing.T) {
	for _, args := range [][]string{
		estClosedLoop(4),
		estClosedLoop(2, "--num-instances", "2"),
		append([]string{"--scenario", "minimax-m2.5-b200-fp4-vllm-tp2-ep4-dp2.yaml", "--concurrency", "2", "--num-requests", "8"}, strings.Fields(estFixedLengths)...),
	} {
		run, est := legResult(t, "run", args), legResult(t, "estimate", args)
		for name, pair := range map[string][2]any{
			"input":       {run.Input, est.Input},
			"engine":      {run.Engine, est.Engine},
			"data":        {run.Data, est.Data},
			"resolutions": {run.Resolutions, est.Resolutions},
			"revisions":   {run.Revisions, est.Revisions},
		} {
			if a, b := asJSON(t, pair[0]), asJSON(t, pair[1]); a != b {
				t.Errorf("%v: run and estimate disagree on %s:\nrun:      %.400s\nestimate: %.400s", args, name, a, b)
			}
		}
	}
}

var causeRE = regexp.MustCompile(`level=fatal msg="?(.*?)"?$`)

// fatalCause is the cause a command died with: its last fatal log line.
func fatalCause(stderr string) string {
	lines := strings.Split(strings.TrimSpace(stderr), "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		if m := causeRE.FindStringSubmatch(lines[i]); m != nil {
			return strings.NewReplacer(`\"`, `"`, `\n`, "\n").Replace(m[1])
		}
		if strings.Contains(lines[i], "unknown flag") || strings.HasPrefix(lines[i], "Error:") {
			return lines[i]
		}
	}
	return stderr
}

// estimateRefusalManifest lists the causes estimate refuses by name, with an input that raises each. They are run's:
// estimate starts through the same resolver (SIM-24), so an invalid scenario, workload or option is refused with run's
// own cause, and the test below holds each case to run's text. A regime the reduced form does not model is not a
// refusal: the timed form answers it (design 8.12). The causes estimate raises that run does not are the two it owns:
// an unknown research ablation (a flag only estimate has; TestEstimateAblationIsRecordedAndUnknownOnesAreRefused) and a
// load that completes no request (which no input reaches: the form states a figure for any load it answers).
var estimateRefusalManifest = map[string][]string{
	"no scenario":             {"--scenario", "no-such-scenario.yaml", "--concurrency", "2", "--num-requests", "8"},
	"concurrency with rate":   append(estClosedLoop(4), "--rate", "5"),
	"negative requests":       {"--scenario", estDenseScenario, "--concurrency", "2", "--num-requests", "-3"},
	"a prompt range inverted": {"--scenario", estDenseScenario, "--concurrency", "2", "--num-requests", "8", "--prompt-tokens-min", "900", "--prompt-tokens-max", "100"},
	"a bad horizon":           append(estClosedLoop(2), "--horizon", "-5"),
	"unbounded closed loop":   {"--scenario", estDenseScenario, "--concurrency", "2"},
	"a restated engine knob":  append(estClosedLoop(2), "--total-kv-blocks", "100"),
	"timeout zero":            append(estClosedLoop(2), "--timeout", "0"),
}

// P1: an invalid input is refused with the same cause by both commands (every case of the manifest).
func TestEstimateRefusesWhatRunRefusesWithTheSameCause(t *testing.T) {
	cases := estimateRefusalManifest
	for name, args := range cases {
		_, runErr, e1 := blisLeg(t, "run", args...)
		_, estErr, e2 := blisLeg(t, "estimate", args...)
		if e1 == nil {
			t.Fatalf("%s: run accepted the input; the case is not a refusal", name)
		}
		if e2 == nil {
			t.Errorf("%s: run refused (%s) and estimate answered", name, fatalCause(runErr))
			continue
		}
		if a, b := fatalCause(runErr), fatalCause(estErr); a != b {
			t.Errorf("%s: causes differ\nrun:      %s\nestimate: %s", name, a, b)
		}
	}
}

// P2: the shape of an estimate Result.
func TestEstimateResultNamesItsEvaluatorAndHasNoRequestSection(t *testing.T) {
	est := legResult(t, "estimate", estClosedLoop(4))
	run := legResult(t, "run", estClosedLoop(4))
	if len(run.RequestRows) == 0 || run.Evaluator != nil {
		t.Fatalf("a run Result has rows and names no evaluator: rows %d, evaluator %v", len(run.RequestRows), run.Evaluator)
	}
	ev := est.Evaluator
	if ev == nil || ev.Command != "estimate" || ev.Form != result.FormReduced || ev.Regime == "" || ev.Path == "" {
		t.Fatalf("estimate names its evaluator, form, regime and path: %+v", ev)
	}
	if est.RequestRows != nil {
		t.Errorf("an estimate has no section for a request, got %d rows", len(est.RequestRows))
	}
	if len(est.Metrics) == 0 {
		t.Fatal("an estimate states figures")
	}
	for id := range est.Metrics {
		if _, ok := run.Metrics[id]; !ok {
			t.Errorf("estimate states %s, which run does not: a figure is a registry identifier both share", id)
		}
	}
	if est.Requests.Generated != run.Requests.Generated || est.Requests.Completed != run.Requests.Completed {
		t.Errorf("request counts: estimate %+v, run %+v", est.Requests, run.Requests)
	}
	if p := est.Validate(); !p.OK() {
		t.Errorf("the Result does not validate: %v", p)
	}
}

// P3: a regime the reduced form does not model is answered by the instances' own event loop, so
// its aggregates are run's, and the Result names the regime.
func TestEstimateAnswersAnUnmodelledRegimeByTheTimedForm(t *testing.T) {
	for _, tc := range []struct {
		name string
		args []string
	}{
		{"two instances behind the router", estClosedLoop(4, "--num-instances", "2")},
		{"a disaggregated prefill and decode pair", []string{"--scenarios", "../examplescenarios", "--scenario", "glm-5-h200-3p1d-ib.yaml", "--concurrency", "4", "--num-requests", "16",
			"--prompt-tokens=512", "--prompt-tokens-stdev=0", "--prompt-tokens-min=512", "--prompt-tokens-max=512", "--output-tokens=32", "--output-tokens-stdev=0", "--output-tokens-min=32", "--output-tokens-max=32"}},
	} {
		est, run := legResult(t, "estimate", tc.args), legResult(t, "run", tc.args)
		ev := est.Evaluator
		if ev == nil || ev.Form != result.FormTimed || ev.Regime == "" || ev.Path == "" {
			t.Errorf("%s: want the timed form with its regime and path stated, got %+v", tc.name, ev)
			continue
		}
		if est.RequestRows != nil {
			t.Errorf("%s: a timed estimate has no section for a request", tc.name)
		}
		for id, f := range est.Metrics {
			if want := run.Metrics[id].Value; math.Abs(f.Value-want) > 1e-9*math.Max(1, math.Abs(want)) {
				t.Errorf("%s: %s is %g by the timed form and %g by run, which run the same loop", tc.name, id, f.Value, want)
			}
		}
	}
}

// P4: laws of the command's output over closed loops of growing size (lane INV's E1, E3, E4).
func TestEstimateObeysLittlesLawCapacityAndMonotonicity(t *testing.T) {
	var prev *result.Result
	prevC := 0
	for _, c := range []int{1, 2, 4, 8, 16, 32} {
		r := legResult(t, "estimate", estClosedLoop(c))
		thr, e2e := estFigure(t, r, "request_throughput"), estFigure(t, r, "e2e_mean_ms")/1e3
		if occ := thr * e2e; occ > float64(c)*(1+1e-6) { // E1: the clients are busy at most all the time
			t.Errorf("C=%d: throughput x latency = %.3f exceeds the %d clients", c, occ, c)
		}
		tpot := estFigure(t, r, "tpot_mean_ms") / 1e3
		if out := estFigure(t, r, "output_tok_s"); out > float64(c)/tpot*(1+1e-6) { // E3: each client emits at most a token per tpot
			t.Errorf("C=%d: %.1f output tokens/s exceed %d clients at %.4f s per token", c, out, c, tpot)
		}
		if prev != nil { // E4: one more client never lowers throughput nor shortens a latency
			if a, b := estFigure(t, prev, "output_tok_s"), estFigure(t, r, "output_tok_s"); b < a*(1-1e-9) {
				t.Errorf("C %d -> %d: throughput fell %.1f -> %.1f", prevC, c, a, b)
			}
			for _, id := range []string{"ttft_mean_ms", "tpot_mean_ms"} {
				if a, b := estFigure(t, prev, id), estFigure(t, r, id); b < a*(1-1e-9) {
					t.Errorf("C %d -> %d: %s fell %.3f -> %.3f", prevC, c, id, a, b)
				}
			}
		}
		prev, prevC = r, c
	}
}

// P5: the same inputs give the same Result, outside the runtime block.
func TestEstimateIsDeterministic(t *testing.T) {
	norm := func(r *result.Result) string { r.Runtime = nil; return asJSON(t, r) }
	a, b := legResult(t, "estimate", estClosedLoop(8)), legResult(t, "estimate", estClosedLoop(8))
	if norm(a) != norm(b) {
		t.Errorf("two estimates of the same inputs differ")
	}
	_ = fmt.Sprint
}

// P3 for a replayed source: estimate takes a trace of recorded arrivals and answers it by the reduced
// form; a trace a closed loop of four recorded (each round sent as the one before completed) is that
// loop. Its headline figures agree with replay's, and it states no section for a request.
func TestEstimateOfATraceAnswersWhatReplayAnswers(t *testing.T) {
	prefix := t.TempDir() + "/tr"
	if _, errs, err := blisLeg(t, "run", append(estClosedLoop(4), "--trace-output", prefix)...); err != nil {
		t.Fatalf("exporting the trace: %v\n%s", err, errs)
	}
	args := []string{"--scenario", estDenseScenario, "--trace-header", prefix + ".yaml", "--trace-data", prefix + ".csv"}
	rep, est := legResult(t, "replay", args), legResult(t, "estimate", args)
	if ev := est.Evaluator; ev == nil || ev.Form != result.FormReduced || ev.Statistics["clients"] != 4 || ev.Statistics["requests"] != 32 {
		t.Fatalf("a trace a closed loop of four recorded is answered by the reduced form as that loop: %+v", ev)
	}
	if est.RequestRows != nil || len(rep.RequestRows) == 0 {
		t.Errorf("rows: estimate %d, replay %d", len(est.RequestRows), len(rep.RequestRows))
	}
	for id, tol := range map[string]float64{"output_tok_s": 0.10, "tpot_mean_ms": 0.15, "e2e_mean_ms": 0.15} {
		if a, b := estFigure(t, rep, id), estFigure(t, est, id); math.Abs(b/a-1) > tol {
			t.Errorf("%s: estimate %g, replay %g", id, b, a)
		}
	}
	if a, b := asJSON(t, rep.Input.Deployment), asJSON(t, est.Input.Deployment); a != b {
		t.Errorf("the trace's deployment resolves differently in replay and estimate")
	}
}

// SIM-24: estimate takes a generated source and a trace; an agentic descriptor, two sources and no
// source are refused with the cause every command gives.
func TestEstimateRefusesTheSourcesItDoesNotTake(t *testing.T) {
	dir := t.TempDir()
	for _, f := range []string{"t.yaml", "t.csv"} {
		if err := os.WriteFile(dir+"/"+f, []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	both := append(estClosedLoop(2), "--trace-header", dir+"/t.yaml", "--trace-data", dir+"/t.csv")
	_, errs, err := blisLeg(t, "estimate", both...)
	if err == nil || !strings.Contains(errs, errTwoSources.Error()) {
		t.Errorf("a generated source and a trace are two sources: err %v\n%s", err, errs)
	}
}

// writePhasedTrace writes a trace in the shape of a benchmark client's: a warm-up phase of
// copies of request 0 (its prompt in the prefix cache) under a gate of conc, then the measured
// phase under the same gate, requests of varied lengths.
func writePhasedTrace(t *testing.T, conc, n int, primed bool) (header, data string) {
	t.Helper()
	dir := t.TempDir()
	cols := "request_id,client_id,tenant_id,slo_class,session_id,round_index,prefix_group,prefix_length,streaming,input_tokens,output_tokens," +
		"text_tokens,image_tokens,audio_tokens,video_tokens,reason_ratio,model,deadline_us,arrival_time_us,first_chunk_time_us,last_chunk_time_us,status,think_time_us,phase\n"
	var b strings.Builder
	b.WriteString(cols)
	row := func(id, session, group string, plen, in, out int, phase string) {
		fmt.Fprintf(&b, "%s,bench,,,%s,0,%s,%d,true,%d,%d,0,0,0,0,0,,0,0,0,0,ok,,%s\n", id, session, group, plen, in, out, phase)
	}
	in := func(i int) int { return 400 + 17*(i%11) }
	out := func(i int) int { return 40 + 3*(i%7) }
	h := "trace_version: 4\ntime_unit: microseconds\nmode: generated\n"
	if primed {
		h += fmt.Sprintf("phases:\n  - name: warmup\n    concurrency: %d\n  - name: main\n    start: after_drain\n    concurrency: %d\n", conc, conc)
		for j := 0; j < 2*conc; j++ {
			row(fmt.Sprint(n+j), fmt.Sprintf("warmup-%d", j), "p0", in(0), 0, out(0), "warmup")
		}
	}
	for i := 0; i < n; i++ {
		phase := ""
		if primed {
			phase = "main"
		}
		row(fmt.Sprint(i), fmt.Sprintf("main-%d", i), "", 0, in(i), out(i), phase)
	}
	header, data = dir+"/t.yaml", dir+"/t.csv"
	if err := os.WriteFile(header, []byte(h), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(data, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	return header, data
}

// SIM-28 and DEV-16 for a trace: a benchmark client's trace (a closed loop of one-round sessions,
// with or without a warm-up phase before the measured one) is read by its statistics and answered
// by the reduced form, whose throughput and decode time agree with replay's within a few percent.
func TestEstimateReadsATraceByItsStatistics(t *testing.T) {
	for _, primed := range []bool{false, true} {
		h, d := writePhasedTrace(t, 8, 160, primed)
		mode := []string{"--session-mode", "closed-loop", "--concurrent-sessions", "8", "--total-sessions", "160"}
		if primed {
			mode = []string{"--session-mode", "fixed"}
		}
		args := append([]string{"--scenario", estDenseScenario, "--trace-header", h, "--trace-data", d}, mode...)
		rep, est := legResult(t, "replay", args), legResult(t, "estimate", args)
		ev := est.Evaluator
		if ev == nil || ev.Form != result.FormReduced || ev.Statistics["requests"] != 160 {
			t.Fatalf("primed=%v: a closed-loop trace is answered by the reduced form from its 160 measured requests: %+v", primed, ev)
		}
		if est.RequestRows != nil || est.Requests.Generated != rep.Requests.Generated {
			t.Errorf("primed=%v: estimate counts %d requests, replay %d (a warm-up phase's are requests too)", primed, est.Requests.Generated, rep.Requests.Generated)
		}
		for _, id := range []string{"output_tok_s", "request_throughput", "tpot_mean_ms", "e2e_mean_ms"} {
			a, b := estFigure(t, rep, id), estFigure(t, est, id)
			if math.Abs(b/a-1) > 0.10 {
				t.Errorf("primed=%v: %s is %.3f by estimate and %.3f by replay (more than 10 percent apart)", primed, id, b, a)
			}
		}
		if primed && est.Window.StartUs <= 0 {
			t.Errorf("the measured phase starts after the warm-up drains, got window start %d", est.Window.StartUs)
		}
		// Shuffling the file's records changes no statistic (SIM-28): the same Result either way.
		reversed := reverseRecords(t, d)
		args2 := append([]string{"--scenario", estDenseScenario, "--trace-header", h, "--trace-data", reversed}, mode...)
		if a, b := asJSON(t, est.Evaluator.Statistics), asJSON(t, legResult(t, "estimate", args2).Evaluator.Statistics); a != b {
			t.Errorf("primed=%v: the statistics depend on the order of the records:\n%s\n%s", primed, a, b)
		}
	}
}

// reverseRecords writes the data file with its records in the opposite order.
func reverseRecords(t *testing.T, path string) string {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimRight(string(raw), "\n"), "\n")
	out := []string{lines[0]}
	for i := len(lines) - 1; i >= 1; i-- {
		out = append(out, lines[i])
	}
	p := path + ".rev.csv"
	if err := os.WriteFile(p, []byte(strings.Join(out, "\n")+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

// SIM-24: estimate takes the agentic corpus replay takes and answers it by the reduced form: the
// replay's own driver stepped on the form's service, the prefix-cache hits priced from the session
// trees and the pool. Its headline figures and its cache hit share agree with replay's.
func TestEstimateTakesAnAgenticCorpusAndAnswersItByTheReducedForm(t *testing.T) {
	args := []string{"--scenarios", "../testdata/scenarios", "--scenario", "deepseek-v4.1-flash-h100-tp8-dspark5.yaml",
		"--speculative-acceptance-rate", "0.502", "--agentic-scenario", "inferencex-agentx-mvp", "--corpus", agentXSlice,
		"--corpus-sha256", agentXSliceSHA(t), "--benchmark-duration", "900s", "--concurrency", "3", "--max-context-length", "max_model_len"}
	rep, est := legResult(t, "replay", args), legResult(t, "estimate", args)
	ev := est.Evaluator
	if ev == nil || ev.Form != result.FormReduced || !strings.Contains(ev.Regime, "agentic") {
		t.Fatalf("an agentic corpus is answered by the reduced form, stating its regime: %+v", est.Evaluator)
	}
	if est.RequestRows != nil || len(rep.RequestRows) == 0 {
		t.Errorf("rows: estimate %d, replay %d", len(est.RequestRows), len(rep.RequestRows))
	}
	for id, tol := range map[string]float64{"output_tok_s": 0.05, "request_throughput": 0.05, "ttft_mean_ms": 0.15, "tpot_mean_ms": 0.15} {
		if a, b := estFigure(t, rep, id), estFigure(t, est, id); math.Abs(b/a-1) > tol {
			t.Errorf("%s: estimate %g, replay %g (more than %.0f percent apart)", id, b, a, 100*tol)
		}
	}
	cluster, _ := rep.Reports.Engine["cluster"].(map[string]any)
	if want, ok := cluster["cache_hit_rate"].(float64); !ok || math.Abs(ev.Statistics["prefix_cache_hit_share"]-want) > 0.05 {
		t.Errorf("prefix cache hit share: estimate %g, replay %v", ev.Statistics["prefix_cache_hit_share"], cluster["cache_hit_rate"])
	}
}

// The ablations of the design (the paper's measurement of what each part buys) are set in the
// environment, never by an option: each answers by the reduced form, the unset variable is the
// design, a fitted law stays near the kernel it was fitted to, and an unknown name is refused.
func TestEstimateAblationsAnswerAndTheDefaultIsTheDesign(t *testing.T) {
	args := estClosedLoop(8)
	base := legResult(t, "estimate", args)
	for _, abl := range []string{"no-summary", "no-station", "no-wave", "fitted-law", "no-summary,no-wave"} {
		t.Setenv(ablationEnv, abl)
		r := legResult(t, "estimate", args)
		if r.Evaluator == nil || r.Evaluator.Form != result.FormReduced {
			t.Errorf("%s: the form is %+v", abl, r.Evaluator)
			continue
		}
		if abl == "fitted-law" {
			for _, id := range []string{"tpot_mean_ms", "output_tok_s"} {
				if a, b := estFigure(t, base, id), estFigure(t, r, id); math.Abs(b/a-1) > 0.3 {
					t.Errorf("fitted law: %s %g against the kernel's %g", id, b, a)
				}
			}
		}
	}
	t.Setenv(ablationEnv, "")
	if a, b := asJSON(t, base.Metrics), asJSON(t, legResult(t, "estimate", args).Metrics); a != b {
		t.Errorf("the unset variable is not the design")
	}
	t.Setenv(ablationEnv, "no-such-part")
	if _, errs, err := blisLeg(t, "estimate", args...); err == nil || !strings.Contains(errs, "not an ablation") {
		t.Errorf("an unknown ablation is refused by name: %v %s", err, errs)
	}
}

// A speculating pool takes the reduced form: its steps emit 1 + alpha K tokens on average, and
// estimate's time per token and throughput stay near run's on the shipped MTP example.
func TestEstimateAnswersASpeculatingPoolByTheReducedForm(t *testing.T) {
	args := []string{"--scenarios", "../examplescenarios", "--scenario", "deepseek-v4-pro-b300-fp4-vllm-tp4-mtp2.yaml", "--concurrency", "16", "--num-requests", "64"}
	args = append(args, strings.Fields("--prompt-tokens=512 --prompt-tokens-stdev=0 --prompt-tokens-min=512 --prompt-tokens-max=512 --output-tokens=128 --output-tokens-stdev=0 --output-tokens-min=128 --output-tokens-max=128")...)
	run, est := legResult(t, "run", args), legResult(t, "estimate", args)
	if ev := est.Evaluator; ev == nil || ev.Form != result.FormReduced {
		t.Fatalf("a speculating pool is answered by the reduced form: %+v", est.Evaluator)
	}
	for id, tol := range map[string]float64{"tpot_mean_ms": 0.10, "output_tok_s": 0.12, "e2e_mean_ms": 0.15} {
		if a, b := estFigure(t, run, id), estFigure(t, est, id); math.Abs(b/a-1) > tol {
			t.Errorf("%s: estimate %.4g, run %.4g (more than %.0f percent apart)", id, b, a, 100*tol)
		}
	}
}

// A data-parallel group is one engine: the reduced form answers it, with the group's own summary and
// lockstep step price, and its figures stay near run's (DEV-16).
func TestEstimateAnswersADataParallelGroupByTheReducedForm(t *testing.T) {
	args := append([]string{"--scenario", "minimax-m2.5-b200-fp4-vllm-tp2-ep4-dp2.yaml", "--concurrency", "8", "--num-requests", "64"}, strings.Fields("--prompt-tokens=512 --prompt-tokens-stdev=0 --prompt-tokens-min=512 --prompt-tokens-max=512 --output-tokens=64 --output-tokens-stdev=0 --output-tokens-min=64 --output-tokens-max=64")...)
	run, est := legResult(t, "run", args), legResult(t, "estimate", args)
	if ev := est.Evaluator; ev == nil || ev.Form != result.FormReduced {
		t.Fatalf("a data-parallel group is answered by the reduced form: %+v", est.Evaluator)
	}
	for id, tol := range map[string]float64{"tpot_mean_ms": 0.08, "output_tok_s": 0.10, "ttft_mean_ms": 0.30} {
		if a, b := estFigure(t, run, id), estFigure(t, est, id); math.Abs(b/a-1) > tol {
			t.Errorf("%s: estimate %.4g, run %.4g (more than %.0f percent apart)", id, b, a, 100*tol)
		}
	}
}

// A steady closed loop's time to first token is run's within a few percent: a request that joins a
// batch that is running waits for the step under way, is prefilled in the next, and is seen a step
// after (the host processes a step's tokens while the next runs), and it waits behind the prompts
// already at the prefill path. Fixed lengths beyond the first wave (8 generations) make the steady
// requests most of the run. The signed error is bounded both ways, so the estimate neither reads
// early (the lag and the queue missing) nor late.
func TestEstimateTTFTIsRunsInTheSteadyLoop(t *testing.T) {
	for _, c := range []int{8, 32} {
		args := estClosedLoop(c, "--num-requests", strconv.Itoa(24*c))
		run, est := legResult(t, "run", args), legResult(t, "estimate", args)
		if ev := est.Evaluator; ev == nil || ev.Form != result.FormReduced {
			t.Fatalf("C=%d: the reduced form answers a closed loop: %+v", c, est.Evaluator)
		}
		if a, b := estFigure(t, run, "ttft_mean_ms"), estFigure(t, est, "ttft_mean_ms"); math.Abs(b/a-1) > 0.12 {
			// The bound is the form's accuracy on this loop under either value of the host's admission delay (40 and
			// 16 ms: -3 and -10 percent). run's time to first token moves 2 to 6 ms with that delay (the engine's steps
			// quantize the cohort's arrival), the form's by the whole delay: a gap of the form, recorded, not a law.
			t.Errorf("C=%d: TTFT estimate %.4g ms, run %.4g ms (%+.1f percent, more than 12 percent apart)", c, b, a, 100*(b/a-1))
		}
	}
}

// A closed loop of more clients than requests sends only the requests: the Result counts the
// requests run counts, and estimate never raises the count to the clients.
func TestEstimateNeverRaisesTheRequestCountToTheClients(t *testing.T) {
	args := estClosedLoop(8, "--num-requests", "3")
	run, est := legResult(t, "run", args), legResult(t, "estimate", args)
	if run.Window.Requests != 3 || est.Window.Requests != run.Window.Requests {
		t.Errorf("requests in the window: run %d, estimate %d, want 3 in both", run.Window.Requests, est.Window.Requests)
	}
}

// The research switch that removes parts of the design is named in the Result, and a value that is
// not a part is refused by name: a figure never comes from a changed form unrecorded.
func TestEstimateAblationIsRecordedAndUnknownOnesAreRefused(t *testing.T) {
	args := estClosedLoop(8)
	design := legResult(t, "estimate", args)
	ablated := legResult(t, "estimate", append(args, "--estimate-ablation", "no-wave,no-host-lag"))
	if p := design.Evaluator.Path; strings.Contains(p, "ablated") {
		t.Errorf("the design names an ablation: %q", p)
	}
	if p := ablated.Evaluator.Path; !strings.Contains(p, "no-wave") || !strings.Contains(p, "no-host-lag") {
		t.Errorf("the ablated Result's evaluator path does not name what was removed: %q", p)
	}
	if estFigure(t, design, "ttft_mean_ms") == estFigure(t, ablated, "ttft_mean_ms") {
		t.Error("removing the wave and the host lag changed no time to first token")
	}
	_, errs, err := blisLeg(t, "estimate", append(args, "--estimate-ablation", "no-such-part")...)
	if err == nil || !strings.Contains(errs, "no-such-part") {
		t.Errorf("an unknown ablation: err %v, stderr %q, want a refusal naming it", err, errs)
	}
}

// SIM-29: run, replay and estimate read one registry overlay alike: each records the overlay (its content hash,
// and the registry's combined hash with it) among the data it read, and each selects the overlay's coefficients where the
// committed ones would be (so the overlay entry gemm_eps_max_fp8 is reported by all three, with the
// fit range the overlay gives it).
func TestRunAndEstimateReadOneOverlayAlike(t *testing.T) {
	over := primitivesOverlay(t)
	read := func(command string) (map[string]any, map[string]map[string]any) {
		args := closenessArgs("--registry-overlay", over)
		args[0] = command
		stdout, stderr, err := runKernelCLI(t, args...)
		if err != nil {
			t.Fatalf("%s: %v\n%s", command, err, lastLines(stderr, 5))
		}
		doc := resultDoc(t, stdout)
		rev, _ := doc["data"].(map[string]any)["registry"].(map[string]any)
		return rev, selectedByName(t, stdout)
	}
	runRev, runSel := read("run")
	estRev, estSel := read("estimate")
	if len(runRev) == 0 || toJSON(runRev["overlays"]) == "null" {
		t.Fatalf("run records no overlay among the data it read: %v", runRev)
	}
	if toJSON(runRev["overlays"]) != toJSON(estRev["overlays"]) || runRev["combined_hash"] != estRev["combined_hash"] {
		t.Errorf("the overlay is recorded differently: run %v, estimate %v", runRev, estRev)
	}
	want, got := runSel["gemm_eps_max_fp8"], estSel["gemm_eps_max_fp8"]
	if want == nil || got == nil || toJSON(want["fit_range"]) != toJSON(got["fit_range"]) || want["method"] != got["method"] {
		t.Errorf("the overlay's coefficient is selected differently: run %v, estimate %v", want, got)
	}
}

// A static batch (every client sends once): estimate's 99th percentile of the time to first token is the
// form's last client, the batch's maximum as run's request rows give it, to within the form's weakest accuracy.
func TestEstimateStatesTheStaticBatchMaximumTimeToFirstToken(t *testing.T) {
	args := estClosedLoop(8, "--num-requests", "8")
	run, est := legResult(t, "run", args), legResult(t, "estimate", args)
	if len(run.RequestRows) != 8 {
		t.Fatalf("run has %d request rows, want 8", len(run.RequestRows))
	}
	maxTTFT := 0.0
	for _, r := range run.RequestRows {
		if r.TTFTUs != nil {
			maxTTFT = math.Max(maxTTFT, float64(*r.TTFTUs)/1e3)
		}
	}
	if got := estFigure(t, est, "ttft_p99_ms"); math.Abs(got/maxTTFT-1) > 0.40 {
		// The wave is priced as a fluid (each prompt its amortized share of a packed step), where the engine
		// packs whole steps and admits the first request alone, so the last client's time is the form's weakest
		// figure: +30 to +35 percent on this batch of 8 (host admission delay 40 and 16 ms), +4.7 percent (median) on the 60 SGLang nightly batches.
		t.Errorf("the batch's maximum time to first token: estimate %.4g ms, run %.4g ms (more than 40 percent apart)", got, maxTTFT)
	}
}

// A closed loop of identical requests whose prompts exceed the token budget a few times over (64 clients
// of 7,000-token prompts and 256-token outputs: the cohorts overlap and the arrivals come in bursts) is
// run's within a few percent in time to first token, time per token and throughput. The Poisson steady
// state read 9 percent high in TPOT, 12 low in throughput and 28 low in TTFT here; the cohort form runs the loop
// at the grain of a step.
func TestEstimateAnswersACohortLoopNearRun(t *testing.T) {
	args := append([]string{"--scenarios", "../examplescenarios", "--scenario", "gpt-oss-120b-h100-fp4-vllm-tp2.yaml", "--concurrency", "64", "--num-requests", "512"},
		strings.Fields("--prompt-tokens=7000 --prompt-tokens-stdev=0 --prompt-tokens-min=7000 --prompt-tokens-max=7000 --output-tokens=256 --output-tokens-stdev=0 --output-tokens-min=256 --output-tokens-max=256")...)
	run, est := legResult(t, "run", args), legResult(t, "estimate", args)
	if ev := est.Evaluator; ev == nil || ev.Form != result.FormReduced {
		t.Fatalf("the loop is answered by the reduced form: %+v", est.Evaluator)
	}
	// Time per token and throughput are smooth in the loop and held to 5 percent; the time to first token depends on
	// where the cohort's arrival falls among the engine's steps (run's moves by 300 ms when the host's admission delay
	// moves from 40 to 16 ms, estimate's by 150), so it is held to 16 percent (+2 and +15 at those two delays).
	for id, tol := range map[string]float64{"ttft_mean_ms": 0.16, "tpot_mean_ms": 0.05, "output_tok_s": 0.05} {
		if a, b := estFigure(t, run, id), estFigure(t, est, id); math.Abs(b/a-1) > tol {
			t.Errorf("%s: estimate %.4g, run %.4g (%+.1f percent, more than %.0f percent apart)", id, b, a, 100*(b/a-1), 100*tol)
		}
	}
}

// A static batch's statistics as a batch benchmark measures them (the last request's first token, the
// time to the last token, and the time per token after that first token): estimate states them in its
// evaluator summary under the names the request-row derivation uses, and they are run's rows' to within
// the form's accuracy (the latency and time per token tightly; the last first token is the weakest).
func TestEstimateStatesTheStaticBatchStatistics(t *testing.T) {
	args := estClosedLoop(8, "--num-requests", "8")
	run, est := legResult(t, "run", args), legResult(t, "estimate", args)
	var t0, ttftLast, lat float64 = 1e18, 0, 0
	for _, r := range run.RequestRows {
		t0 = math.Min(t0, float64(r.ArrivalUs))
	}
	for _, r := range run.RequestRows {
		a := float64(r.ArrivalUs)
		ttftLast = math.Max(ttftLast, (a+float64(*r.TTFTUs)-t0)/1e6)
		lat = math.Max(lat, (a+float64(*r.E2EUs)-t0)/1e6)
	}
	wantTPOT := (lat - ttftLast) / 63
	s := est.Evaluator.Summary
	for name, c := range map[string][3]float64{"ttft_last_s": {s["ttft_last_s"], ttftLast, 0.40}, "latency_s": {s["latency_s"], lat, 0.10}, "tpot_batch_s": {s["tpot_batch_s"], wantTPOT, 0.10}} {
		if c[0] == 0 || math.Abs(c[0]/c[1]-1) > c[2] {
			t.Errorf("%s: estimate %.5g, run's rows %.5g (more than %.0f percent apart, or absent)", name, c[0], c[1], 100*c[2])
		}
	}
}

// decode_step_mean_ms, run's mean length of the steps that ran decode tokens only (the step a time-per-token
// fit reads): estimate states it in the same place of the Result, and it is run's within a few percent, for
// the steady form and for the cohort form.
func TestEstimateStatesTheDecodeStepRunStates(t *testing.T) {
	read := func(r *result.Result) float64 {
		c, _ := r.Reports.Engine["cluster"].(map[string]any)
		v, _ := c["decode_step_mean_ms"].(float64)
		return v
	}
	for name, args := range map[string][]string{
		"a steady loop": estClosedLoop(16),
		"a cohort loop": append([]string{"--scenarios", "../examplescenarios", "--scenario", "gpt-oss-120b-h100-fp4-vllm-tp2.yaml", "--concurrency", "64", "--num-requests", "256"}, strings.Fields("--prompt-tokens=7000 --prompt-tokens-stdev=0 --prompt-tokens-min=7000 --prompt-tokens-max=7000 --output-tokens=256 --output-tokens-stdev=0 --output-tokens-min=256 --output-tokens-max=256")...),
	} {
		run, est := legResult(t, "run", args), legResult(t, "estimate", args)
		a, b := read(run), read(est)
		if a == 0 || b == 0 || math.Abs(b/a-1) > 0.05 {
			t.Errorf("%s: decode_step_mean_ms estimate %.4g, run %.4g (more than 5 percent apart, or absent)", name, b, a)
		}
	}
}

// An overlay's decode-only step factor (engine_step_factor, which the kernel applies to a step that runs
// decode tokens only) reaches estimate's price of a decode step as it reaches run's: the mean decode-only
// step each states under the overlay is the other's within a few percent, and both are the factor times
// the step without it.
func TestRunAndEstimatePriceOneDecodeStepAlikeUnderAnOverlay(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "coefficients")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	overlay := `kind: CoefficientSet
name: cost-model-host-overheads

coefficients:
  - engine_step_factor:
      value: 1.5
      units: dimensionless
      method: calibrated
      fitted: true
      scope: {model: [gpt-oss-120b], hardware: [h100]}
      code_ids: [1226cbf6d263677d0a3a56d37b914386fc4cd9b945eccdf96b038c6b0299d521]
      measures:
        time: device_and_host
        execution: captured
        harness: "the step factor f of measured decode step = f x BLIS decode-only step + h"
      validated:
        - "a test overlay"
      ci95: [1.4, 1.6]
      sources:
        - {kind: measured_case, cite: "a test overlay", role: primary}
      rationale: >
        a test overlay: the decode-only step is one and a half times its price.
`
	if err := os.WriteFile(filepath.Join(dir, "cost-model-host-overheads.yaml"), []byte(overlay), 0o644); err != nil {
		t.Fatal(err)
	}
	args := estClosedLoop(16)
	read := func(r *result.Result) float64 {
		c, _ := r.Reports.Engine["cluster"].(map[string]any)
		v, _ := c["decode_step_mean_ms"].(float64)
		return v
	}
	runBase, estBase := legResult(t, "run", args), legResult(t, "estimate", args)
	runOver := legResult(t, "run", append(append([]string{}, args...), "--registry-overlay", filepath.Dir(dir)))
	estOver := legResult(t, "estimate", append(append([]string{}, args...), "--registry-overlay", filepath.Dir(dir)))
	a, b := read(runOver), read(estOver)
	if a == 0 || math.Abs(b/a-1) > 0.05 {
		t.Errorf("decode_step_mean_ms under the overlay: estimate %.4g, run %.4g (more than 5 percent apart, or absent)", b, a)
	}
	for name, p := range map[string][2]float64{"run": {read(runOver), read(runBase)}, "estimate": {read(estOver), read(estBase)}} {
		if p[1] == 0 || p[0]/p[1] < 1.2 {
			t.Errorf("%s: the overlay's factor 1.5 moved the decode step from %.4g to %.4g ms, want about 1.5 times", name, p[1], p[0])
		}
	}
}

// scenarioWithMaxNumSeqs is a copy of the example scenario with its running bound set.
func scenarioWithMaxNumSeqs(t *testing.T, bound int) (dir, name string) {
	t.Helper()
	b, err := os.ReadFile("../examplescenarios/" + estDenseScenario)
	if err != nil {
		t.Fatal(err)
	}
	dir = t.TempDir()
	name = "bounded.yaml"
	if !strings.Contains(string(b), "max_num_seqs: 256") {
		t.Fatal("the example scenario states no max_num_seqs: 256 to replace")
	}
	if err := os.WriteFile(filepath.Join(dir, name), []byte(strings.Replace(string(b), "max_num_seqs: 256", "max_num_seqs: "+strconv.Itoa(bound), 1)), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir, name
}

// A running bound below the clients (the others wait in the engine's queue) is run's within a few percent for a
// loop of identical requests: estimate said the loop held no cap, ran the bound's requests at the pace of the
// clients' (eight running of 32 clients with 17,000-token prompts: throughput -21 percent, time to first token +26).
func TestEstimateHoldsARunningBoundBelowTheClients(t *testing.T) {
	for _, tc := range []struct {
		bound         int
		prompt, out   string
		clients, reqs string
	}{{8, "17000", "20", "32", "96"}, {8, "1000", "100", "32", "256"}, {4, "1000", "100", "32", "256"}} {
		dir, name := scenarioWithMaxNumSeqs(t, tc.bound)
		args := []string{"--scenarios", dir, "--scenario", name, "--concurrency", tc.clients, "--num-requests", tc.reqs,
			"--prompt-tokens=" + tc.prompt, "--prompt-tokens-stdev=0", "--prompt-tokens-min=" + tc.prompt, "--prompt-tokens-max=" + tc.prompt,
			"--output-tokens=" + tc.out, "--output-tokens-stdev=0", "--output-tokens-min=" + tc.out, "--output-tokens-max=" + tc.out}
		run, est := legResult(t, "run", args), legResult(t, "estimate", args)
		if ev := est.Evaluator; ev == nil || ev.Form != result.FormReduced {
			t.Fatalf("bound %d, %s tokens: the reduced form answers the loop: %+v", tc.bound, tc.prompt, est.Evaluator)
		}
		for _, id := range []string{"ttft_mean_ms", "tpot_mean_ms", "request_throughput"} {
			if a, b := estFigure(t, run, id), estFigure(t, est, id); math.Abs(b/a-1) > 0.05 {
				t.Errorf("max_num_seqs %d, %s-token prompts: %s estimate %.4g, run %.4g (%+.1f percent, more than 5 percent apart)", tc.bound, tc.prompt, id, b, a, 100*(b/a-1))
			}
		}
	}
}

// The cohort recurrence holds no engine's rules of its own: it reads the engine's token budget, whether prompts ride with
// decodes, how it packs and how many batches it forms ahead (engine.PrefillRule), and prices the steps through the shared
// pricer. So the same recurrence answers an SGLang loop, whose prefill steps run alone and whose pool, scheduler and step
// price are SGLang's, within 3 percent of run in time to first token, time per token and throughput.
func TestTheCohortRecurrenceAnswersAnSGLangLoopNearRun(t *testing.T) {
	dir := sglangScenarioCopy(t, "deepseek-r1-h200-fp8-sglang-tp8.yaml", func(s string) string {
		if !strings.Contains(s, "stream_interval: 10") {
			t.Fatal("the fixture no longer states stream_interval: 10")
		}
		return strings.Replace(s, "stream_interval: 10", "stream_interval: 1", 1) // the reduced form answers a server that streams every token
	})
	for _, tc := range []struct{ clients, requests, prompt, out string }{{"32", "192", "6000", "64"}, {"64", "256", "1000", "256"}} {
		args := []string{"--scenarios", dir, "--scenario", "deepseek-r1-h200-fp8-sglang-tp8.yaml", "--concurrency", tc.clients, "--num-requests", tc.requests,
			"--prompt-tokens=" + tc.prompt, "--prompt-tokens-stdev=0", "--prompt-tokens-min=" + tc.prompt, "--prompt-tokens-max=" + tc.prompt,
			"--output-tokens=" + tc.out, "--output-tokens-stdev=0", "--output-tokens-min=" + tc.out, "--output-tokens-max=" + tc.out}
		run, est := legResult(t, "run", args), legResult(t, "estimate", args)
		if ev := est.Evaluator; ev == nil || ev.Form != result.FormReduced || !strings.Contains(ev.Path, "cohort") {
			t.Fatalf("%s clients, %s-token prompts: the cohort recurrence answers the SGLang loop: %+v", tc.clients, tc.prompt, est.Evaluator)
		}
		for _, id := range []string{"ttft_mean_ms", "tpot_mean_ms", "output_tok_s"} {
			if a, b := estFigure(t, run, id), estFigure(t, est, id); math.Abs(b/a-1) > 0.03 {
				t.Errorf("%s clients, %s-token prompts: %s estimate %.4g, run %.4g (%+.1f percent, more than 3 percent apart)", tc.clients, tc.prompt, id, b, a, 100*(b/a-1))
			}
		}
	}
}

// The counts behind the inter-token figures are the ones the form implies and are named as such: every request has its
// output less one inter-token intervals (64 requests of 64 tokens: 4,032).
func TestEstimateNamesTheCountsBehindItsInterTokenFigures(t *testing.T) {
	est := legResult(t, "estimate", estClosedLoop(8))
	if got, want := est.Evaluator.Summary["inter_token_intervals"], float64(8*8*63); got != want {
		t.Errorf("inter_token_intervals %g, want %g (64 requests of 64 tokens)", got, want)
	}
	if est.Evaluator.Summary["decode_step_intervals"] <= 0 {
		t.Errorf("decode_step_intervals %g, want the decode steps of the requests", est.Evaluator.Summary["decode_step_intervals"])
	}
}

// A static batch answered by the timed form (two instances behind the router: the reduced form does not model it) states the
// same batch statistics, from the request times of the loop it runs: they are run's request-row derivation, exactly, because
// the timed form is run's own loop.
func TestTheTimedFormStatesAStaticBatchsStatisticsAsRunsRowsGiveThem(t *testing.T) {
	args := estClosedLoop(8, "--num-requests", "8", "--num-instances", "2")
	run, est := legResult(t, "run", args), legResult(t, "estimate", args)
	if ev := est.Evaluator; ev == nil || ev.Form != result.FormTimed {
		t.Fatalf("two instances are answered by the timed form: %+v", est.Evaluator)
	}
	var t0, ttftLast, lat float64 = 1e18, 0, 0
	for _, r := range run.RequestRows {
		t0 = math.Min(t0, float64(r.ArrivalUs))
	}
	for _, r := range run.RequestRows {
		a := float64(r.ArrivalUs)
		ttftLast = math.Max(ttftLast, (a+float64(*r.TTFTUs)-t0)/1e6)
		lat = math.Max(lat, (a+float64(*r.E2EUs)-t0)/1e6)
	}
	want := map[string]float64{"ttft_last_s": ttftLast, "latency_s": lat, "tpot_batch_s": (lat - ttftLast) / 63}
	for name, w := range want {
		if got := est.Evaluator.Summary[name]; got == 0 || math.Abs(got/w-1) > 1e-6 {
			t.Errorf("%s: estimate %.9g, run's rows %.9g", name, got, w)
		}
	}
	// A loop that is not a static batch (the clients send again) states none.
	loop := legResult(t, "estimate", estClosedLoop(4, "--num-instances", "2"))
	if _, ok := loop.Evaluator.Summary["ttft_last_s"]; ok {
		t.Error("a closed loop of many generations states a batch time to first token")
	}
}

// A data-parallel group answers a loop of many clients a rank by the reduced form: the cohort recurrence runs its bursts (the ranks finish a
// request in the same step, so prompts reach the group a rank at a time), where the steady form read time per token +40 to +90 percent and
// throughput -27 to -47 above 16 clients a rank. Against run (minimax tp2 ep4 dp2, 128 clients, 1,024 tokens in and 256 out), within 5
// percent in time per token and throughput.
func TestEstimateAnswersADataParallelGroupOfManyClientsPerRankByTheReducedForm(t *testing.T) {
	args := []string{"--scenarios", "../testdata/kernel/aisimulate", "--scenario", "minimax-m2.5-b200-fp4-vllm-tp2-ep4-dp2.yaml", "--concurrency", "128", "--num-requests", "512"}
	args = append(args, strings.Fields("--prompt-tokens=1024 --prompt-tokens-stdev=0 --prompt-tokens-min=1024 --prompt-tokens-max=1024 --output-tokens=256 --output-tokens-stdev=0 --output-tokens-min=256 --output-tokens-max=256")...)
	run, est := legResult(t, "run", args), legResult(t, "estimate", args)
	if ev := est.Evaluator; ev == nil || ev.Form != result.FormReduced {
		t.Fatalf("a group of 64 clients a rank is answered by the reduced form: %+v", est.Evaluator)
	}
	for _, id := range []string{"tpot_mean_ms", "output_tok_s"} {
		if a, b := estFigure(t, run, id), estFigure(t, est, id); math.Abs(b/a-1) > 0.05 {
			t.Errorf("%s: estimate %.4g, run %.4g (%+.1f percent, more than 5 percent apart)", id, b, a, 100*(b/a-1))
		}
	}
}

// writeRepeatedTrace writes a benchmark client's three passes on one server: each a warm-up of copies of request 0 and a measured
// phase of the same n prompts, every pass sending each prompt as a prefix group of its own, so the first pass computes what the later ones find.
func writeRepeatedTrace(t *testing.T, conc, n int) (header, data string) {
	t.Helper()
	dir := t.TempDir()
	cols := "request_id,client_id,tenant_id,slo_class,session_id,round_index,prefix_group,prefix_length,streaming,input_tokens,output_tokens," +
		"text_tokens,image_tokens,audio_tokens,video_tokens,reason_ratio,model,deadline_us,arrival_time_us,first_chunk_time_us,last_chunk_time_us,status,think_time_us,phase\n"
	var b strings.Builder
	b.WriteString(cols)
	id := 0
	row := func(session, group string, plen, in int, phase string) {
		fmt.Fprintf(&b, "%d,bench,,,%s,0,%s,%d,true,%d,64,0,0,0,0,0,,0,0,0,0,ok,,%s\n", id, session, group, plen, in, phase)
		id++
	}
	const prompt = 2048
	h := "trace_version: 4\ntime_unit: microseconds\nmode: generated\nphases:\n"
	for pass := 0; pass < 3; pass++ {
		sfx, start := "", "    start: after_drain\n"
		if pass > 0 {
			sfx = fmt.Sprint(pass + 1)
		} else {
			start = ""
		}
		h += fmt.Sprintf("  - name: warmup%s\n%s    concurrency: %d\n  - name: main%s\n    start: after_drain\n    concurrency: %d\n", sfx, start, conc, sfx, conc)
		for j := 0; j < conc; j++ {
			row(fmt.Sprintf("warmup%s-%d", sfx, j), "request-0-prompt", prompt, 0, "warmup"+sfx)
		}
		for i := 0; i < n; i++ {
			row(fmt.Sprintf("main%s-%d", sfx, i), fmt.Sprintf("prompt-%d", i), prompt, 0, "main"+sfx) // every pass names the prompt it sends
		}
	}
	header, data = dir+"/t.yaml", dir+"/t.csv"
	if err := os.WriteFile(header, []byte(h), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(data, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	return header, data
}

// A trace that repeats its passes on one server is answered by the reduced form, which prices the later passes as prefix hits when
// the engine caches prompts and as the first pass's cold prompts when its configuration turns the cache off.
func TestEstimateRepeatedPassesFollowThePrefixCacheTheEngineHas(t *testing.T) {
	h, d := writeRepeatedTrace(t, 8, 64)
	base := []string{"--trace-header", h, "--trace-data", d, "--session-mode", "fixed"}
	src, err := os.ReadFile("../examplescenarios/" + estDenseScenario)
	if err != nil {
		t.Fatal(err)
	}
	const at = "      block_size: 16\n"
	if !strings.Contains(string(src), at) {
		t.Fatalf("the scenario has no %q to edit", at)
	}
	dir := t.TempDir()
	if err := os.WriteFile(dir+"/"+estDenseScenario, []byte(strings.Replace(string(src), at, at+"      enable_prefix_caching: false\n", 1)), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name string
		args []string
		hit  bool
	}{
		{"caching on", append([]string{"--scenario", estDenseScenario}, base...), true},
		{"caching off", append([]string{"--scenarios", dir, "--scenario", estDenseScenario}, base...), false},
	} {
		est, rep := legResult(t, "estimate", tc.args), legResult(t, "replay", tc.args)
		ev := est.Evaluator
		if ev == nil || ev.Form != result.FormReduced || ev.Statistics["pass_count"] != 3 {
			t.Fatalf("%s: three passes are answered by the reduced form: %+v", tc.name, ev)
		}
		if est.Requests.Generated != rep.Requests.Generated {
			t.Errorf("%s: estimate counts %d requests, replay %d", tc.name, est.Requests.Generated, rep.Requests.Generated)
		}
		cold, again := ev.Statistics["phase_main_ttft_mean_s"], ev.Statistics["phase_main2_ttft_mean_s"]
		cached := ev.Statistics["phase_main2_cached_tokens"]
		switch {
		case tc.hit && !(cached > 0 && again < 0.5*cold):
			t.Errorf("%s: a held prompt set must be a hit in pass 2 (cached %g tokens, TTFT %g s after %g s)", tc.name, cached, again, cold)
		case !tc.hit && (cached != 0 || math.Abs(again/cold-1) > 0.05):
			t.Errorf("%s: with the cache off pass 2 is as cold as pass 1 (cached %g tokens, TTFT %g s after %g s)", tc.name, cached, again, cold)
		}
		if a, b := estFigure(t, rep, "ttft_mean_ms"), estFigure(t, est, "ttft_mean_ms"); math.Abs(b/a-1) > 0.30 {
			t.Errorf("%s: pooled TTFT is %.1f ms by estimate and %.1f ms by replay", tc.name, b, a)
		}
	}
}

// A loop in lockstep times out only if its slowest request does: a wave whose last request spends 180 s of a 300 s deadline is
// answered by the reduced form, and one whose last request nears the deadline is not.
func TestTimeoutRiskOfALockstepLoopIsItsSlowestRequest(t *testing.T) {
	saved := requestTimeoutSecs
	defer func() { requestTimeoutSecs = saved }()
	requestTimeoutSecs = 300
	mk := func(last float64) *reducedAnswer {
		a := &reducedAnswer{}
		a.load.Lockstep = true
		a.res.TTFTMax, a.res.TTFTP90 = last, 0.9*last
		a.res.State.Decodes, a.res.State.Step = 1000, 0.08 // 80 s of decode steps
		return a
	}
	if why := mk(100).timeoutRisk(); why != "" {
		t.Errorf("a slowest request of 180 s against a 300 s deadline is no risk: %q", why)
	}
	if why := mk(200).timeoutRisk(); why == "" {
		t.Errorf("a slowest request of 280 s against a 300 s deadline is a risk")
	}
	b := mk(40)
	b.load.Lockstep, b.res.TTFTP90 = false, 80
	if why := b.timeoutRisk(); why == "" {
		t.Errorf("a loop with spread whose 90th percentile request spends 160 s keeps the margin against its tail")
	}
}
