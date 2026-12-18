package cmd

// Behavioural contract of blis estimate on the workloads beyond a plain closed loop (SIM-28): an open
// loop (a stated rate, or a trace's recorded arrival times), sessions that send their rounds back to
// back, and a horizon that ends the run first. Each is answered by the reduced form, never by the
// timed form, and its headline figures agree with run's or replay's on the same inputs.

import (
	"fmt"
	"math"
	"os"
	"runtime"
	"runtime/debug"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
)

func estOpenLoop(rate float64, n int, extra ...string) []string {
	a := []string{"--scenario", estDenseScenario, "--rate", strconv.FormatFloat(rate, 'g', -1, 64), "--num-requests", strconv.Itoa(n)}
	a = append(a, strings.Fields(estFixedLengths)...)
	return append(a, extra...)
}

// wantReducedNear asserts the reduced form answered and that each figure is within tol of the
// reference's.
func wantReducedNear(t *testing.T, name string, est, ref *result.Result, tol map[string]float64) {
	t.Helper()
	if ev := est.Evaluator; ev == nil || ev.Form != result.FormReduced {
		t.Fatalf("%s: want the reduced form, got %+v", name, est.Evaluator)
	}
	for id, tl := range tol {
		a, b := estFigure(t, ref, id), estFigure(t, est, id)
		if math.Abs(b/a-1) > tl {
			t.Errorf("%s: %s is %.4g by estimate and %.4g by the event loop (more than %.0f percent apart)", name, id, b, a, 100*tl)
		}
	}
}

// An open loop, stated as a rate or replayed from the arrival times a run recorded, is answered by
// the reduced form, which names the rate in its regime; its throughput, time per token and time to
// first token agree with the event loop's.
func TestEstimateAnswersAnOpenLoopByTheReducedForm(t *testing.T) {
	tol := map[string]float64{"output_tok_s": 0.03, "tpot_mean_ms": 0.08, "ttft_mean_ms": 0.15, "e2e_mean_ms": 0.08}
	for _, rate := range []float64{2, 20} {
		args := estOpenLoop(rate, 400)
		prefix := t.TempDir() + "/tr"
		run := legResult(t, "run", append(args, "--trace-output", prefix))
		est := legResult(t, "estimate", args)
		wantReducedNear(t, fmt.Sprintf("rate %g", rate), est, run, tol)
		if !strings.Contains(est.Evaluator.Regime, "open-loop") || est.Evaluator.Statistics["arrival_rate"] != rate {
			t.Errorf("rate %g: the regime names the open loop and its rate: %q %v", rate, est.Evaluator.Regime, est.Evaluator.Statistics)
		}
		targs := []string{"--scenario", estDenseScenario, "--trace-header", prefix + ".yaml", "--trace-data", prefix + ".csv"}
		rep, test := legResult(t, "replay", targs), legResult(t, "estimate", targs)
		wantReducedNear(t, fmt.Sprintf("rate %g, recorded", rate), test, rep, tol)
	}
}

// writeSessionTrace writes s sessions of r rounds each, every round recorded at time zero (no round
// waits after the one before), with absolute prompts.
func writeSessionTrace(t *testing.T, s, r int) (header, data string) {
	return writeStaggeredSessionTrace(t, s, r, 0)
}

// writeStaggeredSessionTrace is writeSessionTrace with session i starting at i x stagger microseconds.
func writeStaggeredSessionTrace(t *testing.T, s, r int, stagger int64) (header, data string) {
	t.Helper()
	dir := t.TempDir()
	var b strings.Builder
	b.WriteString("request_id,client_id,tenant_id,slo_class,session_id,round_index,prefix_group,prefix_length,streaming,input_tokens,output_tokens," +
		"text_tokens,image_tokens,audio_tokens,video_tokens,reason_ratio,model,deadline_us,arrival_time_us,first_chunk_time_us,last_chunk_time_us,status\n")
	id := 0
	for i := 0; i < s; i++ {
		for k := 0; k < r; k++ {
			fmt.Fprintf(&b, "%d,bench,,,s%d,%d,,0,true,512,64,0,0,0,0,0,,0,%d,0,0,ok\n", id, i, k, int64(i)*stagger)
			id++
		}
	}
	header, data = dir+"/t.yaml", dir+"/t.csv"
	if err := os.WriteFile(header, []byte("trace_version: 4\ntime_unit: microseconds\nmode: generated\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(data, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	return header, data
}

// Sessions that send their rounds back to back are a closed loop of the sessions: the reduced form
// answers it with a client per session and a request per round, and agrees with replay. A horizon that
// ends the replay first leaves the requests that complete by it, which the form counts the same way.
func TestEstimateAnswersBackToBackSessionsAsAClosedLoop(t *testing.T) {
	h, d := writeSessionTrace(t, 8, 20)
	args := []string{"--scenario", estDenseScenario, "--trace-header", h, "--trace-data", d, "--session-mode", "closed-loop"}
	rep, est := legResult(t, "replay", args), legResult(t, "estimate", args)
	wantReducedNear(t, "sessions", est, rep, map[string]float64{"output_tok_s": 0.10, "tpot_mean_ms": 0.10, "e2e_mean_ms": 0.10})
	if st := est.Evaluator.Statistics; st["clients"] != 8 || st["requests"] != 160 {
		t.Errorf("a client per session and a request per round: %v", st)
	}
	// The horizon at about half the replay's window: about half the requests complete.
	half := strconv.FormatInt(rep.Window.EndUs/2, 10)
	hargs := append(append([]string{}, args...), "--horizon", half)
	hrep, hest := legResult(t, "replay", hargs), legResult(t, "estimate", hargs)
	wantReducedNear(t, "under a horizon", hest, hrep, map[string]float64{"tpot_mean_ms": 0.10})
	if a, b := float64(hrep.Requests.Completed), float64(hest.Requests.Completed); math.Abs(b/a-1) > 0.15 {
		t.Errorf("under a horizon the estimate counts %g completed requests, replay %g", b, a)
	}
}

// Sessions that start at different times (a ramp-up) and then send their rounds back to back are
// the same closed loop, starting late on average by the mean start: the reduced form answers it, and
// its throughput agrees with replay's, the ramp included in the window. Its time per token is the
// steady form's: the staggered clients never fall back into step, which the steady form takes as
// fully spread (within 20 percent here, where the cohort of clients in step would be 15 percent low).
func TestEstimateAnswersARampedUpSessionLoop(t *testing.T) {
	h, d := writeStaggeredSessionTrace(t, 8, 20, 400_000)
	args := []string{"--scenario", estDenseScenario, "--trace-header", h, "--trace-data", d, "--session-mode", "closed-loop"}
	rep, est := legResult(t, "replay", args), legResult(t, "estimate", args)
	wantReducedNear(t, "ramped sessions", est, rep, map[string]float64{"output_tok_s": 0.10, "tpot_mean_ms": 0.20})
	if st := est.Evaluator.Statistics; st["clients"] != 8 || st["requests"] != 160 {
		t.Errorf("a client per session and a request per round: %v", st)
	}
}

// The collector settings the process had before estimate's start-up are the ones restored after it.
func TestRestoreGCPutsBackWhatTheProcessHad(t *testing.T) {
	prevPct := debug.SetGCPercent(50)
	prevLimit := debug.SetMemoryLimit(3 << 30)
	defer func() { debug.SetGCPercent(prevPct); debug.SetMemoryLimit(prevLimit) }()
	startGC()
	if got := debug.SetMemoryLimit(-1); got != 768<<20 {
		t.Errorf("start-up limit %d, want 768 MiB", got)
	}
	restoreGC()
	if got := debug.SetGCPercent(50); got != 50 {
		t.Errorf("GC percent %d after restore, want the 50 the process had", got)
	}
	if got := debug.SetMemoryLimit(-1); got != 3<<30 {
		t.Errorf("memory limit %d after restore, want the 3 GiB the process had", got)
	}
}

// A second start before the first collection (an embedded caller, or a test running the command twice in one process) must not
// record the held policy as the process's own: the restore then puts back what the process had, never the collector-off policy.
func TestASecondStartBeforeACollectionStillRestoresWhatTheProcessHad(t *testing.T) {
	prevPct := debug.SetGCPercent(50)
	prevLimit := debug.SetMemoryLimit(3 << 30)
	defer func() { debug.SetGCPercent(prevPct); debug.SetMemoryLimit(prevLimit) }()
	startGC()
	startGC()
	restoreGC()
	if got := debug.SetGCPercent(50); got != 50 {
		t.Errorf("GC percent %d after two starts and a restore, want the 50 the process had", got)
	}
	if got := debug.SetMemoryLimit(-1); got != 3<<30 {
		t.Errorf("memory limit %d after two starts and a restore, want the 3 GiB the process had", got)
	}
}

// The collector is off only while the heap is small: the first collection (which the memory limit starts) puts the process's own
// settings back. Left under the limit with the collector off, a run whose live heap passes 768 MiB collects continuously (an
// InferenceX trace replay took more than 34 minutes where the default policy took 209 s).
func TestTheFirstCollectionEndsTheStartUpPolicy(t *testing.T) {
	prevPct := debug.SetGCPercent(50)
	prevLimit := debug.SetMemoryLimit(math.MaxInt64)
	defer func() { debug.SetGCPercent(prevPct); debug.SetMemoryLimit(prevLimit) }()
	startGC()
	if got := debug.SetGCPercent(-1); got != -1 {
		t.Fatalf("start-up left GC percent %d, want it off", got)
	}
	for i := 0; i < 5; i++ {
		runtime.GC() // a collection runs the sentinel's finalizer
		time.Sleep(50 * time.Millisecond)
	}
	if got := debug.SetGCPercent(50); got != 50 {
		t.Errorf("GC percent %d after a collection, want the 50 the process had", got)
	}
	if got := debug.SetMemoryLimit(-1); got != math.MaxInt64 {
		t.Errorf("memory limit %d after a collection, want none", got)
	}
}

// A pool whose engine core schedules prefills every few steps (prefill_schedule_interval above 1) is a
// limit the engine states on the reduced form (engine.ReducedFormLimit), whatever the loop: an open
// loop opens the gap engine-reduced-form-limit and is answered by the event loop, so its figures are
// run's. At interval 1 the reduced form answers the same open loop.
func TestEstimateOpensTheFormLimitGapForAnOpenLoopAtAPrefillScheduleInterval(t *testing.T) {
	scenarios, _, _ := kernelRepos(t)
	body, err := os.ReadFile(scenarios + "/" + estDenseScenario)
	if err != nil {
		t.Fatal(err)
	}
	const anchor = "      max_model_len: 32768\n"
	if !strings.Contains(string(body), anchor) {
		t.Fatalf("%s has no %q", estDenseScenario, anchor)
	}
	for _, interval := range []int{1, 8} {
		dir := t.TempDir()
		out := strings.Replace(string(body), anchor, anchor+"      prefill_schedule_interval: "+strconv.Itoa(interval)+"\n", 1)
		if err := os.WriteFile(dir+"/"+estDenseScenario, []byte(out), 0o644); err != nil {
			t.Fatal(err)
		}
		args := estOpenLoop(10, 200, "--scenarios", dir)
		stdout, stderr, err := blisLeg(t, "estimate", args...)
		if err != nil {
			t.Fatalf("interval %d: blis estimate: %v\n%s", interval, err, lastLines(stderr, 5))
		}
		est, gap := parseResult(t, stdout), openGapNamed(stderr)
		if interval == 1 {
			if gap != "" || est.Evaluator == nil || est.Evaluator.Form != result.FormReduced {
				t.Errorf("interval 1: want the reduced form and no gap, got gap %q, %+v", gap, est.Evaluator)
			}
			continue
		}
		if gap != gapEngineFormLimit || est.Evaluator == nil || est.Evaluator.Form != result.FormTimed {
			t.Fatalf("interval %d: want the gap %s and the timed form, got gap %q, %+v", interval, gapEngineFormLimit, gap, est.Evaluator)
		}
		run := legResult(t, "run", args)
		if a, b := estFigure(t, run, "ttft_mean_ms"), estFigure(t, est, "ttft_mean_ms"); a != b {
			t.Errorf("interval %d: ttft_mean_ms is %g by estimate and %g by run, which run the same loop", interval, b, a)
		}
	}
}
