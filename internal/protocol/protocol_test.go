// Package protocol tests the closed-loop measurement protocol of `blis run`: --ramp-up,
// --duration and --warmup, which make a simulated closed-loop run follow a benchmark client's
// protocol (GuideLLM's concurrent profile: users that start over a ramp-up, a run that ends at
// a time, a measured window that leaves out a warm-up).
//
// Each test runs the blis binary and reads the Result's request rows, which state every
// request's arrival and completion, so a property of the protocol is checked against what the
// run did and not against how the code is written. Set PROTOCOL_BLIS_BIN to test an existing
// binary (for instance one built before the change, to see each test fail).
package protocol

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"sort"
	"strings"
	"sync"
	"testing"

	"github.com/inference-sim/inference-sim/internal/substratedata"
)

type row struct {
	ID          string `json:"id"`
	Fate        string `json:"fate"`
	ArrivalUs   int64  `json:"arrival_us"`
	TTFTUs      *int64 `json:"ttft_us"`
	E2EUs       *int64 `json:"e2e_us"`
	OutputToks  int    `json:"output_tokens"`
	PromptToks  int    `json:"prompt_tokens"`
	SessionID   string `json:"session_id"`
	RoundIndex  int    `json:"round_index"`
	CompletedAt int64  // arrival + e2e, for a completed row
}

type figure struct {
	Value   float64 `json:"value"`
	Samples int     `json:"samples"`
}

type result struct {
	Window struct {
		StartUs   int64   `json:"start_us"`
		EndUs     int64   `json:"end_us"`
		DurationS float64 `json:"duration_s"`
		Requests  int     `json:"requests"`
	} `json:"window"`
	Requests map[string]int    `json:"requests"`
	Metrics  map[string]figure `json:"metrics"`
	Rows     []row             `json:"request_rows"`
	Frame    struct {
		Stop struct {
			HorizonS *float64 `json:"horizon_s"`
		} `json:"stop"`
		Protocol *struct {
			Name          string   `json:"name"`
			Source        string   `json:"source"`
			RampUpS       *float64 `json:"ramp_up_s"`
			RangeRatio    *float64 `json:"random_range_ratio"`
			LengthDraw    string   `json:"length_draw"`
			DurationS     *float64 `json:"duration_s"`
			InFlightAtEnd string   `json:"in_flight_at_end"`
			Unmodelled    []string `json:"unmodelled"`
		} `json:"protocol"`
		Phases struct {
			Warmup struct {
				Rule      string  `json:"rule"`
				Requests  int     `json:"requests"`
				DurationS float64 `json:"duration_s"`
			} `json:"warmup"`
		} `json:"phases"`
	} `json:"frame"`
	raw map[string]json.RawMessage
}

var (
	buildOnce sync.Once
	binPath   string
	buildErr  error
)

func repoRoot(t *testing.T) string {
	t.Helper()
	_, self, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("no caller information")
	}
	return filepath.Dir(filepath.Dir(filepath.Dir(self)))
}

func binary(t *testing.T) string {
	t.Helper()
	if testing.Short() {
		t.Skip("builds and runs the blis binary")
	}
	if p := os.Getenv("PROTOCOL_BLIS_BIN"); p != "" {
		return p
	}
	buildOnce.Do(func() {
		dir, err := os.MkdirTemp("", "protocol-blis-")
		if err != nil {
			buildErr = err
			return
		}
		binPath = filepath.Join(dir, "blis")
		b := exec.Command("go", "build", "-buildvcs=false", "-trimpath", "-o", binPath, ".")
		b.Dir = repoRoot(t)
		if out, err := b.CombinedOutput(); err != nil {
			buildErr = fmt.Errorf("go build: %v\n%s", err, out)
		}
	})
	if buildErr != nil {
		t.Fatal(buildErr)
	}
	return binPath
}

// load is the workload specification a test runs: C closed-loop users with constant lengths, so
// that the users would stay in lock-step were it not for the protocol, and the protocol's values.
type load struct {
	users          int
	rampUpUs       int64
	durationUs     int64
	warmupUs       int64
	warmupRequests int
	numRequests    int
	protocol       string
	extra          string // further top-level keys of the specification
	rampZero       bool   // state ramp_up_us: 0 explicitly
	gaussianInput  bool   // the input lengths are gaussian, not constant
}

func (l load) yaml() string {
	var b strings.Builder
	b.WriteString("version: \"2\"\nseed: 3\ncategory: language\n")
	for k, v := range map[string]any{"protocol": l.protocol, "duration_us": l.durationUs, "warmup_us": l.warmupUs,
		"warmup_requests": l.warmupRequests, "num_requests": l.numRequests} {
		switch x := v.(type) {
		case string:
			if x != "" {
				fmt.Fprintf(&b, "%s: %s\n", k, x)
			}
		case int64:
			if x != 0 {
				fmt.Fprintf(&b, "%s: %d\n", k, x)
			}
		case int:
			if x != 0 {
				fmt.Fprintf(&b, "%s: %d\n", k, x)
			}
		}
	}
	b.WriteString(l.extra)
	fmt.Fprintf(&b, `clients:
  - id: users
    tenant_id: t
    slo_class: batch
    concurrency: %d
    arrival: {process: constant}
    input_distribution: %s
    output_distribution: {type: constant, params: {value: 64}}
`, l.users, l.inputDist())
	if l.rampUpUs != 0 || l.rampZero {
		fmt.Fprintf(&b, "    ramp_up_us: %d\n", l.rampUpUs)
	}
	return b.String()
}

func (l load) inputDist() string {
	if l.gaussianInput {
		return "{type: gaussian, params: {mean: 512, std_dev: 10, min: 400, max: 600}}"
	}
	return "{type: constant, params: {value: 512}}"
}

func blisArgs(t *testing.T, specPath string, flags ...string) []string {
	root := repoRoot(t)
	args := []string{"run", "--scenario", "gpt-oss-120b-h100-fp4-vllm-tp2.yaml", "--seed", "3", "--log", "error",
		"--workload-spec", specPath,
		"--scenarios", filepath.Join(root, "testdata", "bytegate", "scenarios"),
		"--catalog", substratedata.MustCatalog(), "--registry", substratedata.MustRegistry()}
	return append(args, flags...)
}

// try runs `blis run` on the load and returns its standard output and error.
func try(t *testing.T, l load, flags ...string) (stdout, stderr []byte, err error) {
	t.Helper()
	bin := binary(t)
	dir := t.TempDir()
	specPath := filepath.Join(dir, "workload.yaml")
	if werr := os.WriteFile(specPath, []byte(l.yaml()), 0o644); werr != nil {
		t.Fatal(werr)
	}
	cmd := exec.Command(bin, blisArgs(t, specPath, flags...)...)
	cmd.Dir = dir
	cmd.Env = []string{"HOME=" + dir, "PATH=" + os.Getenv("PATH")}
	var so, se bytes.Buffer
	cmd.Stdout, cmd.Stderr = &so, &se
	err = cmd.Run()
	return so.Bytes(), se.Bytes(), err
}

// run runs the load and parses its Result.
func run(t *testing.T, l load, flags ...string) result {
	t.Helper()
	stdout, stderr, err := try(t, l, flags...)
	if err != nil {
		t.Fatalf("blis run: %v\n%s\nspecification:\n%s", err, stderr, l.yaml())
	}
	var r result
	if err := json.Unmarshal(stdout, &r); err != nil {
		t.Fatalf("the Result is not JSON: %v", err)
	}
	if err := json.Unmarshal(stdout, &r.raw); err != nil {
		t.Fatal(err)
	}
	for i := range r.Rows {
		if rw := &r.Rows[i]; rw.Fate == "completed" && rw.E2EUs != nil {
			rw.CompletedAt = rw.ArrivalUs + *rw.E2EUs
		}
	}
	return r
}

func userOf(t *testing.T, sessionID string) int {
	t.Helper()
	var k int
	if _, err := fmt.Sscanf(sessionID[strings.LastIndex(sessionID, "_user_"):], "_user_%d", &k); err != nil {
		t.Fatalf("session id %q names no user", sessionID)
	}
	return k
}

// TestRampUpStartsUserKAtKRoverC: with ramp-up R and C users, the first request of user k
// arrives at k*R/C, and every later request of a user starts when its previous one completes.
func TestRampUpStartsUserKAtKRoverC(t *testing.T) {
	for _, c := range []struct {
		users  int
		rampUs int64
	}{{8, 4_000_000}, {7, 1_000_000}} {
		t.Run(fmt.Sprintf("%dusers-%dus", c.users, c.rampUs), func(t *testing.T) {
			r := run(t, load{users: c.users, rampUpUs: c.rampUs, durationUs: 12_000_000})
			first := map[int]int64{}
			last := map[int]row{}
			for _, rw := range r.Rows {
				k := userOf(t, rw.SessionID)
				if rw.RoundIndex == 0 {
					first[k] = rw.ArrivalUs
					last[k] = rw
					continue
				}
				// closed loop: a request is sent only after the user's previous one completed
				prev := last[k]
				if prev.Fate != "completed" || rw.ArrivalUs < prev.CompletedAt {
					t.Errorf("user %d round %d arrives at %d before round %d completed (%d)", k, rw.RoundIndex, rw.ArrivalUs, prev.RoundIndex, prev.CompletedAt)
				}
				last[k] = rw
			}
			if len(first) != c.users {
				t.Fatalf("%d users sent a first request, want %d", len(first), c.users)
			}
			for k := 0; k < c.users; k++ {
				if want := int64(k) * c.rampUs / int64(c.users); first[k] != want {
					t.Errorf("user %d starts at %d µs, want k*R/C = %d µs", k, first[k], want)
				}
			}
		})
	}
}

// TestRampUpZeroIsToday: a ramp-up of zero is no ramp-up, and a specification that states none of
// the protocol's fields is the run it always was. Everything the run did is the same; only the
// specification file differs.
func TestRampUpZeroIsToday(t *testing.T) {
	plain := run(t, load{users: 8, numRequests: 64})
	zero := run(t, load{users: 8, numRequests: 64, rampZero: true})
	for _, k := range []string{"request_rows", "metrics", "window", "requests", "reports", "frame", "breakdowns"} {
		if !bytes.Equal(plain.raw[k], zero.raw[k]) {
			t.Errorf("%s differs between ramp_up_us: 0 and none", k)
		}
	}
	zeros := 0
	for _, rw := range plain.Rows {
		if rw.RoundIndex == 0 && rw.ArrivalUs == 0 {
			zeros++
		}
	}
	if zeros != 8 {
		t.Errorf("%d users start at 0 without a ramp-up, want 8", zeros)
	}
	if plain.Frame.Protocol != nil || plain.Frame.Phases.Warmup.Rule != "none" {
		t.Errorf("a run that states no protocol has frame.protocol %+v and warm-up %+v", plain.Frame.Protocol, plain.Frame.Phases.Warmup)
	}
}

// TestDurationEndsTheRunAtATime: with duration_us no request starts after the end, the run needs
// no request count, and a request still in flight at the end is not a completed one.
func TestDurationEndsTheRunAtATime(t *testing.T) {
	const end = 6_000_000
	r := run(t, load{users: 8, durationUs: end, rampUpUs: 2_000_000})
	var completed int
	for _, rw := range r.Rows {
		if rw.ArrivalUs > end {
			t.Errorf("request %s starts at %d µs, after the end at %d µs", rw.ID, rw.ArrivalUs, end)
		}
		if rw.Fate == "completed" {
			completed++
			if rw.CompletedAt > end {
				t.Errorf("request %s is completed at %d µs, after the end", rw.ID, rw.CompletedAt)
			}
		}
	}
	if len(r.Rows) < 50 || r.Requests["in_flight_at_horizon"]+r.Requests["queued_at_horizon"] == 0 {
		t.Fatalf("the run (%d requests, %v) did not reach the duration with requests in flight; the test checks nothing", len(r.Rows), r.Requests)
	}
	if r.Window.EndUs != end || r.Window.Requests != completed {
		t.Errorf("window = %+v, want it to close at the end with the %d completed requests", r.Window, completed)
	}
	if h := r.Frame.Stop.HorizonS; h == nil || *h != 6 {
		t.Errorf("frame.stop.horizon_s = %v, want 6", h)
	}
}

// TestWarmupExcludesExactlyTheRequestsCompletedBeforeIt: the same run with and without a warm-up
// differs in the window by the requests that completed before the warm-up ended.
func TestWarmupExcludesExactlyTheRequestsCompletedBeforeIt(t *testing.T) {
	const warm = 3_000_000
	base := run(t, load{users: 8, durationUs: 10_000_000, rampUpUs: 2_000_000})
	w := run(t, load{users: 8, durationUs: 10_000_000, rampUpUs: 2_000_000, warmupUs: warm})
	if !reflect.DeepEqual(base.Rows, w.Rows) {
		t.Fatal("a warm-up changed what the run did; it may only change what is measured")
	}
	before, straddle := 0, 0
	for _, rw := range w.Rows {
		if rw.Fate == "completed" && rw.CompletedAt < warm {
			before++
		}
		if rw.Fate == "completed" && rw.ArrivalUs < warm && rw.CompletedAt >= warm {
			straddle++
		}
	}
	if before == 0 || straddle == 0 {
		t.Fatalf("%d requests completed in the warm-up and %d straddle its end; the test checks nothing", before, straddle)
	}
	if got := base.Window.Requests - w.Window.Requests; got != before {
		t.Errorf("the warm-up removed %d requests from the window, want the %d completed before it", got, before)
	}
	if w.Window.StartUs != warm || w.Window.EndUs != 10_000_000 {
		t.Errorf("window = %+v, want it to open at the end of the warm-up and close at the duration", w.Window)
	}
	if ph := w.Frame.Phases.Warmup; ph.Rule != "duration" || ph.DurationS != 3 {
		t.Errorf("frame.phases.warmup = %+v, want a 3 s duration", ph)
	}
}

// TestWarmupByRequestCount: a warm-up of N requests opens the window when the (N+1)th request
// starts, and leaves out the requests that completed before it.
func TestWarmupByRequestCount(t *testing.T) {
	const n = 20
	base := run(t, load{users: 8, durationUs: 10_000_000, rampUpUs: 2_000_000})
	w := run(t, load{users: 8, durationUs: 10_000_000, rampUpUs: 2_000_000, warmupRequests: n})
	arr := make([]int64, 0, len(w.Rows))
	for _, rw := range w.Rows {
		arr = append(arr, rw.ArrivalUs)
	}
	sort.Slice(arr, func(i, j int) bool { return arr[i] < arr[j] })
	if w.Window.StartUs != arr[n] {
		t.Errorf("window opens at %d µs, want the start of request %d at %d µs", w.Window.StartUs, n+1, arr[n])
	}
	before := 0
	for _, rw := range w.Rows {
		if rw.Fate == "completed" && rw.CompletedAt < arr[n] {
			before++
		}
	}
	if got := base.Window.Requests - w.Window.Requests; got != before || before == 0 {
		t.Errorf("the warm-up removed %d requests, want the %d completed before it (nonzero)", got, before)
	}
	if ph := w.Frame.Phases.Warmup; ph.Rule != "requests" || ph.Requests != n {
		t.Errorf("frame.phases.warmup = %+v, want %d requests", ph, n)
	}
}

// TestFiguresAreOverTheWindow: the reported throughput and latency are those of the requests
// completed in the window, over the window's length, not of the whole run.
func TestFiguresAreOverTheWindow(t *testing.T) {
	r := run(t, load{users: 8, durationUs: 10_000_000, rampUpUs: 2_000_000, warmupUs: 3_000_000})
	ws, we := r.Window.StartUs, r.Window.EndUs
	var n, toks int
	var ttft, e2e float64
	for _, rw := range r.Rows {
		if rw.Fate != "completed" || rw.CompletedAt < ws || rw.CompletedAt > we {
			continue
		}
		n++
		toks += rw.OutputToks
		ttft += float64(*rw.TTFTUs) / 1e3
		e2e += float64(*rw.E2EUs) / 1e3
	}
	if n == 0 || n != r.Window.Requests {
		t.Fatalf("%d requests completed in the window, the Result says %d", n, r.Window.Requests)
	}
	secs := float64(we-ws) / 1e6
	near := func(name string, got, want, tol float64) {
		t.Helper()
		if math.Abs(got-want) > tol*math.Max(1, math.Abs(want)) {
			t.Errorf("%s = %v, want %v over the window", name, got, want)
		}
	}
	near("request_throughput", r.Metrics["request_throughput"].Value, float64(n)/secs, 1e-9)
	near("output_tok_s", r.Metrics["output_tok_s"].Value, float64(toks)/secs, 1e-9)
	near("ttft_mean_ms", r.Metrics["ttft_mean_ms"].Value, ttft/float64(n), 1e-4)
	near("e2e_mean_ms", r.Metrics["e2e_mean_ms"].Value, e2e/float64(n), 1e-4)
	if got := r.Metrics["ttft_mean_ms"].Samples; got != n {
		t.Errorf("ttft_mean_ms is over %d samples, want the %d requests in the window", got, n)
	}
}

// TestGuideLLMConcurrentRules: the preset's rules are the ramp-up (user k of C at k*R/C), the end
// at a time with the requests in flight cancelled, and the window of the requests completed after
// the warm-up; the frame names the protocol with the values the run gave.
func TestGuideLLMConcurrentRules(t *testing.T) {
	const users, ramp, end, warm = 8, 4_000_000, 10_000_000, 2_000_000
	r := run(t, load{users: users, protocol: "guidellm-concurrent", rampUpUs: ramp, durationUs: end, warmupUs: warm})
	first := map[int]int64{}
	completed := 0
	for _, rw := range r.Rows {
		if rw.ArrivalUs > end {
			t.Errorf("request %s starts at %d, after the end", rw.ID, rw.ArrivalUs)
		}
		if rw.RoundIndex == 0 {
			first[userOf(t, rw.SessionID)] = rw.ArrivalUs
		}
		if rw.Fate == "completed" && rw.CompletedAt >= warm && rw.CompletedAt <= end {
			completed++
		}
	}
	for k := 0; k < users; k++ {
		if want := int64(k) * ramp / users; first[k] != want {
			t.Errorf("user %d starts at %d, want %d", k, first[k], want)
		}
	}
	if r.Requests["in_flight_at_horizon"]+r.Requests["queued_at_horizon"] == 0 {
		t.Error("no request was in flight at the end; the cancellation rule is not exercised")
	}
	if r.Window.StartUs != warm || r.Window.EndUs != end || r.Window.Requests != completed {
		t.Errorf("window = %+v, want [%d, %d] with the %d requests completed in it", r.Window, warm, end, completed)
	}
	p := r.Frame.Protocol
	if p == nil || p.Name != "guidellm-concurrent" || p.InFlightAtEnd != "cancelled" || !strings.Contains(p.Source, "GuideLLM 0.8.1") ||
		p.RampUpS == nil || *p.RampUpS != 4 || p.DurationS == nil || *p.DurationS != 10 {
		t.Errorf("frame.protocol = %+v, want guidellm-concurrent with ramp-up 4 s, duration 10 s, requests in flight cancelled", p)
	}
}

// TestCountClientRules: vllm bench serve and the InferenceX client start every user together,
// run a given number of requests and wait for all of them: nothing is cut at the end, and the
// window is the whole run, from the first start to the last completion.
func TestCountClientRules(t *testing.T) {
	for _, c := range []struct {
		preset string
		n      int
	}{{"vllm-bench-serve", 40}, {"inferencex-serving", 80}} {
		t.Run(c.preset, func(t *testing.T) {
			const users = 8
			r := run(t, load{users: users, protocol: c.preset, numRequests: c.n})
			var last int64
			together := 0
			for _, rw := range r.Rows {
				if rw.Fate != "completed" {
					t.Errorf("request %s is %s: the client waits for every request", rw.ID, rw.Fate)
				}
				if rw.RoundIndex == 0 && rw.ArrivalUs == 0 {
					together++
				}
				last = max(last, rw.CompletedAt)
			}
			if len(r.Rows) != c.n || together != users {
				t.Errorf("%d requests with %d users starting together, want %d and %d", len(r.Rows), together, c.n, users)
			}
			if r.Window.StartUs != 0 || r.Window.EndUs != last || r.Window.Requests != c.n {
				t.Errorf("window = %+v, want the whole run [0, %d] over all %d requests", r.Window, last, c.n)
			}
			p := r.Frame.Protocol
			if p == nil || p.Name != c.preset || p.InFlightAtEnd != "awaited" || p.RampUpS != nil || p.DurationS != nil || len(p.Unmodelled) == 0 {
				t.Errorf("frame.protocol = %+v, want %s: users together, run by count, requests awaited, the warm-up primer named as not simulated", p, c.preset)
			}
			if h := r.Frame.Stop.HorizonS; h != nil {
				t.Errorf("frame.stop.horizon_s = %v: the run is by count", *h)
			}
		})
	}
}

// TestRefusals names each refusal a specification can reach, by the protocol and the value.
func TestRefusals(t *testing.T) {
	for _, c := range []struct {
		name  string
		l     load
		flags []string
		want  string
	}{
		{"unknown protocol", load{users: 2, numRequests: 6, protocol: "wrk"}, nil, "wrk"},
		{"ramp-up the client does not take", load{users: 2, numRequests: 6, protocol: "vllm-bench-serve", rampUpUs: 2_000_000}, nil, "ramp_up_us, which protocol vllm-bench-serve"},
		{"duration the client does not take", load{users: 2, numRequests: 6, protocol: "vllm-bench-serve", durationUs: 2_000_000}, nil, "duration_us, which protocol vllm-bench-serve"},
		{"warm-up the client does not take", load{users: 2, numRequests: 6, protocol: "inferencex-serving", warmupUs: 1_000_000}, nil, "warmup_us, which protocol inferencex-serving"},
		{"horizon with a client that awaits every request", load{users: 2, numRequests: 6, protocol: "vllm-bench-serve"}, []string{"--horizon", "2000000"}, "vllm-bench-serve waits for every request"},
		{"count client without a count", load{users: 2, protocol: "vllm-bench-serve"}, nil, "num_requests"},
		{"unknown field", load{users: 2, numRequests: 6, extra: "ramp_up: 35s\n"}, nil, "ramp_up"},
		{"duration and horizon", load{users: 2, durationUs: 5_000_000}, []string{"--horizon", "5000000"}, "both end the run"},
		{"warm-up past the duration", load{users: 2, durationUs: 5_000_000, warmupUs: 6_000_000}, nil, "nothing would be measured"},
		{"warm-up count past the run", load{users: 2, numRequests: 6, warmupRequests: 50}, nil, "none is left"},
		{"negative duration", load{users: 2, numRequests: 6, durationUs: -1}, nil, "duration_us"},
		{"two warm-ups", load{users: 2, numRequests: 6, warmupUs: 1, warmupRequests: 2}, nil, "exclusive"},
	} {
		t.Run(c.name, func(t *testing.T) {
			_, stderr, err := try(t, c.l, c.flags...)
			if err == nil {
				t.Fatalf("blis accepted the specification:\n%s", c.l.yaml())
			}
			if !strings.Contains(string(stderr), c.want) {
				t.Errorf("refusal %q does not say %q", stderr, c.want)
			}
		})
	}
}

// TestRateWorkloadsRefuseTheProtocol: the protocol's fields apply to a closed-loop run only.
func TestRateWorkloadsRefuseTheProtocol(t *testing.T) {
	bin := binary(t)
	dir := t.TempDir()
	spec := filepath.Join(dir, "rate.yaml")
	body := "version: \"2\"\nseed: 3\ncategory: language\naggregate_rate: 4\nnum_requests: 6\nduration_us: 5000000\nclients:\n" +
		"  - {id: c, tenant_id: t, slo_class: batch, rate_fraction: 1, arrival: {process: constant}," +
		" input_distribution: {type: constant, params: {value: 64}}, output_distribution: {type: constant, params: {value: 8}}}\n"
	if err := os.WriteFile(spec, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(bin, blisArgs(t, spec)...)
	cmd.Dir = dir
	cmd.Env = []string{"HOME=" + dir, "PATH=" + os.Getenv("PATH")}
	var se bytes.Buffer
	cmd.Stderr = &se
	if err := cmd.Run(); err == nil || !strings.Contains(se.String(), "closed-loop") {
		t.Errorf("a rate workload with duration_us: err %v, stderr %q; want a closed-loop refusal", err, se.String())
	}
}

// lengths are the distinct prompt and output lengths of the completed requests, and their ranges.
func lengths(r result) (in, out map[int]bool, inLo, inHi, outLo, outHi int) {
	in, out = map[int]bool{}, map[int]bool{}
	inLo, outLo = math.MaxInt, math.MaxInt
	for _, rw := range r.Rows {
		if rw.Fate != "completed" {
			continue
		}
		in[rw.PromptToks], out[rw.OutputToks] = true, true
		inLo, inHi = min(inLo, rw.PromptToks), max(inHi, rw.PromptToks)
		outLo, outHi = min(outLo, rw.OutputToks), max(outHi, rw.OutputToks)
	}
	return
}

// TestInferenceXDrawsItsLengths: the InferenceX client draws each request's input and output
// length uniformly over [floor(0.8 n), n], so the users do not stay in lock-step; a ratio of 1
// is the nominal length; a stated ratio overrides the default.
func TestInferenceXDrawsItsLengths(t *testing.T) {
	r := run(t, load{users: 8, protocol: "inferencex-serving", numRequests: 160})
	in, out, inLo, inHi, outLo, outHi := lengths(r)
	if inLo < 409 || inHi > 512 || outLo < 51 || outHi > 64 {
		t.Errorf("prompt lengths [%d, %d] and output lengths [%d, %d] leave [0.8n, n] = [409, 512] and [51, 64]", inLo, inHi, outLo, outHi)
	}
	if len(in) < 20 || len(out) < 5 {
		t.Errorf("%d distinct prompt lengths and %d distinct output lengths: the lengths are not drawn", len(in), len(out))
	}
	if p := r.Frame.Protocol; p == nil || p.RangeRatio == nil || *p.RangeRatio != 0.8 || p.LengthDraw != "lower_fraction" {
		t.Errorf("frame.protocol = %+v, want the range ratio 0.8 and its draw", p)
	}
	one := run(t, load{users: 8, protocol: "inferencex-serving", numRequests: 160, extra: "random_range_ratio: 1\n"})
	in, out, inLo, _, outLo, _ = lengths(one)
	if len(in) != 1 || len(out) != 1 || inLo != 512 || outLo != 64 {
		t.Errorf("with random_range_ratio 1 the lengths are %v and %v, want the constant 512 and 64", in, out)
	}
	half := run(t, load{users: 8, protocol: "inferencex-serving", numRequests: 160, extra: "random_range_ratio: 0.5\n"})
	_, _, inLo, inHi, outLo, outHi = lengths(half)
	if inLo < 256 || inHi > 512 || inLo > 340 || outLo < 32 || outHi > 64 {
		t.Errorf("with random_range_ratio 0.5 the prompt lengths [%d, %d] and output lengths [%d, %d] are not drawn over [256, 512] and [32, 64]", inLo, inHi, outLo, outHi)
	}
}

// TestVLLMBenchServeDrawsNoRangeByDefault: vllm bench serve's random range ratio defaults to 0.0,
// every length the nominal one; a stated ratio r draws over [floor(n(1-r)), ceil(n(1+r))].
func TestVLLMBenchServeDrawsNoRangeByDefault(t *testing.T) {
	r := run(t, load{users: 8, protocol: "vllm-bench-serve", numRequests: 80})
	if in, out, _, _, _, _ := lengths(r); len(in) != 1 || len(out) != 1 {
		t.Errorf("default lengths %v and %v, want the constant nominal ones", in, out)
	}
	if p := r.Frame.Protocol; p == nil || p.RangeRatio != nil {
		t.Errorf("frame.protocol = %+v, want no range ratio", p)
	}
	h := run(t, load{users: 8, protocol: "vllm-bench-serve", numRequests: 160, extra: "random_range_ratio: 0.5\n"})
	in, _, inLo, inHi, outLo, outHi := lengths(h)
	if inLo < 256 || inHi > 768 || outLo < 32 || outHi > 96 || len(in) < 20 || inHi <= 512 {
		t.Errorf("with random_range_ratio 0.5 the prompt lengths [%d, %d] (%d distinct) and output lengths [%d, %d] are not drawn over [256, 768] and [32, 96]", inLo, inHi, len(in), outLo, outHi)
	}
}

// TestLengthRangeRefusals: a protocol without a length draw refuses the ratio by name, and a
// client without nominal lengths is refused.
func TestLengthRangeRefusals(t *testing.T) {
	for name, c := range map[string]struct {
		l    load
		want string
	}{
		"client that draws none": {load{users: 2, protocol: "guidellm-concurrent", numRequests: 6, extra: "random_range_ratio: 0.8\n"}, "random_range_ratio, which protocol guidellm-concurrent"},
		"no protocol":            {load{users: 2, numRequests: 6, extra: "random_range_ratio: 0.8\n"}, "protocol's value"},
		"gaussian lengths":       {load{users: 2, protocol: "inferencex-serving", numRequests: 6, gaussianInput: true}, "not a constant one"},
		"ratio above 1":          {load{users: 2, protocol: "inferencex-serving", numRequests: 6, extra: "random_range_ratio: 1.5\n"}, "random_range_ratio"},
		"symmetric at 1":         {load{users: 2, protocol: "vllm-bench-serve", numRequests: 6, extra: "random_range_ratio: 1\n"}, "below 1"},
	} {
		t.Run(name, func(t *testing.T) {
			_, stderr, err := try(t, c.l)
			if err == nil || !strings.Contains(string(stderr), c.want) {
				t.Errorf("err %v, stderr %q; want a refusal saying %q", err, stderr, c.want)
			}
		})
	}
}
