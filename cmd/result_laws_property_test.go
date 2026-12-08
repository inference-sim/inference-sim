package cmd

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"pgregory.net/rapid"
)

// resultLaws is the part of a Result the closed-loop laws read: the measured window, the
// window's request throughput and mean E2E, the whole-run counts, and every request row.
type resultLaws struct {
	Window struct {
		DurationS float64 `json:"duration_s"`
		Requests  int     `json:"requests"`
		StartUs   int64   `json:"start_us"`
		EndUs     int64   `json:"end_us"`
	} `json:"window"`
	Metrics map[string]struct {
		Value   float64 `json:"value"`
		Samples int     `json:"samples"`
	} `json:"metrics"`
	Requests struct {
		Completed int `json:"completed"`
	} `json:"requests"`
	Rows []struct {
		Fate     string  `json:"fate"`
		Phase    string  `json:"phase"`
		TTFTUs   float64 `json:"ttft_us"`
		TPOTUs   float64 `json:"tpot_us"`
		E2EUs    float64 `json:"e2e_us"`
		EndedUs  int64   `json:"ended_us"`
		Arrival  int64   `json:"arrival_us"`
		OutputTk int     `json:"output_tokens"`
	} `json:"request_rows"`
}

// The laws a closed loop of C clients with no think time obeys over its measured window,
// checked on BLIS's own Result for generated loads (design: the Result's window and its
// metrics describe one request set):
//
//   - the window's request count over its duration is the reported request throughput, and
//     the window's E2E mean is taken over exactly those requests;
//   - C clients can hold at most C requests at a time, so the time the measured requests spend
//     inside the window sums to at most C times the window (the response-time law, X (R + Z) <= C
//     with Z = 0). A request that began before the window opened and completed inside it is
//     measured (GuideLLM counts the requests that overlap its window, ends inclusive) and holds a
//     client only from the opening on;
//   - and at least C x (T - max E2E): every client is busy except while its last request is cut
//     by the window's end (the drain bound);
//   - each request's E2E is its first token plus its remaining tokens at its TPOT.
//
// The counts, rates and means are Result fields; nothing here reads the engine.
func TestAClosedLoopResultObeysTheResponseTimeLaw(t *testing.T) {
	rapid.Check(t, func(rt *rapid.T) {
		c := rapid.IntRange(1, 12).Draw(rt, "clients")
		n := rapid.IntRange(2*c, 4*c+12).Draw(rt, "requests")
		seed := rapid.IntRange(1, 1000).Draw(rt, "seed")
		// A warm-up by request count opens the window at the first arrival after it; requests that
		// complete inside the window are measured whichever phase they started in (GuideLLM's rule).
		warm := rapid.IntRange(0, n/2).Draw(rt, "warmup requests")
		doc := fmt.Sprintf("kind: Frame\nschema_version: 1\nseed: %d\nstop: {rule: workload_end}\n", seed)
		if warm > 0 {
			doc += fmt.Sprintf("warmup: {requests: %d}\n", warm)
		}
		frameFile := filepath.Join(t.TempDir(), "frame.yaml")
		if err := os.WriteFile(frameFile, []byte(doc), 0o644); err != nil {
			rt.Fatal(err)
		}
		stdout, stderr, err := runKernelCLI(t, "run", "--scenario", "llama-3.1-70b-instruct-h200-fp8-vllm-tp4.yaml",
			"--concurrency", itoa(c), "--num-requests", itoa(n), "--frame", frameFile)
		if err != nil {
			rt.Fatalf("run: %v\n%s", err, stderr)
		}
		var r resultLaws
		if err := json.Unmarshal([]byte(stdout), &r); err != nil {
			rt.Fatalf("Result: %v", err)
		}
		T := r.Window.DurationS
		if T <= 0 || r.Window.Requests == 0 {
			rt.Fatalf("empty window %+v", r.Window)
		}
		x := r.Metrics["request_throughput"].Value
		if got := float64(r.Window.Requests) / T; math.Abs(got-x) > 1e-9*x {
			rt.Fatalf("window holds %d requests over %.6f s (%.9f/s), the Result reports %.9f/s",
				r.Window.Requests, T, got, x)
		}
		if s := r.Metrics["e2e_mean_ms"].Samples; s != r.Window.Requests {
			rt.Fatalf("E2E mean over %d requests, the window holds %d", s, r.Window.Requests)
		}
		var sum, full, longest float64
		measured := 0
		for _, q := range r.Rows {
			// A request is in the window when its last token is: arrival plus E2E (ended_us also
			// holds the host's completion work after the last token).
			done := q.Arrival + int64(q.E2EUs)
			if q.Phase == "warmup" || q.Fate != "completed" || done < r.Window.StartUs || done > r.Window.EndUs {
				continue
			}
			measured++
			e := q.E2EUs / 1e6
			full += e
			// The part of the request inside the window: a request that began before the window opened
			// holds a client only from the opening on.
			in := float64(done-max(q.Arrival, r.Window.StartUs)) / 1e6
			sum += in
			longest = math.Max(longest, e)
			if q.OutputTk > 1 {
				want := q.TTFTUs + float64(q.OutputTk-1)*q.TPOTUs
				if math.Abs(want-q.E2EUs) > 1e-6*q.E2EUs+1 {
					rt.Fatalf("a request's E2E is %.0f us; its TTFT and %d tokens at its TPOT give %.0f us",
						q.E2EUs, q.OutputTk, want)
				}
			}
		}
		if measured != r.Window.Requests {
			rt.Fatalf("%d completed rows end inside the window, the window counts %d", measured, r.Window.Requests)
		}
		mean := r.Metrics["e2e_mean_ms"].Value / 1e3
		if math.Abs(mean*float64(measured)-full) > 1e-6*full {
			rt.Fatalf("E2E mean %.6f s over %d requests is %.6f s in all, the rows sum to %.6f s",
				mean, measured, mean*float64(measured), full)
		}
		if sum > float64(c)*T*(1+1e-9) {
			rt.Fatalf("the measured requests spend %.6f s in the window, more than %d clients can hold in %.6f s (X(R+Z)/C = %.4f)",
				sum, c, T, sum/(float64(c)*T))
		}
		if lo := float64(c) * (T - longest); sum < lo*(1-1e-9) {
			rt.Fatalf("the measured requests spend %.6f s in the window, below the drain bound C(T - max E2E) = %.6f s", sum, lo)
		}
	})
}
