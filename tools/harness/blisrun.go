package harness

// blisrun.go is the harness's only route to a simulation: it writes the point as files and
// runs `blis replay` on them, the way any user replays a trace (#1902).
//
// Replay rather than `blis run`, because the benchmark's workload is a fixed list of requests
// with known lengths in a known order, and a TraceV2 states exactly that. `blis run` would
// re-sample the lengths with BLIS's own generator.

import (
	"bytes"
	_ "embed"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"

	"github.com/inference-sim/inference-sim/engines/vllm/core/build"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/trace"

	"github.com/inference-sim/inference-sim/sim/workload"
)

// RequireBlis refuses a blis binary path that is empty or does not name an executable file,
// naming how to provide one. Scorers call it before their first point so a missing binary is
// one clear error rather than one failure per point.
func RequireBlis(path string) error {
	if path == "" {
		return errors.New("harness: no blis binary given. Every point is simulated by `blis replay`; " +
			"build it with `go build -o blis .` at the repository root and pass its path " +
			"(-blis on the scorer commands, Config.Blis in code)")
	}
	fi, err := os.Stat(path)
	if err != nil {
		return fmt.Errorf("harness: blis binary %q: %w", path, err)
	}
	if fi.IsDir() || fi.Mode()&0o111 == 0 {
		return fmt.Errorf("harness: blis binary %q is not an executable file", path)
	}
	return nil
}

// writeScenarioVariant writes the scenario file src to dst with its single pool's run settings
// replaced by pc's, through the engine's build package (engines/vllm/core/build.ScenarioVariant), which owns the engine
// block: max_num_seqs, max_num_batched_tokens, block_size, enable_prefix_caching,
// max_model_len, gpu_memory_utilization, parallel.enable_expert_parallel, enable_extensible_kv_cache: false
// for a run of a release before v0.34.0 (build.PredatesExtensibleKVCache), all2all_backend:
// allgather_reducescatter for an expert-parallel run of a release before the "auto" default that the
// scenario leaves to "auto" (build.PredatesAutoAll2All) and, when the run
// passed one, max_cudagraph_capture_size. Everything else is carried over as the committed file
// states it. A scenario stating more than one pool is refused: the corpus scores aggregated
// serving, and the resolved settings describe one engine.
//
// A non-nil router becomes the variant's router block (its paths relative to dst's directory); a
// committed scenario that already states one is refused rather than overwritten.
func writeScenarioVariant(src, dst string, pc PointConfig, router *deployment.Router) error {
	out, err := build.ScenarioVariant(src, pc.runSettings(), router)
	if err != nil {
		return err
	}
	return os.WriteFile(dst, out, 0o644)
}

// blisArgs is the `blis replay` command line for one point: the variant scenario's file name
// and directory, the point's trace, and the Result on standard output. dp is not on it: the command reads
// the scenario's data-parallel width and places that many per-rank replicas itself.
//
// The pool flags are the benchmark's concurrency gate. With --concurrent-sessions CONC every
// trace record is a one-round session, the first CONC start at t=0, and each later one is
// admitted, in trace order, when a session completes (workload.BuildSessionPool and
// SessionPoolDriver.OnComplete) -- the semaphore of CONC the client holds its 10*CONC tasks
// under. --total-sessions equals the trace length, so no session is cloned, and
// --shuffle-corpus is absent, so the order is the trace's. No --think-time-ms: a pooled
// session is admitted at the completion tick, which is the client's zero-wait behaviour at
// --request-rate inf. No per-request deadline: the trace states none (deadline_us 0), as the
// client sets no timeout on a request.
//
// A phased trace (the primed run) is not pooled: the replay refuses closed-loop and pooled replays of phases
// (inference-sim#1926), so it replays with --session-mode fixed and no pool flags, and the trace header's
// per-phase concurrency is the gate.
func blisArgs(cfg Config, scenarioName, scenarioDir, headerPath, dataPath string, sessions, concurrency int, phased bool) []string {
	gate := []string{"--session-mode", "closed-loop",
		"--concurrent-sessions", strconv.Itoa(concurrency), "--total-sessions", strconv.Itoa(sessions)}
	if phased {
		gate = []string{"--session-mode", "fixed"}
	}
	args := []string{
		"replay",
		"--scenario", scenarioName,
		"--scenarios", scenarioDir,
		"--catalog", cfg.Catalog,
		"--registry", cfg.Registry,
		"--trace-header", headerPath,
		"--trace-data", dataPath,
	}
	args = append(args, gate...)
	return append(args, "--seed", strconv.FormatInt(cfg.Seed, 10), "--format", "json", "--log", "error")
}

// pointTrace is one point's main phase as a TraceV2: request i of the benchmark is record i,
// a one-round session asking for exactly the fixture's target lengths. Nothing else is
// stated -- no prefix group (the benchmark's random prompts share none), no deadline, no
// arrival time beyond 0 (the pool, not the trace, decides when each one starts).
func pointTrace(pl PointLengths) (*workload.TraceHeader, []workload.TraceRecord) {
	header := &workload.TraceHeader{
		Version:  workload.TraceVersion,
		TimeUnit: "microseconds",
		Mode:     "generated",
	}
	records := make([]workload.TraceRecord, len(pl.InputLens))
	for i := range pl.InputLens {
		records[i] = workload.TraceRecord{
			RequestID:    i,
			ClientID:     "inferencex-benchmark-serving",
			SessionID:    "main-" + strconv.Itoa(i),
			RoundIndex:   0,
			Streaming:    true,
			InputTokens:  pl.InputLens[i],
			OutputTokens: pl.OutputLens[i],
			Status:       "ok",
		}
	}
	return header, records
}

// replayRun is one `blis replay` invocation: the trace and the pool that gates it.
type replayRun struct {
	header   *workload.TraceHeader
	records  []workload.TraceRecord
	sessions int  // --total-sessions: the trace's session count
	pool     int  // --concurrent-sessions
	phased   bool // the header's drain-gated phases gate it: no pool flags
}

// mainPhase is the point's main phase alone, as pointTrace states it.
func mainPhase(pl PointLengths) replayRun {
	h, r := pointTrace(pl)
	return replayRun{header: h, records: r, sessions: len(r), pool: pl.Concurrency}
}

// The primed main phase -- request 0's prompt already in the prefix cache when the main phase
// starts -- is two drain-gated phases of the trace header (inference-sim#1926, #2156, #2166), so that
// BLIS itself carries nothing of the benchmark's protocol:
//
//   - phase "warmup": `copies` one-round sessions, each a copy of request 0 (its prompt as a shared
//     prefix group, zero further tokens, its output length);
//   - phase "main": the main requests, request 0 in the same prefix group, so its prompt is
//     token-for-token the warm-up copy's. The replay starts it when the warm-up has drained.
//
// Each phase runs at most CONC requests at once, as the client's semaphore of CONC does: the first
// CONC main requests start together at the drain, in trace order, exactly as the cold main phase
// starts at 0, and each later one is sent when a main request ends. copies is the deployment's dp
// width: the harness's router places by requests in flight (vllm-dp-lb.epp.yaml), so each copy goes
// to a replica not yet holding one, every replica ends up holding request 0's prompt, and the main
// phase starts on idle replicas as in the cold run.
const (
	primeWarmupPhase = "warmup"
	primeMainPhase   = "main"
	primePrefixGroup = "request-0-prompt"
)

// primedPhase is pointTrace with request 0's prompt cached by `copies` warm-up copies.
func primedPhase(pl PointLengths, copies int) replayRun {
	h, main := pointTrace(pl)
	n := len(main)
	h.Phases = []trace.Phase{
		{Name: primeWarmupPhase, Concurrency: pl.Concurrency},
		{Name: primeMainPhase, Start: trace.StartAfterDrain, Concurrency: pl.Concurrency},
	}
	var records []workload.TraceRecord
	for j := 0; j < copies; j++ {
		records = append(records,
			workload.TraceRecord{RequestID: n + j, ClientID: "inferencex-benchmark-serving", SessionID: "warmup-" + strconv.Itoa(j),
				RoundIndex: 0, PrefixGroup: primePrefixGroup, PrefixLength: pl.InputLens[0], Streaming: true,
				InputTokens: 0, OutputTokens: pl.OutputLens[0], Status: "ok", Phase: primeWarmupPhase})
	}
	for i := range main {
		main[i].Phase = primeMainPhase
	}
	main[0].PrefixGroup, main[0].PrefixLength, main[0].InputTokens = primePrefixGroup, pl.InputLens[0], 0
	records = append(records, main...)
	return replayRun{header: h, records: records, sessions: n + copies, pool: pl.Concurrency, phased: true}
}

// vllmDPLoadBalancer is the router configuration of every point: vLLM's data-parallel load
// balancer sends a request to the rank with the fewest requests in flight, and BLIS simulates
// each rank as a replica behind the llm-d router, so the router places by requests in flight.
//
//go:embed vllm-dp-lb.epp.yaml
var vllmDPLoadBalancer []byte

// vllmDPLoadBalancerFile is the name the variant scenario's router block gives that configuration.
const vllmDPLoadBalancerFile = "vllm-dp-lb.epp.yaml"

// runBlis runs one point through `blis replay` in a fresh temporary directory and returns the
// Result, read from standard output.
func runBlis(cfg Config, scenarioName string, pc PointConfig, run replayRun) (*result.Result, error) {
	dir, err := os.MkdirTemp("", "blis-harness-")
	if err != nil {
		return nil, err
	}
	defer func() { _ = os.RemoveAll(dir) }()

	// The router places like vLLM's own data-parallel balancer: the variant's router block names
	// vllm-dp-lb.epp.yaml, written beside it.
	if err := os.WriteFile(filepath.Join(dir, vllmDPLoadBalancerFile), vllmDPLoadBalancer, 0o644); err != nil {
		return nil, err
	}
	if err := writeScenarioVariant(filepath.Join(cfg.Repos.Scenarios, scenarioName),
		filepath.Join(dir, scenarioName), pc, &deployment.Router{EndpointPickerConfig: vllmDPLoadBalancerFile}); err != nil {
		return nil, err
	}
	records := run.records
	headerPath, dataPath := filepath.Join(dir, "trace.yaml"), filepath.Join(dir, "trace.csv")
	if err := workload.ExportTraceV2(run.header, records, headerPath, dataPath); err != nil {
		return nil, err
	}

	cmd := exec.Command(cfg.Blis, blisArgs(cfg, scenarioName, dir, headerPath, dataPath,
		run.sessions, run.pool, run.phased)...)
	// From the repository root, as a user runs it: the command reads its bundled defaults.yaml
	// relative to the working directory, and scorer tests run from their package directory.
	cmd.Dir = repoRoot()
	var stderr, stdout bytes.Buffer
	cmd.Stderr, cmd.Stdout = &stderr, &stdout
	// stdout is one Result (contracts/spec/result); everything the harness reads is in it, the
	// per-request rows included (#2071).
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("blis replay: %w: %s", err, lastLines(stderr.String(), 10))
	}
	var out result.Result
	if err := result.Unmarshal(stdout.Bytes(), &out); err != nil {
		return nil, fmt.Errorf("blis replay wrote no Result this build reads: %w", err)
	}
	if len(out.RequestRows) == 0 {
		return nil, errors.New("blis replay's Result has no request_rows")
	}
	// The measured point completed every request it sent, so the simulated one must too: an
	// average over the survivors of a run that timed out, dropped or never finished requests
	// describes a different, easier point (the slowest requests are the ones lost). The Result
	// counts every generated request's fate once, so completed == generated == sent leaves no
	// request with another fate.
	q := out.Requests
	if q.Generated != len(records) || q.Completed != len(records) || q.LengthCapped > 0 {
		return nil, fmt.Errorf("blis replay completed %d of %d generated request(s), %d sent (%d dropped, %d timed out, "+
			"%d length-capped, %d queued and %d in flight at the horizon, %d not started)",
			q.Completed, q.Generated, len(records), sumDropped(q.Dropped), q.TimedOut,
			q.LengthCapped, q.QueuedAtHorizon, q.InFlightAtHorizon, q.NotStarted)
	}
	return &out, nil
}

// sumDropped is the number of requests dropped for any reason.
func sumDropped(d map[result.DropReason]int) int {
	n := 0
	for _, v := range d {
		n += v
	}
	return n
}

// repoRoot is this repository's root, located from this file's compiled-in path
// (<repo>/tools/harness/blisrun.go) rather than the working directory, the same way
// kernelmodel locates its vendored roots.
func repoRoot() string {
	_, self, _, ok := runtime.Caller(0)
	if !ok {
		return "."
	}
	return filepath.Join(filepath.Dir(self), "..", "..")
}

// lastLines keeps an error message to the tail of a long stderr.
func lastLines(s string, n int) string {
	lines := strings.Split(strings.TrimRight(s, "\n"), "\n")
	if len(lines) > n {
		lines = lines[len(lines)-n:]
	}
	return strings.Join(lines, "\n")
}
