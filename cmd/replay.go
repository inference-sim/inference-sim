package cmd

import (
	"fmt"
	"math"
	"os"
	"time"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	sim "github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/check"
	"github.com/inference-sim/inference-sim/sim/cluster"
	"github.com/inference-sim/inference-sim/sim/llmd"
	"github.com/inference-sim/inference-sim/sim/workload"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/measurement"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/trace"
	schemaworkload "github.com/inference-sim/inference-sim/substrate/contracts/spec/workload"
)

var (
	traceHeaderPath     string
	traceDataPath       string
	replayTraceOutput   string // File prefix for TraceV2 re-export (<prefix>.yaml + <prefix>.csv)
	replaySessionMode   string
	replayThinkTimeMs   int
	replayThinkTimeDist string // distribution spec for think time (e.g. "lognormal:mu=2.0,sigma=0.6,min=3s,max=30s")
	// saturationReport is declared in root.go and shared by run and replay

	replayConcurrentSessions int  // >0 enables fixed-pool closed-loop replay (N concurrent sessions)
	replayTotalSessions      int  // total sessions to replay when pooling (0 = corpus size)
	replayShuffleCorpus      bool // randomize corpus step order (pool mode only; seeded from --seed) (#1480)
)

var replayCmd = &cobra.Command{
	Use:   "replay",
	Short: "Replay a TraceV2 file through the discrete-event simulator",
	Long: `Replay takes a TraceV2 file (header YAML + data CSV) and runs the DES against the
exact request sequence captured in the trace. Unlike 'blis run', it does not generate
requests from distributions — the request sequence is fully determined by the trace.

The Result document on standard output carries the per-request rows (request_rows).

The trace is in trace format version 4. A version 3 trace is refused; convert it with
'blis convert trace'.

Known limitations:
  - Every request is measured; a trace states no warm-up.
  - Multi-model traces: per-request Model field is propagated to the simulator, but
    the deployment (--scenario) applies globally to all requests.
  - Horizon: --horizon defaults to 2x the latest arrival time. For heavy-load traces
    where requests queue past 2x max_arrival, pass --horizon explicitly and monitor
    still_queued/still_running in the aggregate metrics output.

Example:
  blis replay --trace-header t.yaml --trace-data d.csv \
    --scenario <scenario.yaml> --scenarios <dir>

With --check, replay applies every start-up rule (the trace load among them) and stops before the
first simulated step: it prints one check document ({"valid", "refusals", "warnings"}) instead of a
Result, and exits 0 when the replay is valid, 1 when it is refused, 2 when it could not run.`,
	Run: func(cmd *cobra.Command, args []string) {
		if checkOnly {
			runCheck(func() { replayCommand(cmd, "replay", (*replaySession).check) })
			return
		}
		replayCommand(cmd, "replay", (*replaySession).runExact)
	},
}

// replaySession is what the start-up of a replayed source (blis replay, and blis estimate given a
// trace or an agentic corpus) hands its evaluator: the requests as the one source resolver and
// loaders built them, the deployment as the one resolution adopted it, and the cluster assembled
// from both (SIM-25).
type replaySession struct {
	cmd            *cobra.Command
	command        string
	started        time.Time
	traceData      *workload.TraceV2
	agx            *agentXRun
	requests       []*sim.Request
	allRequests    []*sim.Request
	sessionMgr     *workload.SessionManager
	poolDriver     *workload.SessionPoolDriver
	kvOffloadCfg   kvOffloadConfig
	loraCfg        loraConfig
	config         cluster.DeploymentConfig
	cs             *cluster.ClusterSimulator
	gw             *llmd.Gateway
	model          string
	loraAdapters   []string
	router         routerInputs
	satTracer      *saturationTracer
	followUps      []*sim.Request
	thinkUsByReqID map[string]int64
}

// replayCommand is the start-up that blis replay and blis estimate share for a replayed source,
// and then the evaluator the command names.
func replayCommand(cmd *cobra.Command, command string, evaluate func(*replaySession)) {
	var err error
	level, err := logrus.ParseLevel(logLevel)
	if err != nil {
		checkInputFatalf("Invalid log level: %s", logLevel)
	}
	logrus.SetLevel(level)
	checkWarnLevel()
	applyFrameDocument(command, cmd)
	validateRouterFlags()
	checkResultFlags()
	defer applyFromResult(command, cmd)()
	snapshotResultFlags(command, cmd)
	defer applyScenarioHomes(cmd)()
	// A plugin of a seam that does not state run/replay parity is refused here, as the
	// autoscaler below is (INV-13).
	checkScenarioPlugins(command, true)
	validateRouterFlags()

	// Validate required inputs (BC-6, BC-8). An agentic replay (#1937) reads its
	// corpus instead of a TraceV2 file.
	// One resolver names the workload source for every inference command (SIM-24).
	kind, srcErr := resolveWorkloadSource(cmd, command)
	if srcErr != nil {
		checkInputFatalf("%v", srcErr) // the command line names no source, or names two
	}
	if command == "estimate" && kind == sourceAgentic {
		// estimate's one --workload-spec and --concurrency state the agentic replay's too
		agxWorkloadSpec, agxConcurrency = workloadSpecPath, concurrency
	}
	if command == "estimate" && cmd.Flags().Changed("think-time-ms") {
		replayThinkTimeMs = thinkTimeMs // estimate's one --think-time-ms states a trace's too
	}
	if kind == sourceTrace {
		if traceHeaderPath == "" {
			checkInputFatalf("--trace-header is required")
		}
		if traceDataPath == "" {
			checkInputFatalf("--trace-data is required")
		}
		if _, statErr := os.Stat(traceHeaderPath); os.IsNotExist(statErr) {
			checkInputFatalf("--trace-header file not found: %s", traceHeaderPath)
		}
		if _, statErr := os.Stat(traceDataPath); os.IsNotExist(statErr) {
			checkInputFatalf("--trace-data file not found: %s", traceDataPath)
		}
	}
	// Same as runCmd: the deployment and the engine knobs come
	// from the scenario and the kernel, resolved before any gate reads them.
	adoptKernelDeployment(cmd)
	if model == "" {
		logrus.Fatalf("LLM name not provided. Exiting simulation.")
	}

	// Load trace (BC-1). An agentic replay builds its driver from the corpus instead
	// and carries an empty generated-mode header through the shared path below.
	var agx *agentXRun
	var agxInitial []*sim.Request
	var traceData *workload.TraceV2
	if agentXRequested() {
		agx, agxInitial = buildAgentXRun(cmd)
		traceData = &workload.TraceV2{Header: workload.TraceHeader{Version: workload.TraceVersion, TimeUnit: "microseconds", Mode: "generated"}}
		replaySessionMode = "agentic"
	} else {
		traceData, err = workload.LoadTraceV2(traceHeaderPath, traceDataPath)
		if err != nil {
			logrus.Fatalf("Failed to load trace: %v", err)
		}
		logrus.Infof("Loaded trace: %d records (mode=%s)", len(traceData.Records), traceData.Header.Mode)
		// The terms the run's workload stated are the workload layer of the acceptance
		// resolution, which runs below (DEV-7, #2115); a selector flag still overrides them.
		workloadAcceptance = traceData.Header.Acceptance
	}

	// #2146: refuse a trace whose source run had a multi-node fleet. Cross-node
	// collective traffic is charged to step time, but replay cannot reconstruct a
	// multi-node fleet — node pools are `blis run`-only and rejected below — so
	// replaying such a trace would silently reproduce the workload at single-node
	// speed, faster than the run it came from. INV-13 requires a loud failure for a
	// feature replay cannot reproduce, never silent degradation. Absent/0/1 (every
	// run without multi-node placement) passes through untouched.
	if span := traceData.Header.MaxNodesSpanned; span > 1 {
		logrus.Fatalf("blis replay cannot reproduce this trace: its source run placed a model "+
			"instance across %d nodes (max_nodes_spanned=%d in the trace header), and cross-node "+
			"collective traffic is charged to step time (#1530). Replay does not support node_pools, "+
			"so it would model the same workload at single-node speed — faster than the run that "+
			"produced this trace. Re-run the workload with `blis run` if you need multi-node timing.",
			span, span)
	}

	// Validate session mode flags (BC-11)
	// fixed-accumulate (#1692): recorded (open-loop) arrivals like "fixed", but with
	// the growing accumulate-delta input reconstructed like "closed-loop". It is the
	// only faithful replay mode for a high-concurrency agentic corpus — see the guards
	// and request-building branch below.
	if replaySessionMode != "fixed" && replaySessionMode != "closed-loop" && replaySessionMode != "fixed-accumulate" && agx == nil {
		logrus.Fatalf("--session-mode must be \"fixed\", \"closed-loop\", or \"fixed-accumulate\", got %q", replaySessionMode)
	}
	if err := check.DurationMs("--think-time-ms", int64(replayThinkTimeMs)); err != nil {
		logrus.Fatalf("%v", err)
	}
	// --timeout override (#2064): reject 0 the same way `blis run` does — positive sets
	// a deadline, negative disables, 0 is ambiguous. Only meaningful when explicitly set.
	if cmd.Flags().Changed("timeout") && requestTimeoutSecs == 0 {
		logrus.Fatalf("--timeout must be positive (seconds) or negative to disable; got 0")
	}
	if replayConcurrentSessions < 0 {
		logrus.Fatalf("--concurrent-sessions must be >= 0, got %d", replayConcurrentSessions)
	}
	// fixed-accumulate is an open-loop mode: it injects every round at its recorded
	// arrival, so there is no session pool to maintain. --concurrent-sessions (which
	// auto-promotes to closed-loop below) is incompatible — reject it here, BEFORE
	// the auto-promote block, so the conflict is reported rather than silently
	// overridden into closed-loop (R1).
	if replaySessionMode == "fixed-accumulate" && replayConcurrentSessions > 0 {
		logrus.Fatalf("--concurrent-sessions is incompatible with --session-mode fixed-accumulate (fixed-accumulate injects every round at its recorded arrival time; use --concurrent-sessions with --session-mode closed-loop for a pooled prediction instead)")
	}
	if replayTotalSessions < 0 {
		logrus.Fatalf("--total-sessions must be >= 0, got %d", replayTotalSessions)
	}
	// Auto-promote BEFORE the think-time-requires-closed-loop checks below:
	// --concurrent-sessions' help text promises it "implies closed-loop session
	// semantics", so a caller pairing it with --think-time-ms/--think-time-dist
	// but omitting --session-mode must not be fatal'd for missing a mode that
	// this very flag is about to supply.
	if replayConcurrentSessions > 0 && replaySessionMode != "closed-loop" {
		// Pool mode requires closed-loop; promote automatically with a notice.
		logrus.Infof("--concurrent-sessions set; forcing --session-mode closed-loop")
		replaySessionMode = "closed-loop"
	}
	// blis convert otel writes session_context_growth=accumulate and encodes
	// per-round input_tokens as DELTAS, which only reconstruct correctly via
	// the closed-loop accumulate-buffer path. Fixed-mode replay reads
	// input_tokens as absolute per-round counts and never consults
	// SessionContextGrowth, so it would silently misinterpret the deltas and
	// produce wrong-but-plausible-looking metrics. Fail fast instead. This
	// check runs after the auto-promote block above, so a pool run
	// (--concurrent-sessions > 0, already promoted to closed-loop) passes.
	// fixed-accumulate (#1692) is the third way to reconstruct the deltas correctly:
	// it walks the same accumulate delta law on the request-building path while
	// keeping recorded (open-loop) arrivals, so it is EXEMPT from this reject.
	if traceData.Header.SessionContextGrowth == "accumulate" && replaySessionMode != "closed-loop" && replaySessionMode != "fixed-accumulate" {
		logrus.Fatalf("trace header has session_context_growth=accumulate (per-round input_tokens are deltas that only reconstruct correctly in closed-loop or fixed-accumulate replay), but --session-mode is %q. Re-run with --session-mode closed-loop (load-adaptive arrivals), --session-mode fixed-accumulate (recorded arrivals — faithful for high-concurrency runs), or use --concurrent-sessions N for pooled replay.", replaySessionMode)
	}
	// fixed-accumulate only makes sense on an accumulate corpus: on a non-accumulate
	// trace the per-round inputs are already absolute, so plain --session-mode fixed
	// is correct and fixed-accumulate would needlessly walk an inert delta law. Reject
	// rather than silently behave like fixed (R1).
	if replaySessionMode == "fixed-accumulate" && traceData.Header.SessionContextGrowth != "accumulate" {
		logrus.Fatalf("--session-mode fixed-accumulate requires an accumulate corpus (trace header session_context_growth=accumulate), but this trace's session_context_growth is %q. Use --session-mode fixed for a trace with absolute per-round inputs.", traceData.Header.SessionContextGrowth)
	}
	if replayTotalSessions > 0 && replayConcurrentSessions == 0 {
		logrus.Fatalf("--total-sessions requires --concurrent-sessions > 0")
	}
	// --shuffle-corpus is a pool-mode concept (it randomizes the pool's step
	// order). Plain closed-loop replay injects every session at its recorded
	// arrival, so there is no step order to randomize — fail loudly (R1), never
	// a silent no-op.
	if replayShuffleCorpus && replayConcurrentSessions == 0 {
		logrus.Fatalf("--shuffle-corpus requires --concurrent-sessions > 0")
	}
	// NOTE (#1630): the two #1623 fail-fast guards that rejected --trace-output for
	// pool mode and for plain-closed-loop accumulate traces are gone — a closed-loop
	// re-export is now FAITHFUL. It captures every round (round-0 + follow-ups), and
	// for an accumulate corpus re-derives per-round deltas + input_tokens_reset
	// markers and sets session_context_growth on the header (see the export block
	// below via workload.ReExportClosedLoopRecords). Per-request results still exclude
	// clone/follow-up sessions (non-numeric ids), so the pool --results-path warning
	// below stays.
	if replayThinkTimeMs > 0 && replaySessionMode != "closed-loop" {
		logrus.Fatalf("--think-time-ms requires --session-mode closed-loop")
	}
	if replayThinkTimeDist != "" && replaySessionMode != "closed-loop" {
		logrus.Fatalf("--think-time-dist requires --session-mode closed-loop")
	}
	if cmd.Flags().Changed("think-time-ms") && cmd.Flags().Changed("think-time-dist") {
		logrus.Fatalf("--think-time-ms and --think-time-dist are mutually exclusive")
	}

	// Resolve think-time sampler: --think-time-dist takes the general distribution;
	// --think-time-ms is a convenience alias for constant:<N>ms.
	// Neither → nil (derive per-session think time from trace arrival gaps).
	var thinkTimeSampler workload.LengthSampler
	if cmd.Flags().Changed("think-time-dist") {
		var err error
		thinkTimeSampler, err = workload.ParseThinkTimeDist(replayThinkTimeDist)
		if err != nil {
			logrus.Fatalf("--think-time-dist: %v", err)
		}
	} else if replayThinkTimeMs > 0 {
		var err error
		thinkTimeSampler, err = workload.ParseThinkTimeDist(fmt.Sprintf("constant:value=%dms", replayThinkTimeMs))
		if err != nil {
			logrus.Fatalf("--think-time-ms: %v", err)
		}
	}

	// Build requests from trace — mode selects pre-baked vs closed-loop (BC-8, BC-9)
	var requests []*sim.Request
	var sessionMgr *workload.SessionManager
	var poolDriver *workload.SessionPoolDriver
	switch replaySessionMode {
	case "agentic":
		// The agentic driver issues every request itself (#1937): the warm-up's
		// initial sends now, the rest as follow-ups and gated sends.
		requests = agxInitial
	case "closed-loop":
		// Closed-loop: inject only round-0 requests; SessionManager drives follow-ups.
		// The blueprints get the horizon the simulation runs to (#1615, INV-13): unlimited
		// with no --horizon, so no follow-up round is cut off by a bound the run did not
		// have (a twice-the-last-arrival cap issued 97 of a run's 200 requests), and the
		// user's --horizon otherwise. Pool mode drains on session count, not wall-clock
		// (INV-11 / conservation), and is unbounded the same way.
		replayHorizonPrelim := replayHorizonFor(cmd)
		r0Requests, blueprints, bErr := workload.LoadTraceV2SessionBlueprints(traceData, seed, thinkTimeSampler, replayHorizonPrelim)
		if bErr != nil {
			logrus.Fatalf("Failed to build session blueprints from trace: %v", bErr)
		}
		// --timeout override (#2064): apply to the round-0 requests AND the blueprints
		// HERE, before BuildSessionPool / NewSessionManager consume them. Doing it on
		// r0Requests (not just the post-switch `requests` slice) is required for pool
		// mode: `requests` there is only the first `concurrent` round-0s, while the
		// queued round-0s and the clones BuildSessionPool derives from r0Requests would
		// otherwise keep the trace deadline. Blueprints carry it to every follow-up via
		// followUpDeadline's explicit-Timeout tier. The post-switch applyReplayTimeout
		// below skips closed-loop (handled here) and covers fixed / fixed-accumulate /
		// default, whose requests slice is the complete pre-baked set.
		if cmd.Flags().Changed("timeout") {
			applyReplayTimeout(r0Requests, blueprints, requestTimeoutSecs)
		}
		if len(blueprints) == 0 {
			logrus.Warnf("--session-mode closed-loop: no session records found in trace; all requests injected with fixed timing")
			requests = r0Requests
		} else if replayConcurrentSessions > 0 {
			// Pool mode requires a pure-session corpus: every record must belong to
			// a session (carry a session_id). LoadTraceV2SessionBlueprints returns one
			// round-0 request per session PLUS one per non-session (single-shot)
			// record, so a mixed trace yields more round-0 requests than blueprints.
			// Surface that here with an actionable message naming the offending count,
			// rather than letting BuildSessionPool fail with its internal
			// "count mismatch" wording (R1 — no opaque internal-invariant error).
			if nonSession := len(r0Requests) - len(blueprints); nonSession > 0 {
				logrus.Fatalf("--concurrent-sessions requires every trace record to belong to a session, but %d of %d records have no session_id. Pooled replay cannot mix session and non-session (single-shot) records; re-export the corpus so every row carries a session_id (e.g. via `blis convert otel`), or drop --concurrent-sessions to replay it in plain closed-loop mode.", nonSession, len(r0Requests))
			}
			// Optional seeded shuffle of the corpus step order (#1480), drawn from its
			// own named stream (workload.CorpusShuffleStream), so it is reproducible
			// from --seed and does not move any session's token draws.
			if replayShuffleCorpus {
				workload.ShuffleSessions(blueprints, r0Requests, workload.CorpusShuffleStream(seed))
			}
			driver, initial, pErr := workload.BuildSessionPool(blueprints, r0Requests, replayConcurrentSessions, replayTotalSessions, seed)
			if pErr != nil {
				logrus.Fatalf("Failed to build session pool: %v", pErr)
			}
			poolDriver = driver
			requests = initial
			logrus.Infof("Session-pool mode: pool=%d total=%d, %d round-0 requests injected initially",
				replayConcurrentSessions, driver.TotalSessions(), len(initial))
		} else {
			requests = r0Requests
			sessionMgr = workload.NewSessionManager(blueprints)
			logrus.Infof("Closed-loop mode: %d session blueprints, %d round-0 requests", len(blueprints), len(requests))
		}
	case "fixed-accumulate":
		// fixed-accumulate (#1692): pre-bake every session round as a request at its
		// RECORDED arrival time (open-loop, breaks the closed-loop self-throttling
		// feedback loop) while reconstructing the growing accumulate-delta input purely
		// from trace data. The real cross-session arrival overlap is preserved, so N
		// large prefills pile into the scheduler at the real clock and produce genuine
		// queueing delay — the whole point for high-concurrency agentic corpora.
		var bErr error
		requests, bErr = workload.LoadTraceV2FixedAccumulateRequests(traceData, seed)
		if bErr != nil {
			logrus.Fatalf("Failed to build fixed-accumulate requests from trace: %v", bErr)
		}
		logrus.Infof("Built %d fixed-accumulate requests for replay (recorded arrivals, reconstructed accumulate inputs)", len(requests))
	default:
		// Fixed mode (default): pre-baked arrivals, existing behavior (BC-8)
		var bErr error
		requests, bErr = workload.LoadTraceV2Requests(traceData, seed)
		if bErr != nil {
			logrus.Fatalf("Failed to build requests from trace: %v", bErr)
		}
		logrus.Infof("Built %d requests for replay", len(requests))
	}

	// --timeout override (#2064): set one client deadline for every replayed round.
	// Scoped here to fixed / fixed-accumulate only, whose `requests` slice is the
	// complete pre-baked set of rounds. The closed-loop paths (manager, pool, and the
	// no-session fallback where requests == the already-overridden r0Requests) were all
	// handled at the load site above, before the pool/manager consumed the blueprints.
	// An agentic replay carries no trace deadlines; its override is applied to the
	// AgentX driver's RequestTimeoutUs in buildAgentXRun (agx != nil here). Applied only
	// when explicitly set, so the trace's own deadlines stand by default (BC-4).
	overrideOpenLoop := cmd.Flags().Changed("timeout") && agx == nil &&
		(replaySessionMode == "fixed" || replaySessionMode == "fixed-accumulate")
	if overrideOpenLoop {
		applyReplayTimeout(requests, nil, requestTimeoutSecs)
	}
	if cmd.Flags().Changed("timeout") && agx == nil {
		if requestTimeoutSecs > 0 {
			logrus.Infof("--timeout %ds: every replayed round uses a %ds client deadline (overriding the trace)", requestTimeoutSecs, requestTimeoutSecs)
		} else {
			logrus.Infof("--timeout %d: client deadlines disabled for every replayed round (overriding the trace)", requestTimeoutSecs)
		}
	}

	// Drain-gated phases (#1926, blis-substrate#156): the first phase is sent now, each later
	// one when the one before it drains. allRequests is every request the trace holds, for the
	// run controls and the re-export; requests is what is sent first.
	workload.FoldAllToVocabulary(requests, kernelDeploymentVocab)
	allRequests := requests
	var phaseGate *workload.PhaseGate
	if len(traceData.Header.Phases) > 0 {
		if agx != nil || (replaySessionMode != "fixed" && replaySessionMode != "fixed-accumulate") {
			logrus.Fatalf("a trace with phases replays with --session-mode fixed or fixed-accumulate; closed-loop, pooled and agentic replays do not run drain-gated phases yet (inference-sim#1926)")
		}
		g, initial, gErr := workload.NewPhaseGate(traceData.Header.Phases, requests)
		if gErr != nil {
			logrus.Fatalf("trace phases: %v", gErr)
		}
		phaseGate, requests = g, initial
		logrus.Infof("Phased replay: %d phases, %d of %d requests sent at the start", len(traceData.Header.Phases), len(initial), len(allRequests))
	}

	// Compute horizon (BC-3)
	// #1615 (INV-13): with no --horizon the replay runs until the requests drain, as a run
	// with no horizon does; the former twice-the-last-arrival default truncated the tail.
	replayHorizon := replayHorizonFor(cmd)
	logrus.Infof("Simulation horizon: %d ticks", replayHorizon)

	// LoRA control-plane (#1464): resolve ONCE (R4) so the kernel's KV sizing
	// (applyKernelLoRAReservation here, each P/D pool's overrides below) sets aside
	// the same static HBM reservation runCmd does (PR5 / INV-13 parity) and the
	// SimConfig below reuses it. Reservation is 0 when the subsystem is inert (INV-6).
	loraCfg := resolveLoRAConfig(cmd)
	loraReservedBytesForKV = adapterReservedBytesFor(loraCfg)
	applyKernelLoRAReservation()

	// KV-cache offload config (#1587, BC-G6): the trace header is authoritative on
	// replay (unlike --lora-config, which is flags-only). Reconstruct the recorded
	// config, Fatalf if this binary cannot reproduce it, and Fatalf on a genuine
	// flag/header conflict. Inert when the trace carries no offload config (BC-G5).
	// A converted trace (mode "converted", #2067) records no deployment, so the
	// scenario's offload block states its tiers; a trace blis run or blis replay wrote
	// stays header-authoritative (INV-13). An agentic replay has no trace, so no recorded
	// deployment: the scenario's offload block is its tiers.
	kvOffloadCfg := reconcileReplayKVOffload(traceData.Header.KVOffload,
		!replayRecordsDeployment(traceData.Header, agx != nil))
	// The decode pool of a P/D replay reconciles its own scenario offload against the same record.
	decodeOffloadCfg := reconcileReplayDecodeKVOffload(traceData.Header.KVOffload,
		!replayRecordsDeployment(traceData.Header, agx != nil))

	// Resolve the latency model (single code path shared with runCmd).
	lr := resolveLatencyConfig(cmd)

	// Numeric flag validation (same as runCmd)
	if numInstances < 1 {
		logrus.Fatalf("num-instances must be >= 1")
	}
	if cmd.Flags().Changed("horizon") && replayHorizon <= 0 {
		logrus.Fatalf("--horizon must be > 0, got %d", replayHorizon)
	}

	// E/P/D topology, validated as runCmd does (INV-13).
	if encodeInstances < 0 {
		logrus.Fatalf("--encode-instances must be >= 0, got %d", encodeInstances)
	}

	// Resolve policy configuration (single code path shared with runCmd).
	// Autoscaler and node-pool configs are not supported in replay — fail fast
	// rather than silently producing divergent results (INV-13, Track B).
	bundle := resolvePolicies(cmd)
	if cmd.Flags().Changed("model-autoscaler-interval-us") {
		logrus.Fatalf("--model-autoscaler-interval-us is not supported in blis replay; remove this flag or use blis run instead")
	}
	var bundleInstanceLifecycle cluster.InstanceLifecycleConfig
	if bundle != nil {
		if bundle.Autoscaler.IntervalUs > 0 {
			logrus.Fatalf("blis replay does not support autoscaler config (policy bundle interval_us=%g); remove the autoscaler section from the policy bundle or use blis run instead", bundle.Autoscaler.IntervalUs)
		}
		if len(bundle.NodePools) > 0 {
			logrus.Fatalf("blis replay does not support node_pools config (%d pool(s) in policy bundle); remove the node_pools section from the policy bundle or use blis run instead", len(bundle.NodePools))
		}
		bundleInstanceLifecycle = cluster.InstanceLifecycleConfig{
			LoadingDelay: cluster.DelaySpec{
				Mean:   bundle.InstanceLifecycle.LoadingDelay.Mean,
				Stddev: bundle.InstanceLifecycle.LoadingDelay.Stddev,
			},
			WarmStartInitialInstances: bundle.InstanceLifecycle.WarmStartInitialInstances,
			WeightSource:              bundle.InstanceLifecycle.WeightSource,
			DrainPolicy:               bundle.InstanceLifecycle.DrainPolicy,
		}
		if p := bundle.InstanceLifecycle.DrainPolicy; p != "" && !cluster.IsValidDrainPolicy(p) {
			logrus.Fatalf("policy bundle instance_lifecycle.drain_policy %q is not one of IMMEDIATE, WAIT, REDIRECT", p)
		}
		requireWeightSource(bundleInstanceLifecycle.WeightSource, kernelOpened, nil)
	}

	// PD disaggregation validation (same as runCmd, R3) — INV-13 Track A.
	if prefillInstances < 0 {
		logrus.Fatalf("--prefill-instances must be >= 0, got %d", prefillInstances)
	}
	if decodeInstances < 0 {
		logrus.Fatalf("--decode-instances must be >= 0, got %d", decodeInstances)
	}
	if prefillDecodeInstances < 0 {
		logrus.Fatalf("--prefill-decode-instances must be >= 0, got %d", prefillDecodeInstances)
	}
	if err := cluster.ValidatePoolTopology(prefillInstances, decodeInstances, prefillDecodeInstances, encodeInstances, numInstances); err != nil {
		logrus.Fatalf("Invalid PD pool topology: %v", err)
	}

	if err := refuseDPAutoscaler(lr.ModelConfig.IsMoE(), dataParallelism,
		cmd.Flags().Changed("model-autoscaler-interval-us") || (bundle != nil && bundle.Autoscaler.IntervalUs > 0)); err != nil {
		logrus.Fatalf("%v", err)
	}
	// Per-pool hardware override construction (same as runCmd).
	var prefillOverrides, decodeOverrides poolOverrides

	// Same as runCmd: each P/D role's engine is its own pool's.
	kernelPD := openKernelPools()
	if kernelPD != nil {
		prefillOverrides, decodeOverrides = kernelPD.overrides()
		if replayTraceOutput != "" {
			if err := refuseUnrecordableOffload(kvOffloadCfg, decodeOffloadCfg); err != nil {
				logrus.Fatalf("--trace-output: %v", err)
			}
		}
	}

	// Size scenario-derived configs after the export guard compares the two
	// resolved configs. A generated or replayed input already records the size.
	sizeOffloadBlocks(&kvOffloadCfg, true)
	applyKernelOffloadPricing(&kvOffloadCfg)
	if kernelPD != nil {
		// Each pool sizes and prices the offload by its own kernel, as in runCmd (INV-13).
		kernelPD.applyOffload(kvOffloadCfg, decodeOffloadCfg, &prefillOverrides, &decodeOverrides)
	}

	logrus.Infof("Starting replay with %d KV blocks, horizon=%dticks", totalKVBlocks, replayHorizon)

	startTime := time.Now()

	// Build cluster config (same as runCmd, using replayHorizon instead of simulationHorizon).
	// INV-13 SYNC POINT: PD fields below must stay in sync with cmd/root.go (runCmd
	// DeploymentConfig literal). See .github/agent-prompts/standards/invariants.md INV-13.
	// Under external DP load balancing every rank is its own instance (as on run).
	scaleInstanceCountsForExternalDP()
	requireKernelCapacity(kernelPD)
	sglangPD.requireCapacity()
	requirePullPricing(kernelPD, pdTransferContention, false)
	scenarioTopology, topologyErr := scenarioEndpointTopology(kernelOpened, kernelPD, numInstances, prefillInstances, decodeInstances)
	if topologyErr != nil {
		logrus.Fatalf("scenario endpoint placement: %v", topologyErr)
	}
	ec := engineConfigFor(cmd, lr.ModelConfig, dataParallelism, kvOffloadCfg, loraCfg)
	// Pools that draft differently each advance by their own speculation (inference-sim#2125); as in
	// the other command (INV-13).
	adoptPoolSpeculation(&prefillOverrides, &decodeOverrides)
	runEngine := engineConfigOfRun(ec, replayHorizon, seed, lr.KernelModel, sloPriorityOverrides)
	config := cluster.DeploymentConfig{
		InstanceConfig:             instanceConfigOf(runEngine),
		NumInstances:               numInstances,
		DPLoadBalancing:            effectiveDPLoadBalancing(),
		DPLockstepRanks:            externalDPLockstepRanks(),
		TraceLevel:                 traceLevel,
		CounterfactualK:            counterfactualK,
		PrefillInstances:           prefillInstances,
		DecodeInstances:            decodeInstances,
		SharedInstances:            prefillDecodeInstances,
		EncodeInstances:            encodeInstances,
		InstanceEndpoint:           instanceEndpointOf(kernelPD),
		PeerEndpoint:               peerEndpointOf(kernelPD, kernelOpened),
		PeerMessageLatency:         peerMessageLatencyUs,
		PDTransferContention:       pdTransferContention,
		PDPrefillKVHold:            kernelPD.holdsPrefillKV(),
		PDPush:                     pdPushProtocol(),
		PDPrefillSamplesFirstToken: true,
		Roles:                      rolesOf(runEngine, prefillOverrides, decodeOverrides),
		InstanceLifecycle:          bundleInstanceLifecycle,
		ScenarioEndpointTopology:   cluster.StaticEndpointTopology(scenarioTopology),
		// A contract-built release replays on the engine it ran on, built the same way as in
		// run (INV-13); a compatibility release keeps the compatibility engine.
		WeightLoadTime: weightLoader(kernelOpened, nil),
		NewEngine:      engineDriverFactory(scenarioEngine, replayHorizon, seed, lr.KernelModel, ec.Speculative.Acceptance),
	}

	// Run simulation — wire SessionManager for closed-loop, nil for fixed mode
	// Collect follow-ups for saturation analysis in closed-loop mode (BC-12, issue #1298).
	// Also capture each follow-up's think time (arrival − completion clock) so a faithful
	// --trace-output re-export can reproduce the exact per-round arrivals via the
	// recorded-think column (#1630). thinkUsByReqID is keyed by request ID and consulted
	// only for round>0 records, so a pool admission (a round-0 request returned as a
	// "follow-up" with think 0) never receives a spurious think value.
	s := &replaySession{}
	thinkUsByReqID := make(map[string]int64)
	captureFollowUps := func(followUps []*sim.Request, clock int64) {
		workload.FoldAllToVocabulary(followUps, kernelDeploymentVocab)
		for _, fu := range followUps {
			s.followUps = append(s.followUps, fu)
			// Only round>0 follow-ups carry a meaningful think (arrival − completion).
			// A pool admission is a round-0 request returned as a "follow-up" with
			// arrival == clock (think 0) and is never consulted for think; gate on the
			// writer side so the round-0-has-no-think invariant is structural, not just
			// enforced by the round>0 reader guards in ReExportClosedLoopRecords.
			if fu.RoundIndex > 0 {
				thinkUsByReqID[fu.ID] = fu.ArrivalTime - clock
			}
		}
	}
	var onRequestDone func(*sim.Request, int64) []*sim.Request
	// unservedHook routes a request the cluster ended WITHOUT serving (gateway
	// client-deadline expiry, admission/routing rejection, shed, in-flight eviction)
	// into the session driver's OnUnserved, which cancels the session and refills a
	// pool slot (#2064 review). recordUnserved never reaches onRequestDone, so without
	// this hook a cut-short session would not be cancelled and a pool slot would not
	// refill. OnUnserved drop-marks a copy so an evicted request's StateCompleted
	// tombstone is not misread as a successful round. Both callbacks capture follow-ups
	// for the faithful trace re-export.
	var unservedHook func(*sim.Request, int64) []*sim.Request
	switch {
	case agx != nil:
		onRequestDone = func(req *sim.Request, clock int64) []*sim.Request {
			followUps := agx.driver.OnComplete(req, clock)
			workload.FoldAllToVocabulary(followUps, kernelDeploymentVocab)
			return followUps
		}
	case poolDriver != nil:
		onRequestDone = func(req *sim.Request, clock int64) []*sim.Request {
			followUps := poolDriver.OnComplete(req, clock)
			captureFollowUps(followUps, clock)
			return followUps
		}
		unservedHook = func(req *sim.Request, clock int64) []*sim.Request {
			followUps := poolDriver.OnUnserved(req, clock)
			captureFollowUps(followUps, clock)
			return followUps
		}
	case sessionMgr != nil:
		onRequestDone = func(req *sim.Request, clock int64) []*sim.Request {
			followUps := sessionMgr.OnComplete(req, clock)
			captureFollowUps(followUps, clock)
			return followUps
		}
		unservedHook = func(req *sim.Request, clock int64) []*sim.Request {
			followUps := sessionMgr.OnUnserved(req, clock)
			captureFollowUps(followUps, clock)
			return followUps
		}
	}
	cs, csErr := cluster.BuildClusterSimulator(config, cluster.NewSliceRequestSource(requests), onRequestDone)
	if csErr != nil {
		logrus.Fatalf("%v", csErr)
	}
	if phaseGate != nil {
		cs.SetGate(phaseGate)
	}
	// INV-13: the router the trace was recorded with, unless the command line names one.
	router := reconcileReplayRouter(cmd, traceData.Header.Router)
	var gw *llmd.Gateway
	if !lazyGateway(command, router) {
		gw = newGateway(router, model, adapterIDsOf(loraCfg)...)
		cs.SetGateway(gw)
	}
	if agx != nil {
		cs.SetArrivalGate(agx.driver.Gate)
		cs.SetUnservedHook(agx.driver.OnUnserved)
		agx.driver.BindHorizon(cs.SetHorizon)
	} else if unservedHook != nil {
		cs.SetUnservedHook(unservedHook)
	}
	if sessionMgr != nil {
		cs.SetPlannedRounds(sessionMgr.PlannedUnissued)
	}

	// Resolve the saturation tracer BEFORE the run so a bad flag / config /
	// report path fails fast (#1516 single detector, #1519 bank).
	satTracer, satErr := resolveSaturation()
	if satErr != nil {
		logrus.Fatalf("%v", satErr)
	}

	s.cmd, s.command, s.started, s.traceData, s.agx = cmd, command, startTime, traceData, agx
	s.requests, s.allRequests, s.sessionMgr, s.poolDriver = requests, allRequests, sessionMgr, poolDriver
	s.kvOffloadCfg, s.loraCfg, s.config, s.cs, s.gw, s.router = kvOffloadCfg, loraCfg, config, cs, gw, router
	s.satTracer, s.thinkUsByReqID = satTracer, thinkUsByReqID
	s.model, s.loraAdapters = model, adapterIDsOf(loraCfg)
	evaluate(s)
}

// runExact is the evaluator of blis replay: the event loop over the cluster the start-up built, and
// the Result with the sections for each request.
// It logs the kernel's skipped-rule findings as blis run does: both open the deployment's kernel
// (adoptKernelDeployment), and the Result of each records the same findings.
func (s *replaySession) runExact() {
	warnSkippedRules()
	s.runLoop(nil)
}

// runLoop runs the event loop and emits the Result; with an evaluator named (blis estimate's timed
// form) the Result states it and has no section for a request.
func (s *replaySession) runLoop(ev *result.Evaluator) {
	cmd, traceData, agx, requests, allRequests := s.cmd, s.traceData, s.agx, s.requests, s.allRequests
	s.ensureGateway()
	gw := s.gw
	sessionMgr, poolDriver, kvOffloadCfg, cs, router := s.sessionMgr, s.poolDriver, s.kvOffloadCfg, s.cs, s.router
	satTracer, thinkUsByReqID, startTime := s.satTracer, s.thinkUsByReqID, s.started
	_, _, _ = cmd, requests, thinkUsByReqID
	if err := clusterEventLoop(cs); err != nil {
		logrus.Fatalf("Replay simulation failed: %v", err)
	}
	if agx != nil {
		agx.driver.Finish(cs.Clock())
		ps, pe := agx.driver.Window()
		logrus.Infof("agentic replay: profiling %s -> %s, %+v", fmtUs(ps), fmtUs(pe), agx.driver.Stats())
	}
	if poolDriver != nil {
		// A session is started when its round 0 arrived. A refill the horizon discarded was
		// created and ended not_started (DEV-9), so the fate ledger counts it unstarted (#1483).
		if un := poolDriver.TotalSessions() - poolDriver.ArrivedSessions(cs.Fates()); un > 0 {
			logrus.Warnf("%d of %d pooled sessions never started: the --horizon cap ended the run before their first round arrived. Omit --horizon to self-drain, which starts every session.",
				un, poolDriver.TotalSessions())
		}
	}
	// Cancelled-session count (#2064, BC-5): a timed-out (or dropped) round cancels its
	// whole session, so every later round is never issued — the aggregate timed-out
	// count alone understates the lost work. Report the sessions cut short alongside it.
	if cancelled := replayCancelledSessions(sessionMgr, poolDriver); cancelled > 0 {
		logrus.Warnf("[replay] %d session(s) were cancelled before serving every round (a round timed out or was dropped); later rounds of those sessions were never issued. Pass --timeout to lengthen or disable the deadline, or add KV offload tiers to relieve pressure.",
			cancelled)
	}

	logrus.Infof("Replay wall-clock time: %.3fs", time.Since(startTime).Seconds())

	// Resolve goodput SLO targets early so the re-export header carries them (#1413, BC-7).
	// Replay precedence: CLI > trace header. (No workload spec in replay path.)
	cliTTFT, cliITL, cliE2E, gpErr := resolveGoodputCLIFlags(goodputSLOTTFT, goodputSLOITL, goodputSLOE2E)
	if gpErr != nil {
		logrus.Fatalf("%v", gpErr)
	}
	goodputTargets := mergeGoodputTargets(cliTTFT, cliITL, cliE2E, traceData.Header.GoodputSLOTargets, nil)

	// Warn if --fitness-weights is set (not supported in replay mode per R1)
	if fitnessWeights != "" {
		logrus.Warnf("--fitness-weights has no effect in replay mode (fitness evaluation not supported for replay)")
	}

	// The Result document (#1871), through the path run shares (INV-13). It is emitted
	// before the --trace-output re-export below, so a re-export failure cannot discard it
	// (#1630); the re-exported trace is therefore not among its artifacts.
	// An agentic replay sets the measured window on the aggregate before the
	// document is computed from it.
	agx.setMeasuredWindow(cs.AggregatedMetrics())
	emitRunResult(postRun{
		cs: cs, gateway: gw, run: replayRunControls(agx, traceData, allRequests, cs.Horizon()), goodputTargets: goodputTargets,
		satTracer: satTracer, agentic: agx.resultSummary(), started: startTime,
		frame: replayFrameGenerator(agx),
		// A replay stops when its requests are exhausted or its horizon is reached: the
		// frame's stop rule states the count it replays (the trace's records, or the
		// agentic scenario's requests), which is what a pooled replay without a horizon
		// stops on.
		numRequestsCap: len(allRequests), evaluator: ev,
	})

	// Export trace if requested (runs LAST, after all primary metrics are emitted —
	// #1630 Issue C: a secondary-artifact failure must not discard primary results).
	// Closed-loop / pool replay: capture EVERY round (round-0 + generated follow-ups)
	// and re-derive a faithful record set (#1630) — for an accumulate corpus this means
	// per-round deltas + input_tokens_reset markers and a session_context_growth header,
	// via workload.ReExportClosedLoopRecords. Fixed mode (and closed-loop with no session
	// records) keeps the byte-identical RequestsToTraceRecords(requests) path (INV-6).
	if replayTraceOutput != "" {
		var records []workload.TraceRecord
		var reexportGrowth trace.ContextGrowth
		if sessionMgr != nil || poolDriver != nil {
			allReqs := append(append([]*sim.Request{}, requests...), s.followUps...)
			var rErr error
			records, rErr = workload.ReExportClosedLoopRecords(traceRequestsWithOutcomes(cs, allReqs), thinkUsByReqID, string(traceData.Header.SessionContextGrowth))
			if rErr != nil {
				logrus.Fatalf("faithful closed-loop re-export: %v", rErr)
			}
			reexportGrowth = traceData.Header.SessionContextGrowth
			if poolDriver != nil {
				// Pool re-export is a COMPLETE session corpus (all originals + clones as
				// distinct sessions), not a pool config — re-cloning it would double-expand.
				// Replay it with --session-mode closed-loop (or --concurrent-sessions N for
				// pool semantics, WITHOUT --total-sessions). Aggregate CONSERVATION metrics
				// (completed/injected requests, total tokens) reproduce; per-request and
				// cache/latency aggregates are NOT guaranteed — pool admission timing is
				// data-dependent, and a non-accumulate clone's cache-busting divergence is
				// not preserved when it shares a prefix_group (issue #1630, BC-4).
				logrus.Infof("--trace-output in pool mode: re-exported %d captured records as a complete closed-loop session corpus; replay with --session-mode closed-loop (not re-cloned).", len(records))
			}
		} else {
			records = workload.RequestsToTraceRecords(traceRequestsWithOutcomes(cs, allRequests))
		}
		header := &workload.TraceHeader{
			Version:              workload.TraceVersion,
			TimeUnit:             "microseconds",
			Mode:                 "replayed",
			SessionContextGrowth: reexportGrowth,                   // #1630: carry accumulate forward so deltas re-replay correctly
			GoodputSLOTargets:    goodputTargets,                   // #1413, BC-7
			KVOffload:            simToHeaderOffload(kvOffloadCfg), // #1587, BC-G6: carry the offload config forward
			Router:               router.header(gw.Seed()),
			Phases:               traceData.Header.Phases,     // #1926: the stages the run ran in
			Acceptance:           traceData.Header.Acceptance, // #2115: the workload's acceptance terms
		}
		if err := workload.ExportTraceV2(header, records, replayTraceOutput+".yaml", replayTraceOutput+".csv"); err != nil {
			logrus.Fatalf("Trace export failed: %v", err)
		}
		logrus.Infof("Trace exported: %s.yaml, %s.csv (%d records)", replayTraceOutput, replayTraceOutput, len(records))
	}

	logrus.Info("Replay complete.")
}

// registerTraceSourceFlags registers the options that state a replayed trace and how its sessions
// are driven: blis replay and blis estimate take the same (SIM-24).
func registerTraceSourceFlags(cmd *cobra.Command) {
	cmd.Flags().StringVar(&traceHeaderPath, "trace-header", "", "Path to TraceV2 header YAML file (required)")
	cmd.Flags().StringVar(&traceDataPath, "trace-data", "", "Path to TraceV2 data CSV file (required)")
	cmd.Flags().StringVar(&replaySessionMode, "session-mode", "fixed", `Session replay mode: "fixed" (pre-baked arrivals from trace), "closed-loop" (load-adaptive follow-ups via SessionManager), or "fixed-accumulate" (recorded arrivals + reconstructed accumulate-delta inputs; faithful replay of high-concurrency agentic corpora, #1692)`)
	cmd.Flags().StringVar(&replayThinkTimeDist, "think-time-dist", "", `Think-time distribution spec for closed-loop replay (e.g. "lognormal:mu=2.0,sigma=0.6,min=3s,max=30s" or "constant:value=500ms"). Mutually exclusive with --think-time-ms. Requires --session-mode closed-loop.`)
	cmd.Flags().IntVar(&replayConcurrentSessions, "concurrent-sessions", 0, "Replay a fixed pool of N concurrent closed-loop sessions drawn from the trace corpus (0 = disabled). Implies closed-loop session semantics.")
	cmd.Flags().IntVar(&replayTotalSessions, "total-sessions", 0, "Total sessions to replay under --concurrent-sessions; duplicates the corpus (with cache-busting) to fill. 0 = replay each corpus session once.")
	cmd.Flags().BoolVar(&replayShuffleCorpus, "shuffle-corpus", false, "Randomize the corpus step/admission order (seeded from --seed for reproducibility). Requires --concurrent-sessions > 0. With --total-sessions < corpus this yields a random subset; every session still runs otherwise.")
}

func init() {
	registerSimConfigFlags(replayCmd)
	registerTraceSourceFlags(replayCmd)
	replayCmd.Flags().StringVar(&replayTraceOutput, "trace-output", "", "Export replay results as TraceV2 files (<prefix>.yaml + <prefix>.csv); header mode is \"replayed\". Under --session-mode fixed-accumulate the export records reconstructed ABSOLUTE per-round inputs (no session_context_growth header) — re-replay it with --session-mode fixed, not fixed-accumulate.")

	// Saturation trace flags (#1516): --detectors + --saturation-report.
	registerDetectorFlags(replayCmd)
	registerAgentXReplayFlags(replayCmd, false)
	// The Result document's encoding, file and summary view (#1871).
	registerResultFlags(replayCmd)

	replayCmd.Flags().IntVar(&replayThinkTimeMs, "think-time-ms", 0, "Override think time between session rounds in milliseconds (0 = derive from trace inter-round arrival gaps; mutually exclusive with --think-time-dist; requires --session-mode closed-loop)")
	// --timeout (#2064): symmetric with `blis run --timeout`. Default 300 but only applied
	// when explicitly set; unset leaves the trace's own per-round deadlines in force (BC-4).
	replayCmd.Flags().IntVar(&requestTimeoutSecs, "timeout", 300, "Per-request deadline in seconds, overriding every round's trace deadline (issue #2064). Negative = disabled (no deadline); 0 is rejected. Applied to all rounds and all session modes only when explicitly set; unset keeps the trace's recorded deadlines. Consistent with `blis run --timeout`.")
	replayCmd.Flags().StringVar(&goodputSLOTTFT, "slo-ttft", "", "Per-class TTFT goodput thresholds (e.g. \"critical=100ms,standard=500ms\"). Precedence: CLI > trace header > workload spec.")
	replayCmd.Flags().StringVar(&goodputSLOITL, "slo-itl", "", "Per-class mean ITL goodput thresholds (e.g. \"critical=50ms,standard=150ms\").")
	replayCmd.Flags().StringVar(&goodputSLOE2E, "slo-e2e", "", "Per-class E2E goodput thresholds (e.g. \"critical=5s,standard=30s\").")
	refuseRemovedFlags(replayCmd)
	rootCmd.AddCommand(replayCmd)
}

// replayCancelledSessions returns the cancelled-session count from whichever session
// driver is active (closed-loop manager or pool), 0 when neither is (fixed /
// fixed-accumulate / agentic have no SessionManager). Used for the #2064 BC-5 warning.
func replayCancelledSessions(sessionMgr *workload.SessionManager, poolDriver *workload.SessionPoolDriver) int {
	switch {
	case poolDriver != nil:
		return poolDriver.CancelledSessions()
	case sessionMgr != nil:
		return sessionMgr.CancelledSessions()
	default:
		return 0
	}
}

// applyReplayTimeout sets a single client deadline for every replayed round (#2064),
// the replay counterpart of runCmd's applyTimeoutToSessions. timeoutSecs>0 sets each
// request's Deadline to ArrivalTime+timeout and each session blueprint's Timeout to the
// µs value (so follow-ups pick it up via followUpDeadline's explicit-Timeout tier);
// timeoutSecs<0 disables deadlines (Deadline=0, blueprint Timeout=&0, an explicit
// "no timeout"). It overwrites whatever the trace recorded — the caller only invokes it
// when --timeout was explicitly set, so an unset flag leaves the trace rule intact (BC-4).
// Applied across ALL replay modes (the requests slice holds round-0 for closed-loop and
// every pre-baked round for fixed / fixed-accumulate), so the override never silently
// no-ops on an open-loop trace.
func applyReplayTimeout(requests []*sim.Request, blueprints []workload.SessionBlueprint, timeoutSecs int) {
	var timeoutUs int64
	if timeoutSecs > 0 {
		timeoutUs = int64(timeoutSecs) * 1_000_000
	}
	for _, req := range requests {
		if timeoutUs == 0 {
			req.Deadline = 0
		} else {
			req.Deadline = req.ArrivalTime + timeoutUs
		}
	}
	for i := range blueprints {
		t := timeoutUs
		blueprints[i].Timeout = &t
	}
}

// replayHorizonFor is the horizon a replay runs to, which its session blueprints are built with
// as well: the user's --horizon when given, else unlimited, as the run it replays had no horizon
// (#1615, INV-13). One function, so the blueprints and the simulation cannot disagree.
func replayHorizonFor(cmd *cobra.Command) int64 {
	if cmd.Flags().Changed("horizon") {
		return simulationHorizon
	}
	return math.MaxInt64
}

// replayFrameGenerator is what a replay tells the experimental frame about its requests: the
// trace (by its data file's sha256) and session mode, or the agentic scenario with its seed
// and warm-up rule.
func replayFrameGenerator(agx *agentXRun) frameGenerator {
	if agx != nil {
		g := frameGenerator{Kind: generatorAgenticReplay, Source: "sha256:" + agx.spec.Corpus.SHA256,
			Seed: agx.spec.Seed(), Warmup: string(agx.spec.WarmupMode())}
		if _, ok := frameSet["seed"]; !ok && !flagGiven("seed") {
			g.SeedFrom = result.InputSource{Kind: result.SourceDocument, Document: "workload", Field: "replay.seed"}
		}
		return g
	}
	g := frameGenerator{Kind: generatorTrace, Seed: seed, SessionMode: replaySessionMode}
	if d, err := fileDigest(traceDataPath); err == nil {
		g.Source = "sha256:" + d
	} else {
		logrus.Fatalf("--trace-data %s: %v", traceDataPath, err)
	}
	return g
}

// replayRunControls are the run controls a replay records: the trace's offered load (or the
// agentic scenario's lanes), the requests it replays, the seed and the horizon it ran to. No warmup is
// recorded for a trace: a replay measures every request, and an agentic replay's warmup is part of its workload.replay.
func replayRunControls(agx *agentXRun, trace *workload.TraceV2, requests []*sim.Request, horizonUs int64) runControls {
	numRequests, load := len(requests), measurement.Load{}
	var binding *schemaworkload.Binding
	if agx == nil && trace != nil {
		numRequests = max(numRequests, len(trace.Records))
		load = traceLoad(trace)
		b, err := traceBinding(traceDataPath, trace.Header, len(trace.Records))
		if err != nil {
			logrus.Fatalf("%v", err)
		}
		binding = b
	}
	if agx != nil {
		load = measurement.Load{Concurrency: agx.spec.Concurrency}
		binding = &schemaworkload.Binding{Replay: agx.spec}
	}
	// The horizon the replay ran to: --horizon, or the one replay derives from the trace (2x
	// its last arrival), or the end an agentic replay moved it to, so a rerun from the document
	// stops where this one did (#1871 B2).
	return runControls{Seed: seed, NumRequests: numRequests, Load: load, Binding: binding}
}

// ensureGateway builds the embedded router and hands it to the cluster, unless the start-up did.
func (s *replaySession) ensureGateway() {
	if s.gw != nil {
		return
	}
	s.gw = newGateway(s.router, s.model, s.loraAdapters...)
	s.cs.SetGateway(s.gw)
}
