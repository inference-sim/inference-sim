package cmd

// blis estimate (design §5, §8.12): the third inference command. It takes the inputs run takes and
// resolves them through the same start-up (inferenceCommand), so the deployment, the workload
// source and the refusals are run's. It differs in its evaluator alone (SIM-25): where run runs
// the event loop over every request, estimate answers the aggregates of a frame by one of two
// forms and names which in the Result.
//
//   - the reduced form (sim/estimate), a queueing network over the pool's clients priced by the
//     pool's own kernel, with the engine's summary of how it schedules (SIM-30), for one engine
//     instance under a closed loop of clients;
//   - the timed form for every other regime (a disaggregated pair, a data-parallel group, a KV
//     offload tier, several instances behind the router, speculation, an open loop...): the
//     instances' own event loop, as run drives it, with no section for a request. It answers
//     what run answers, so estimate's coverage is run's.
//
// The reduced form's every input is read from what the start-up adopted: the plan and host facts
// of the pool's engine, the kernel, the workload's own length distributions. It draws no random
// number, so the same inputs give the same Result.

import (
	"fmt"
	"math"
	"os"
	"reflect"
	"runtime"
	"runtime/debug"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	sim "github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/cluster"
	"github.com/inference-sim/inference-sim/sim/estimate"
	"github.com/inference-sim/inference-sim/sim/llmd"
	"github.com/inference-sim/inference-sim/sim/workload"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
)

// estimateCmd answers the aggregates of one scenario under one workload and frame.
var estimateCmd = &cobra.Command{
	Use:   "estimate",
	Short: "Estimate the aggregates of a scenario by the fast form (reduced where the regime has one, else timed)",
	Run: func(cmd *cobra.Command, args []string) {
		// The start-up allocates a few tens of megabytes once and the reduced form little more, so the
		// collector does nothing useful there: it stays off, under a memory limit, until the timed
		// form's event loop starts (restoreGC).
		startGC()
		// The kind of source the options name picks the start-up that builds it; a source that
		// names none, or two, or a kind estimate does not take, goes to the generated start-up,
		// whose one resolver refuses it with the cause every command gives (SIM-24).
		// A Result to reproduce names its source in its frame (a trace or an agentic replay is replay's).
		if fromResultReplays() {
			replayCommand(cmd, "estimate", (*replaySession).estimate)
			return
		}
		if named := namedSources(cmd, "estimate"); len(named) == 1 && named[0].kind != sourceGenerated {
			replayCommand(cmd, "estimate", (*replaySession).estimate)
			return
		}
		inferenceCommand(cmd, "estimate", (*inferenceSession).estimate)
	},
}

// configureEstimateCmd declares blis estimate's options on c (see configureRunCmd).
func configureEstimateCmd(c *cobra.Command) {
	registerSimConfigFlags(c)
	registerGeneratedWorkloadFlags(c)
	registerTraceSourceFlags(c)
	registerAgentXReplayFlags(c, true)
	registerResultFlags(c)
	refuseRemovedFlags(c)
	// A research switch, not a way to choose the form: it removes parts of the design to measure what each
	// is worth, it is hidden, and the Result names it in the evaluator section when it is set.
	c.Flags().StringVar(&estimateAblation, "estimate-ablation", "", "research switch: comma-separated parts of the design to remove (no-summary, no-station, no-wave, no-host-lag, fitted-law); the Result names them")
	_ = c.Flags().MarkHidden(ablationFlag)
}

func init() {
	configureEstimateCmd(estimateCmd)
	rootCmd.AddCommand(estimateCmd)
	// The flags estimate does not record as overrides are run's, less the replications it has not.
	resultFlagsExempt["estimate"][ablationFlag] = "evaluator.path (the Result names the removed parts)"
	for name, home := range resultFlagsExempt["run"] {
		switch name {
		case "replications", "max-replications", "interval-width", "trace-output", "saturation-report":
			continue
		}
		resultFlagsExempt["estimate"][name] = home
	}
	for _, name := range []string{"trace-header", "trace-data", "agentic-scenario", "corpus", "corpus-sha256", "benchmark-duration",
		"grace-period", "max-context-length", "output-length-ratio", "corpus-cache"} {
		resultFlagsExempt["estimate"][name] = resultFlagsExempt["replay"][name]
	}
}

// reducedWorkload is the closed loop the reduced form answers, reduced to the statistics it
// needs (SIM-28): the clients, the requests the frame measures, the laws of their lengths and,
// when a trace states a warm-up phase before the measured one, that phase's own loop.
type reducedWorkload struct {
	clients, requests   int
	prompt, output      workload.LengthLaw
	promptSD, outputSD  float64
	promptMean, outMean float64
	promptQ, outputQ    []int
	// generated is every request the source sends, those of a warm-up phase included; the Result
	// counts them (DEV-9).
	generated int
	// warm is the closed loop of a warm-up phase that drains before the measured one, nil for none.
	warm *warmPhase
	// reps are the passes after the first of a trace that repeats its warm-up and measured phases (the client's repetitions on one
	// server): each sends the same prompts, which the first pass left in the engine's prefix cache.
	reps []repPass
	// open is the arrival side of an open loop (clients is then 1 and means nothing), nil for a closed loop.
	open *openArrivals
	// deadline is the shortest time a trace's request has from its arrival to its deadline, seconds; 0 for none.
	deadline float64
	// agentic is an agentic replay's measured requests reduced to a law of prompts, nil for any other source.
	agentic *agenticLaw
	// maxRunning, when positive, is the most requests the workload has in flight at once (an agentic
	// replay's driver), which bounds the batches the engine is asked to price.
	maxRunning int
	// noRunTimeout says the run's --timeout does not apply: a replay without the option keeps the trace's deadlines.
	noRunTimeout bool
	// rampMean is the mean time after the first session's start that a session of a closed loop starts
	// (its ramp-up), seconds; zero when every session starts together.
	rampMean float64
	// probePrompt, when positive, is the prompt length the engine's prefill rule is read with in place of
	// the mean prompt (the tokens a prompt prefills); budgetGrid is that rule's answers once read.
	probePrompt float64
	budgetGrid  *[2][]float64
	// preExtra and afterExtra are a client's seconds at the other node of a disaggregated pair before and after this
	// node, and remotePrompt says this node holds the prompt its peer computed (the pair form, estimate_pd.go).
	preExtra, afterExtra float64
	remotePrompt         bool
	pairNode             bool
}

// warmPhase is a warm-up phase of a trace: copies of one request sent under a gate of clients,
// whose prompt the engine already holds in its prefix cache, so each costs its decode steps.
type warmPhase struct{ clients, requests, output, prompt int } // prompt is the length of the request they copy

// repPass is a later pass of a trace that repeats: the copies of its warm-up phase and the lengths of the prompts it sends again.
type repPass struct {
	warmRequests, warmOutput int
	prompts                  []int
}

type repPassRaw = struct {
	warmRequests, warmOutput int
	prompts, outs            []int
}

// setLaws fills the length statistics from the two laws.
func (w *reducedWorkload) setLaws(prompt, output workload.LengthLaw) {
	w.prompt, w.output = prompt, output
	w.promptMean, w.promptSD = prompt.Mean(), prompt.SD()
	w.outMean, w.outputSD = output.Mean(), output.SD()
	w.promptQ, w.outputQ = prompt.Quantiles(64), output.Quantiles(64)
}

// deployFacts are what a start-up hands the reduced evaluator about the deployment, the same for
// every kind of source.
type deployFacts struct {
	config       cluster.DeploymentConfig
	cs           *cluster.ClusterSimulator
	gw           *llmd.Gateway
	router       routerInputs
	kvOffload    kvOffloadConfig
	decodeOffl   kvOffloadConfig
	lora         loraConfig
	autoscalerUs float64
	started      time.Time
	// at is the instance the reduced form answers, and unpaired, when set, the engine it asks in
	// place of that instance's own: a node of a disaggregated pair's unpaired twin (the pair form).
	at       int
	unpaired engine.Engine
}

func (s *inferenceSession) facts() deployFacts {
	return deployFacts{config: s.config, cs: s.cs, gw: s.gw, router: s.router, kvOffload: s.kvOffloadCfg, decodeOffl: s.decodeOffload, lora: s.loraCfg, autoscalerUs: s.bundleAutoscalerIntervalUs, started: s.started}
}

func (s *replaySession) facts() deployFacts {
	return deployFacts{config: s.config, cs: s.cs, gw: s.gw, router: s.router, kvOffload: s.kvOffloadCfg, lora: s.loraCfg, started: s.started}
}

// emitContext is what a source tells the Result about itself: the frame's generator, the run
// controls, the request cap and the overrides it adds.
type emitContext struct {
	frame     frameGenerator
	run       runControls
	cap       int
	overrides []sim.ScenarioOverride
}

// estimate is the evaluator of blis estimate for a generated source.
func (s *inferenceSession) estimate() {
	d := s.facts()
	var why estimateCause
	var w *reducedWorkload
	switch {
	case s.phaseGate != nil || len(s.spec.Phases) > 0:
		why = causeOf(gapPhasedWorkload, "a phased workload")
	default:
		w, why = s.reduceWorkload()
	}
	ctx := emitContext{frame: runFrameGenerator(s.spec),
		run: runControls{Load: runLoadOf(s.spec, nil), NumRequests: int(max(s.maxRequests, 1)), Seed: seed, Binding: runWorkloadBinding()},
		cap: int(max(s.maxRequests, 0))}
	if s.spec != nil && s.spec.Seed != seed {
		ctx.overrides = append(ctx.overrides, sim.ScenarioOverride{Setting: "workload_seed", Scenario: fmt.Sprint(seed),
			Run: fmt.Sprint(s.spec.Seed), Source: "--workload-spec (its seed: field; --seed not given)"})
	}
	if !why.some() {
		if why = d.estimateReduced(w, ctx); !why.some() {
			return
		}
	}
	gap := refuseUnlessOpenGap(why)
	restoreGC()
	s.runLoop(&result.Evaluator{Command: "estimate", Form: result.FormTimed, Regime: why.text,
		Path:       "the instances' event loop, as run drives it, for the open gap " + gap + "; no section for a request",
		PerRequest: result.NoPerRequestStatement})
}

// estimate is the evaluator of blis estimate for a replayed trace.
func (s *replaySession) estimate() {
	d := s.facts()
	var w *reducedWorkload
	var why estimateCause
	switch {
	case s.agx != nil:
		if why = s.estimateAgentic(d); !why.some() {
			return
		}
	default:
		w, why = s.reduceTrace()
	}
	if !why.some() {
		ctx := emitContext{frame: replayFrameGenerator(nil), run: replayRunControls(nil, s.traceData, s.allRequests, s.cs.Horizon()),
			cap: len(s.allRequests)}
		if why = d.estimateReduced(w, ctx); !why.some() {
			return
		}
	}
	gap := refuseUnlessOpenGap(why)
	restoreGC()
	s.runLoop(&result.Evaluator{Command: "estimate", Form: result.FormTimed, Regime: why.text,
		Path:       "the instances' event loop, as replay drives it, for the open gap " + gap + "; no section for a request",
		PerRequest: result.NoPerRequestStatement})
}

// estimateReduced answers a reduced workload by the reduced form and writes the Result, or returns
// why the reduced form does not answer it (the caller then answers by the timed form).
func (d deployFacts) estimateReduced(w *reducedWorkload, ctx emitContext) estimateCause {
	if d.isPair() { // a disaggregated pair: its two engines and the handoff (estimate_pd.go)
		return d.estimatePD(w, ctx)
	}
	if why := d.blocker(); why.some() {
		return why
	}
	a, why := d.reduceEngine(w)
	if why.some() {
		return why
	}
	// A replay applies --timeout only when it is given (a trace's own deadlines otherwise, deadlineRisk).
	if why := a.timeoutRisk(); why.some() && !w.noRunTimeout {
		return why
	}
	if why := a.deadlineRisk(); why.some() {
		return why
	}
	if why := a.transientRisk(); why.some() {
		return why
	}
	// A horizon that ends the run first: the run counts the requests that complete by it, so the form
	// answers the loop of those, the count scaled by the share of the predicted window the horizon
	// leaves (a few rounds, as the window shrinks with the count).
	// A loop that ramps up (its sessions starting at different times) runs, on average, the mean start
	// longer, and its window opens at the first session's start.
	if h := d.cs.Horizon(); h != math.MaxInt64 && float64(h)/1e6 < a.start+a.res.Duration+w.rampMean {
		if w.open != nil || w.warm != nil {
			return causeOf(gapHorizon, "a horizon that ends the run before the form's predicted end")
		}
		// A closed loop whose clients all start together completes, by time t, about rate x t less half
		// the requests in service (each one's k-th completion falls near k service times, its phase
		// spread; the clients waiting for a slot add none): the requests the horizon leaves are those.
		left := float64(h)/1e6 - a.start - w.rampMean // a session that starts late completes for that much less
		lam := float64(w.requests) / a.res.Duration
		inService := float64(w.clients)
		if r := a.summary.Running; r > 0 {
			inService = math.Min(inService, r)
		}
		n := int(math.Floor(lam*left - inService/2))
		if n < 1 {
			return causeOf(gapHorizon, "a horizon that ends the run before its first request completes")
		}
		// Fewer completions than clients is a loop whose clients never all hold a request: pricing the loop of n clients instead
		// would answer a smaller loop than the one run drives (a closed loop of 16 clients cut at 3 completions is not a closed
		// loop of 3).
		if w.open == nil && n < w.clients {
			return causeOf(gapHorizon, fmt.Sprintf("a horizon that ends the run with %d completions, fewer than its %d clients", n, w.clients))
		}
		cut := *w
		cut.requests, cut.generated = n, n
		var why estimateCause
		if a, why = d.reduceEngine(&cut); why.some() {
			return why
		}
		w = &cut
		// The window ends at the last completion before the horizon. A loop of identical requests run step
		// by step (the cohort form) completes in waves, and its own trajectory says when the last wave
		// ends; any other loop completes about evenly, the last half a gap before the horizon.
		if !a.res.Cohort || float64(h)/1e6 < a.start+a.res.Duration {
			a.res.Duration = math.Max(left-0.5*a.res.Duration/float64(n), 0.5*left)
		}
	}
	a.res.Duration += w.rampMean
	d.emitReduced(a, ctx)
	return estimateCause{}
}

// blocker names why the deployment is not one engine instance the reduced form models, or "" when
// it is. Every other regime is answered by the timed form.
func (d deployFacts) blocker() estimateCause {
	switch {
	case d.config.NumInstances != 1 || len(d.cs.Instances()) != 1:
		return causeOf(gapRouter, fmt.Sprintf("%d instances behind the router", d.config.NumInstances))
	case d.config.PrefillInstances+d.config.DecodeInstances+d.config.SharedInstances+d.config.EncodeInstances > 0 || kernelPDOpened != nil:
		return refusedCause("a disaggregated prefill and decode deployment")
	case d.kvOffload.Enabled || d.decodeOffl.Enabled:
		return causeOf(gapKVOffload, "a KV offload tier")
	case d.autoscalerUs > 0 || len(d.config.NodePools) > 0:
		return causeOf(gapAutoscaler, "an autoscaler or node pools")
	case len(adapterIDsOf(d.lora)) > 0:
		return causeOf(gapLoRA, "LoRA adapters")
	case len(sloPriorityOverrides) > 0:
		return causeOf(gapPriorities, "request priorities")
	}
	return estimateCause{}
}

// reduceWorkload reduces the generated source to the statistics of one closed loop (SIM-28), or
// names what in the source the reduced form does not model.
func (s *inferenceSession) reduceWorkload() (*reducedWorkload, estimateCause) {
	sp := s.spec
	if sp.WarmupRequests > 0 || sp.WarmupUs > 0 || runProto.durationUs > 0 || runProto.warmupRequests > 0 || runProto.warmupUs > 0 {
		return nil, causeOf(gapMeasurementWindow, "a measurement window with a warm-up or a duration")
	}
	if s.maxRequests <= 0 {
		return nil, causeOf(gapHorizon, "a request count bounded only by the horizon")
	}
	w := &reducedWorkload{requests: int(s.maxRequests)}
	openLoop := len(sp.Clients) > 0 && sp.Clients[0].Concurrency <= 0
	for i, c := range sp.Clients {
		switch {
		case (c.Concurrency <= 0) != openLoop:
			return nil, causeOf(gapMixedLoops, "open-loop and closed-loop clients together")
		case c.ThinkTimeUs > 0 || c.RampUpUs > 0:
			return nil, causeOf(gapThinkTime, "think time or ramp-up between a closed loop's requests")
		case c.Reasoning != nil || c.PrefixGroup != "" || c.Lifecycle != nil || c.Network != nil || c.Multimodal != nil || c.Adapter != "":
			return nil, causeOf(gapClientFeatures, "clients with sessions, a shared prefix, a lifecycle, a network, multimodal input or an adapter")
		case i > 0 && (!reflect.DeepEqual(c.InputDist, sp.Clients[0].InputDist) || !reflect.DeepEqual(c.OutputDist, sp.Clients[0].OutputDist)):
			return nil, causeOf(gapClientLengths, "clients with different length distributions")
		}
		w.clients += c.Concurrency
	}
	if openLoop {
		o, why := generatedOpenLoop(sp, w.requests)
		if why.some() {
			return nil, why
		}
		w.open, w.clients = o, 1
	}
	if len(sp.Cohorts) > 0 {
		return nil, causeOf(gapCohorts, "no closed loop of clients")
	}
	if w.clients < 1 {
		return nil, refusedCause("no closed loop of clients")
	}
	prompt, err := workload.LawOf(sp.Clients[0].InputDist)
	if err != nil {
		return nil, causeOf(gapLengthLaw, "a prompt distribution with no exact law: "+err.Error())
	}
	output, err := workload.LawOf(sp.Clients[0].OutputDist)
	if err != nil {
		return nil, causeOf(gapLengthLaw, "an output distribution with no exact law: "+err.Error())
	}
	// A loop of more clients than requests sends only the requests: the others never send, so the
	// loop is one of as many clients as requests (the count of requests is never raised).
	w.clients = min(w.clients, w.requests)
	w.generated = w.requests
	w.setLaws(prompt, output)
	return w, estimateCause{}
}

// reduceTrace reduces a replayed trace to the statistics of one closed loop (SIM-28): it reads
// every record. The measured requests are those of the trace's last phase (the whole trace when it
// has none), sent by a closed loop of the clients the phase's gate, or a pool of concurrent
// sessions, states; each is a one-round session. A trace phase before it is a warm-up of copies of
// one request whose prompt the engine holds. Anything else (recorded arrivals, sessions with
// rounds, a shared prefix, deadlines) the reduced form does not model.
func (s *replaySession) reduceTrace() (*reducedWorkload, estimateCause) {
	tr := s.traceData
	if len(tr.Records) == 0 {
		return nil, refusedCause("a trace with no record")
	}
	phases := tr.Header.Phases
	w := &reducedWorkload{generated: len(tr.Records), noRunTimeout: !s.cmd.Flags().Changed("timeout")}
	last := ""
	if len(phases) > 0 {
		last = phases[len(phases)-1].Name
		if len(phases) > 2 {
			// The same warm-up and gated measured phase, repeated on one server.
			if len(phases)%2 != 0 {
				return nil, causeOf(gapPhasedWorkload, "a trace of phases that are not a warm-up and a gated measured phase")
			}
			for i, ph := range phases {
				if ph.Concurrency != phases[1].Concurrency || (i > 0 && ph.Start != "after_drain") {
					return nil, causeOf(gapPhasedWorkload, "a trace of phases that are not a warm-up and a gated measured phase")
				}
			}
			last = phases[1].Name
		}
		if phases[len(phases)-1].Concurrency <= 0 || phases[len(phases)-1].Start == "at" {
			return nil, causeOf(gapPhasedWorkload, "a trace of phases that are not a warm-up and a gated measured phase")
		}
		w.clients = phases[len(phases)-1].Concurrency
	}
	rounds := false // the records may be rounds of sessions, each its own request
	switch s.cmd.Flag("session-mode").Value.String() {
	case "closed-loop":
		switch {
		case len(phases) > 0:
			return nil, causeOf(gapThinkTime, "sessions replayed with their own think times")
		case replayConcurrentSessions <= 0:
			// Every session sends its rounds one after another: a closed loop of the sessions when no
			// round waits (no think time, every session starting together, absolute prompts).
			c, ramp, why := sessionsAsClosedLoop(tr)
			if why.some() {
				return nil, why
			}
			w.clients, w.rampMean, rounds = c, ramp, true
		default:
			w.clients = replayConcurrentSessions
		}
	case "fixed":
		if len(phases) == 0 {
			// Every record is sent at its recorded time. A trace a closed loop recorded (each round sent
			// as the round before completed) replays as that loop; any other is an open loop at the
			// trace's rate.
			if c := recordedClosedLoop(tr); c > 0 {
				w.clients, rounds = c, true
				break
			}
			o, why := recordedArrivals(tr)
			if why.some() {
				return nil, why
			}
			if o == nil { // every record at one instant: a static batch, a closed loop of one request per client
				w.clients = len(tr.Records)
			} else {
				w.open, w.clients = o, 1
			}
			rounds = true
		}
	case "fixed-accumulate":
		// Replay answers it: every round at its recorded arrival, each round's prompt the session's context so far plus the
		// round's delta. The reduced form has no law of those growing prompts yet.
		return nil, causeOf(gapSessionAccumulate, "sessions whose rounds accumulate their context, sent at their recorded arrivals")
	default:
		return nil, refusedCause("a session mode the reduced form does not model")
	}
	var ins, outs, warmOuts []int
	warmPrompt := 0
	prefixed := 0
	phaseIndex := map[string]int{}
	for i, ph := range phases {
		phaseIndex[ph.Name] = i
	}
	groups := map[string]int{} // the requests of the measured phase in each prefix group
	for _, r := range tr.Records {
		if string(r.Phase) == last && r.PrefixGroup != "" {
			groups[r.PrefixGroup]++
		}
	}
	repPasses := make([]repPassRaw, max(len(phases)/2-1, 0))
	for _, r := range tr.Records {
		switch {
		case !rounds && (r.RoundIndex > 0 || r.ThinkTimeUs != nil && *r.ThinkTimeUs > 0):
			return nil, causeOf(gapSessionRounds, "sessions with rounds")
		case r.DeadlineUs > 0 && r.DeadlineUs <= r.ArrivalTimeUs:
			return nil, causeOf(gapExpiredDeadline, "requests with deadlines")
		case r.TextTokens+r.ImageTokens+r.AudioTokens+r.VideoTokens > 0 && r.TextTokens != r.InputTokens:
			return nil, causeOf(gapMultimodal, "multimodal requests")
		}
		if k := phaseIndex[string(r.Phase)]; k >= 2 {
			pass := &repPasses[k/2-1]
			if k%2 == 0 { // the copies of the warm-up
				if r.InputTokens != 0 || r.PrefixGroup == "" {
					return nil, causeOf(gapPhasedWorkload, "a warm-up phase that is not copies of a cached request")
				}
				pass.warmRequests++
				pass.warmOutput = r.OutputTokens
			} else { // the prompts of the first pass, sent again with their whole length as a prefix
				if r.InputTokens != 0 || r.PrefixLength <= 0 || r.OutputTokens < 1 {
					return nil, causeOf(gapPhasedWorkload, "a repeated pass that is not the first pass's prompts as prefixes")
				}
				pass.prompts = append(pass.prompts, r.PrefixLength)
				pass.outs = append(pass.outs, max(r.OutputTokens, 1))
			}
			continue
		}
		if string(r.Phase) != last {
			if r.InputTokens != 0 || r.PrefixGroup == "" {
				return nil, causeOf(gapPhasedWorkload, "a warm-up phase that is not copies of a cached request")
			}
			warmOuts = append(warmOuts, r.OutputTokens)
			warmPrompt = r.PrefixLength
			continue
		}
		// A request sent as its whole prompt held in a prefix group of its own (a benchmark client's repeated prompt, cold in this
		// phase) is that prompt; only a group that several requests share is a shared prefix.
		size := r.InputTokens
		if r.InputTokens == 0 && r.PrefixLength > 0 && groups[r.PrefixGroup] <= 1 {
			size = r.PrefixLength
		} else if r.PrefixGroup != "" {
			prefixed++
		}
		if r.DeadlineUs > 0 { // the shortest time a request has before its deadline
			if d := float64(r.DeadlineUs-r.ArrivalTimeUs) / 1e6; w.deadline == 0 || d < w.deadline {
				w.deadline = d
			}
		}
		ins = append(ins, max(size, 1))
		outs = append(outs, max(r.OutputTokens, 1))
	}
	if len(ins) == 0 {
		return nil, causeOf(gapPhasedWorkload, "a trace with no measured request")
	}
	if prefixed*100 > len(ins) {
		return nil, causeOf(gapSharedPrefix, "requests that share a prefix")
	}
	w.requests = len(ins)
	if replayTotalSessions > 0 && s.cmd.Flag("session-mode").Value.String() == "closed-loop" {
		w.requests, w.generated = replayTotalSessions, replayTotalSessions
	}
	w.clients = min(w.clients, w.requests) // as in reduceWorkload: the count of requests is never raised
	if len(warmOuts) > 0 {
		o := warmOuts[0]
		for _, x := range warmOuts {
			if x != o {
				return nil, causeOf(gapPhasedWorkload, "a warm-up phase of different requests")
			}
		}
		w.warm = &warmPhase{clients: w.clients, requests: len(warmOuts), output: o, prompt: warmPrompt}
	}
	for _, rp := range repPasses {
		a, b := append([]int(nil), rp.prompts...), append([]int(nil), ins...)
		oa, ob := append([]int(nil), rp.outs...), append([]int(nil), outs...)
		sort.Ints(a)
		sort.Ints(b)
		sort.Ints(oa)
		sort.Ints(ob)
		if !slices.Equal(a, b) || !slices.Equal(oa, ob) {
			return nil, causeOf(gapPhasedWorkload, "a repeated pass of requests that are not the first pass's")
		}
		if rp.warmRequests != len(warmOuts) || (len(warmOuts) > 0 && rp.warmOutput != warmOuts[0]) {
			return nil, causeOf(gapPhasedWorkload, "a repeated pass whose warm-up is not the first pass's")
		}
		w.reps = append(w.reps, repPass{warmRequests: rp.warmRequests, warmOutput: rp.warmOutput, prompts: rp.prompts})
	}
	w.setLaws(workload.LawOfSamples(ins), workload.LawOfSamples(outs))
	return w, estimateCause{}
}

// ablationEnv names the parts of the design a measurement removes: BLIS_ESTIMATE_ABLATION is a
// comma-separated list of no-summary (the running bound from max_num_seqs, the token budget and the KV
// pool alone, as the form had no engine summary), no-station (no occupancy-bounded engine station),
// no-wave (no start-up wave and no steady shape), no-host-lag (no one-step lag of a first token and no wait behind the prompts at the prefill path) and fitted-law (a law fitted to the kernel's prices
// in place of the kernel). It is read from the environment, not from an option: no option of a command
// chooses its form (design §8.12), and an unset variable is the design.
const ablationEnv = "BLIS_ESTIMATE_ABLATION"

// ablationFlag is the hidden flag that sets the same list; the variable is read when the flag is not set.
const ablationFlag = "estimate-ablation"

var estimateAblation string

// ablationList is the list in force: the flag, else the environment.
func ablationList() string {
	if estimateAblation != "" {
		return estimateAblation
	}
	return os.Getenv(ablationEnv)
}

type ablations struct{ noSummary, noStation, noWave, noHostLag, noCohort, fittedLaw bool }

func ablationsOfEnv() ablations {
	var a ablations
	for _, f := range strings.Split(ablationList(), ",") {
		switch strings.TrimSpace(f) {
		case "":
		case "no-summary":
			a.noSummary = true
		case "no-station":
			a.noStation = true
		case "no-wave":
			a.noWave = true
		case "no-host-lag":
			a.noHostLag = true
		case "no-cohort":
			a.noCohort = true
		case "fitted-law":
			a.fittedLaw = true
		default:
			logrus.Fatalf("--%s (or %s): %q is not an ablation (no-summary, no-station, no-wave, no-host-lag, no-cohort, fitted-law)", ablationFlag, ablationEnv, f)
		}
	}
	return a
}

// reducedAnswer is the reduced form's inputs and answer.
type reducedAnswer struct {
	w       *reducedWorkload
	load    estimate.Load
	summary engine.ScheduleSummary
	res     estimate.Result
	priced  func() int // the prices the engine or kernel made
	calls   func() int // the prices asked for
	// start is when the measured phase begins, after a warm-up that drains before it.
	start float64
	// passes are the phases of a trace that repeats, in order, each with its requests and means; the Result pools them as run does
	// (only the first warm-up is left out of the window), and the evaluator states each pass's own.
	passes []passStat
	// byLength is an open loop's mean time to first token for each prompt length of its law, in
	// the order the arrival side states them (openSide).
	byLength []float64
	// modulate, for an open loop, states the answer's time per output token on the loop's own time series (sim/estimate/modulated.go).
	modulate func(r estimate.Result, m *estimate.Modulation) (estimate.Result, bool)
	// regime and stats, when set, are the regime and the statistics of a form over several engines (the pair form),
	// which the Result states in place of the one engine's.
	regime string
	stats  map[string]float64
	// pair says the answer is a disaggregated pair, and pushed that the run hands both of a request's legs to their engines when it
	// dispatches it (the push protocol), so the run counts the request in flight in both pools at once.
	pair, pushed bool
}

// passStat is one phase of a repeating trace.
type passStat struct {
	name                string
	n                   int
	ttft, tpot, seconds float64
	cached              float64 // the prompt tokens the phase finds in the prefix cache
}

// reduceEngine reads the pool's plan and host facts from the adopted engine, asks the engine for
// its summary of how it schedules the load (SIM-30), and solves the form. It returns a reason
// when the engine offers no summary or the plan states something the form does not model.
func (d deployFacts) reduceEngine(w *reducedWorkload) (*reducedAnswer, estimateCause) {
	inst := d.cs.Instances()[d.at]
	drv := inst.Driver()
	if drv == nil {
		return nil, refusedCause("an instance with no engine")
	}
	// The engine the form asks how it schedules and prices: the instance's own, or, for a node of a
	// disaggregated pair, its unpaired twin (engine.PairNode), whose schedule is the node's own.
	eng := drv.Engine()
	if d.unpaired != nil {
		eng = d.unpaired
	}
	hf := drv.HostFacts()
	if !hf.Planned {
		return nil, causeOf(gapEngineUnreadable, "an engine that states no plan")
	}
	if hf.StreamInterval > 1 {
		return nil, causeOf(gapStreamInterval, "an API server that streams every few tokens")
	}
	if len(hf.Plan.Tiers) > 0 {
		return nil, causeOf(gapKVOffload, "a KV tier below GPU memory")
	}
	if hf.Environment == nil {
		return nil, causeOf(gapEngineUnreadable, "an engine with no cost model to price it")
	}
	ld := estimate.Load{
		Clients: float64(w.clients), Requests: float64(w.requests),
		PromptMean: w.promptMean, PromptSD: w.promptSD, OutputMean: w.outMean, OutputSD: w.outputSD,
		TokenBudget: float64(hf.Plan.Batch.Tokens), MaxSeqs: float64(hf.Plan.Batch.Requests),
		AcceptLen: 1, KVTokens: float64(inst.TotalKvCapacityTokens()),
		TokenHost: float64(hf.OutputTokenProcessingTime) / 1e6, CompletionHost: float64(hf.PostDecodeFixedOverhead) / 1e6,
	}
	if ld.TokenBudget < 1 {
		ld.TokenBudget = float64(maxNumBatchedTokens)
	}
	if ld.MaxSeqs < 1 {
		ld.MaxSeqs = float64(maxNumSeqs)
	}
	// Speculation: K drafts a step, of which the run's driver accepts the mean fraction alpha, so a
	// step emits 1 + alpha K tokens on average (the driver's carry rule, no random draw).
	// With no drafts (K = 0) this is the identity: one token a step, no draft tokens.
	alpha := math.Min(math.Max(hf.Acceptance, 0), 1) * math.Min(float64(numSpeculativeTokens), 1)
	ld.DraftTokens = float64(numSpeculativeTokens)
	ld.AcceptLen = 1 + alpha*ld.DraftTokens
	h, err := hf.Environment.HostDemand(hf.Plan, int(math.Round(w.promptMean)))
	if err != nil {
		return nil, causeOf(gapEngineUnreadable, "a host demand the cost model refuses: "+err.Error())
	}
	if w.remotePrompt { // a decode node receives its request from its peer, past the API server's admission
		h = kernel.HostDemand{}
	}
	ld.PreEngine = float64(d.router.GatewayLatencyUs)/1e6 + (h.Total() - h.Service).Seconds()
	// A node of a disaggregated pair: a client's time at the other node (the prefill and the handoff before a decode
	// node, the handoff and the decode after a prefill node) is part of its cycle, and a decode node holds the prompt
	// its peer computed, so a request computes its last prompt token only, at the context of the whole prompt.
	ld.PreEngine += w.preExtra
	ld.CompletionHost += w.afterExtra
	if w.remotePrompt {
		ld.Cached, ld.PromptMean, ld.PromptSD = math.Max(ld.PromptMean-1, 0), 1, 0
	}
	if q := hf.Plan.Host.Admission; q.Enabled() && !w.remotePrompt {
		ld.AdmissionServers = q.Queues() * q.WorkersPerServer
		ld.AdmissionService = h.Service.Seconds()
	}
	// The engine's own summary of how it schedules this load: closed-form where no cap binds, else
	// its twin under a closed loop (SIM-30), with the host's delays the run's driver takes.
	abl := ablationsOfEnv()
	var sum engine.ScheduleSummary
	if !abl.noSummary && w.open == nil { // an open loop's running set is the form's own (Little's law), not a closed loop's

		load := engine.ClosedLoad{
			Clients: w.clients, Requests: max(w.requests, 6*w.clients, 48), PromptTokens: w.promptQ, OutputTokens: w.outputQ, Acceptance: alpha,
			Host: engine.HostDelays{QueueingUs: d.router.GatewayLatencyUs + h.Total().Microseconds() + int64(math.Round(w.preExtra*1e6)),
				OutputTokenUs: hf.OutputTokenProcessingTime, PostDecodeUs: hf.PostDecodeFixedOverhead + int64(math.Round(w.afterExtra*1e6))}}
		// The engine states the loads its schedule is not reduced for (a data-parallel group's bursts).
		if lim, ok := eng.(engine.ReducedFormLimit); ok {
			if why := lim.ReducedFormRefusal(load); why != "" {
				return nil, causeOf(gapEngineFormLimit, why)
			}
		}
		sum, err = sim.SummarizeEngine(eng, load)
		if err != nil {
			return nil, causeOf(gapEngineUnreadable, "an engine with no schedule summary: "+err.Error())
		}
	}
	logrus.Infof("estimate: the engine's pool %d tokens, max_num_seqs %d, max_num_batched_tokens %d", inst.TotalKvCapacityTokens(), hf.Plan.Batch.Requests, hf.Plan.Batch.Tokens)
	if sum.Declined != "" {
		logrus.Infof("estimate: the engine's closed form declined: %s", sum.Declined)
	}
	logrus.Infof("estimate: engine summary %+v for %d clients (host delays: gateway %d us, host demand %v, token %d us, completion %d us)",
		sum, w.clients, d.router.GatewayLatencyUs, h.Total(), hf.OutputTokenProcessingTime, hf.PostDecodeFixedOverhead)
	// A measured summary of a loop that no bound holds back reads a little below its clients: the clients in transit
	// between a request's end and its next arrival are in neither count. With almost every client in the engine and
	// next to none waiting, nothing bounds the loop, and it runs all its clients.
	if !sum.ClosedForm && sum.PreemptionsPer == 0 && sum.Waiting <= 0.1*sum.Running && sum.Running+sum.Waiting >= 0.95*float64(w.clients) && sum.Running < float64(w.clients) {
		sum.Running = float64(w.clients)
	}
	if !w.noRunTimeout { // a replay without --timeout keeps the trace's deadlines
		ld.Timeout = float64(requestTimeoutSecs)
	}
	// A node of a disaggregated pair sees its clients staggered by the other node's time, so its loop is never in step.
	ld.Identical = !abl.noSummary && !w.pairNode && w.open == nil && w.rampMean == 0 && w.promptSD == 0 && w.outputSD == 0 && sum.PreemptionsPer == 0
	ld.Lockstep = ld.Identical && sum.Running >= float64(w.clients)*0.95
	// The prompt tokens a step carries, and whether decoding requests ride in it, are the engine's
	// own (engine.PrefillRule, read from its scheduler), asked on a grid of decode batches and
	// interpolated: no scheduler rule is written here (SIM-30).
	rule, err := sim.NewPrefillRule(eng)
	if err != nil {
		return nil, causeOf(gapPrefillRuleUnread, "an engine whose prefill rule cannot be read: "+err.Error())
	}
	mixes, err := rule.MixesDecode()
	if err != nil {
		return nil, causeOf(gapPrefillRuleUnread, "an engine whose prefill rule cannot be read: "+err.Error())
	}
	if ld.Identical || w.open != nil { // the cohort and trajectory forms read how the engine packs and how far ahead it forms steps
		if ld.InFlight, err = rule.InFlight(); err != nil {
			return nil, causeOf(gapPrefillRuleUnread, "an engine whose prefill rule cannot be read: "+err.Error())
		}
		if ld.ChunksPrompts, err = rule.ChunksPrompts(); err != nil {
			return nil, causeOf(gapPrefillRuleUnread, "an engine whose prefill rule cannot be read: "+err.Error())
		}
	}
	maxM := int(math.Min(ld.MaxSeqs, float64(w.clients)))
	if w.open != nil { // an open loop's decode batch is bounded by the engine (its KV pool too) and the workload
		maxM = int(math.Min(math.Min(ld.MaxSeqs, ld.TokenBudget), math.Max(0.9*ld.KVTokens/(w.promptMean+w.outMean/2), 1)))
		if w.maxRunning > 0 {
			maxM = min(maxM, w.maxRunning)
		}
	}
	if w.outMean <= 1 { // requests that sample only their first token (a pair's prefill node) never decode
		maxM = 0
	}
	// enough waiting prompts of the mean length to fill any budget, so the answer is the budget
	probe := w.promptMean
	if w.probePrompt > 0 { // the tokens a prompt prefills, when a prefix cache holds the rest
		probe = w.probePrompt
	}
	waiting := sim.PromptsToFill(eng, ld.TokenBudget, probe)
	var grid, tok []float64
	if w.budgetGrid != nil { // read before, for the same engine and prompts
		grid, tok = w.budgetGrid[0], w.budgetGrid[1]
	} else {
		for _, m := range gridOf(maxM, 12) {
			// In a data-parallel group only the clients that are not decoding can be waiting: with fewer of them than prompts to fill the
			// budget the budget is what they take (a group's ranks cut each prompt to the rank's own chunk).
			wait := waiting
			if _, group := eng.(engine.RankObserver); group {
				wait = waiting[:max(min(len(waiting), w.clients-m), 1)]
			}
			n, perr := rule.PrefillTokens(m, wait)
			if perr != nil {
				return nil, causeOf(gapPrefillRuleUnread, "an engine whose prefill rule cannot be read: "+perr.Error())
			}
			grid, tok = append(grid, float64(m)), append(tok, float64(n))
		}
		w.budgetGrid = &[2][]float64{grid, tok}
	}
	ld.Budget = func(m float64) float64 { return interpolate(grid, tok, m) }
	// What a lone prompt takes of a step: below the budget when the engine cuts each prompt to a chunk of its own
	// (a data-parallel group's rank), which a budget shared by many prompts does not show.
	// A closed loop asks about the rounded mean, so a lone prompt that takes all of it (514 of a mean of 514.2) is no cut. An open
	// loop keeps the comparison with the unrounded mean: its answers against run are measured with it, and changing it moves them
	// (a separate change, with its own measurement).
	one, perr := rule.PrefillTokens(0, []int{int(math.Round(w.promptMean))})
	if perr != nil {
		return nil, causeOf(gapPrefillRuleUnread, "an engine whose prefill rule cannot be read: "+perr.Error())
	}
	asked := math.Round(w.promptMean)
	if w.open != nil {
		asked = w.promptMean
	}
	if float64(one) < math.Min(tok[0], asked) {
		ld.MaxChunk = float64(one)
	}
	ld.NoMix = !mixes
	ld.Ablate = estimate.Ablation{NoStation: abl.noStation, NoWave: abl.noWave, NoHostLag: abl.noHostLag, NoCohort: abl.noCohort}
	// A vLLM pool is priced by its kernel; any other engine by its own step price (engine.StepPricer, read
	// from a priced twin), so the evaluator holds no cost model of an engine it has no type for.
	var p interface {
		estimate.Pricer
		Err() error
	}
	var priced, calls func() int
	// An engine that prices a step from the requests' shapes alone (engine.ShapePriced) is priced by its own StepTime on a
	// batch made up of the shapes; any other engine, and a data-parallel group (one engine priced by its lockstep step at
	// its busiest rank), by its own step price read from a twin.
	if sp, ok := eng.(engine.ShapePriced); ok && sp.PricedByShape() {
		kp := estimate.NewKernelPricer(func(reqs []kernel.ReqShape) int64 {
			b := engine.Batch{Reqs: make([]engine.Scheduled, len(reqs))}
			for i, r := range reqs {
				b.Reqs[i] = engine.Scheduled{ID: strconv.Itoa(i), Tokens: r.Scheduled, Computed: r.Computed, PromptLen: r.PromptLen}
			}
			return int64(eng.StepTime(b))
		})
		p, priced, calls = kernelErr{kp}, func() int { return kp.Priced }, func() int { return kp.Calls }
	} else {
		sp, err := sim.NewStepPricer(eng)
		if err != nil {
			return nil, causeOf(gapStepUnpriced, "an engine whose step price cannot be read: "+err.Error())
		}
		ep := estimate.NewGroupPricer(sp.StepSecondsPacked, sum.Imbalance)
		ep.Pool = float64(inst.TotalKvCapacityTokens())
		ep.MaxDec = sum.Running
		if w.open != nil { // an open loop has no summary: its decode batch is bounded as the form's is
			ep.MaxDec = float64(maxM)
		}
		p, priced, calls = ep, func() int { return ep.Priced }, func() int { return ep.Calls }
	}
	var pricer estimate.Pricer = p
	if w.remotePrompt {
		pricer = heldPromptPricer{pricer}
	}
	if abl.fittedLaw && kernelOpened != nil && dataParallelism <= 1 {
		ctx := int(math.Round(w.promptMean + w.outMean/2))
		batches := []int{1, 2, 4, 8, 16, 32, 64, 128, 256}
		pricer = estimate.FitLinear(func(reqs []kernel.ReqShape) int64 { return kernelOpened.StepTimeOfShapes(reqs) }, batches,
			[]int{max(ctx/2, 1), ctx, 2 * ctx}, []int{256, 1024, 4096, int(ld.TokenBudget)})
	}
	given := !abl.noSummary
	var res estimate.Result
	var byLength []float64
	var modulate func(r estimate.Result, m *estimate.Modulation) (estimate.Result, bool)
	if o := w.open; o != nil {
		var op estimate.Open
		if op, err = d.openSide(w, hf); err != nil {
			return nil, causeOf(gapEngineUnreadable, "a host demand the cost model refuses: "+err.Error())
		}
		ol := ld
		ol.PreEngine = float64(d.router.GatewayLatencyUs)/1e6 + w.preExtra // each length's own host delay is in op.Host
		res, byLength, err = estimate.SolveOpenByLength(ol, op, pricer)
		modulate = func(r estimate.Result, m *estimate.Modulation) (estimate.Result, bool) {
			return estimate.Modulate(ol, op, pricer, r, m)
		}
		sum.Running = res.State.M + res.State.U
		// A loop too short for the steady state (its requests' time in the system a large share of the span they arrive
		// over) is run step by step from empty instead.
		if err == nil && w.agentic == nil && transientShare(w, res, ol) > openLoopSteadyShare {
			if tr, tb, ok := estimate.SolveOpenTrajectory(ol, op, estimate.TrajectoryLengths{Outputs: outputLengths(w)}, pricer, res.State, w.requests); ok {
				res, byLength = tr, tb
				sum.Running = res.State.M + res.State.U // the trajectory's own running set, not the steady solution's
			}
		}
	} else {
		ld.PromptLaw = promptLengths(w, ld)
		res, err = estimate.Solve(ld, pricer, estimate.Summary{Running: sum.Running, PreemptionsPer: sum.PreemptionsPer, Given: given})
	}
	if err != nil {
		return nil, causeOf(gapLoadRefused, "a load the reduced form refuses: "+err.Error())
	}
	logrus.Infof("estimate: solved decode batch %.1f of %d clients; decode step %.2f ms, chunk step %.2f ms, mean step %.2f ms, chunk %.0f tokens in %.2f passes, lambda %.2f/s",
		res.State.M, w.clients, res.State.StepDec*1e3, res.State.StepMix*1e3, res.State.Step*1e3, res.State.Chunk, res.State.Passes, res.State.Lambda)
	if err := p.Err(); err != nil {
		return nil, causeOf(gapStepUnpriced, "a step the engine refused to price: "+err.Error())
	}
	a := &reducedAnswer{w: w, load: ld, summary: sum, res: res, priced: priced, calls: calls, byLength: byLength, modulate: modulate}
	cachingOn := false
	if w.warm != nil {
		pc, ok := eng.(engine.PrefixCaching)
		if !ok {
			return nil, causeOf(gapEngineUnreadable, "an engine that does not state whether it keeps prompts for a later request")
		}
		cachingOn = pc.PrefixCaching()
	}
	if wp := w.warm; wp != nil {
		// The warm-up copies hold their prompt in the prefix cache: a one-token prefill and the
		// request's decode steps. The measured phase starts when it drains.
		wl := ld
		wl.Clients, wl.Requests = float64(wp.clients), float64(max(wp.requests, wp.clients))
		wl.PromptMean, wl.PromptSD, wl.OutputMean, wl.OutputSD = 1, 0, float64(wp.output), 0
		if !cachingOn { // the engine keeps no prompt: each copy prefills the whole request
			wl.PromptMean = float64(max(wp.prompt, 1))
		}
		wl.Lockstep, wl.PromptLaw = false, nil
		wr, err := estimate.Solve(wl, p, estimate.Summary{})
		if err != nil {
			return nil, causeOf(gapLoadRefused, "a warm-up phase the reduced form refuses: "+err.Error())
		}
		a.start = wr.Duration
	}
	if len(w.reps) > 0 {
		if why := d.repeatPasses(a, w, ld, p, sum, inst.TotalKvCapacityTokens(), int(drv.Snapshot().KVBlockSize), cachingOn); why.some() {
			return nil, why
		}
	}
	return a, estimateCause{}
}

// repeatPasses solves the passes after the first of a trace that repeats: each warm-up is cached copies of one request, and each
// measured phase sends the first pass's prompts again, which the first pass left in the prefix cache when the pool held them (a
// pool that cannot hold them all evicts each before it comes round again in the order they were sent: no hit). A hit is the whole
// blocks of the prompt less its last token, which the engine always computes.
func (d deployFacts) repeatPasses(a *reducedAnswer, w *reducedWorkload, ld estimate.Load, p estimate.Pricer, sum engine.ScheduleSummary, kvTokens int64, block int, cachingOn bool) estimateCause {
	first := passStat{name: "main", n: w.requests, ttft: a.res.TTFTMean, tpot: a.res.TPOTMean, seconds: a.res.Duration}
	a.passes = []passStat{first}
	held := cachingOn && float64(w.requests)*w.promptMean+float64(w.clients)*(w.promptMean+w.outMean) <= float64(kvTokens)
	hit := 0.0
	if held && block > 0 {
		hit = math.Floor((w.promptMean-1)/float64(block)) * float64(block)
	}
	for i, rp := range w.reps {
		sfx := strconv.Itoa(i + 2)
		if rp.warmRequests > 0 && w.warm != nil {
			wl := ld
			wl.Clients, wl.Requests = float64(w.warm.clients), float64(max(rp.warmRequests, w.warm.clients))
			wl.PromptMean, wl.PromptSD, wl.OutputMean, wl.OutputSD = 1, 0, float64(rp.warmOutput), 0
			if !cachingOn {
				wl.PromptMean = float64(max(w.warm.prompt, 1))
			}
			wl.Lockstep, wl.Identical, wl.PromptLaw = false, false, nil
			wr, err := estimate.Solve(wl, p, estimate.Summary{})
			if err != nil {
				return causeOf(gapLoadRefused, "a warm-up phase the reduced form refuses: "+err.Error())
			}
			a.passes = append(a.passes, passStat{name: "warmup" + sfx, n: rp.warmRequests, ttft: wr.TTFTMean, tpot: wr.TPOTMean, seconds: wr.Duration})
		}
		pl := ld
		if hit > 0 {
			pl.Cached, pl.PromptMean = hit, math.Max(w.promptMean-hit, 1)
			pl.PromptLaw = nil // the prompts less the hit are no longer the law's lengths
		}
		r, err := estimate.Solve(pl, p, estimate.Summary{Running: sum.Running, PreemptionsPer: sum.PreemptionsPer, Given: !ablationsOfEnv().noSummary})
		if err != nil {
			return causeOf(gapLoadRefused, "a repeated pass the reduced form refuses: "+err.Error())
		}
		a.passes = append(a.passes, passStat{name: "main" + sfx, n: w.requests, ttft: r.TTFTMean, tpot: r.TPOTMean, seconds: r.Duration, cached: hit})
		if r.TTFTP90 > a.res.TTFTP90 {
			a.res.TTFTP90, a.res.TTFTP95, a.res.TTFTP99 = r.TTFTP90, r.TTFTP95, r.TTFTP99
		}
		a.res.TPOTP90 = math.Max(a.res.TPOTP90, r.TPOTP90)
	}
	// The Result pools the phases after the first warm-up, request by request.
	n, ttft, tpot, secs := 0.0, 0.0, 0.0, 0.0
	for _, ps := range a.passes {
		n += float64(ps.n)
		ttft += float64(ps.n) * ps.ttft
		tpot += float64(ps.n) * ps.tpot
		secs += ps.seconds
	}
	a.res.TTFTMean, a.res.TPOTMean, a.res.Duration = ttft/n, tpot/n, secs
	a.res.Served = int(n)
	return estimateCause{}
}

// heldPromptPricer prices the steps of a decode node of a disaggregated pair, which holds the prompt its peer
// computed: a request it has just received computes no prompt; it joins the decode batch at once, a decoding row
// at the context of its whole prompt. The form's one-token prompt (Load.Cached the rest) is priced as that row.
type heldPromptPricer struct{ estimate.Pricer }

func (h heldPromptPricer) Seconds(s estimate.StepShape) float64 {
	if s.NPre > 0 {
		s.NDec, s.DecTokens, s.CtxDecSum = s.NDec+s.NPre, s.DecTokens+s.PreTokens, s.CtxDecSum+s.PreCtxSum+0.5*s.PreTokens
		s.NPre, s.PreTokens, s.PreCtxSum = 0, 0, 0
	}
	return h.Pricer.Seconds(s)
}

// kernelErr gives the kernel pricer the Err of every pricer: the kernel refuses no step.
type kernelErr struct{ *estimate.KernelPricer }

func (kernelErr) Err() error { return nil }

// timeoutRisk names why the answer may be wrong because requests would time out, which the
// reduced form does not model: a request whose time in the system nears the deadline.
func (a *reducedAnswer) timeoutRisk() estimateCause {
	if requestTimeoutSecs <= 0 || a.res.Cohort { // the cohort form ends a request at its deadline as run does
		return estimateCause{}
	}
	st := a.res.State
	e2e, share := a.res.TTFTP90+st.Decodes*st.Step+a.load.CompletionHost, 0.5
	if a.load.Lockstep && a.res.TTFTMax > 0 {
		// A loop in lockstep has no spread beyond its wave: its slowest request is the wave's last, and it times out only if
		// that one's time in the system passes the deadline.
		e2e, share = a.res.TTFTMax+st.Decodes*st.Step+a.load.CompletionHost, 0.9
	}
	if e2e > share*float64(requestTimeoutSecs) {
		return causeOf(gapDeadline, fmt.Sprintf("requests that approach the %d s deadline", requestTimeoutSecs))
	}
	return estimateCause{}
}

// openLoopSteadyShare is the largest share of an open loop's arrival span that a request's time in the system may
// take for the steady form to answer it. Past it the run ends before its batch fills: measured on the catalog
// presets (vLLM gpt-oss-120b H100, 4 requests/s, 64 requests), time per output token is within 3 percent at a share of
// 0.07 to 0.22 and 45 to 140 percent high at 0.5 to 2.3, and the same presets at 640 requests (share 0.02 to 0.13)
// come within 4 percent. Throughput over the window drifts first (19 percent at 0.18), so the bound sits below it.
const openLoopSteadyShare = 0.15

// transientShare is the share of an open loop's arrival span that a request's time in the system takes, by the
// answer res: rate x E2E / requests.
func transientShare(w *reducedWorkload, res estimate.Result, l estimate.Load) float64 {
	if w == nil || w.open == nil || w.requests < 1 || !(w.open.rate > 0) {
		return 0
	}
	e2e := res.TTFTMean + (w.outMean-1)*res.PerToken() + l.CompletionHost
	return w.open.rate * e2e / float64(w.requests)
}

// promptLengths are the prompt law's equally likely lengths the closed form prices over (at most 16 of its quantiles, as the
// open loop's arrival side states them), scaled to the load's mean so that the counts built on the mean stay the same; nil
// where the prompts have one length (the mean is then the law) or the load's prompts are not the law's (a decode node's held
// prompt).
func promptLengths(w *reducedWorkload, ld estimate.Load) []float64 {
	q := w.promptQ
	if w.remotePrompt || ld.PromptMean != w.promptMean || len(q) < 2 {
		return nil
	}
	stride := max(len(q)/16, 1)
	var lens []float64
	sum := 0.0
	for i := stride / 2; i < len(q); i += stride {
		lens = append(lens, float64(max(q[i], 1)))
		sum += lens[len(lens)-1]
	}
	if len(lens) < 2 || !(sum > 0) {
		return nil
	}
	scale := ld.PromptMean * float64(len(lens)) / sum
	if slices.Min(lens) == slices.Max(lens) {
		return nil
	}
	for i := range lens {
		lens[i] = math.Max(float64(lens[i]*scale), 1)
	}
	return lens
}

// outputLengths are the output law's equally likely lengths the trajectory form assigns (at most 16 quantiles).
func outputLengths(w *reducedWorkload) []float64 {
	q := w.outputQ
	if len(q) == 0 {
		return []float64{w.outMean}
	}
	stride := max(len(q)/16, 1)
	var out []float64
	for i := stride / 2; i < len(q); i += stride {
		out = append(out, float64(max(q[i], 1)))
	}
	return out
}

// closedLoopSteadyRounds is the fewest requests per client for which a closed loop's steady form answers within the contract's
// bounds: a loop of fewer rounds is mostly its fill and drain (every client starts at once and the last ones finish alone), which
// the steady form does not hold. Measured against run on the catalog's vLLM presets (gpt-oss-120b H100, qwen3.5-397b B200; 4, 16,
// 32 and 64 clients; 1 to 8 rounds): at one round throughput is 20 to 37 percent high, at two 11 to 21, at three 4 to 15; and
// time to first token is 12 to 30 percent low at one round. The bound sits where the throughput error falls under the 15 percent
// of contractBounds.
const closedLoopSteadyRounds = 3

// shortClosedLoop says a closed loop sends too few requests per client for the steady form (closedLoopSteadyRounds). A loop of
// one client has no fill: it is a chain of requests, and is not short. The cohort form (identical requests, run step by step)
// is exact in the rounds it runs, and a loop with a warm-up or repeated passes states its own phases.
func shortClosedLoop(w *reducedWorkload, res estimate.Result) bool {
	if w == nil || w.open != nil || w.agentic != nil || w.warm != nil || len(w.reps) > 0 || res.Cohort || w.clients < 2 {
		return false
	}
	return w.requests < closedLoopSteadyRounds*w.clients
}

// transientRisk names why a loop's answer may be wrong because the run is too short for the steady form and the form that
// answers short loops did not hold it: a closed loop of few rounds, or an open loop too short to reach its steady state whose
// trajectory the evaluator does not hold (an engine that speculates).
func (a *reducedAnswer) transientRisk() estimateCause {
	if a.w == nil || a.w.agentic != nil {
		return estimateCause{}
	}
	if shortClosedLoop(a.w, a.res) {
		return causeOf(gapClosedLoopShort, fmt.Sprintf("a closed loop too short for its steady state (%d requests for %d clients, fewer than %d per client)", a.w.requests, a.w.clients, closedLoopSteadyRounds))
	}
	share := transientShare(a.w, a.res, a.load)
	switch {
	case a.res.Trajectory:
		// The trajectory form steps the engine's mean acceptance, not each request's draws, and against run its time per output token
		// is 12 to 31 percent off at the load that fills the batch (deepseek-v4.1-flash dspark5, muse dspark and deepseek-v4-pro mtp2,
		// 20 to 40 requests/s, 64 to 100 requests; seeds 1 to 3), where a non-speculating engine (gpt-oss-120b, qwen3.5-397b) is within 10.
		if a.load.AcceptLen > 1 {
			return causeOf(gapOpenLoopTransient, fmt.Sprintf("an open loop too short to reach its steady state (rate x E2E / requests = %.2g, above %.2g) on an engine that speculates, whose trajectory the form does not hold", share, openLoopSteadyShare))
		}
	case share > openLoopSteadyShare:
		return causeOf(gapOpenLoopTransient, fmt.Sprintf("an open loop too short to reach its steady state (rate x E2E / requests = %.2g, above %.2g)", share, openLoopSteadyShare))
	}
	return estimateCause{}
}

// reducedFigures are the headline figures the reduced form states, by registry identifier. Every
// other figure of a run (a percentile it has no distribution for, a per-step series) is absent
// from an estimate, not zero.
var reducedFigures = map[string]bool{
	"ttft_mean_ms": true, "ttft_p90_ms": true, "ttft_p95_ms": true, "ttft_p99_ms": true, "e2e_mean_ms": true, "tpot_mean_ms": true, "tpot_p90_ms": true, "interactivity_p90": true, "itl_mean_ms": true,
	"step_interval_mean_ms": true, "output_tok_s": true, "output_tok_s_per_gpu": true, "request_throughput": true,
	"total_tokens_per_second_per_gpu": true, "interactivity_of_mean_tpot": true,
}

// emitReduced writes the Result of the reduced form.
func (d deployFacts) emitReduced(a *reducedAnswer, ctx emitContext) {
	cs, w, r := d.cs, a.w, a.res
	n := w.requests
	if r.Served > 0 { // the requests that completed: the cohort form ended the others at their client's deadline
		n = r.Served
	}
	step := r.State.Step
	e2e := r.TTFTMean + (w.outMean-1)*r.PerToken() + a.load.CompletionHost // a token every TPOT: a step emits AcceptLen of them
	sum := sim.MeasuredSummary{}
	sum.MeasuredCompletedRequests = n
	sum.MeasuredWindowS = r.Duration
	sum.WindowStartUs = int64(math.Round(a.start * 1e6))
	sum.WindowEndUs = int64(math.Round((a.start + r.Duration) * 1e6))
	sum.OutputThroughputTokS = float64(n) * w.outMean / r.Duration
	sum.InputThroughputTokS = float64(n) * w.promptMean / r.Duration
	sum.TTFTMeanMs, sum.TTFTP90Ms = r.TTFTMean*1e3, r.TTFTP90*1e3
	sum.TTFTP95Ms, sum.TTFTP99Ms = r.TTFTP95*1e3, r.TTFTP99*1e3
	sum.E2EMeanMs = e2e * 1e3
	// The counts behind the inter-token figures are what the form implies, not a measurement: each request has its
	// output less one inter-token intervals, and each decode step of each request is one step interval.
	intervals := int(math.Round(float64(n) * math.Max(w.outMean-1, 0)))
	stepIntervals := int(math.Round(float64(n) * math.Max(w.outMean-1, 0) / math.Max(a.load.AcceptLen, 1)))
	sum.RequestITLMeanMs, sum.RequestITLP90Ms, sum.RequestITLCount = r.TPOTMean*1e3, r.TPOTP90*1e3, intervals
	if r.TPOTP90 > 0 {
		sum.InteractivityP90 = 1 / r.TPOTP90
	}
	sum.ClientITLMeanMs, sum.ClientITLCount = r.TPOTMean*1e3, intervals
	sum.StepIntervalMeanMs, sum.StepIntervalCount = step*1e3, stepIntervals

	docs, err := resultScenarioDocs()
	if err != nil {
		logrus.Fatalf("%v", err)
	}
	policy, err := resultPolicy(policyConfigPath)
	if err != nil {
		logrus.Fatalf("%v", err)
	}
	files, err := resultFiles(docs.Deployment)
	if err != nil {
		logrus.Fatalf("%v", err)
	}
	data := mustRunData()
	p := postRun{cs: cs, gateway: d.gw, started: d.started, frame: ctx.frame, numRequestsCap: ctx.cap, run: ctx.run,
		extraOverrides: ctx.overrides}
	in := p.inputs(docs, policy, files, nil, data)
	var engineReport map[string]any
	if r.DecodeStep > 0 { // the mean decode-only step, as run's engine report states it
		engineReport = map[string]any{"cluster": map[string]any{"decode_step_mean_ms": r.DecodeStep * 1e3}}
	}
	out := resultMetrics{Aggregated: sim.NewMetrics(), Ledger: result.Requests{Generated: w.generated, Completed: w.generated}, Engine: engineReport,
		Kernel:  kernelSection(kernelProvenance(kernelOpened, kernelPDOpened), memorySection(pooled(kernelOpened, kernelPDOpened), cs)),
		ClockUs: sum.WindowEndUs, HorizonUs: cs.Horizon()}
	res := buildResultFromSummary(in, out, sum)
	stats := map[string]float64{"clients": float64(w.clients), "requests": float64(n),
		"prompt_mean": w.promptMean, "prompt_sd": w.promptSD, "output_mean": w.outMean, "output_sd": w.outputSD}
	regime := fmt.Sprintf("one %s instance under a closed loop of %d clients", scenarioEngine.Kind, w.clients)
	if o := w.open; o != nil {
		regime = fmt.Sprintf("one %s instance under open-loop arrivals at %.4g requests/s (gap spread %.3g)", scenarioEngine.Kind, o.rate, o.scv)
		stats["arrival_rate"], stats["arrival_scv"], stats["arrival_span_s"] = o.rate, o.scv, o.span
	}
	if g := w.agentic; g != nil {
		regime = fmt.Sprintf("one %s instance under an agentic replay of %d lanes, its driver stepped on the form's service, "+
			"%.4g requests/s in the measured window", scenarioEngine.Kind, g.stats.Lanes, w.open.rate)
		stats["prefix_cache_hit_share"], stats["lanes"] = g.hit, float64(g.stats.Lanes)
	}
	if w.warm != nil {
		stats["warmup_requests"] = float64(w.warm.requests)
		regime += ", after a warm-up phase of cached copies of one request"
	}
	if a.regime != "" { // a form over several engines (the pair form) names its own regime and statistics
		regime = a.regime
		for k, v := range a.stats {
			stats[k] = v
		}
	}
	pooledNote := ""
	if len(a.passes) > 0 {
		// Each phase's own means, in seconds, so that a pass statistic (the median of the passes' means) can be read from the
		// Result; the pooled figures above are the Result's own, which pool every request after the first warm-up.
		var mt, mp []float64
		for _, ps := range a.passes {
			stats["phase_"+ps.name+"_requests"], stats["phase_"+ps.name+"_ttft_mean_s"], stats["phase_"+ps.name+"_tpot_mean_s"] = float64(ps.n), ps.ttft, ps.tpot
			if strings.HasPrefix(ps.name, "main") {
				stats["phase_"+ps.name+"_cached_tokens"] = ps.cached
				mt, mp = append(mt, ps.ttft), append(mp, ps.tpot)
			}
		}
		sort.Float64s(mt)
		sort.Float64s(mp)
		stats["pass_count"], stats["pass_median_ttft_mean_s"], stats["pass_median_tpot_mean_s"] = float64(len(mt)), mt[len(mt)/2], mp[len(mp)/2]
		regime += fmt.Sprintf(", over %d passes of the same prompts", len(mt))
		pooledNote = "; the pooled TTFT, TPOT and their percentiles above the mean are the largest pass's, not the mixture's (the mixture's tail cannot be recovered from the passes' summaries); the pooled means and the median of the pass means are the form's own"
	}
	res.Window.Requests = n
	lq := a.load.WaitingQueue(r, float64(w.clients))
	kvInUse := math.Min(a.summary.Running, float64(w.clients)) * (w.promptMean + 0.5*w.outMean)
	kvInUse = math.Min(kvInUse, a.load.KVTokens)
	res.Evaluator = &result.Evaluator{Command: "estimate", Form: result.FormReduced, Regime: regime,
		Path: "the reduced queueing form of the pool (sim/estimate), priced by the pool's kernel; the engine's schedule summary " +
			summaryKind(a) + cohortNote(a.res) + ablationNote() + pooledNote,
		Statistics: stats,
		Summary: batchSummary(a, map[string]float64{"running": a.summary.Running, "waiting": a.summary.Waiting,
			"preemptions_per_request": a.summary.PreemptionsPer,
			"request_rate":            r.State.Lambda, "host_path_s": lq.Host, "own_prefill_s": lq.Prefill,
			"inter_token_intervals": float64(intervals), "recurrence_steps": float64(r.Steps), "decode_step_intervals": float64(stepIntervals), // the counts behind the inter-token figures: implied by the form, not measured
			"step_alignment_s": lq.Alignment, "waiting_little": lq.Waiting,
			"running_little": math.Max(a.summary.Running-lq.Waiting, 0),
			// The KV the running requests hold: each at its mean context, half its output done.
			"kv_tokens_in_use": kvInUse, "kv_pool_tokens": a.load.KVTokens, "kv_occupancy": kvInUse / math.Max(a.load.KVTokens, 1)}),
		PerRequest: result.NoPerRequestStatement}
	schedulingStatements(res.Evaluator.Summary, a, n)
	res.Estimate.NoInterval = estimateNoInterval
	if len(res.Metrics) == 0 {
		logrus.Fatalf("the estimate states no figure: the load has no completed request")
	}
	p.conclude(res, data, windowRules{result.StartFirstArrivalAfterWarmup, result.StopLastCompletion}, cs)
	emitResult(res, &summaryView{})
	logrus.Infof("estimate: reduced form, %d kernel calls for %d prices", a.priced(), a.calls())
}

// schedulingStatements adds to the evaluator's summary the counts from which a run or replay of the same point can be
// predicted in wall time and memory. They are the quantities run's engine report states (total_input_tokens,
// total_output_tokens, the steps of class_shares, in_flight_requests_max); they come from figures the form already has, so
// they cost no price.
//
//   - sched_requests is exact.
//   - Tokens: where the law has no spread the prompt and output tokens are exact (sched_prompt_tokens, sched_output_tokens).
//     Where it has, the run's draws are not the law's mean, so the figures are named as means (sched_prompt_tokens_mean,
//     sched_output_tokens_mean: requests times the law's mean) and the law's quantiles state the tail (sched_prompt_len_p50,
//     _p90, _p99, _max, and the same for output).
//   - sched_steps is every step the run takes, prefill and mixed steps included: each request is scheduled for the chunks of its
//     prompt and then for ceil((output-1)/accepted length) decode steps (the first token comes with the last chunk), over the
//     law's quantiles; the engine's steps are those request-steps over the mean batch. A closed loop whose clients stay in step
//     takes a wave's prompt chunks together and its decode steps once. The recurrence's own count is used where the form
//     stepped one (cohort and trajectory).
//   - sched_running_peak is the most requests the run counts in flight. A disaggregated pair run by the push
//     protocol counts a request in both pools, as run does, and states each pool's peak
//     (sched_running_peak_prefill_pool, sched_running_peak_decode_pool).
//   - sched_kv_full_context_tokens is the KV the peak batch holds if every request is at its full context (prompt plus
//     output at the law's means), capped at the pool: an upper bound of the KV in use, not a prediction of the run's peak (run
//     states no KV peak in its Result).
func schedulingStatements(m map[string]float64, a *reducedAnswer, n int) {
	w, r, ld := a.w, a.res, a.load
	gen := float64(w.generated)
	m["sched_requests"] = gen
	lawFields(m, "prompt", gen, w.promptMean, w.promptSD, w.promptQ)
	lawFields(m, "output", gen, w.outMean, w.outputSD, w.outputQ)

	steps, peak := float64(r.Steps), r.RunningPeak
	if steps == 0 {
		steps = math.Round(requestSteps(a) / math.Max(a.summary.Running, 1))
		if ld.Lockstep && !ld.NoMix && w.open == nil {
			waves := math.Ceil(gen / float64(max(w.clients, 1)))
			lead := math.Ceil(float64(min(float64(w.clients), ld.MaxSeqs)) * math.Max(w.promptMean, 1) / math.Max(ld.TokenBudget, 1))
			steps = math.Round(waves * (lead + stepsOver(w.outputQ, w.outMean, func(o float64) float64 { return math.Ceil((o - 1) / math.Max(ld.AcceptLen, 1)) })))
		}
	}
	if peak == 0 {
		if w.open == nil {
			peak = float64(min(w.clients, n))
		} else {
			peak = math.Min(math.Ceil(a.summary.Running), float64(n))
		}
	}
	if a.pair {
		in := peak
		if a.pushed {
			peak = 2 * in
		}
		m["sched_running_peak_prefill_pool"], m["sched_running_peak_decode_pool"] = in, in
	}
	m["sched_steps"], m["sched_running_peak"] = steps, peak
	m["sched_kv_full_context_tokens"] = math.Min(poolPeak(a, peak)*(w.promptMean+w.outMean), ld.KVTokens)
}

// poolPeak is the peak of one pool's requests: a pair under the push protocol states twice that as its in-flight peak.
func poolPeak(a *reducedAnswer, peak float64) float64 {
	if a.pair && a.pushed {
		return peak / 2
	}
	return peak
}

// lawFields states a length law's tokens over gen requests: exactly where the law has no spread, else as a mean with the
// law's quantiles.
func lawFields(m map[string]float64, name string, gen, mean, sd float64, q []int) {
	if sd == 0 && (len(q) == 0 || q[0] == q[len(q)-1]) {
		m["sched_"+name+"_tokens"] = math.Round(gen * mean)
		return
	}
	m["sched_"+name+"_tokens_mean"] = math.Round(gen * mean)
	if len(q) == 0 {
		return
	}
	at := func(p float64) float64 { return float64(q[min(int(p*float64(len(q))), len(q)-1)]) }
	m["sched_"+name+"_len_p50"], m["sched_"+name+"_len_p90"], m["sched_"+name+"_len_p99"] = at(0.5), at(0.9), at(0.99)
	m["sched_"+name+"_len_max"] = float64(q[len(q)-1])
}

// stepsOver is the mean of f over a law's quantiles, or f at the mean where the law states none.
func stepsOver(q []int, mean float64, f func(float64) float64) float64 {
	if len(q) == 0 {
		return f(mean)
	}
	t := 0.0
	for _, v := range q {
		t += f(float64(v))
	}
	return t / float64(len(q))
}

// requestSteps is the steps the engine schedules requests for, summed: each request takes the chunks of its prompt (the
// tokens the step budget leaves a prompt, at the mean batch) and then its decode steps.
func requestSteps(a *reducedAnswer) float64 {
	w, ld := a.w, a.load
	chunk := ld.TokenBudget - a.summary.Running
	if ld.Budget != nil {
		chunk = ld.Budget(a.summary.Running)
	}
	if ld.MaxChunk > 0 {
		chunk = math.Min(chunk, ld.MaxChunk)
	}
	chunk = math.Max(chunk, 1)
	chunks := stepsOver(w.promptQ, w.promptMean, func(p float64) float64 { return math.Max(math.Ceil(p/chunk), 1) })
	dec := stepsOver(w.outputQ, w.outMean, func(o float64) float64 { return math.Ceil(math.Max(o-1, 0) / math.Max(ld.AcceptLen, 1)) })
	if a.pair { // the answer is the decode node's, whose budget says nothing of the prefill pool's chunks: one step a prompt
		chunks = 1
	}
	return float64(w.generated) * (chunks + dec)
}

// summaryKind says how the engine's summary was made, for the Result's path.
func summaryKind(a *reducedAnswer) string {
	s := a.summary
	if a.w.open != nil {
		if a.res.Trajectory {
			return "was not asked: a loop too short for its steady state is run step by step from empty (the trajectory form), and its running set is the mean of that run's steps"
		}
		return "was not asked: an open loop's running set is the form's own fixed point of Little's law at the arrival rate"
	}
	if s.ClosedForm {
		return "was stated in closed form (the engine proves the running set is its request bound or the clients, and nothing preempts)"
	}
	return "was measured on the engine's twin under the closed loop"
}

// buildResultFromSummary is buildResult for a command that has a measured summary and no metrics
// object: the figures of the summary, restricted to those the reduced form states.
func buildResultFromSummary(in resultInputs, out resultMetrics, sum sim.MeasuredSummary) *result.Result {
	r := buildResultOf(in, out, sum, true)
	for k := range r.Metrics {
		if !reducedFigures[k] {
			delete(r.Metrics, k)
		}
	}
	return r
}

// gridOf returns at most n distinct integers from 0 to max, evenly spread, both ends included.
func gridOf(max, n int) []int {
	out := []int{0}
	for i := 1; i <= n; i++ {
		v := int(math.Round(float64(i) * float64(max) / float64(n)))
		if v > out[len(out)-1] {
			out = append(out, v)
		}
	}
	return out
}

// interpolate is the piecewise-linear function through the points (xs, ys), held constant beyond them.
func interpolate(xs, ys []float64, x float64) float64 {
	switch {
	case x <= xs[0]:
		return ys[0]
	case x >= xs[len(xs)-1]:
		return ys[len(ys)-1]
	}
	i := 1
	for xs[i] < x {
		i++
	}
	f := (x - xs[i-1]) / (xs[i] - xs[i-1])
	return ys[i-1] + f*(ys[i]-ys[i-1])
}

// The collector's settings as the process had them before startGC, which restoreGC puts back (a GC percent of 100 and no
// memory limit unless the environment's GOGC or GOMEMLIMIT say otherwise).
var priorGCPercent, priorMemoryLimit = 100, int64(math.MaxInt64)

// gcManaged says the collector's settings are this command's to change, as they are for a process that runs one command and
// exits. An in-process evaluation (session.go) clears it: the settings are process-wide, so a call that changed them would
// change them for the host's other goroutines, and the host chooses its own policy.
var gcManaged = true

// gcHeld says startGC's settings are in force and restoreGC has not put the prior ones back.
var gcHeld atomic.Bool

// startGC keeps the collector off for the reduced form's start-up, which allocates a few tens of megabytes. The 768 MiB was
// chosen in the start-up change (commit 1bd96adf5) from a sample, not derived: over the 251 reduced points of that sample the
// median resident size was 181 MiB and the largest 778 MiB with the collector on. No design section or measurement fixes 768
// beyond that sample.
//
// The limit only starts the first collection; it is not a policy to live under. A path whose live heap passes it (the engine's
// twin run over a trace of tens of thousands of requests holds more than a gigabyte) would otherwise run with the collector
// always on, each cycle tracing a heap that stays above the limit, at the runtime's cap of half the CPU: an InferenceX replay
// point took more than 34 minutes at 19 GB where the same point took 209 s with the default policy. So a sentinel object whose
// finalizer runs at the first collection puts the process's own settings back (restoreGC): the collector is off only while the
// heap is small, and never thrashes.
func startGC() {
	if !gcManaged {
		return
	}
	if gcHeld.CompareAndSwap(false, true) { // the priors are the process's own only on the first hold
		priorGCPercent = debug.SetGCPercent(-1)
		priorMemoryLimit = debug.SetMemoryLimit(768 << 20)
	}
	armGCSentinel()
}

// gcSentinel is an object of a size class the allocator does not batch with others, so its finalizer runs when a collection
// first finds it unreachable.
type gcSentinel [64]byte

func armGCSentinel() {
	runtime.SetFinalizer(new(gcSentinel), func(*gcSentinel) { restoreGC() })
}

// restoreGC puts the collector back as startGC found it: a command that runs the event loop over many requests (the timed
// form) allocates for as long as it runs, under the settings GOGC and GOMEMLIMIT gave the process.
func restoreGC() {
	if !gcHeld.CompareAndSwap(true, false) { // once per startGC: the sentinel and the timed form's start both ask
		return
	}
	debug.SetGCPercent(priorGCPercent)
	debug.SetMemoryLimit(priorMemoryLimit)
}

// ablationNote names the parts of the design a research switch removed, for the Result's evaluator
// section; nothing when none is set.
func ablationNote() string {
	if list := strings.TrimSpace(ablationList()); list != "" {
		return "; ablated by the research switch: " + list
	}
	return ""
}

// cohortNote names the cohort form where it answered, for the Result's evaluator path.
func cohortNote(r estimate.Result) string {
	if r.Cohort {
		return "; the closed loop of identical requests run step by step (the cohort form)"
	}
	return ""
}

// batchSummary adds a static batch's statistics as a batch benchmark measures them, under the names
// the request-row derivation uses: the time to first token is the last request's first token, the
// latency is the time to the last token, and the time per token is the latency after that first
// token over the other output tokens. A static batch is every client sending once.
func batchSummary(a *reducedAnswer, m map[string]float64) map[string]float64 {
	if a.w.requests > a.w.clients || a.res.TTFTMax <= 0 {
		return m
	}
	lat := a.res.Duration
	m["ttft_last_s"], m["latency_s"] = a.res.TTFTMax, lat
	if a.w.outMean > 1 {
		m["tpot_batch_s"] = (lat - a.res.TTFTMax) / (a.w.outMean - 1)
	}
	return m
}
