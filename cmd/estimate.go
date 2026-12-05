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
	"reflect"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	sim "github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/estimate"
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
		// The kind of source the options name picks the start-up that builds it; a source that
		// names none, or two, or a kind estimate does not take, goes to the generated start-up,
		// whose one resolver refuses it with the cause every command gives (SIM-24).
		if named := namedSources(cmd, "estimate"); len(named) == 1 && named[0].kind == sourceTrace {
			replayCommand(cmd, "estimate", (*replaySession).estimate)
			return
		}
		inferenceCommand(cmd, "estimate", (*inferenceSession).estimate)
	},
}

func init() {
	registerSimConfigFlags(estimateCmd)
	registerGeneratedWorkloadFlags(estimateCmd)
	registerTraceSourceFlags(estimateCmd)
	registerResultFlags(estimateCmd)
	refuseRemovedFlags(estimateCmd)
	rootCmd.AddCommand(estimateCmd)
	// The flags estimate does not record as overrides are run's, less the replications it has not.
	for name, home := range resultFlagsExempt["run"] {
		switch name {
		case "replications", "max-replications", "interval-width", "trace-output", "saturation-report":
			continue
		}
		resultFlagsExempt["estimate"][name] = home
	}
	for _, name := range []string{"trace-header", "trace-data"} {
		resultFlagsExempt["estimate"][name] = resultFlagsExempt["replay"][name]
	}
}

// reducedWorkload is the closed loop of one kind of client, reduced to the statistics the form
// needs (SIM-28), from the specification's own length distributions.
type reducedWorkload struct {
	clients, requests   int
	prompt, output      workload.LengthLaw
	promptSD, outputSD  float64
	promptMean, outMean float64
	promptQ, outputQ    []int
}

// estimate is the evaluator of blis estimate.
func (s *inferenceSession) estimate() {
	form, regime, path := result.FormTimed, "", ""
	var red *reducedAnswer
	if why := s.reducedBlocker(); why != "" {
		regime = why
	} else if w, why := s.reduceWorkload(); why != "" {
		regime = why
	} else if a, why := s.reduceEngine(w); why != "" {
		regime = why
	} else {
		red = a
		form = result.FormReduced
	}
	if red != nil {
		if why := red.timeoutRisk(s); why != "" {
			regime, red, form = why, nil, result.FormTimed
		}
	}
	if red == nil {
		path = "the instances' event loop, as run drives it, with no section for a request"
		logrus.Infof("estimate: timed form (%s)", regime)
		s.runLoop(&result.Evaluator{Command: "estimate", Form: form, Regime: regime, Path: path,
			PerRequest: result.NoPerRequestStatement})
		return
	}
	s.emitReduced(red)
}

// reducedBlocker names why the deployment is not one engine instance under the reduced form, or
// "" when it is. The reduced form models one vLLM instance; every other regime is answered by the
// timed form.
func (s *inferenceSession) reducedBlocker() string {
	switch {
	case scenarioEngine.Kind != engineKindVLLM:
		return fmt.Sprintf("a %s engine: the reduced form models the vllm engine", scenarioEngine.Kind)
	case s.config.NumInstances != 1 || len(s.cs.Instances()) != 1:
		return fmt.Sprintf("%d instances behind the router", s.config.NumInstances)
	case s.config.PrefillInstances+s.config.DecodeInstances+s.config.SharedInstances+s.config.EncodeInstances > 0 || kernelPDOpened != nil:
		return "a disaggregated prefill and decode deployment"
	case dataParallelism > 1:
		return "a data-parallel group"
	case s.kvOffloadCfg.Enabled || s.decodeOffload.Enabled:
		return "a KV offload tier"
	case s.bundleAutoscalerIntervalUs > 0 || len(s.config.NodePools) > 0:
		return "an autoscaler or node pools"
	case len(adapterIDsOf(s.loraCfg)) > 0:
		return "LoRA adapters"
	case numSpeculativeTokens > 0:
		return "speculative decoding"
	case len(sloPriorityOverrides) > 0:
		return "request priorities"
	case simulationHorizon != math.MaxInt64:
		return "a horizon that ends the run"
	case s.phaseGate != nil || len(s.spec.Phases) > 0:
		return "a phased workload"
	}
	return ""
}

// reduceWorkload reduces the generated source to the statistics of one closed loop (SIM-28), or
// names what in the source the reduced form does not model.
func (s *inferenceSession) reduceWorkload() (*reducedWorkload, string) {
	sp := s.spec
	if sp.WarmupRequests > 0 || sp.WarmupUs > 0 || runProto.durationUs > 0 || runProto.warmupRequests > 0 || runProto.warmupUs > 0 {
		return nil, "a measurement window with a warm-up or a duration"
	}
	if s.maxRequests <= 0 {
		return nil, "a request count bounded only by the horizon"
	}
	w := &reducedWorkload{requests: int(s.maxRequests)}
	for i, c := range sp.Clients {
		switch {
		case c.Concurrency <= 0:
			return nil, "an open-loop client"
		case c.ThinkTimeUs > 0 || c.RampUpUs > 0:
			return nil, "think time or ramp-up between a closed loop's requests"
		case c.Reasoning != nil || c.PrefixGroup != "" || c.Lifecycle != nil || c.Network != nil || c.Multimodal != nil || c.Adapter != "":
			return nil, "clients with sessions, a shared prefix, a lifecycle, a network, multimodal input or an adapter"
		case i > 0 && (!reflect.DeepEqual(c.InputDist, sp.Clients[0].InputDist) || !reflect.DeepEqual(c.OutputDist, sp.Clients[0].OutputDist)):
			return nil, "clients with different length distributions"
		}
		w.clients += c.Concurrency
	}
	if w.clients < 1 || len(sp.Cohorts) > 0 {
		return nil, "no closed loop of clients"
	}
	var err error
	if w.prompt, err = workload.LawOf(sp.Clients[0].InputDist); err != nil {
		return nil, "a prompt distribution with no exact law: " + err.Error()
	}
	if w.output, err = workload.LawOf(sp.Clients[0].OutputDist); err != nil {
		return nil, "an output distribution with no exact law: " + err.Error()
	}
	w.requests = max(w.requests, w.clients)
	w.promptMean, w.promptSD = w.prompt.Mean(), w.prompt.SD()
	w.outMean, w.outputSD = w.output.Mean(), w.output.SD()
	w.promptQ, w.outputQ = w.prompt.Quantiles(64), w.output.Quantiles(64)
	return w, ""
}

// reducedAnswer is the reduced form's inputs and answer.
type reducedAnswer struct {
	w       *reducedWorkload
	load    estimate.Load
	summary engine.ScheduleSummary
	res     estimate.Result
	pricer  *estimate.KernelPricer
}

// reduceEngine reads the pool's plan and host facts from the adopted engine, asks the engine for
// its summary of how it schedules the load (SIM-30), and solves the form. It returns a reason
// when the engine offers no summary or the plan states something the form does not model.
func (s *inferenceSession) reduceEngine(w *reducedWorkload) (*reducedAnswer, string) {
	inst := s.cs.Instances()[0]
	drv := inst.Driver()
	if drv == nil {
		return nil, "an instance with no engine"
	}
	hf := drv.HostFacts()
	if !hf.Planned {
		return nil, "an engine that states no plan"
	}
	if hf.StreamInterval > 1 {
		return nil, "an API server that streams every few tokens"
	}
	if len(hf.Plan.Tiers) > 0 {
		return nil, "a KV tier below GPU memory"
	}
	if kernelOpened == nil || hf.Environment == nil {
		return nil, "an engine with no kernel to price it"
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
	h, err := hf.Environment.HostDemand(hf.Plan, int(math.Round(w.promptMean)))
	if err != nil {
		return nil, "a host demand the cost model refuses: " + err.Error()
	}
	ld.PreEngine = float64(s.router.GatewayLatencyUs)/1e6 + (h.Total() - h.Service).Seconds()
	if q := hf.Plan.Host.Admission; q.Enabled() {
		ld.AdmissionServers = q.Queues() * q.WorkersPerServer
		ld.AdmissionService = h.Service.Seconds()
	}
	// The engine's own summary of how it schedules this load: closed-form where no cap binds, else
	// its stub twin under a closed loop (SIM-30).
	sum, err := sim.SummarizeEngine(drv.Engine(), engine.ClosedLoad{
		Clients: w.clients, Requests: max(w.requests, 3*w.clients), PromptTokens: w.promptQ, OutputTokens: w.outputQ,
		// The host's delays are the three numbers run's driver takes, so a KV-bound schedule that
		// depends on how long a request is away from the engine is the run's.
		Host: engine.HostDelays{QueueingUs: s.router.GatewayLatencyUs + h.Total().Microseconds(),
			OutputTokenUs: hf.OutputTokenProcessingTime, PostDecodeUs: hf.PostDecodeFixedOverhead}})
	if err != nil {
		return nil, "an engine with no schedule summary: " + err.Error()
	}
	logrus.Infof("estimate: the engine's pool %d tokens, max_num_seqs %d, max_num_batched_tokens %d", inst.TotalKvCapacityTokens(), hf.Plan.Batch.Requests, hf.Plan.Batch.Tokens)
	logrus.Infof("estimate: engine summary %+v for %d clients (host delays: gateway %d us, host demand %v, token %d us, completion %d us)",
		sum, w.clients, s.router.GatewayLatencyUs, h.Total(), hf.OutputTokenProcessingTime, hf.PostDecodeFixedOverhead)
	ld.Lockstep = w.promptSD == 0 && w.outputSD == 0 && sum.PreemptionsPer == 0 && sum.Running >= float64(w.clients)*0.999
	p := estimate.NewKernelPricer(func(reqs []kernel.ReqShape) int64 { return kernelOpened.StepTimeOfShapes(reqs) })
	res, err := estimate.Solve(ld, p, estimate.Summary{Running: sum.Running, PreemptionsPer: sum.PreemptionsPer, Given: true})
	if err != nil {
		return nil, "a load the reduced form refuses: " + err.Error()
	}
	return &reducedAnswer{w: w, load: ld, summary: sum, res: res, pricer: p}, ""
}

// timeoutRisk names why the answer may be wrong because requests would time out, which the
// reduced form does not model: a request whose time in the system nears the deadline.
func (a *reducedAnswer) timeoutRisk(s *inferenceSession) string {
	if requestTimeoutSecs <= 0 {
		return ""
	}
	st := a.res.State
	e2e := a.res.TTFTP90 + st.Decodes*st.Step + a.load.CompletionHost
	if e2e > 0.5*float64(requestTimeoutSecs) {
		return fmt.Sprintf("requests that approach the %d s deadline", requestTimeoutSecs)
	}
	return ""
}

// reducedFigures are the headline figures the reduced form states, by registry identifier. Every
// other figure of a run (a percentile it has no distribution for, a per-step series) is absent
// from an estimate, not zero.
var reducedFigures = map[string]bool{
	"ttft_mean_ms": true, "ttft_p90_ms": true, "e2e_mean_ms": true, "tpot_mean_ms": true, "itl_mean_ms": true,
	"step_interval_mean_ms": true, "output_tok_s": true, "output_tok_s_per_gpu": true, "request_throughput": true,
	"total_tokens_per_second_per_gpu": true, "interactivity_of_mean_tpot": true,
}

// emitReduced writes the Result of the reduced form.
func (s *inferenceSession) emitReduced(a *reducedAnswer) {
	cs, w, r := s.cs, a.w, a.res
	n := w.requests
	step := r.State.Step
	e2e := r.TTFTMean + (w.outMean-1)*step + a.load.CompletionHost
	sum := sim.MeasuredSummary{}
	sum.MeasuredCompletedRequests = n
	sum.MeasuredWindowS = r.Duration
	sum.WindowStartUs, sum.WindowEndUs = 0, int64(math.Round(r.Duration*1e6))
	sum.OutputThroughputTokS = float64(n) * w.outMean / r.Duration
	sum.InputThroughputTokS = float64(n) * w.promptMean / r.Duration
	sum.TTFTMeanMs, sum.TTFTP90Ms = r.TTFTMean*1e3, r.TTFTP90*1e3
	sum.E2EMeanMs = e2e * 1e3
	sum.RequestITLMeanMs, sum.RequestITLCount = r.TPOTMean*1e3, n
	sum.ClientITLMeanMs, sum.ClientITLCount = r.TPOTMean*1e3, n
	sum.StepIntervalMeanMs, sum.StepIntervalCount = step*1e3, n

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
	p := postRun{cs: cs, gateway: s.gw, started: s.started, frame: runFrameGenerator(s.spec),
		numRequestsCap: n, run: runControls{Load: runLoadOf(s.spec, nil), NumRequests: n, Seed: seed, Binding: runWorkloadBinding()}}
	if s.spec != nil && s.spec.Seed != seed {
		p.extraOverrides = append(p.extraOverrides, sim.ScenarioOverride{Setting: "workload_seed", Scenario: fmt.Sprint(seed),
			Run: fmt.Sprint(s.spec.Seed), Source: "--workload-spec (its seed: field; --seed not given)"})
	}
	in := p.inputs(docs, policy, files, nil, data)
	m := sim.NewMetrics()
	out := resultMetrics{Aggregated: m, Ledger: result.Requests{Generated: n, Completed: n},
		Kernel:  kernelSection(kernelProvenance(kernelOpened, kernelPDOpened), memorySection(pooled(kernelOpened, kernelPDOpened), cs)),
		ClockUs: sum.WindowEndUs, HorizonUs: cs.Horizon()}
	res := buildResultFromSummary(in, out, sum)
	res.Evaluator = &result.Evaluator{Command: "estimate", Form: result.FormReduced,
		Regime: fmt.Sprintf("one %s instance under a closed loop of %d clients", scenarioEngine.Kind, w.clients),
		Path: "the reduced queueing form of the pool (sim/estimate), priced by the pool's kernel; the engine's schedule summary " +
			summaryKind(a.summary),
		Statistics: map[string]float64{"clients": float64(w.clients), "requests": float64(n),
			"prompt_mean": w.promptMean, "prompt_sd": w.promptSD, "output_mean": w.outMean, "output_sd": w.outputSD},
		Summary: map[string]float64{"running": a.summary.Running, "waiting": a.summary.Waiting,
			"preemptions_per_request": a.summary.PreemptionsPer},
		PerRequest: result.NoPerRequestStatement}
	res.Estimate.NoInterval = estimateNoInterval
	if len(res.Metrics) == 0 {
		logrus.Fatalf("the estimate states no figure: the load has no completed request")
	}
	p.conclude(res, data, windowRules{result.StartFirstArrivalAfterWarmup, result.StopLastCompletion}, cs)
	emitResult(res, &summaryView{})
	logrus.Infof("estimate: reduced form, %d kernel calls for %d prices", a.pricer.Priced, a.pricer.Calls)
}

// summaryKind says how the engine's summary was made, for the Result's path.
func summaryKind(s engine.ScheduleSummary) string {
	if s.ClosedForm {
		return "was stated in closed form (no cap binds)"
	}
	return "was measured on the engine's stub twin under the closed loop"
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

// estimate is the evaluator of blis estimate for a replayed trace. The reduced form reads a trace
// by its statistics (SIM-28); until it does, a trace is answered by the timed form: the replay
// event loop with no section for a request, which answers what replay answers.
func (s *replaySession) estimate() {
	logrus.Infof("estimate: timed form (a replayed trace)")
	s.runLoop(&result.Evaluator{Command: "estimate", Form: result.FormTimed, Regime: "a replayed trace",
		Path:       "the instances' event loop, as replay drives it, with no section for a request",
		PerRequest: result.NoPerRequestStatement})
}
