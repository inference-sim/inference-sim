package cmd

// The single post-run path both blis run and blis replay take (#1871, INV-13): every figure
// of the Result document, and the --view summary come from one call, so the two commands cannot drift into reporting different things.

import (
	"fmt"
	"sort"
	"time"

	"github.com/sirupsen/logrus"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/measurement"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/scenario"
	schemaworkload "github.com/inference-sim/inference-sim/substrate/contracts/spec/workload"
	"github.com/inference-sim/inference-sim/substrate/load"

	sim "github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/cluster"
	"github.com/inference-sim/inference-sim/sim/llmd"
	"github.com/inference-sim/inference-sim/sim/trace"
	"github.com/inference-sim/inference-sim/sim/workload"
)

// floatMapAny copies a float map into a generic one, for an open-ended section.
func floatMapAny(in map[string]float64) map[string]any {
	out := make(map[string]any, len(in))
	for k, v := range in {
		out[k] = v
	}
	return out
}

// runControls are what a command tells the frame's generator and stop rule: the offered load,
// the request bound the run kept, the seed, and the workload binding.
type runControls struct {
	Load        measurement.Load
	NumRequests int
	Seed        int64
	Binding     *schemaworkload.Binding
}

// postRun is what a finished run hands the emitter.
type postRun struct {
	cs      *cluster.ClusterSimulator
	gateway *llmd.Gateway
	// run are the run controls the document records.
	run runControls
	// goodputTargets are the resolved SLO targets.
	goodputTargets map[string]workload.SLODimTargets
	// satTracer is the saturation tracer, nil when no detector was selected.
	satTracer *saturationTracer
	// agentic is an agentic replay's own counts (workload.AgentXSummary), nil otherwise.
	agentic any
	// artifacts are the bulk files the command wrote before emitting, by role.
	artifacts []artifactFile
	// fitnessWeights is --fitness-weights, "" for none (run only).
	fitnessWeights string
	// extraOverrides are the command's own overrides beyond the flags it was given (a workload
	// spec's seed the run did not use, a request cap the run's follow-ups exceeded).
	extraOverrides []sim.ScenarioOverride
	// started is when the command started, for the runtime block.
	started time.Time
	// frame is what the command tells the experimental frame about its request source.
	frame frameGenerator
	// numRequestsCap is the request cap the generator was given, 0 for none (the frame's
	// stop rule).
	numRequestsCap int
	// evaluator, when set, names the evaluator of blis estimate: the Result states it and carries
	// no section for a request (SIM-27).
	evaluator *result.Evaluator
}

// emitRunResult builds, validates and prints the Result document, and renders --view summary.
func emitRunResult(p postRun) {
	cs := p.cs
	aggregated := cs.AggregatedMetrics()

	raw := cluster.CollectRawMetrics(aggregated, cs.PerInstanceMetrics(), cs.RejectedRequests(), scheduler,
		cs.RoutingRejections(), cs.InjectedByClass())
	pdMetrics := cs.PDMetrics()
	// INV-13 SYNC POINT (metrics): run and replay share this block.
	raw.PD = pdMetrics
	raw.ShedByTier = cs.ShedByTier()
	raw.GatewayQueueDepth = cs.GatewayQueueDepth()
	raw.GatewayQueueRejected = cs.GatewayQueueRejected()
	raw.GatewayEvicted = cs.GatewayEvicted()
	raw.GatewayExpired = cs.GatewayExpired()

	series := cs.ServerSeries()

	docs, err := resultScenarioDocs()
	if err != nil {
		logrus.Fatalf("%v", err)
	}
	warnP2PHandoffsWithoutWrite(pdMetrics, docs.Deployment)
	policy, err := resultPolicy(policyConfigPath)
	if err != nil {
		logrus.Fatalf("%v", err)
	}
	files, err := resultFiles(docs.Deployment)
	if err != nil {
		logrus.Fatalf("%v", err)
	}
	sum := aggregated.Summary()
	// Saturation (DEV-10): the steady-state detector classifies the measured window, or the
	// whole run when it has none.
	var satFinal map[string]any
	if p.satTracer != nil {
		start, end := sum.WindowStartUs, sum.WindowEndUs
		if sum.MeasuredWindowS <= 0 {
			start, end = 0, cs.Clock()
		}
		jobs := saturationJobs(cs, aggregated, cs.Clock())
		// The load is applied until the last arrival; the drain after it is not steady state.
		var lastArrival int64
		for _, j := range jobs {
			lastArrival = max(lastArrival, j.ArrivalUs)
		}
		if lastArrival > start {
			end = min(end, lastArrival)
		}
		v, err := p.satTracer.run(jobs, start, end)
		if err != nil {
			logrus.Fatalf("Saturation: %v", err)
		}
		satFinal = map[string]any{"final": map[string]any{settleDetector: string(v.State)}, "detail": toGeneric(v)}
	}
	routerReq := p.gateway.Requirements()
	data := mustRunData()
	in := p.inputs(docs, policy, files, satFinal, data)
	eng := engineSection(aggregated, sum, raw, series, prefixCacheRecords, acceptanceRecord, poolAcceptanceRecords(), instanceSections(cs, sum), p.agentic)
	addBusy(eng, cs, docs.Deployment, sum)
	addClassShares(eng, cs, docs.Deployment, sum)
	out := resultMetrics{
		Aggregated:      aggregated,
		Ledger:          resultLedger(cs),
		PD:              pdMetrics,
		TierLinks:       cs.TierLinkPeakConcurrent(),
		Peer:            cs.PeerStats(),
		Engine:          eng,
		Router:          routerSection(routerReq, raw.ShedByTier, raw),
		Kernel:          kernelSection(kernelProvenance(kernelOpened, kernelPDOpened), memorySection(pooled(kernelOpened, kernelPDOpened), cs)),
		InjectedByClass: cs.InjectedByClass(),
		Rows:            rowsOf(p, cs, aggregated),
		ClockUs:         cs.Clock(),
		HorizonUs:       cs.Horizon(),
	}
	// The generator's request cap bounds what it emits; a closed-loop session's follow-up
	// rounds are generated during the run on top of it. The frame's stop rule states the cap
	// the run was given; when the run generated more, an override row says so.
	if cap := in.NumRequests; cap > 0 && cap < out.Ledger.Generated {
		in.Overrides = append(in.Overrides, sim.ScenarioOverride{Setting: "num_requests_cap",
			Scenario: fmt.Sprint(out.Ledger.Generated), Run: fmt.Sprint(cap),
			Source: "the workload generator's cap; closed-loop follow-up rounds are generated beyond it"})
	}
	r := buildResult(in, out)
	runPlugins.attach(r) // the plugins the run hosted (#2888 H2); none in a replay
	if p.evaluator != nil {
		r.Evaluator = p.evaluator
		r.Estimate.NoInterval = estimateNoInterval
		// The timed form's loop knows each request's times though the Result states no section for a request: a static
		// batch's statistics, as a batch benchmark measures them, are read from them here.
		if bs := staticBatchStatistics(requestRows(cs, aggregated)); bs != nil {
			if r.Evaluator.Summary == nil {
				r.Evaluator.Summary = map[string]float64{}
			}
			for k, v := range bs {
				r.Evaluator.Summary[k] = v
			}
		}
	}
	if len(r.Metrics) == 0 {
		// Nothing arrived and simulated time never advanced (no horizon bounded it): there is no
		// span to state any rate over, so the run measured nothing a Result can report.
		logrus.Fatalf("the run simulated no time: no request arrived (generated %d) and no --horizon bounds the run, "+
			"so there is nothing to report; check the workload's arrival windows, or pass --horizon", out.Ledger.Generated)
	}
	p.conclude(r, data, windowRulesOf(aggregated, sum), cs)

	view := &summaryView{
		Raw:               raw,
		PerSLO:            cluster.ComputePerSLODistributions(aggregated),
		GoodputConfigured: len(p.goodputTargets) > 0,
		PerModel:          cluster.ComputePerModelMetrics(aggregated),
		PerTenant:         cluster.ComputePerTenantMetrics(aggregated),
		Sessions:          cluster.ComputeSessionMetrics(aggregated),
	}
	if p.fitnessWeights != "" {
		weights, err := cluster.ParseFitnessWeights(p.fitnessWeights)
		if err != nil {
			logrus.Fatalf("Invalid fitness weights: %v", err)
		}
		fitness, err := cluster.ComputeFitness(raw, weights)
		if err != nil {
			logrus.Fatalf("Fitness evaluation failed: %v", err)
		}
		view.Fitness = &fitness
		// The score is reported in the document too, under router: it scores the run's routing
		// outcome from its raw metrics (#1871 review S5).
		r.Reports.Router["fitness"] = map[string]any{"score": fitness.Score, "components": floatMapAny(fitness.Components),
			"weights": p.fitnessWeights}
	}
	if cs.Trace() != nil && summarizeTrace {
		view.Trace = trace.Summarize(cs.Trace())
		r.Reports.Router["trace_summary"] = toGeneric(view.Trace)
	}
	if resultView != viewSummary && (p.fitnessWeights != "" || (cs.Trace() != nil && summarizeTrace)) {
		logrus.Warnf("--fitness-weights and --summarize-trace are reported in the Result's router section; " +
			"pass --view summary to also print them as text on stderr")
	}
	emitResult(r, view)
}

// conclude completes a Result the same way for every command: the frame, the selected-entry
// report (read last, so it covers every lookup), the engine's resolutions and refusals, and the
// rerun mark and runtime.
func (p postRun) conclude(r *result.Result, data *load.Data, rules windowRules, cs *cluster.ClusterSimulator) {
	// The experimental frame (DEV-7, result_frame.go), then the selected-entry report, read
	// last so it covers every lookup the run made (VAL-6).
	buildFrame(p.frame, r, rules, p.numRequestsCap, cs.Horizon())
	r.SelectedEntries = data.Report().Result()
	res, err := engineResolutions(pooled(kernelOpened, kernelPDOpened), r.Input.Deployment)
	if err != nil {
		logrus.Fatalf("the engine's resolutions: %v", err)
	}
	r.Resolutions = res
	for _, ir := range cs.EngineRefusals() {
		r.EngineRefusals = append(r.EngineRefusals, result.EngineRefusal{Member: ir.Member, Pool: ir.Pool,
			AtUs: ir.Refusal.AtUs, Cause: ir.Refusal.Cause, Held: ir.Refusal.Held, Dropped: ir.Refusal.Dropped})
	}
	r.Input.Resolved = withRecordedSources(append(r.Input.Resolved, resolutionInputs(res)...))
	sort.Slice(r.Input.Resolved, func(i, j int) bool { return r.Input.Resolved[i].Field < r.Input.Resolved[j].Field })
	markRerun(r)
	r.Runtime = resultRuntime(p.started)
}

// inputs are the facts of a Result that are not its metrics: what the command was given, as the
// shared resolution resolved it. blis run and blis estimate state them by this one function, so
// their inputs sections are equal (SIM-26).
func (p postRun) inputs(docs resultDocs, policy map[string]any, files []result.File, saturation map[string]any, data *load.Data) resultInputs {
	cs := p.cs
	artifacts, err := resultArtifacts(p.artifacts)
	if err != nil {
		logrus.Fatalf("%v", err)
	}
	// The frame document as the run resolved it, and every resolved input with its source
	// (SIM-19, SIM-20). The data is recorded by its hash.
	rec := buildFrameRecord(frameFacts{g: p.frame, horizonUs: cs.Horizon(), goodput: p.goodputTargets, data: resultData(data)})
	return resultInputs{
		FrameDocument:  rec.doc,
		Resolved:       withRecordedSources(rec.resolved),
		Scenario:       docs.Scenario,
		Deployment:     docs.Deployment,
		Packaging:      resultPackaging(kernelOpened),
		Policy:         policy,
		Options:        resultInputOptions,
		Files:          files,
		Generator:      result.Generator{Workload: p.run.Binding, Load: p.run.Load, Seed: p.frame.Seed},
		NumRequests:    p.run.NumRequests,
		Overrides:      runOverrides(p.extraOverrides...),
		GPUs:           runGPUs(cs, docs.Deployment),
		DecodeGPUs:     runDecodeGPUs(cs, docs.Deployment),
		GoodputTargets: p.goodputTargets,
		Saturation:     saturation,
		Artifacts:      artifacts,
		Engine:         result.Engine{Kind: scenarioEngine.Kind, Version: scenarioEngine.Version, Commit: scenarioEngine.Commit},
		Revisions:      resultRevisions(),
		Data:           resultData(data),
	}
}

// estimateNoInterval is Estimate.NoInterval of blis estimate: its figures are point estimates, and
// the interval of DEV-17 is not computed yet.
const estimateNoInterval = "the estimate evaluator states its figures as point estimates: it has no interval yet (DEV-17), so neither the coefficients' uncertainty, the workload's sampling error nor the reduced form's error against run is covered"

// rowsOf is the per-request rows of the Result: none from an evaluator that states no section for a request.
func rowsOf(p postRun, cs *cluster.ClusterSimulator, m *sim.Metrics) []result.RequestRow {
	if p.evaluator != nil {
		return nil
	}
	return requestRows(cs, m)
}

// resultPackaging is the packaging the Result's inputs record: the kernel's resolved
// packaging when any value came from the chip's catalog entry, nil when the scenario stated
// every value (input.scenario then records each as stated) or no kernel is open.
func resultPackaging(m *engineModel) *scenario.Packaging {
	var pk scenario.Packaging
	switch {
	case m != nil:
		pk = m.Packaging()
	case adoptedSGLang != nil:
		pk = adoptedSGLang.packaging
	default:
		return nil
	}
	if pk.GPUsPerNodeSource == scenario.SourceStated && pk.GPUsPerRack == 0 {
		return nil
	}
	return &pk
}

// staticBatchStatistics is a static batch's statistics as a batch benchmark measures them, from its requests' rows, under the names
// estimate's reduced form states them by: the last request's first token (ttft_last_s), the time to the last token (latency_s) and
// the time per token after that first token (tpot_batch_s). A batch is static when every completed request arrives at one instant;
// any other load states none.
func staticBatchStatistics(rows []result.RequestRow) map[string]float64 {
	var t0, t1 int64
	first := true
	var ttftLast, lat int64
	osl := 0
	for _, q := range rows {
		if q.Fate != result.FateCompleted || q.Phase == result.PhaseWarmup || q.TTFTUs == nil || q.E2EUs == nil {
			continue
		}
		if first || q.ArrivalUs < t0 {
			t0 = q.ArrivalUs
		}
		if first || q.ArrivalUs > t1 {
			t1 = q.ArrivalUs
		}
		first = false
		ttftLast, lat = max(ttftLast, q.ArrivalUs+*q.TTFTUs), max(lat, q.ArrivalUs+*q.E2EUs)
		osl = max(osl, q.OutputTokens)
	}
	if first || t0 != t1 {
		return nil
	}
	out := map[string]float64{"ttft_last_s": float64(ttftLast-t0) / 1e6, "latency_s": float64(lat-t0) / 1e6}
	if osl > 1 {
		out["tpot_batch_s"] = (out["latency_s"] - out["ttft_last_s"]) / float64(osl-1)
	}
	return out
}
