package cmd

import (
	"bytes"
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"
	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/scenario"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/workload"

	sim "github.com/inference-sim/inference-sim/sim"
	simworkload "github.com/inference-sim/inference-sim/sim/workload"
)

// `blis replay --agentic-scenario inferencex-agentx-mvp` (#1937): replay aiperf 0.12.0's
// AgentX scenario from the raw Weka v7 corpus instead of a TraceV2 file. The workload is
// described by blis-schemas' Replay descriptor (https://github.com/inference-sim/blis-schemas/issues/71), given whole with
// --workload-spec or assembled from the flags below; the flags override the file.

var (
	agxScenarioFlag     string
	agxWorkloadSpec     string
	agxCorpusPath       string
	agxCorpusSHA256     string
	agxConcurrency      int
	agxBenchmarkDur     time.Duration
	agxGracePeriod      string
	agxMaxContextLength string
	agxCorpusCache      string
	agxOutputRatio      float64
)

// registerAgentXReplayFlags registers the options of an agentic replay. blis estimate also has
// --workload-spec and --concurrency for its generated clients: shared leaves those two to that
// registration, and the start-up reads them as the agentic replay's when the source is one.
func registerAgentXReplayFlags(c *cobra.Command, shared bool) {
	c.Flags().StringVar(&agxScenarioFlag, "agentic-scenario", "", `Replay an agentic harness scenario from its raw corpus instead of a TraceV2 file. "inferencex-agentx-mvp" (aiperf 0.12.0 --scenario inferencex-agentx-mvp) or "aiperf-constant-load" (aiperf 0.12.0 without --scenario: --concurrency live root sessions, recycled as they end; its load block comes from --workload-spec). Excludes --trace-header/--trace-data/--session-mode`)
	if !shared {
		c.Flags().StringVar(&agxWorkloadSpec, "workload-spec", "", "With --agentic-scenario: a substrate/contracts replay workload YAML (a Replay, or a document whose workload.replay is one); the flags below override it")
	}
	c.Flags().StringVar(&agxCorpusPath, "corpus", "", "With --agentic-scenario: the Weka v7 corpus file (JSONL, one trace per line), read once and streamed")
	c.Flags().StringVar(&agxCorpusSHA256, "corpus-sha256", "", "With --agentic-scenario: the corpus file's sha256; the replay refuses a corpus that does not match (defaults to the descriptor's corpus.sha256)")
	if !shared {
		c.Flags().IntVar(&agxConcurrency, "concurrency", 0, "With --agentic-scenario: session-tree lanes (live trees, not requests); under aiperf-constant-load, session slots (live root sessions)")
	}
	c.Flags().DurationVar(&agxBenchmarkDur, "benchmark-duration", 0, "With --agentic-scenario: the profiling sending window (inferencex-agentx-mvp: at least 900s, default 1800s; aiperf-constant-load: required, no floor)")
	c.Flags().StringVar(&agxGracePeriod, "grace-period", "", `With --agentic-scenario: how long requests in flight at the end of the window may finish before they are cancelled without a record (a duration or "inf"; default 30s)`)
	c.Flags().StringVar(&agxCorpusCache, "corpus-cache", "", "With --agentic-scenario: a directory for parsed-corpus snapshots, keyed by the corpus sha256, the max-context filter, chain splitting and the snapshot schema (any build reuses a snapshot another wrote). A run that finds a valid snapshot skips the JSON parse; a missing, damaged or mismatched one is ignored (and logged) and rewritten. Output is identical with or without it")
	c.Flags().Float64Var(&agxOutputRatio, "output-length-ratio", 0, `With --agentic-scenario: the run's mean actual output length over its mean expected one (InferenceX records both for an agentic run), in (0, 1]. The client sends the corpus's recorded length as max_tokens and the server stops at its own end of sequence, so it generates fewer tokens; the replay generates each request's recorded length times this ratio (at least one token). Default: the recorded length`)
	c.Flags().StringVar(&agxMaxContextLength, "max-context-length", "", `With --agentic-scenario: drop every trace whose peak prompt + max(output, 1) exceeds this ("max_model_len" = the deployment's resolved max_model_len, or a token count; default no filter)`)
}

func agentXRequested() bool { return agxScenarioFlag != "" || agxWorkloadSpec != "" }

// agentXRun is a resolved agentic replay: the driver and its corpus.
type agentXRun struct {
	spec   *workload.Replay
	corpus *simworkload.AgentXCorpus
	driver *simworkload.AgentXReplay
	limit  int
	// cfg is the driver's configuration, from which estimate builds fresh drivers of the same replay.
	cfg simworkload.AgentXReplayConfig
}

// loadReplaySpec reads a replay workload document: a bare Replay or a document with a
// replay: or workload.replay: key. It may be a reference to a catalog replay workload
// (workload: <name>, with the run's choices), which resolveAgentXSpec resolves against the
// catalog in use.
func loadReplaySpec(path string) (*workload.Replay, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var doc map[string]any
	if err := yaml.Unmarshal(b, &doc); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	node := any(doc)
	if bare, ok := node.(map[string]any); ok {
		// A bare descriptor may carry the catalog's _comment keys, which are not part of it.
		node = withoutCommentKeys(bare)
	}
	if r, ok := doc["replay"]; ok {
		if err := onlyKey(path, "", doc, "replay"); err != nil {
			return nil, err
		}
		node = r
	} else if w, ok := doc["workload"].(map[string]any); ok {
		if r, ok := w["replay"]; ok {
			if err := onlyKey(path, "", doc, "workload"); err != nil {
				return nil, err
			}
			if err := onlyKey(path, "workload.", w, "replay"); err != nil {
				return nil, err
			}
			node = r
		}
	}
	raw, err := yaml.Marshal(node)
	if err != nil {
		return nil, err
	}
	// The replay descriptor selects the corpus, the phase windows, the warm-up and the
	// acceptance provenance, so a misspelled field must fail and not fall back to a default.
	var r workload.Replay
	dec := yaml.NewDecoder(bytes.NewReader(raw))
	dec.KnownFields(true)
	if err := dec.Decode(&r); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return &r, nil
}

// isCommentKey reports a top-level key the catalog's workload files carry for their reader
// (_comment, _comment_corpus, ...), which names no field.
func isCommentKey(k string) bool { return strings.HasPrefix(k, "_comment") }

// withoutCommentKeys returns m without its comment keys.
func withoutCommentKeys(m map[string]any) map[string]any {
	out := make(map[string]any, len(m))
	for k, v := range m {
		if !isCommentKey(k) {
			out[k] = v
		}
	}
	return out
}

// onlyKey refuses a wrapper mapping that holds a key besides the one that leads to the replay
// descriptor, naming the rejected key and where it is.
func onlyKey(path, prefix string, m map[string]any, want string) error {
	var extra []string
	for k := range m {
		if k != want && !isCommentKey(k) {
			extra = append(extra, prefix+k)
		}
	}
	if len(extra) == 0 {
		return nil
	}
	sort.Strings(extra)
	return fmt.Errorf("%s: unknown field %q beside %q: a replay document holds the descriptor and nothing else", path, extra[0], prefix+want)
}

// resolveAgentXSpec merges the flags over the descriptor and validates the result as
// aiperf's scenario validator would (blis-schemas Replay.Validate).
func resolveAgentXSpec(cmd *cobra.Command) (*workload.Replay, error) {
	r := &workload.Replay{}
	if agxWorkloadSpec != "" {
		var err error
		if r, err = loadReplaySpec(agxWorkloadSpec); err != nil {
			return nil, err
		}
	}
	if r.Workload != "" {
		// A reference to a catalog replay workload: the run's own choices (flags included)
		// go over the entry's definition (Replay.Resolve), which the flags may not restate.
		if err := applyReplayRunFlags(cmd, r); err != nil {
			return nil, err
		}
		entry, err := mustRunData().Workload(r.Workload)
		if err != nil {
			return nil, fmt.Errorf("replay workload %q: %w", r.Workload, err)
		}
		if entry.Replay == nil {
			return nil, fmt.Errorf("catalog workload %q is a traffic shape, not a replay workload", r.Workload)
		}
		if agxScenarioFlag != "" && agxScenarioFlag != string(entry.Replay.Scenario) {
			return nil, fmt.Errorf("--agentic-scenario %s disagrees with catalog replay workload %q, which is %s",
				agxScenarioFlag, r.Workload, entry.Replay.Scenario)
		}
		if r, err = r.Resolve(entry.Replay); err != nil {
			return nil, err
		}
	}
	if agxScenarioFlag != "" {
		r.Scenario = workload.ReplayScenario(agxScenarioFlag)
	}
	if r.HarnessVersion == "" {
		r.HarnessVersion = "0.12.0"
	}
	if r.Corpus.Loader == "" {
		// The corpus is given as a local file: describe it as the pinned 256k corpus the
		// scenario names, which the sha256 check holds it to.
		r.Corpus = workload.Corpus{
			Loader: "semianalysis_cc_traces_weka_062126_256k", Format: workload.CorpusWekaTraceV7, Encoding: workload.CorpusJSONL,
			Source: workload.CorpusSource{HuggingFace: "semianalysisai/cc-traces-weka-062126-256k", Revision: "local", File: agxCorpusPath},
		}
	}
	if agxCorpusSHA256 != "" {
		r.Corpus.SHA256 = strings.ToLower(agxCorpusSHA256)
	}
	if cmd.Flags().Changed("concurrency") {
		r.Concurrency = agxConcurrency
	}
	if cmd.Flags().Changed("seed") || r.RandomSeed == nil {
		s := seed
		r.RandomSeed = &s
	}
	if cmd.Flags().Changed("benchmark-duration") {
		r.BenchmarkDurationS = agxBenchmarkDur.Seconds()
	}
	if agxGracePeriod != "" {
		g := math.Inf(1)
		if agxGracePeriod != "inf" && agxGracePeriod != ".inf" {
			d, err := time.ParseDuration(agxGracePeriod)
			if err != nil {
				return nil, fmt.Errorf("--grace-period: %w", err)
			}
			g = d.Seconds()
		}
		r.GracePeriodS = &g
	}
	if agxMaxContextLength != "" {
		var n yaml.Node
		if err := yaml.Unmarshal([]byte(agxMaxContextLength), &n); err != nil || len(n.Content) == 0 {
			return nil, fmt.Errorf("--max-context-length %q", agxMaxContextLength)
		}
		if err := r.MaxContextLength.UnmarshalYAML(n.Content[0]); err != nil {
			return nil, fmt.Errorf("--max-context-length: %w", err)
		}
	}
	if p := r.Validate(); !p.OK() {
		return nil, fmt.Errorf("agentic replay:\n%s", p.Error())
	}
	// Synthesized primers are always implemented; the request-bounded cache-pressure extras
	// (requests_per_lane) are too. The time-bounded cache-pressure warmup (duration_s) is not
	// yet modelled.
	if w := r.Warmup; w != nil && w.Mode == workload.WarmupCachePressure && w.DurationS > 0 {
		return nil, fmt.Errorf("a time-bounded cache_pressure warmup (duration_s) is not implemented; " +
			"use requests_per_lane, or the synthesized warmup")
	} else if r.WarmupMode() != workload.WarmupSynthesized && (w == nil || w.RequestsPerLane == 0) {
		return nil, fmt.Errorf("warmup mode %q is not implemented", r.WarmupMode())
	}
	return r, nil
}

// applyReplayRunFlags puts the flags that state a run's own choices (a reference may state
// exactly these) onto r.
func applyReplayRunFlags(cmd *cobra.Command, r *workload.Replay) error {
	if cmd.Flags().Changed("concurrency") {
		r.Concurrency = agxConcurrency
	}
	if cmd.Flags().Changed("seed") {
		s := seed
		r.RandomSeed = &s
	}
	if cmd.Flags().Changed("benchmark-duration") {
		r.BenchmarkDurationS = agxBenchmarkDur.Seconds()
	}
	if agxGracePeriod != "" {
		g := math.Inf(1)
		if agxGracePeriod != "inf" && agxGracePeriod != ".inf" {
			d, err := time.ParseDuration(agxGracePeriod)
			if err != nil {
				return fmt.Errorf("--grace-period: %w", err)
			}
			g = d.Seconds()
		}
		r.GracePeriodS = &g
	}
	return nil
}

// buildAgentXRun resolves the descriptor against the deployment, loads the corpus once,
// and builds the driver. It returns the initial requests.
func buildAgentXRun(cmd *cobra.Command) (*agentXRun, []*sim.Request) {
	for _, f := range []string{"trace-header", "trace-data", "session-mode", "concurrent-sessions", "total-sessions", "shuffle-corpus", "think-time-ms", "think-time-dist", "trace-output"} {
		if cmd.Flags().Changed(f) {
			logrus.Fatalf("--%s does not apply to --agentic-scenario (the corpus and the scenario fix the workload)", f)
		}
	}
	if agxCorpusPath == "" {
		logrus.Fatalf("--agentic-scenario requires --corpus <traces.jsonl>")
	}
	spec, err := resolveAgentXSpec(cmd)
	if err != nil {
		logrus.Fatalf("%v", err)
	}
	// The replay is the simulated workload, so its acceptance terms are the workload layer
	// (#1939); resolveSpeculativeConfig runs after this.
	terms := spec.AcceptanceTerms()
	workloadAcceptance = &terms
	limit, _, err := spec.MaxContextLength.Resolve(int(maxModelLen))
	if err != nil {
		logrus.Fatalf("%v", err)
	}
	t0 := time.Now()
	var corpus *simworkload.AgentXCorpus
	if agxCorpusCache == "" {
		corpus, err = simworkload.LoadAgentXCorpus(agxCorpusPath, spec.Corpus.SHA256, limit, spec.SplitsFlattenedAgents())
	} else {
		var res simworkload.AgentXCacheResult
		corpus, res, err = simworkload.LoadAgentXCorpusCached(agxCorpusPath, spec.Corpus.SHA256, limit, spec.SplitsFlattenedAgents(), agxCorpusCache)
		switch {
		case res.Hit:
			logrus.Infof("agentic replay: corpus snapshot %s", res.Path)
		case res.Ignored != "":
			logrus.Warnf("agentic replay: ignoring corpus snapshot %s (%s); parsed the corpus afresh", res.Path, res.Ignored)
		}
		if res.WriteErr != nil {
			logrus.Warnf("agentic replay: could not write corpus snapshot %s: %v", res.Path, res.WriteErr)
		}
	}
	if err != nil {
		logrus.Fatalf("agentic replay corpus: %v", err)
	}
	logrus.Infof("agentic replay: %d of %d traces kept (max_context_length %d, %d filtered), corpus sha256 %s, loaded in %.1fs",
		len(corpus.Traces), corpus.Rows, limit, corpus.FilteredByMaxCtx, corpus.SHA256, time.Since(t0).Seconds())
	lo, hi := spec.StartWindow()
	grace := spec.Grace()
	graceUs := int64(math.MaxInt64)
	if !math.IsInf(grace, 1) {
		graceUs = int64(math.Round(grace * 1e6))
	}
	cfg := simworkload.AgentXReplayConfig{
		Concurrency:           spec.Concurrency,
		Seed:                  spec.Seed(),
		DurationUs:            int64(math.Round(spec.Duration() * 1e6)),
		GraceUs:               graceUs,
		IdleCapUs:             int64(math.Round(spec.IdleCap() * 1e6)),
		TraceIdleCapUs:        agxTraceIdleCapUs(spec),
		WarmupRequestsPerLane: agxWarmupRequestsPerLane(spec),
		MinRatio:              lo,
		MaxRatio:              hi,
		RequestTimeoutUs:      agxRequestTimeoutUs(cmd),
		MaxModelLen:           maxModelLen,
		HorizonCapUs:          horizonCap(cmd),
		OutputLengthRatio:     agxOutputRatio,
	}
	if cmd.Flags().Changed("output-length-ratio") && (agxOutputRatio <= 0 || agxOutputRatio > 1) {
		logrus.Fatalf("--output-length-ratio %v: the ratio of actual to expected output length is in (0, 1]", agxOutputRatio)
	}
	if spec.Scenario == workload.ScenarioAIPerfConstantLoad {
		cfg.Constant = agxConstantLoad(spec)
		cfg.IdleCapUs = 0 // the global idle cap is the agentic strategy's
	}
	drv, err := simworkload.NewAgentXReplay(corpus, cfg)
	if err != nil {
		logrus.Fatalf("agentic replay: %v", err)
	}
	if drv.Lanes() < spec.Concurrency {
		logrus.Warnf("agentic replay: built %d lanes for concurrency %d (too few spawnable traces)", drv.Lanes(), spec.Concurrency)
	}
	return &agentXRun{spec: spec, corpus: corpus, driver: drv, limit: limit, cfg: cfg}, drv.Start()
}

// agxRequestTimeoutUs is the agentic driver's per-request client timeout in µs (#2064).
// Unset --timeout keeps aiperf's 6 h default (AgentXRequestTimeoutUs); an explicit
// --timeout overrides it — positive T → T seconds in µs, negative → 0 (disabled). 0 is
// rejected upstream in replayCmd before this is reached, so it is not special-cased here.
func agxRequestTimeoutUs(cmd *cobra.Command) int64 {
	if !cmd.Flags().Changed("timeout") {
		return simworkload.AgentXRequestTimeoutUs
	}
	if requestTimeoutSecs < 0 {
		logrus.Infof("--timeout %d: agentic replay client deadline disabled (overriding aiperf's 6h default)", requestTimeoutSecs)
		return 0 // disabled
	}
	logrus.Infof("--timeout %ds: agentic replay uses a %ds client deadline (overriding aiperf's 6h default)", requestTimeoutSecs, requestTimeoutSecs)
	return int64(requestTimeoutSecs) * 1_000_000
}

// agxTraceIdleCapUs is the per-trace idle cap in microseconds, 0 when the spec leaves it
// unset (the scenario default: no per-tree watchdog).
func agxTraceIdleCapUs(spec *workload.Replay) int64 {
	if v, ok := spec.TraceIdleCap(); ok {
		return int64(math.Round(v * 1e6))
	}
	return 0
}

// agxConstantLoad is the constant-load mode's settings from a validated aiperf-constant-load
// replay: the recycling rule, the measured session count and the warmup length.
func agxConstantLoad(spec *workload.Replay) *simworkload.AgentXConstantLoad {
	l := spec.Load
	return &simworkload.AgentXConstantLoad{
		Recycling:        string(spec.SessionRecycling()),
		MeasuredSessions: l.MeasuredSessions,
		WarmupUs:         int64(math.Round(l.WarmupDurationS * 1e6)),
	}
}

// agxWarmupRequestsPerLane is the request-bounded cache-pressure warmup count, 0 unless a
// cache_pressure warmup states requests_per_lane.
func agxWarmupRequestsPerLane(spec *workload.Replay) int {
	if w := spec.Warmup; w != nil && w.Mode == workload.WarmupCachePressure {
		return w.RequestsPerLane
	}
	return 0
}

// setMeasuredWindow sets the agentic replay's measured window on the aggregate (#1938: the
// profiling phase's start and completion), before the Result is computed from it. It does
// nothing for any other replay.
func (a *agentXRun) setMeasuredWindow(m *sim.Metrics) {
	if a == nil {
		return
	}
	ps, pe := a.driver.Window()
	m.MeasuredWindow = &sim.MeasuredWindow{StartUs: ps, EndUs: pe}
}

// horizonCap is a user --horizon the replay must not run past, or 0.
func horizonCap(cmd *cobra.Command) int64 {
	if cmd.Flags().Changed("horizon") {
		return simulationHorizon
	}
	return 0
}

// summary is the results file's agentic block.
// resultSummary is the agentic block the Result document carries, nil for any other replay.
func (a *agentXRun) resultSummary() any {
	if a == nil {
		return nil
	}
	return a.summary()
}

func (a *agentXRun) summary() simworkload.AgentXSummary {
	return a.driver.Summary(a.corpus, a.limit, a.spec.Corpus.SHA256 != "")
}

// fmtUs renders microseconds as seconds for logs.
func fmtUs(us int64) string { return strconv.FormatFloat(float64(us)/1e6, 'f', 3, 64) + "s" }

// generatorWorkload is the workload binding a Result's frame states for its run (result.Generator.Workload): the scenario's, or the one that replaced it. It is read here, with the other reads
// of a catalog workload binding, so that the Workload field name stays out of the rest of cmd/ (TestCatalogPresets_DuplicateSourceIsGone).
func generatorWorkload(g result.Generator) *workload.Binding { return g.Workload }

// scenarioWorkloadBinding is the workload a scenario binds itself to, which an acceptance lookup reads
// for the thinking mode and category the workload states. It is here with the other reader of the
// scenario's workload field.
func scenarioWorkloadBinding(sc *scenario.Scenario) *workload.Binding { return sc.Workload }
