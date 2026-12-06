package cmd

// The frame document (design §8.6, SIM-19, SIM-20): the document that states how a run is
// measured. `--frame <file>` names it. Its fields are the home of the options that state the
// same things (--seed, --horizon, --slo-*, --replications and its rule, the observations,
// --detectors, the catalog and registry), and a field stated in the document and by its
// option is refused, naming both: a field has one home. Until the options are refused
// (SIM-19), a run may state each field in the document or by its option, and the Result
// records the frame document whole (input.frame_document) with every resolved input and its
// source (input.resolved, SIM-20).
//
// The document is applied by setting the options it states, so the rest of the command reads
// one resolved value per field.

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"
	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/frame"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"

	"github.com/inference-sim/inference-sim/sim/workload"
)

// framePath is --frame: the frame document a run reads.
var framePath string

// frameDoc is the frame document the run read, nil without --frame.
var frameDoc *frame.Document

// frameSet maps each option the frame document set to the document field that stated it.
var frameSet map[string]string

// frameFlagHomes are the options whose field belongs to the frame document, each with the
// field that is its home. The Result records them in input.frame_document and input.resolved,
// not in input.options.
var frameFlagHomes = map[string]string{
	"seed":                     "seed",
	"horizon":                  "stop",
	"slo-ttft":                 "metrics.goodput.ttft_s",
	"slo-itl":                  "metrics.goodput.itl_s",
	"slo-e2e":                  "metrics.goodput.e2e_s",
	"replications":             "replications.count",
	"max-replications":         "replications.max",
	"interval-width":           "replications.interval_width",
	"trace-level":              "observations.trace_level",
	"counterfactual-k":         "observations.counterfactual_k",
	"summarize-trace":          "observations.summarize_trace",
	"server-series-interval-s": "observations.server_series_interval_s",
	"detectors":                "observations.detectors",
	"catalog":                  "data.catalog",
	"registry":                 "data.registry",
	"catalog-overlay":          "data.catalog_overlays",
	"registry-overlay":         "data.registry_overlays",
}

// registerFrameFlag adds --frame to cmd.
func registerFrameFlag(cmd *cobra.Command) {
	cmd.Flags().StringVar(&framePath, "frame", "",
		"The frame document (design §8.6): how the run is measured. It states the seed, the stop rule (always stated), the warm-up, "+
			"the goodput targets, the replications, what the run records and the data it reads. A field it states cannot also be "+
			"stated by its option (--seed, --horizon, --slo-*, --replications, --max-replications, --interval-width, --trace-level, "+
			"--counterfactual-k, --summarize-trace, --server-series-interval-s, --detectors, --catalog, --registry and the overlays); "+
			"`blis schema frame` prints its schema")
}

// frameStatement is one option the frame document sets, with the field that states it.
type frameStatement struct {
	flag, field string
	// values are the option's values, in order; none for a field that states a rule the
	// option states by its absence (the stop rule "workload_end").
	values []string
}

// frameStatements are the options the document states, in field order.
func frameStatements(d *frame.Document) []frameStatement {
	var out []frameStatement
	add := func(flag, field string, values ...string) {
		out = append(out, frameStatement{flag: flag, field: field, values: values})
	}
	if d.Seed != nil {
		add("seed", "seed", strconv.FormatInt(*d.Seed, 10))
	}
	if d.Stop != nil {
		if d.Stop.Rule == frame.StopHorizon && d.Stop.HorizonS != nil {
			add("horizon", "stop.horizon_s", strconv.FormatInt(int64(math.Round(*d.Stop.HorizonS*1e6)), 10))
		} else {
			add("horizon", "stop.rule")
		}
	}
	if d.Metrics != nil && d.Metrics.Goodput != nil {
		g := d.Metrics.Goodput
		for _, dim := range []struct {
			flag, field string
			targets     map[string]float64
		}{{"slo-ttft", "metrics.goodput.ttft_s", g.TTFTS}, {"slo-itl", "metrics.goodput.itl_s", g.ITLS}, {"slo-e2e", "metrics.goodput.e2e_s", g.E2ES}} {
			if len(dim.targets) > 0 {
				add(dim.flag, dim.field, goodputFlagValue(dim.targets))
			}
		}
	}
	if r := d.Replications; r != nil {
		if r.Count != nil {
			add("replications", "replications.count", strconv.Itoa(*r.Count))
		}
		if r.Max != nil {
			add("max-replications", "replications.max", strconv.Itoa(*r.Max))
		}
		if r.IntervalWidth != nil {
			add("interval-width", "replications.interval_width", strconv.FormatFloat(*r.IntervalWidth, 'g', -1, 64))
		}
	}
	if o := d.Observations; o != nil {
		if o.TraceLevel != nil {
			add("trace-level", "observations.trace_level", string(*o.TraceLevel))
		}
		if o.CounterfactualK != nil {
			add("counterfactual-k", "observations.counterfactual_k", strconv.Itoa(*o.CounterfactualK))
		}
		if o.SummarizeTrace != nil {
			add("summarize-trace", "observations.summarize_trace", strconv.FormatBool(*o.SummarizeTrace))
		}
		if o.ServerSeriesIntervalS != nil {
			add("server-series-interval-s", "observations.server_series_interval_s", strconv.FormatFloat(*o.ServerSeriesIntervalS, 'g', -1, 64))
		}
		if o.Detectors != nil {
			add("detectors", "observations.detectors", *o.Detectors)
		}
	}
	if dt := d.Data; dt != nil {
		if dt.Catalog != "" {
			add("catalog", "data.catalog", dt.Catalog)
		}
		if dt.Registry != "" {
			add("registry", "data.registry", dt.Registry)
		}
		if len(dt.CatalogOverlays) > 0 {
			add("catalog-overlay", "data.catalog_overlays", dt.CatalogOverlays...)
		}
		if len(dt.RegistryOverlays) > 0 {
			add("registry-overlay", "data.registry_overlays", dt.RegistryOverlays...)
		}
	}
	return out
}

// goodputFlagValue is a goodput option's value for the document's targets, in seconds: the
// classes in name order, each as an exact nanosecond count.
func goodputFlagValue(targets map[string]float64) string {
	classes := make([]string, 0, len(targets))
	for c := range targets {
		classes = append(classes, c)
	}
	sort.Strings(classes)
	pairs := make([]string, len(classes))
	for i, c := range classes {
		pairs[i] = fmt.Sprintf("%s=%dns", c, int64(math.Round(targets[c]*1e9)))
	}
	return strings.Join(pairs, ",")
}

// applyFrameDocument reads --frame, refuses a document that is malformed or that states a field
// its option also states, and sets the options the document states. It runs first, before any
// code reads an option. Without --frame it does nothing.
func applyFrameDocument(command string, cmd *cobra.Command) {
	frameDoc, frameSet, workloadResolved = nil, map[string]string{}, nil
	flagGiven = func(name string) bool { f := cmd.Flags().Lookup(name); return f != nil && f.Changed }
	if framePath == "" {
		return
	}
	if fromResultPath != "" {
		logrus.Fatalf("--frame cannot be combined with --from-result: the Result records its own frame document, and a run is reproduced by taking its documents out of its Result whole (SIM-19)")
	}
	doc, err := contracts.LoadFrame(framePath)
	if err != nil {
		logrus.Fatalf("--frame: %v", err)
	}
	if p := doc.Validate(); !p.OK() {
		logrus.Fatalf("--frame %s: the frame document is refused:\n%v", framePath, p)
	}
	if command == "estimate" && doc.Replications != nil {
		logrus.Fatalf("--frame %s: replications: `blis estimate` is deterministic and draws no random numbers, so it has no replications; remove replications from the frame document", framePath)
	}
	if command == "replay" {
		if doc.Warmup != nil {
			logrus.Fatalf("--frame %s: warmup: a trace replay has no warm-up rule; remove warmup from the frame document", framePath)
		}
		if doc.Replications != nil {
			logrus.Fatalf("--frame %s: replications: `blis replay` runs one replication; remove replications from the frame document", framePath)
		}
	}
	// Every conflict is reported, so one run of the command shows them all.
	var conflicts []string
	stmts := frameStatements(doc)
	for _, s := range stmts {
		if cmd.Flags().Lookup(s.flag) != nil && cmd.Flags().Changed(s.flag) {
			conflicts = append(conflicts, fmt.Sprintf("--%s and the frame document's %s both state it: a field has one home (SIM-19); "+
				"remove --%s, or remove %s from %s", s.flag, s.field, s.flag, s.field, framePath))
		}
	}
	if len(conflicts) > 0 {
		logrus.Fatalf("--frame %s:\n  %s", framePath, strings.Join(conflicts, "\n  "))
	}
	for _, s := range stmts {
		if len(s.values) == 0 {
			continue // the rule states the option's absence: "workload_end" is no --horizon
		}
		for _, v := range s.values {
			if err := cmd.Flags().Set(s.flag, v); err != nil {
				logrus.Fatalf("--frame %s: %s: %v", framePath, s.field, err)
			}
		}
		frameSet[s.flag] = s.field
	}
	frameDoc = doc
	if doc.Stop.Rule == frame.StopWorkloadEnd {
		frameSet["horizon"] = "stop.rule"
	}
}

// frameWarmupApply refuses a frame document's warm-up when the workload also states one
// (design §8.6: warm-up has one home), and otherwise writes the document's warm-up into the
// specification, which is where the run's measured window reads it.
func frameWarmupApply(spec *workload.WorkloadSpec, lookup protocolLookup) error {
	if frameDoc == nil || frameDoc.Warmup == nil {
		return nil
	}
	w := frameDoc.Warmup
	if !spec.ClosedLoop() {
		return fmt.Errorf("--frame %s: warmup: a warm-up leaves the start of a closed-loop run out of its measured window, and this run has no client with a concurrency "+
			"(--concurrency N, or a client's concurrency in the workload spec); remove warmup from the frame document", framePath)
	}
	if spec.WarmupUs > 0 || spec.WarmupRequests > 0 {
		return fmt.Errorf("--frame %s: warmup: the workload spec states a warm-up (warmup_us or warmup_requests) and the frame document states one: "+
			"warm-up has one home; a client that warms up before it measures states it in the workload (design §8.6). Remove one", framePath)
	}
	if spec.Protocol != "" {
		entry, err := lookup(spec.Protocol)
		if err != nil {
			return fmt.Errorf("workload spec protocol %q: %w", spec.Protocol, err)
		}
		if d := entry.Defaults; d.WarmupUs > 0 || d.WarmupRequests > 0 {
			return fmt.Errorf("--frame %s: warmup: protocol %s fixes its client's warm-up, so the frame document states none (design §8.6); remove warmup from the frame document",
				framePath, spec.Protocol)
		}
	}
	switch {
	case w.Requests != nil:
		spec.WarmupRequests = *w.Requests
	case w.DurationS != nil:
		spec.WarmupUs = int64(math.Round(*w.DurationS * 1e6))
	}
	return nil
}

// frameSourceOf is where a frame option's value came from: the frame document that set it, the
// command line, or the default given. A reproduction (--from-result) states the sources the
// original recorded (frameRecordedSource).
func frameSourceOf(flag string, def result.InputSource) result.InputSource {
	if f, ok := frameSet[flag]; ok {
		return result.InputSource{Kind: result.SourceDocument, Document: "frame", Field: f}
	}
	if flagGiven(flag) {
		return result.InputSource{Kind: result.SourceCommandLine, Flag: flag}
	}
	return def
}

// schemaDefault is the source of a field its document leaves out and its schema defaults.
func schemaDefault(field string) result.InputSource {
	return result.InputSource{Kind: result.SourceSchemaDefault, Document: "frame", Field: field}
}

// flagGiven reports whether the running command's option was given on the command line (or set
// by a reproduction: withRecordedSources restores the original's source).
var flagGiven = func(string) bool { return false }

// frameRecord is the frame document as the run resolved it, and the resolved input of each of
// its fields with its source (SIM-20). It is built from the options as they stand when the
// result is built, the request source's own facts (the seed, the horizon, the warm-up and where
// each came from) and the merged goodput targets.
type frameRecord struct {
	doc      *frame.Document
	resolved []result.ResolvedInput
}

// frameFacts are what the request source tells the frame record.
type frameFacts struct {
	g frameGenerator
	// horizonUs is the horizon the run stopped at, math.MaxInt64 or 0 for none.
	horizonUs int64
	// goodput are the merged targets; the ones the options did not state come from the
	// workload (a run) or the trace header (a replay).
	goodput map[string]workload.SLODimTargets
	data    result.Data
}

// buildFrameRecord resolves the frame document of a finished run.
func buildFrameRecord(f frameFacts) frameRecord {
	var rec frameRecord
	add := func(field, value string, src result.InputSource) {
		rec.resolved = append(rec.resolved, result.ResolvedInput{Field: field, Value: value, Source: src})
	}
	d := &frame.Document{Kind: frame.Kind, SchemaVersion: frame.SchemaVersion}
	rec.doc = d
	replay := f.g.Kind == generatorTrace || f.g.Kind == generatorAgenticReplay
	goodputDoc := "workload"
	if replay {
		goodputDoc = "trace"
	}

	// The seed.
	seedSrc := f.g.SeedFrom
	if seedSrc.Kind == "" {
		seedSrc = frameSourceOf("seed", schemaDefault("seed"))
	}
	s := f.g.Seed
	d.Seed = &s
	add("frame.seed", strconv.FormatInt(s, 10), seedSrc)

	// The stop rule: always stated in the document. A run with no document and no option that
	// bounds it stops when the workload ends; no schema default says so.
	bounded := f.horizonUs > 0 && f.horizonUs < math.MaxInt64
	horizonSrc := f.g.HorizonFrom
	if horizonSrc.Kind == "" {
		horizonSrc = frameSourceOf("horizon", result.InputSource{Kind: result.SourceFlagDefault, Flag: "horizon"})
	}
	d.Stop = &frame.Stop{Rule: frame.StopWorkloadEnd}
	if bounded {
		h := *horizonSeconds(f.horizonUs)
		d.Stop = &frame.Stop{Rule: frame.StopHorizon, HorizonS: &h}
		add("frame.stop.rule", string(frame.StopHorizon), horizonSrc)
		add("frame.stop.horizon_s", strconv.FormatFloat(h, 'g', -1, 64), horizonSrc)
	} else {
		add("frame.stop.rule", string(frame.StopWorkloadEnd), horizonSrc)
	}

	// The warm-up.
	switch {
	case f.g.WarmupRequests > 0:
		n := f.g.WarmupRequests
		d.Warmup = &frame.Warmup{Requests: &n}
		add("frame.warmup.requests", strconv.Itoa(n), f.g.WarmupFrom)
	case f.g.WarmupDurationUs > 0:
		v := float64(f.g.WarmupDurationUs) / 1e6
		d.Warmup = &frame.Warmup{DurationS: &v}
		add("frame.warmup.duration_s", strconv.FormatFloat(v, 'g', -1, 64), f.g.WarmupFrom)
	default:
		add("frame.warmup", "none", schemaDefault("warmup"))
	}

	// The goodput targets, by dimension and class.
	if len(f.goodput) > 0 {
		g := &frame.Goodput{}
		d.Metrics = &frame.Metrics{Goodput: g}
		classes := make([]string, 0, len(f.goodput))
		for c := range f.goodput {
			classes = append(classes, c)
		}
		sort.Strings(classes)
		for _, dim := range []struct {
			flag, name string
			ms         func(workload.SLODimTargets) float64
			into       *map[string]float64
			given      map[string]time.Duration
		}{
			{"slo-ttft", "ttft_s", func(t workload.SLODimTargets) float64 { return t.TTFTMs }, &g.TTFTS, flagTargets(goodputSLOTTFT)},
			{"slo-itl", "itl_s", func(t workload.SLODimTargets) float64 { return t.ITLMs }, &g.ITLS, flagTargets(goodputSLOITL)},
			{"slo-e2e", "e2e_s", func(t workload.SLODimTargets) float64 { return t.E2EMs }, &g.E2ES, flagTargets(goodputSLOE2E)},
		} {
			for _, c := range classes {
				ms := dim.ms(f.goodput[c])
				if ms <= 0 {
					continue
				}
				if *dim.into == nil {
					*dim.into = map[string]float64{}
				}
				v := ms / 1e3
				(*dim.into)[c] = v
				field := "frame.metrics.goodput." + dim.name + "." + c
				src := result.InputSource{Kind: result.SourceDocument, Document: goodputDoc, Field: "goodput_slo_targets"}
				if _, ok := dim.given[c]; ok {
					src = frameSourceOf(dim.flag, src)
				}
				add(field, strconv.FormatFloat(v, 'g', -1, 64), src)
			}
		}
	}

	// The replications (a run's; a replay runs one).
	if !replay {
		d.Replications, rec.resolved = replicationsRecord(rec.resolved)
	}

	// The observations.
	tl := frame.TraceLevel(traceLevel)
	k, st, sv, det := counterfactualK, summarizeTrace, serverSeriesIntervalS, detectorName
	d.Observations = &frame.Observations{TraceLevel: &tl, CounterfactualK: &k, SummarizeTrace: &st, ServerSeriesIntervalS: &sv, Detectors: &det}
	add("frame.observations.counterfactual_k", strconv.Itoa(k), frameSourceOf("counterfactual-k", schemaDefault("observations.counterfactual_k")))
	add("frame.observations.detectors", det, frameSourceOf("detectors", schemaDefault("observations.detectors")))
	add("frame.observations.server_series_interval_s", strconv.FormatFloat(sv, 'g', -1, 64),
		frameSourceOf("server-series-interval-s", schemaDefault("observations.server_series_interval_s")))
	add("frame.observations.summarize_trace", strconv.FormatBool(st), frameSourceOf("summarize-trace", schemaDefault("observations.summarize_trace")))
	add("frame.observations.trace_level", traceLevel, frameSourceOf("trace-level", schemaDefault("observations.trace_level")))

	// The data: whether the catalog and the registry are the embedded copies or a directory, and
	// the source of the directory's name. The directory is a fact of the host and the content
	// hash is the data record's (data), so neither is repeated here (INV-6: the Result is the same
	// whichever form names the directory).
	dataSource := func(source result.Source, field string) result.InputSource {
		if source == result.SourceEmbedded {
			return schemaDefault(field)
		}
		return result.InputSource{Kind: result.SourceDocument, Document: "frame", Field: field}
	}
	add("frame.data.catalog", string(f.data.Catalog.Source), dataSource(f.data.Catalog.Source, "data.catalog"))
	add("frame.data.registry", string(f.data.Registry.Source), dataSource(f.data.Registry.Source, "data.registry"))
	for i := range f.data.Catalog.Overlays {
		add(fmt.Sprintf("frame.data.catalog_overlays.%02d", i), "named", dataSource(result.SourcePath, "data.catalog_overlays"))
	}
	for i := range f.data.Registry.Overlays {
		add(fmt.Sprintf("frame.data.registry_overlays.%02d", i), "named", dataSource(result.SourcePath, "data.registry_overlays"))
	}

	rec.resolved = append(rec.resolved, workloadResolved...)
	sort.Slice(rec.resolved, func(i, j int) bool { return rec.resolved[i].Field < rec.resolved[j].Field })
	return rec
}

// flagTargets are the classes a goodput option states, nil when it states none.
func flagTargets(v string) map[string]time.Duration {
	m, err := parseSLODurationFlag(v)
	if err != nil {
		return nil
	}
	return m
}

// frameRecordedSources: the sources the original Result recorded for a reproduction, by field.
// A reproduction takes its documents out of the Result, so its inputs state where the original
// got them (SIM-19: identical outside the runtime section).
var frameRecordedSources map[string]result.InputSource

// withRecordedSources gives each resolved input of a reproduction the source the original
// recorded for the same field and value.
func withRecordedSources(rs []result.ResolvedInput) []result.ResolvedInput {
	if len(frameRecordedSources) == 0 {
		return rs
	}
	for i, r := range rs {
		if src, ok := frameRecordedSources[r.Field+"="+r.Value]; ok {
			rs[i].Source = src
		}
	}
	return rs
}

// frameRunOnly are the frame options `blis replay` does not have: it runs one replication.
var frameRunOnly = map[string]bool{"replications": true, "max-replications": true, "interval-width": true}

// The frame options are recorded in the frame document and the resolved inputs, not as options
// or overrides (SIM-19): no other record of them is made.
func init() {
	const home = "input.frame_document and input.resolved"
	resultFlagsExempt["run"]["frame"] = "the frame document is recorded whole in input.frame_document"
	resultFlagsExempt["estimate"]["frame"] = "the frame document is recorded whole in input.frame_document"
	resultFlagsExempt["replay"]["frame"] = "the frame document is recorded whole in input.frame_document"
	optionsExcluded["frame"] = "the frame document is recorded whole in input.frame_document"
	for name := range frameFlagHomes {
		resultFlagsExempt["run"][name] = home
		resultFlagsExempt["estimate"][name] = home
		if !frameRunOnly[name] {
			resultFlagsExempt["replay"][name] = home
		}
		optionsExcluded[name] = home
	}
}

// childFrameDir holds the frame documents of the replications' children; the driver removes it.
var childFrameDir string

// childFrameFile writes the frame document a replication's child reads: the run's, with the
// replication's seed and without the replications the driver itself runs. It returns its path.
func childFrameFile(seedValue int64) string {
	if childFrameDir == "" {
		dir, err := os.MkdirTemp("", "blis-replication-frame-")
		if err != nil {
			logrus.Fatalf("replications: %v", err)
		}
		childFrameDir = dir
	}
	d := *frameDoc
	d.Seed, d.Replications = &seedValue, nil
	data, err := yaml.Marshal(&d)
	if err != nil {
		logrus.Fatalf("replications: %v", err)
	}
	path := filepath.Join(childFrameDir, fmt.Sprintf("frame-%d.yaml", seedValue))
	if err := os.WriteFile(path, data, 0o644); err != nil {
		logrus.Fatalf("replications: %v", err)
	}
	return path
}

// replicationsRecord appends the resolved replications to rs and returns them as the document
// states them.
func replicationsRecord(rs []result.ResolvedInput) (*frame.Replications, []result.ResolvedInput) {
	add := func(field, value string, src result.InputSource) {
		rs = append(rs, result.ResolvedInput{Field: field, Value: value, Source: src})
	}
	n := replications
	r := &frame.Replications{Count: &n}
	add("frame.replications.count", strconv.Itoa(n), frameSourceOf("replications", schemaDefault("replications.count")))
	if n > 1 {
		m, w := maxReplications, intervalWidth
		r.Max, r.IntervalWidth = &m, &w
		add("frame.replications.max", strconv.Itoa(m), frameSourceOf("max-replications", schemaDefault("replications.max")))
		add("frame.replications.interval_width", strconv.FormatFloat(w, 'g', -1, 64),
			frameSourceOf("interval-width", schemaDefault("replications.interval_width")))
	}
	return r, rs
}

// parentFrameRecord is the frame record of an interval's one Result: the first replication's,
// with the run's seed and the replications the driver ran (each replication's own seed is in
// estimate.interval.seeds).
func parentFrameRecord(first *result.Result) (*frame.Document, []result.ResolvedInput) {
	if first.Input.FrameDocument == nil {
		return nil, nil
	}
	d := *first.Input.FrameDocument
	base := seed
	d.Seed = &base
	var rs []result.ResolvedInput
	for _, r := range first.Input.Resolved {
		if r.Field == "frame.seed" || strings.HasPrefix(r.Field, "frame.replications.") {
			continue
		}
		rs = append(rs, r)
	}
	rs = append(rs, result.ResolvedInput{Field: "frame.seed", Value: strconv.FormatInt(base, 10),
		Source: frameSourceOf("seed", schemaDefault("seed"))})
	d.Replications, rs = replicationsRecord(rs)
	sort.Slice(rs, func(i, j int) bool { return rs[i].Field < rs[j].Field })
	return &d, rs
}

// applyRecordedFrame is --from-result's part for the frame: a reproduction takes the frame
// document out of the Result whole (SIM-19). The recorded document states every field the run
// resolved, wherever it came from; only the fields whose recorded source is the frame document
// or the command line are set here, since the others (the workload's, a preset's, a default) are
// resolved again from the workload the reproduction reads. Each resolved input of the
// reproduction then names the source the original recorded.
func applyRecordedFrame(doc *result.Result, cmd *cobra.Command) {
	frameRecordedSources = map[string]result.InputSource{}
	rd := doc.Input.FrameDocument
	if rd == nil {
		return
	}
	for _, r := range doc.Input.Resolved {
		frameRecordedSources[r.Field+"="+r.Value] = r.Source
	}
	sourceOf := func(field string) (result.InputSource, bool) {
		for _, r := range doc.Input.Resolved {
			if r.Field == field || strings.HasPrefix(r.Field, field+".") {
				return r.Source, true
			}
		}
		return result.InputSource{}, false
	}
	stated := func(src result.InputSource) bool {
		return src.Kind == result.SourceCommandLine || (src.Kind == result.SourceDocument && src.Document == "frame")
	}
	for _, s := range frameStatements(rd) {
		f := cmd.Flags().Lookup(s.flag)
		if len(s.values) == 0 || f == nil {
			continue
		}
		field := "frame." + s.field
		if s.flag == "horizon" {
			field = "frame.stop.horizon_s"
		}
		src, ok := sourceOf(field)
		if !ok || !stated(src) {
			continue
		}
		if f.Changed {
			if f.Value.String() != s.values[0] && len(s.values) == 1 {
				logrus.Fatalf("--from-result: --%s %s differs from the Result's %s; a reproduction takes the recorded frame document", s.flag, f.Value.String(), s.values[0])
			}
			continue
		}
		for _, v := range s.values {
			setFlag(cmd, s.flag, v)
		}
		frameSet[s.flag] = s.field
	}
	if rd.Warmup != nil {
		field := "frame.warmup.requests"
		if rd.Warmup.DurationS != nil {
			field = "frame.warmup.duration_s"
		}
		if src, ok := sourceOf(field); ok && stated(src) {
			frameDoc = &frame.Document{Kind: frame.Kind, SchemaVersion: frame.SchemaVersion, Stop: rd.Stop, Warmup: rd.Warmup}
		}
	}
}

// resolutionInputs are the engine's resolutions as resolved inputs of the run (SIM-20): a setting
// the scenario left unset takes the upstream's default, as the upstream would (X1), and is
// recorded as that; a setting the host gave is the scenario's own field.
func resolutionInputs(rs []result.Resolution) []result.ResolvedInput {
	out := make([]result.ResolvedInput, 0, len(rs))
	for _, r := range rs {
		field := "scenario.engine." + r.Setting
		if r.Pool != "" {
			field = "scenario.pools." + r.Pool + ".engine." + r.Setting
		}
		src := result.InputSource{Kind: result.SourceUpstreamDefault, Document: "scenario", Field: "engine." + r.Setting}
		if r.Host != "" {
			src.Kind = result.SourceDocument
		}
		out = append(out, result.ResolvedInput{Field: field, Value: r.Engine, Source: src})
	}
	return out
}

// workloadSpecStatesSeed reports whether the workload spec file states a seed, a stated 0 included:
// WorkloadSpec.Seed is a plain number, and a seed of 0 left out reads the same as one written.
func workloadSpecStatesSeed(path string) bool {
	raw, err := os.ReadFile(path)
	if err != nil {
		return false
	}
	var doc struct {
		Seed *int64 `yaml:"seed"`
	}
	return yaml.Unmarshal(raw, &doc) == nil && doc.Seed != nil
}
