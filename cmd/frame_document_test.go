package cmd

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/spf13/pflag"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/frame"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	schemaworkload "github.com/inference-sim/inference-sim/substrate/contracts/spec/workload"
)

// The frame document (design §8.6, SIM-19, SIM-20) through the command: the document states how
// the run is measured, a field has one home, the Result records the document whole with every
// resolved input and its source, and a run is reproduced from its Result.

func writeFrameDoc(t *testing.T, body string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "frame.yaml")
	if err := os.WriteFile(p, []byte("kind: Frame\nschema_version: 1\n"+body), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

// frameRunArgs is a small run that states its workload and nothing the frame owns.
func frameRunArgs(extra ...string) []string {
	return append([]string{"run", "--scenario", kernelTestScenario, "--num-requests", "30", "--rate", "10"}, extra...)
}

const frameWorkloadEnd = "stop:\n  rule: workload_end\n"

// SIM-20, §8.6: the stop rule is always stated. A frame that states none is refused, naming the
// field and saying it has no default.
func TestFrame_ADocumentWithNoStopRuleIsRefused(t *testing.T) {
	_, stderr, err := runKernelCLI(t, frameRunArgs("--frame", writeFrameDoc(t, "seed: 5\n"))...)
	if err == nil {
		t.Fatal("a frame with no stop rule was accepted")
	}
	for _, want := range []string{"stop", "no default"} {
		if !strings.Contains(stderr, want) {
			t.Errorf("the refusal does not say %q:\n%s", want, lastLines(stderr, 4))
		}
	}
}

// SIM-19: a field has one home. Each option that duplicates a frame field is refused beside the
// document that states the field, and the message names the option, the field and the document.
func TestFrame_AnOptionAndTheDocumentThatBothStateAFieldAreRefused(t *testing.T) {
	for _, tc := range []struct {
		name, doc string
		extra     []string
		want      []string
	}{
		{"seed", frameWorkloadEnd + "seed: 5\n", []string{"--seed", "6"}, []string{"--seed", "seed", "one home"}},
		{"horizon", "stop:\n  rule: horizon\n  horizon_s: 60\n", []string{"--horizon", "60000000"}, []string{"--horizon", "stop.horizon_s", "one home"}},
		{"workload_end", frameWorkloadEnd, []string{"--horizon", "60000000"}, []string{"--horizon", "stop.rule", "one home"}},
		{"goodput", frameWorkloadEnd + "metrics:\n  goodput:\n    ttft_s: {standard: 1}\n", []string{"--slo-ttft", "standard=2s"},
			[]string{"--slo-ttft", "metrics.goodput.ttft_s", "one home"}},
		{"detectors", frameWorkloadEnd + "observations:\n  detectors: settle\n", []string{"--detectors", "settle"},
			[]string{"--detectors", "observations.detectors", "one home"}},
		{"replications", frameWorkloadEnd + "replications:\n  count: 5\n", []string{"--replications", "5"},
			[]string{"--replications", "replications.count", "one home"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, stderr, err := runKernelCLI(t, frameRunArgs(append([]string{"--frame", writeFrameDoc(t, tc.doc)}, tc.extra...)...)...)
			if err == nil {
				t.Fatalf("--frame and %v were both accepted", tc.extra)
			}
			for _, w := range tc.want {
				if !strings.Contains(stderr, w) {
					t.Errorf("the refusal does not say %q:\n%s", w, lastLines(stderr, 4))
				}
			}
		})
	}
}

// A frame document is only another way to state what the options state: the same run, stated
// either way, simulates the same Result. The two differ in the record of where each input came
// from, and in nothing else.
func TestFrame_ADocumentRunSimulatesWhatTheOptionsRunSimulates(t *testing.T) {
	doc := writeFrameDoc(t, "seed: 3\nstop:\n  rule: horizon\n  horizon_s: 600\nmetrics:\n  goodput:\n    ttft_s: {standard: 5}\n"+
		"observations:\n  detectors: settle\n")
	a, stderr, err := runKernelCLI(t, frameRunArgs("--frame", doc)...)
	if err != nil {
		t.Fatalf("document run: %v\n%s", err, lastLines(stderr, 3))
	}
	b, stderr, err := runKernelCLI(t, frameRunArgs("--seed", "3", "--horizon", "600000000", "--slo-ttft", "standard=5s", "--detectors", "settle")...)
	if err != nil {
		t.Fatalf("option run: %v\n%s", err, lastLines(stderr, 3))
	}
	da, db := withoutRecordOfSources(resultDoc(t, a)), withoutRecordOfSources(resultDoc(t, b))
	if !reflect.DeepEqual(da, db) {
		t.Errorf("the document run and the option run differ beyond the record of sources:\n%s", firstDiffPath("", da, db))
	}
	// The sources differ, and say so.
	ra, rb := parseResult(t, a), parseResult(t, b)
	for field, want := range map[string][2]result.SourceKind{
		"frame.seed": {result.SourceDocument, result.SourceCommandLine}, "frame.stop.horizon_s": {result.SourceDocument, result.SourceCommandLine},
		"frame.observations.detectors": {result.SourceDocument, result.SourceCommandLine},
	} {
		if g := sourceKind(t, ra, field); g != want[0] {
			t.Errorf("document run: %s source %q, want %q", field, g, want[0])
		}
		if g := sourceKind(t, rb, field); g != want[1] {
			t.Errorf("option run: %s source %q, want %q", field, g, want[1])
		}
	}
}

// SIM-20: the Result records every resolved input of the frame with its source, and no input
// falls back on a built-in value without saying so. A run stating nothing records the schema's
// default where it has one, and the command line's own built-in value where it has none.
func TestFrame_TheResultRecordsEveryResolvedInputWithItsSource(t *testing.T) {
	out, stderr, err := runKernelCLI(t, frameRunArgs()...)
	if err != nil {
		t.Fatalf("%v\n%s", err, lastLines(stderr, 3))
	}
	r := parseResult(t, out) // validates: sorted, one entry per field, a source that names its origin
	if r.Input.FrameDocument == nil || len(r.Input.Resolved) == 0 {
		t.Fatalf("the Result records no frame document or no resolved inputs: %+v", r.Input.FrameDocument)
	}
	want := map[string]result.SourceKind{
		"frame.seed": result.SourceSchemaDefault, "frame.stop.rule": result.SourceFlagDefault,
		"frame.warmup": result.SourceSchemaDefault, "frame.replications.count": result.SourceSchemaDefault,
		"frame.observations.trace_level": result.SourceSchemaDefault, "frame.observations.detectors": result.SourceSchemaDefault,
		"frame.data.catalog": result.SourceDocument, "frame.data.registry": result.SourceDocument, // the harness names both
	}
	for field, kind := range want {
		if g := sourceKind(t, r, field); g != kind {
			t.Errorf("%s: source %q, want %q", field, g, kind)
		}
	}
	// Each document-stated value in the recorded frame is the value resolved for it.
	if f := r.Input.FrameDocument; f.Seed == nil || *f.Seed != 42 || f.Stop == nil || f.Stop.Rule != "workload_end" {
		t.Errorf("the recorded frame document %+v does not state the seed 42 and the stop rule workload_end", f)
	}
	// The options a frame document owns are recorded there and not as options.
	for _, o := range r.Input.Options {
		if _, owned := frameFlagHomes[o.Name]; owned {
			t.Errorf("option --%s is recorded in input.options as well as in the frame record", o.Name)
		}
	}
}

// A workload specification's own seed and warm-up are inputs of the run, and the record says
// they came from the workload.
func TestFrame_AWorkloadSpecsOwnSeedAndWarmupAreRecordedAsTheWorkloads(t *testing.T) {
	spec := filepath.Join(t.TempDir(), "spec.yaml")
	body := closedLoopSpecBody("warmup_requests: 3\n")
	if err := os.WriteFile(spec, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	out, stderr, err := runKernelCLI(t, "run", "--scenario", kernelTestScenario, "--workload-spec", spec)
	if err != nil {
		t.Fatalf("%v\n%s", err, lastLines(stderr, 3))
	}
	r := parseResult(t, out)
	for field, doc := range map[string]string{"frame.seed": "seed", "frame.warmup.requests": "warmup_requests"} {
		var got *result.ResolvedInput
		for i := range r.Input.Resolved {
			if r.Input.Resolved[i].Field == field {
				got = &r.Input.Resolved[i]
			}
		}
		if got == nil || got.Source.Kind != result.SourceDocument || got.Source.Document != "workload" || got.Source.Field != doc {
			t.Errorf("%s resolved as %+v, want the workload's %s", field, got, doc)
		}
	}
}

// §8.6: warm-up has one home. A frame document's warm-up reaches the measured window; the same
// warm-up in the workload as well is refused.
func TestFrame_WarmupHasOneHome(t *testing.T) {
	doc := writeFrameDoc(t, frameWorkloadEnd+"warmup:\n  requests: 4\n")
	_, stderr, err := runKernelCLI(t, frameRunArgs("--frame", doc)...)
	if err == nil || !strings.Contains(stderr, "closed-loop") {
		t.Errorf("a warm-up on an open-loop run was accepted or not explained: %v\n%s", err, lastLines(stderr, 3))
	}
	out, stderr, err := runKernelCLI(t, "run", "--scenario", kernelTestScenario, "--concurrency", "4", "--num-requests", "30", "--frame", doc)
	if err != nil {
		t.Fatalf("%v\n%s", err, lastLines(stderr, 3))
	}
	r := parseResult(t, out)
	if w := r.Frame.Phases.Warmup; w.Rule != result.WarmupRequests || w.Requests != 4 {
		t.Errorf("the frame's warm-up phase is %+v, want 4 requests", w)
	}
	if g := sourceKind(t, r, "frame.warmup.requests"); g != result.SourceDocument {
		t.Errorf("warm-up source %q, want the frame document", g)
	}
	spec := filepath.Join(t.TempDir(), "spec.yaml")
	body := closedLoopSpecBody("warmup_requests: 3\n")
	if err := os.WriteFile(spec, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	_, stderr, err = runKernelCLI(t, "run", "--scenario", kernelTestScenario, "--workload-spec", spec, "--frame", doc)
	if err == nil || !strings.Contains(stderr, "warm-up has one home") {
		t.Errorf("a warm-up in the workload and in the frame was accepted or not named: %v\n%s", err, lastLines(stderr, 3))
	}
}

// SIM-19: a run reproduced from its Result is identical outside the runtime section, including
// the record of where each input came from.
func TestFrame_AReproductionFromItsResultIsIdentical(t *testing.T) {
	for name, extra := range map[string][]string{
		"options":  {"--seed", "3", "--horizon", "600000000", "--slo-ttft", "standard=5s"},
		"document": {"--frame", writeFrameDoc(t, "seed: 3\nstop:\n  rule: horizon\n  horizon_s: 600\nwarmup:\n  duration_s: 0.5\nmetrics:\n  goodput:\n    ttft_s: {standard: 5}\n")},
	} {
		t.Run(name, func(t *testing.T) {
			load := []string{"--concurrency", "4", "--num-requests", "30"}
			out, stderr, err := runKernelCLI(t, append([]string{"run", "--scenario", kernelTestScenario}, append(load, extra...)...)...)
			if err != nil {
				t.Fatalf("%v\n%s", err, lastLines(stderr, 3))
			}
			p := filepath.Join(t.TempDir(), "result.json")
			if err := os.WriteFile(p, []byte(out), 0o644); err != nil {
				t.Fatal(err)
			}
			again, stderr, err := runKernelCLI(t, "run", "--from-result", p)
			if err != nil {
				t.Fatalf("reproduction: %v\n%s", err, lastLines(stderr, 3))
			}
			a, b := docWithoutRuntime(resultDoc(t, out)), docWithoutRuntime(resultDoc(t, again))
			if !reflect.DeepEqual(a, b) {
				t.Errorf("the reproduction differs from the run:\n%s", firstDiffPath("", a, b))
			}
		})
	}
}

// §8.8: replications come from the document. The driver runs them with the document's other
// fields, each replication on its own seed, and the one Result records the run's seed and the
// replications it stated.
func TestFrame_ReplicationsAndWarmupComeFromTheDocument(t *testing.T) {
	doc := writeFrameDoc(t, "seed: 11\n"+frameWorkloadEnd+"replications:\n  count: 5\n  max: 5\n  interval_width: 0.9\n")
	out, stderr, err := runKernelCLI(t, frameRunArgs("--frame", doc)...)
	if err != nil {
		t.Fatalf("%v\n%s", err, lastLines(stderr, 3))
	}
	r := parseResult(t, out)
	if r.Estimate.Interval == nil || r.Estimate.Replications != 5 {
		t.Fatalf("the document's five replications gave estimate %+v", r.Estimate)
	}
	f := r.Input.FrameDocument
	if f == nil || f.Seed == nil || *f.Seed != 11 || f.Replications == nil || *f.Replications.Count != 5 {
		t.Errorf("the recorded frame %+v does not state seed 11 and five replications", f)
	}
	if g := sourceKind(t, r, "frame.replications.count"); g != result.SourceDocument {
		t.Errorf("replications source %q, want the document", g)
	}
}

// --from-result takes its frame out of the Result: a second frame beside it is a second home.
func TestFrame_AFrameBesideFromResultIsRefused(t *testing.T) {
	_, stderr, err := runKernelCLI(t, "run", "--from-result", "nothing.json", "--frame", writeFrameDoc(t, frameWorkloadEnd))
	if err == nil || !strings.Contains(stderr, "--frame cannot be combined with --from-result") {
		t.Errorf("accepted or not named: %v\n%s", err, lastLines(stderr, 3))
	}
}

// A trace replay has no warm-up and one replication: a frame that states either is refused,
// naming the field.
func TestFrame_AReplayRefusesWhatItCannotDo(t *testing.T) {
	for field, body := range map[string]string{"warmup": "warmup:\n  requests: 2\n", "replications": "replications:\n  count: 5\n"} {
		_, stderr, err := runKernelCLI(t, "replay", "--scenario", kernelTestScenario, "--trace-header", "h.yaml", "--trace-data", "d.csv",
			"--frame", writeFrameDoc(t, frameWorkloadEnd+body))
		if err == nil || !strings.Contains(stderr, field+":") {
			t.Errorf("%s in a replay's frame: accepted or not named: %v\n%s", field, err, lastLines(stderr, 3))
		}
	}
}

// --- helpers

// closedLoopSpecBody is a workload spec of one closed-loop client, with extra top-level lines.
func closedLoopSpecBody(extra string) string {
	return "version: \"2\"\nseed: 9\nnum_requests: 30\n" + extra + "clients:\n" +
		"  - id: c\n    slo_class: standard\n    concurrency: 4\n" +
		"    input_distribution: {type: constant, params: {value: 128}}\n" +
		"    output_distribution: {type: constant, params: {value: 16}}\n"
}

func sourceKind(t *testing.T, r *result.Result, field string) result.SourceKind {
	t.Helper()
	for _, in := range r.Input.Resolved {
		if in.Field == field {
			return in.Source.Kind
		}
	}
	t.Errorf("input.resolved has no %s", field)
	return ""
}

// docWithoutRuntime is a Result document without the runtime section.
func docWithoutRuntime(doc map[string]any) map[string]any {
	delete(doc, "runtime")
	delete(doc, "rerun_of")
	return doc
}

// withoutRecordOfSources is a Result document without the runtime section and without the
// parts of input that record how the run was stated: its options, its frame record and its
// resolved inputs.
func withoutRecordOfSources(doc map[string]any) map[string]any {
	doc = docWithoutRuntime(doc)
	if in, ok := doc["input"].(map[string]any); ok {
		delete(in, "options")
		delete(in, "resolved")
		delete(in, "frame_document")
	}
	delete(doc, "overrides")
	return doc
}

// firstDiffPath names where two documents first differ.
func firstDiffPath(path string, a, b any) string {
	switch x := a.(type) {
	case map[string]any:
		y, ok := b.(map[string]any)
		if !ok {
			return path + ": type"
		}
		for k := range x {
			if _, ok := y[k]; !ok {
				return path + "/" + k + ": only in the first"
			}
			if d := firstDiffPath(path+"/"+k, x[k], y[k]); d != "" {
				return d
			}
		}
		for k := range y {
			if _, ok := x[k]; !ok {
				return path + "/" + k + ": only in the second"
			}
		}
	case []any:
		y, ok := b.([]any)
		if !ok || len(x) != len(y) {
			return path + ": length"
		}
		for i := range x {
			if d := firstDiffPath(path+"/"+string(rune('0'+i%10)), x[i], y[i]); d != "" {
				return d
			}
		}
	default:
		xa, _ := json.Marshal(a)
		xb, _ := json.Marshal(b)
		if string(xa) != string(xb) {
			return path + ": " + string(xa) + " vs " + string(xb)
		}
	}
	return ""
}

// SIM-19: an option whose field belongs to the frame document names a field the frame schema
// has. The table frameFlagHomes is checked against the schema by walking its yaml tags, so a
// field renamed or removed in the schema fails here, and not at a run.
func TestFrame_EveryOptionThatMovedNamesARealField(t *testing.T) {
	for flag, path := range frameFlagHomes {
		if !yamlPathExists(reflect.TypeOf(frame.Document{}), strings.Split(path, ".")) {
			t.Errorf("--%s is homed at frame field %q, which the frame schema does not have", flag, path)
		}
		if runCmd.Flags().Lookup(flag) == nil {
			t.Errorf("--%s is homed in the frame document but `blis run` has no such option", flag)
		}
	}
	if len(frameFlagHomes) < 15 {
		t.Fatalf("non-vacuity: %d options homed", len(frameFlagHomes))
	}
}

// yamlPathExists walks a type by yaml keys.
func yamlPathExists(t reflect.Type, path []string) bool {
	for t.Kind() == reflect.Pointer || t.Kind() == reflect.Map || t.Kind() == reflect.Slice {
		t = t.Elem()
	}
	if t.Kind() == reflect.Interface {
		return true // a document held unopened
	}
	if len(path) == 0 {
		return true
	}
	if t.Kind() != reflect.Struct {
		return false
	}
	for i := 0; i < t.NumField(); i++ {
		if strings.Split(t.Field(i).Tag.Get("yaml"), ",")[0] == path[0] {
			return yamlPathExists(t.Field(i).Type, path[1:])
		}
	}
	return false
}

// SIM-19, "every flag has a home": each option of run and replay is in the mapping, so an option
// added later fails here until it is given a home; each option whose document field exists names
// a field its document's schema has; and the frame options agree with the table that applies them.
func TestEveryOptionHasAHome(t *testing.T) {
	seen := map[string]bool{}
	for _, c := range []struct {
		name string
		fs   interface{ VisitAll(func(*pflag.Flag)) }
	}{{"run", runCmd.Flags()}, {"replay", replayCmd.Flags()}} {
		c.fs.VisitAll(func(f *pflag.Flag) {
			seen[f.Name] = true
			if _, ok := flagHomes[f.Name]; !ok {
				t.Errorf("%s: --%s has no home in flagHomes (SIM-19): name the document and field that will state it", c.name, f.Name)
			}
		})
	}
	for name, h := range flagHomes {
		if !seen[name] {
			t.Errorf("flagHomes lists --%s, which neither command has", name)
		}
		if h.State != flagStays && h.State != flagRemoved && (h.Document == "" || h.Field == "") {
			t.Errorf("--%s moves but names no document and field", name)
		}
		if h.State != flagHomed {
			continue
		}
		var root reflect.Type
		switch h.Document {
		case "frame":
			root = reflect.TypeOf(frame.Document{})
			if frameFlagHomes[name] == "" {
				t.Errorf("--%s is homed in the frame document but the frame table does not apply it", name)
			}
		case "workload":
			root = reflect.TypeOf(schemaworkload.Spec{})
		case "scenario":
			root = reflect.TypeOf(deployment.Deployment{})
			if scenarioHomeFlags[name] != h.Field {
				t.Errorf("--%s is homed at scenario field %q but the scenario table applies %q", name, h.Field, scenarioHomeFlags[name])
			}
		default:
			t.Errorf("--%s is %q in the %s document, which has no schema to check it against", name, h.State, h.Document)
			continue
		}
		path := h.Field
		if h.Document == "frame" {
			path = frameFlagHomes[name]
		}
		if !yamlPathExists(root, strings.Split(path, ".")) {
			t.Errorf("--%s is homed at %s field %q, which its schema does not have", name, h.Document, path)
		}
	}
	// The one-home table agrees with itself: every frame option is homed in the frame document.
	for name := range frameFlagHomes {
		if h := flagHomes[name]; h.Document != "frame" || h.State != flagHomed {
			t.Errorf("--%s is applied from the frame document but flagHomes says %+v", name, h)
		}
	}
	// A message names the document and the field, for each option that has moved.
	for name, h := range flagHomes {
		if h.Document == "" {
			continue
		}
		if m := flagHomeMessage(name); !strings.Contains(m, h.Document) || !strings.Contains(m, h.Field) {
			t.Errorf("--%s: the refusal %q does not name the document %q and the field %q", name, m, h.Document, h.Field)
		}
	}
	if n := len(flagsOf(flagHomed)) + len(flagsOf(flagPending)); n < 60 {
		t.Fatalf("non-vacuity: only %d options move", n)
	}
}

// SIM-19, one home: the seed is the frame document's. A workload spec that states its own seed
// beside a frame that states one used to lose it silently (the frame's value is set through
// --seed, which overwrites the spec's), so a run kept a seed the spec's author never chose. It is
// refused naming both, as the horizon and the warm-up are.
func TestFrame_ASeedStatedByTheWorkloadSpecAndTheFrameIsRefused(t *testing.T) {
	spec := filepath.Join(t.TempDir(), "spec.yaml")
	body := "version: \"2\"\nseed: 9\naggregate_rate: 10\nnum_requests: 20\nclients:\n" + capClient("c", "standard", 1, 128, 16, "")
	if err := os.WriteFile(spec, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	run := func(frame string) (string, error) {
		_, stderr, err := runKernelCLI(t, "run", "--scenario", kernelTestScenario, "--workload-spec", spec, "--frame", writeFrameDoc(t, frame))
		return stderr, err
	}
	stderr, err := run("seed: 3\n" + frameWorkloadEnd)
	if err == nil {
		t.Fatal("a seed stated in both documents was accepted")
	}
	for _, w := range []string{"seed 9", "seed 3", "one home"} {
		if !strings.Contains(stderr, w) {
			t.Errorf("the refusal does not say %q:\n%s", w, lastLines(stderr, 4))
		}
	}
	// The closest runs are accepted: the spec's seed alone, or the frame's seed beside a spec with none.
	if stderr, err := run(frameWorkloadEnd); err != nil {
		t.Errorf("a frame with no seed beside a spec with one: %v\n%s", err, lastLines(stderr, 3))
	}
}

// A seed of 0 written in the workload spec is a stated seed: the frame's seed beside it is refused,
// as for any other value. The spec's Go value cannot tell a written 0 from none, so the file is read.
func TestFrame_ASeedOfZeroStatedByTheWorkloadSpecAndTheFrameIsRefused(t *testing.T) {
	dir := t.TempDir()
	write := func(name, seedLine string) string {
		p := filepath.Join(dir, name)
		body := "version: \"2\"\n" + seedLine + "aggregate_rate: 10\nnum_requests: 20\nclients:\n" + capClient("c", "standard", 1, 128, 16, "")
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	frame := writeFrameDoc(t, "seed: 3\n"+frameWorkloadEnd)
	_, stderr, err := runKernelCLI(t, "run", "--scenario", kernelTestScenario, "--workload-spec", write("zero.yaml", "seed: 0\n"), "--frame", frame)
	if err == nil || !strings.Contains(stderr, "seed 0") || !strings.Contains(stderr, "one home") {
		t.Errorf("a seed of 0 beside the frame's seed was accepted or not named: %v\n%s", err, lastLines(stderr, 3))
	}
	// A spec that states no seed beside a frame that does is not a conflict.
	if _, stderr, err := runKernelCLI(t, "run", "--scenario", kernelTestScenario, "--workload-spec", write("none.yaml", ""), "--frame", frame); err != nil {
		t.Errorf("a workload spec with no seed was refused: %v\n%s", err, lastLines(stderr, 3))
	}
}
