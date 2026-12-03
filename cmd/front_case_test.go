package cmd

import (
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/workload"
	"github.com/inference-sim/inference-sim/substrate/decision"
)

// Every case figure is derived from a document that already states it (#2776, SIM-19): the catalog's model graph and chip entry, and the
// Result's workload. Nothing overrides them, and one function computes them for `blis front` and for the training table's writer.

func frontJSON(t *testing.T, o frontOptions) (frontReport, string) {
	t.Helper()
	var buf bytes.Buffer
	if err := runFront(&buf, o); err != nil {
		t.Fatalf("front: %v", err)
	}
	var rep frontReport
	if err := json.Unmarshal(buf.Bytes(), &rep); err != nil {
		t.Fatal(err)
	}
	return rep, buf.String()
}

// A candidate's figures are the catalog's: its model counted from its graph, its chip the catalog's entry, its lengths the workload's.
func TestFrontDerivesTheCaseFiguresFromTheCatalogAndTheResult(t *testing.T) {
	base, _ := aRealResult(t, "4")
	data, err := runData()
	if err != nil {
		t.Fatal(err)
	}
	g, err := data.Model(base.Input.Scenario.Model)
	if err != nil {
		t.Fatal(err)
	}
	wantTot, wantAct, err := decision.LogParameters(g)
	if err != nil {
		t.Fatal(err)
	}
	chip, err := data.Chip(base.Input.Scenario.Cluster.Hardware)
	if err != nil {
		t.Fatal(err)
	}
	cf, err := decision.ChipFiguresOf(chip)
	if err != nil {
		t.Fatal(err)
	}
	fig, err := caseFiguresOf(data, &base.Input, &base.Frame, base.RequestRows)
	if err != nil {
		t.Fatal(err)
	}
	if fig.MTot != wantTot || fig.MAct != wantAct || fig.CHBM != cf.HBMGB || fig.CBW != cf.BWTBs || fig.CFP8 != cf.FP8PFlops {
		t.Errorf("figures %+v, want the graph's %v %v and the chip's %+v", fig, wantTot, wantAct, cf)
	}
	// Llama 3.1 70B is 70.6 billion parameters; a count that missed a layer or counted an embedding twice would be off by more than the third decimal of its log.
	if got := math.Exp(fig.MTot); math.Abs(got-70.6) > 0.5 {
		t.Errorf("Llama 3.1 70B counted as %.2f billion parameters", got)
	}
	if math.Abs(fig.LISL-math.Log(float64(defaultPromptMean))) > 1e-12 || math.Abs(fig.LOSL-math.Log(float64(defaultOutputMean))) > 1e-12 {
		t.Errorf("lengths %v %v, want the flags' defaults the run used", fig.LISL, fig.LOSL)
	}
	// and the point `blis front` places carries the same figures
	files := aCase(t, base, t.TempDir(), 1, 1, 1)
	c, err := readFrontPoint(files[0], data)
	if err != nil {
		t.Fatal(err)
	}
	if c.Point.MTot != fig.MTot || c.Point.CHBM != fig.CHBM || c.Point.LISL != fig.LISL {
		t.Errorf("blis front's point %+v differs from the function's %+v", c.Point, fig)
	}
}

// A model or a chip the catalog does not hold is refused by name, with the figures it leaves unfilled, as `blis run` refuses it.
func TestFrontRefusesAPointWhoseModelOrChipTheCatalogLacksAndNamesThem(t *testing.T) {
	base, _ := aRealResult(t, "4")
	dir := t.TempDir()
	r := variant(t, base, "p1", 160, 11, 120)
	r.Input.Scenario.Model = "some-model-nobody-trained"
	r.Input.Scenario.Cluster.Hardware = "some-chip-nobody-trained"
	file := writeFrontResult(t, dir, r)
	var buf bytes.Buffer
	err := runFront(&buf, frontOptions{Artifact: frontArtifactFixture, Epsilon: decision.DefaultEpsilon, Files: []string{file}})
	if err == nil {
		t.Fatal("a point with no model or chip figures was accepted")
	}
	for _, want := range []string{`"p1"`, "m_tot", "m_act", "c_hbm", "c_bw", "c_fp8", `model "some-model-nobody-trained"`, `chip "some-chip-nobody-trained"`, "no --context"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not name %s", err, want)
		}
	}
	if strings.Contains(err.Error(), "lisl") {
		t.Errorf("the lengths are known from the run's defaults, yet the error names them: %v", err)
	}
}

// --context is removed: for one release it fails, and its message says where each figure comes from.
func TestFrontContextIsRefusedAndSaysWhereTheFiguresComeFrom(t *testing.T) {
	base, _ := aRealResult(t, "4")
	files := aCase(t, base, t.TempDir(), 1, 1, 1)
	ctx := filepath.Join(t.TempDir(), "context.json")
	if err := os.WriteFile(ctx, []byte(`{"*": {"lisl": 6}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	var out, errOut bytes.Buffer
	rootCmd.SetOut(&out)
	rootCmd.SetErr(&errOut)
	rootCmd.SetArgs(append([]string{"front", "--context", ctx}, files...))
	defer func() { rootCmd.SetArgs(nil); frontCmd.Flags().Lookup("context").Changed = false; frontContext = "" }()
	err := rootCmd.Execute()
	if err == nil {
		t.Fatal("--context was accepted")
	}
	for _, want := range []string{"--context is removed", "catalog's graph", "catalog's entry", "request records", "refused by name"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("the message %q does not say %q", err, want)
		}
	}
	if out.Len() != 0 {
		t.Errorf("a refused command printed a report: %s", out.String())
	}
}

func inputWith(options ...result.Option) *result.Input {
	return &result.Input{Options: options}
}

func rowsOf(isl, osl int, n int) []result.RequestRow {
	var rows []result.RequestRow
	for i := 0; i < n; i++ {
		rows = append(rows, result.RequestRow{ID: "r" + string(rune('a'+i)), PromptTokens: isl, OutputTokens: osl, Phase: result.PhaseProfile})
	}
	return append(rows, result.RequestRow{ID: "warm", PromptTokens: 7, OutputTokens: 3, Phase: result.PhaseWarmup})
}

// The lengths come from the workload the Result states, and for a replayed trace from its request records.
func TestFrontReadsTheWorkloadsLengthsFromTheResult(t *testing.T) {
	data, err := runData()
	if err != nil {
		t.Fatal(err)
	}
	opt := func(n, v string) result.Option {
		return result.Option{Name: n, Value: v, Source: result.OptionCommandLine}
	}
	trace := &result.Frame{Generator: result.Generator{Workload: &workload.Binding{Trace: &workload.TraceRef{Data: filepath.Join(t.TempDir(), "absent.csv")}}}}
	cases := []struct {
		name      string
		in        *result.Input
		fr        *result.Frame
		rows      []result.RequestRow
		isl, osl  float64
		fixed     bool
		whyPrefix string
	}{
		{"stated", inputWith(opt("prompt-tokens", "1024"), opt("output-tokens", "8192")), &result.Frame{}, nil, math.Log(1024), math.Log(8192), true, ""},
		{"defaults when the run gave none", inputWith(), &result.Frame{}, nil, math.Log(float64(defaultPromptMean)), math.Log(float64(defaultOutputMean)), true, ""},
		{"a replayed trace takes its lengths from the Result's request records, outside the warm-up", inputWith(opt("prompt-tokens", "1024")), trace, rowsOf(8192, 1024, 5), math.Log(8192), math.Log(1024), true, ""},
		{"a replayed trace with no records anywhere is refused, naming the trace", inputWith(), trace, nil, 0, 0, false, "the workload is the trace"},
		{"a workload spec takes them from the records", inputWith(opt("workload-spec", "sha256:abc")), &result.Frame{}, rowsOf(300, 40, 3), math.Log(300), math.Log(40), true, ""},
		{"a workload spec with no records is refused", inputWith(opt("workload-spec", "sha256:abc")), &result.Frame{}, nil, 0, 0, false, "the run read its workload"},
		{"an agentic replay has no fixed length, and the training rows had none", inputWith(opt("agentic-scenario", "x")), &result.Frame{}, nil, 0, 0, false, ""},
	}
	for _, c := range cases {
		isl, osl, fixed, why := workloadLengths(data, c.in, c.fr, c.rows)
		if fixed != c.fixed || (fixed && (math.Abs(isl-c.isl) > 1e-12 || math.Abs(osl-c.osl) > 1e-12)) || !strings.HasPrefix(why, c.whyPrefix) || (c.whyPrefix != "" && why == "") {
			t.Errorf("%s: got %v %v %v %q", c.name, isl, osl, fixed, why)
		}
	}
}

// A trace-replay Result gives the same front as the Result of a run of the same fixed lengths: the lengths the dashboard used to pass
// through --context are now the Result's own.
func TestFrontOfATraceReplayResultEqualsTheFrontOfTheSameLengthsStated(t *testing.T) {
	base, _ := aRealResult(t, "4")
	dir := t.TempDir()
	stated := func(r *result.Result) {
		r.Input.Options = append(r.Input.Options, result.Option{Name: "prompt-tokens", Value: "8192", Source: result.OptionCommandLine},
			result.Option{Name: "output-tokens", Value: "1024", Source: result.OptionCommandLine})
	}
	replayed := func(r *result.Result) {
		r.Frame.Generator.Workload = &workload.Binding{Trace: &workload.TraceRef{Data: "trace.csv"}}
		r.RequestRows = rowsOf(8192, 1024, 6)
	}
	build := func(sub string, mark func(*result.Result)) []string {
		d := filepath.Join(dir, sub)
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
		var files []string
		for _, p := range []struct {
			name         string
			x, itl, ttft float64
		}{{"p1", 160, 11, 120}, {"p2", 300, 25, 400}, {"p3", 90, 6, 60}, {"p4", 220, 14, 900}} {
			r := variant(t, base, p.name, p.x, p.itl, p.ttft)
			mark(r)
			files = append(files, writeFrontResult(t, d, r))
		}
		return files
	}
	a, _ := frontJSON(t, frontOptions{Epsilon: decision.DefaultEpsilon, AllPairs: true, Files: build("stated", stated)})
	b, _ := frontJSON(t, frontOptions{Epsilon: decision.DefaultEpsilon, AllPairs: true, Files: build("replayed", replayed)})
	ja, _ := json.Marshal(a)
	jb, _ := json.Marshal(b)
	if !bytes.Equal(ja, jb) {
		t.Errorf("the replayed Result and the stated lengths give different answers:\n%s\n%s", ja, jb)
	}
	// and the lengths matter: another length changes some probability, so the equality is not vacuous
	other, _ := frontJSON(t, frontOptions{Epsilon: decision.DefaultEpsilon, AllPairs: true, Files: build("short", func(r *result.Result) {
		r.Frame.Generator.Workload = &workload.Binding{Trace: &workload.TraceRef{Data: "trace.csv"}}
		r.RequestRows = rowsOf(64, 16, 6)
	})})
	moved := false
	for i := range other.Pairs {
		moved = moved || other.Pairs[i].ADominatesB != a.Pairs[i].ADominatesB
	}
	if !moved {
		t.Error("the request lengths changed no probability: the test would pass whatever the lengths were")
	}
}

// `blis front figures` prints what blis front derives: one function for both.
func TestFrontFiguresPrintsTheFunctionsOutput(t *testing.T) {
	base, _ := aRealResult(t, "4")
	file := writeFrontResult(t, t.TempDir(), variant(t, base, "p1", 160, 11, 120))
	var buf bytes.Buffer
	if err := runFrontFigures(&buf, []string{file}); err != nil {
		t.Fatal(err)
	}
	var got frontFigures
	if err := json.Unmarshal(buf.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	data, _ := runData()
	want, err := caseFiguresOf(data, &base.Input, &base.Frame, base.RequestRows)
	if err != nil {
		t.Fatal(err)
	}
	p := got.Points["p1"]
	for i, v := range want.Values() {
		if p[figureKeys[i]] == nil || *p[figureKeys[i]] != v {
			t.Errorf("%s: printed %v, the function gives %v", figureKeys[i], p[figureKeys[i]], v)
		}
	}
}

// `src` was an input of the first stage and is none now, and the report carries a score, not a probability.
func TestFrontReportsAScoreNotAProbability(t *testing.T) {
	base, _ := aRealResult(t, "4")
	files := aCase(t, base, t.TempDir(), 1, 1, 1)
	rep, raw := frontJSON(t, frontOptions{Artifact: frontArtifactFixture, Epsilon: decision.DefaultEpsilon, Files: files})
	if rep.SchemaVersion != 2 || !strings.Contains(raw, `"front_score"`) || strings.Contains(raw, `"probability"`) {
		t.Errorf("schema %d, front_score present %v, probability present %v", rep.SchemaVersion, strings.Contains(raw, `"front_score"`), strings.Contains(raw, `"probability"`))
	}
}
