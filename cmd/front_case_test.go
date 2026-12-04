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

// The stage was fitted with the model's and the chip's figures and the workload's lengths on every point whose model had them, so `blis front` must
// give a candidate the same figures without being told: what the documented command (docs/workflows.md) does, with no --context.

func writeContext(t *testing.T, body string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "context.json")
	if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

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

// With no --context a candidate gets the figures the artifact holds for its model and chip, and the lengths of its workload; with a --context that states
// the same figures, every answer is the same. The fixture artifact holds Llama 3.1 70B and the H200.
func TestFrontFillsTheCaseFiguresFromTheArtifactAndTheResultAsAContextWouldGiveThem(t *testing.T) {
	base, _ := aRealResult(t, "4")
	files := aCase(t, base, t.TempDir(), 1, 1, 1)
	without, _ := frontJSON(t, frontOptions{Artifact: frontArtifactFixture, Epsilon: decision.DefaultEpsilon, AllPairs: true, Files: files})
	// the figures of the fixture's Llama entry and H200, and the default 512 and 256-token lengths the run used (no --prompt-tokens or --output-tokens was given)
	ctx := writeContext(t, `{"*": {"m_tot": `+jf(math.Log(70.6))+`, "m_act": `+jf(math.Log(70.6))+`, "c_hbm": 141, "c_bw": 4.8, "c_fp8": 1.98, "lisl": `+
		jf(math.Log(float64(defaultPromptMean)))+`, "losl": `+jf(math.Log(float64(defaultOutputMean)))+`}}`)
	with, _ := frontJSON(t, frontOptions{Artifact: frontArtifactFixture, Epsilon: decision.DefaultEpsilon, AllPairs: true, Files: files, Context: ctx})
	a, _ := json.Marshal(without)
	b, _ := json.Marshal(with)
	if !bytes.Equal(a, b) {
		t.Errorf("answers differ with and without the context that states the same figures:\n%s\n%s", a, b)
	}
	// and the figures matter: a model of another size (a larger one here) changes some probability, so the equality above is not vacuous
	other := writeContext(t, `{"*": {"m_tot": 7.3, "m_act": 3.9, "c_hbm": 180, "c_bw": 8, "c_fp8": 4.5}}`)
	moved, _ := frontJSON(t, frontOptions{Artifact: frontArtifactFixture, Epsilon: decision.DefaultEpsilon, AllPairs: true, Files: files, Context: other})
	same := true
	for i := range moved.Pairs {
		same = same && moved.Pairs[i].ADominatesB == without.Pairs[i].ADominatesB
	}
	if same {
		t.Error("the case figures changed no probability: the test would pass whatever the figures were")
	}
}

func jf(v float64) string { b, _ := json.Marshal(v); return string(b) }

// A point whose model is not in the artifact's case context is refused, by name and by figure, and so is one whose chip is not; nothing is
// estimated from a silent NaN. --context supplies the figures and the point is then placed.
func TestFrontRefusesAPointWhoseModelOrChipFiguresItCannotFillAndNamesThem(t *testing.T) {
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
	for _, want := range []string{`"p1"`, "m_tot", "m_act", "c_hbm", "c_bw", "c_fp8", `model "some-model-nobody-trained"`, `chip "some-chip-nobody-trained"`, "--context"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not name %s", err, want)
		}
	}
	if strings.Contains(err.Error(), "lisl") {
		t.Errorf("the lengths are known from the run's defaults, yet the error names them: %v", err)
	}
	ctx := writeContext(t, `{"p1": {"m_tot": 4, "m_act": 3, "c_hbm": 141, "c_bw": 4.8, "c_fp8": 1.98}}`)
	if err := runFront(&buf, frontOptions{Artifact: frontArtifactFixture, Epsilon: decision.DefaultEpsilon, Files: []string{file}, Context: ctx}); err != nil {
		t.Errorf("the figures were given with --context and the point was still refused: %v", err)
	}
	// half the figures given: the error names the ones still missing
	half := writeContext(t, `{"p1": {"m_tot": 4, "c_hbm": 141}}`)
	err = runFront(&buf, frontOptions{Artifact: frontArtifactFixture, Epsilon: decision.DefaultEpsilon, Files: []string{file}, Context: half})
	if err == nil || !strings.Contains(err.Error(), "m_act, c_bw, c_fp8") || strings.Contains(err.Error(), "m_tot,") {
		t.Errorf("got %v, want an error naming exactly m_act, c_bw and c_fp8", err)
	}
}

// A model the training data holds without a size is placed as the trees were fitted: with the size missing, and the point says nothing is wrong.
func TestFrontTakesASizeTheTrainingDataLacksAsMissingAsTheTreesWereFitted(t *testing.T) {
	base, _ := aRealResult(t, "4")
	r := variant(t, base, "p1", 160, 11, 120)
	r.Input.Scenario.Model = "unsized-model"
	p, _ := frontPointOf(r)
	cc := &decision.CaseContext{
		Models: map[string]decision.ModelFigures{"unsized": {Names: []string{"unsized-model"}}},
		Chips:  map[string]decision.ChipFigures{"h200": {HBMGB: 141, BWTBs: 4.8, FP8PFlops: 1.98}}}
	if err := fillCaseFigures(&p, "p1", &r.Input, &r.Frame, cc, nil); err != nil {
		t.Fatal(err)
	}
	if !math.IsNaN(p.MTot) || !math.IsNaN(p.MAct) || p.CHBM != 141 || p.CBW != 4.8 || p.CFP8 != 1.98 {
		t.Errorf("point %+v", p)
	}
}

func inputWith(options ...result.Option) *result.Input {
	return &result.Input{Options: options}
}

// The lengths come from the workload the Result states.
func TestFrontReadsTheWorkloadsLengthsFromTheResult(t *testing.T) {
	opt := func(n, v string) result.Option {
		return result.Option{Name: n, Value: v, Source: result.OptionCommandLine}
	}
	cases := []struct {
		name      string
		in        *result.Input
		fr        *result.Frame
		isl, osl  float64
		fixed     bool
		whyPrefix string
	}{
		{"stated", inputWith(opt("prompt-tokens", "1024"), opt("output-tokens", "8192")), &result.Frame{}, math.Log(1024), math.Log(8192), true, ""},
		{"defaults when the run gave none", inputWith(), &result.Frame{}, math.Log(float64(defaultPromptMean)), math.Log(float64(defaultOutputMean)), true, ""},
		{"a replayed trace has no fixed length", inputWith(opt("prompt-tokens", "1024")), &result.Frame{Generator: result.Generator{Workload: &workload.Binding{Trace: &workload.TraceRef{Data: "t.csv"}}}}, 0, 0, false, ""},
		{"a workload spec states no single length", inputWith(opt("workload-spec", "sha256:abc")), &result.Frame{}, 0, 0, false, "the run read its workload"},
	}
	for _, c := range cases {
		isl, osl, fixed, why := workloadLengths(c.in, c.fr)
		if fixed != c.fixed || (fixed && (math.Abs(isl-c.isl) > 1e-12 || math.Abs(osl-c.osl) > 1e-12)) || !strings.HasPrefix(why, c.whyPrefix) || (c.whyPrefix != "" && why == "") {
			t.Errorf("%s: got %v %v %v %q", c.name, isl, osl, fixed, why)
		}
	}
}

// `src` was an input of the first stage and is none now: --context no longer accepts it, and the report no longer carries a probability.
func TestFrontAcceptsNoDataSourceAndReportsAScoreNotAProbability(t *testing.T) {
	base, _ := aRealResult(t, "4")
	files := aCase(t, base, t.TempDir(), 1, 1, 1)
	var buf bytes.Buffer
	err := runFront(&buf, frontOptions{Artifact: frontArtifactFixture, Epsilon: decision.DefaultEpsilon, Files: files, Context: writeContext(t, `{"*": {"src": 1}}`)})
	if err == nil || !strings.Contains(err.Error(), `unknown field "src"`) {
		t.Errorf("a data-source code in --context: got %v", err)
	}
	rep, raw := frontJSON(t, frontOptions{Artifact: frontArtifactFixture, Epsilon: decision.DefaultEpsilon, Files: files})
	if rep.SchemaVersion != 2 || !strings.Contains(raw, `"front_score"`) || strings.Contains(raw, `"probability"`) {
		t.Errorf("schema %d, front_score present %v, probability present %v", rep.SchemaVersion, strings.Contains(raw, `"front_score"`), strings.Contains(raw, `"probability"`))
	}
}

// The documented command passes no --context: a model and chip the shipped artifact was trained on need none, and get the figures its training
// table states for them (found by catalog name, so a quantised variant and the catalog's name for a chip find their entry).
func TestFrontFillsATrainedModelAndChipFromTheShippedArtifactWithNoContext(t *testing.T) {
	base, _ := aRealResult(t, "4")
	dir := t.TempDir()
	var files []string
	for i, c := range []struct{ model, chip string }{{"deepseek-r1-0528-nvfp4-v2", "b200"}, {"deepseek-r1-0528", "gb200-nvl72"}} {
		r := variant(t, base, "p"+string(rune('1'+i)), float64(100+50*i), 12, 200)
		r.Input.Scenario.Model, r.Input.Scenario.Cluster.Hardware = c.model, c.chip
		files = append(files, writeFrontResult(t, dir, r))
	}
	rep := frontOut(t, frontOptions{Epsilon: decision.DefaultEpsilon, AllPairs: true, Files: files})
	if len(rep.Points) != 2 || len(rep.Pairs) == 0 {
		t.Fatalf("report %+v", rep)
	}
	_, art, err := decision.LoadShipped(decision.DefaultEpsilon)
	if err != nil {
		t.Fatal(err)
	}
	r := variant(t, base, "q", 100, 12, 200)
	r.Input.Scenario.Model, r.Input.Scenario.Cluster.Hardware = "deepseek-r1-0528-nvfp4-v2", "gb200-nvl72"
	p, _ := frontPointOf(r)
	if err := fillCaseFigures(&p, "q", &r.Input, &r.Frame, art.CaseContext, nil); err != nil {
		t.Fatal(err)
	}
	// the table's figures for DeepSeek-R1 (log of 671.03 and 36.63 billion parameters) and the GB200 (186 GB, 8 TB/s, 5 PFLOP/s)
	if math.Abs(p.MTot-math.Log(671.03)) > 1e-3 || math.Abs(p.MAct-math.Log(36.63)) > 1e-3 || p.CHBM != 186 || p.CBW != 8 || p.CFP8 != 5 {
		t.Errorf("figures %v %v %v %v %v", p.MTot, p.MAct, p.CHBM, p.CBW, p.CFP8)
	}
	if math.Abs(p.LISL-math.Log(float64(defaultPromptMean))) > 1e-12 {
		t.Errorf("lisl %v", p.LISL)
	}
}
