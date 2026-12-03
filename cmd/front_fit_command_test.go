package cmd

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The fit tool (substrate/tools/frontfit) reads a Result's configuration and objectives itself, in
// Python. These fixtures are what holds it to this package's reading: the Results below are read here
// by readFrontPoint, the reader `blis front` applies to a candidate, and the points that come out are
// in points.json, which the tool's own test compares its reading to. Regenerate with
// FRONTFIT_UPDATE=1 go test ./cmd -run TestFrontFitFixtures.
const frontFitFixtures = "../substrate/tools/frontfit/testdata/resultdocs"

type fitFixturePoint struct {
	Name                                                        string
	Simulated, Configured                                       bool
	LogX, LogI, LogT                                            *float64
	Kind, TP, EP, DP, GPUs, PD, Spec, Seqs, Btok, PDFrac, LConc *float64
	Engine                                                      float64
}

func fnum(v float64) *float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return nil
	}
	return &v
}

// fixtureVariants edits the keys of a trimmed real Result: name, figures and deployment.
func fixtureVariants(t *testing.T, base map[string]any) map[string]map[string]any {
	t.Helper()
	clone := func(name string, edit func(m map[string]any)) map[string]any {
		b, _ := json.Marshal(base)
		var m map[string]any
		if err := json.Unmarshal(b, &m); err != nil {
			t.Fatal(err)
		}
		m["name"] = name
		edit(m)
		return m
	}
	get := func(m map[string]any, path ...string) map[string]any {
		cur := m
		for _, p := range path {
			cur = cur[p].(map[string]any)
		}
		return cur
	}
	pool := func(m map[string]any) map[string]any {
		return get(m, "input", "deployment")["pools"].([]any)[0].(map[string]any)
	}
	figures := func(m map[string]any, x, itl, ttft float64) {
		mm := get(m, "metrics")
		for id, v := range map[string]float64{frontMetricX: x, frontMetricI: itl, frontMetricT: ttft} {
			f := mm[id].(map[string]any)
			f["value"] = v
		}
	}
	out := map[string]map[string]any{}
	out["tp4"] = clone("tp4", func(m map[string]any) { figures(m, 160, 11, 120) })
	out["ep"] = clone("ep", func(m map[string]any) {
		pool(m)["parallel"].(map[string]any)["enable_expert_parallel"] = true
		figures(m, 210, 14, 300)
	})
	out["dpa"] = clone("dpa", func(m map[string]any) {
		p := pool(m)["parallel"].(map[string]any)
		p["enable_expert_parallel"], p["dp"] = true, 2.0
		figures(m, 250, 18, 700)
	})
	out["pd"] = clone("pd", func(m map[string]any) {
		p := pool(m)
		d := get(m, "input", "deployment")
		pre := map[string]any{}
		b, _ := json.Marshal(p)
		_ = json.Unmarshal(b, &pre)
		pre["role"], p["role"] = "prefill", "decode"
		d["pools"] = []any{pre, p}
		in := get(m, "input")
		in["options"] = append(in["options"].([]any),
			map[string]any{"name": "prefill-instances", "value": "2", "source": "command_line"},
			map[string]any{"name": "decode-instances", "value": "1", "source": "command_line"})
		figures(m, 190, 9, 90)
	})
	out["spec"] = clone("spec", func(m map[string]any) {
		e := pool(m)["engine"].(map[string]any)
		e["max_num_seqs"], e["max_num_batched_tokens"] = 256.0, 8192.0
		e["speculative_config"] = map[string]any{"method": "ngram", "num_speculative_tokens": 3.0}
		figures(m, 175, 8, 150)
	})
	out["sglang"] = clone("sglang", func(m map[string]any) {
		get(m, "engine")["kind"] = "sglang"
		figures(m, 140, 12, 200)
	})
	out["conc16"] = clone("conc16", func(m map[string]any) {
		get(m, "frame", "generator")["load"] = map[string]any{"concurrency": 16.0}
		figures(m, 420, 21, 640)
	})
	out["nofigures"] = clone("nofigures", func(m map[string]any) { delete(m, "metrics") })
	return out
}

func TestFrontFitFixturesAreReadAsTheToolReadsThem(t *testing.T) {
	baseFile := filepath.Join(frontFitFixtures, "..", "base_result.json")
	pointsFile := filepath.Join(frontFitFixtures, "..", "points.json")
	if os.Getenv("FRONTFIT_UPDATE") == "1" {
		_, raw := aRealResult(t, "4")
		var m map[string]any
		if err := json.Unmarshal(raw, &m); err != nil {
			t.Fatal(err)
		}
		for _, k := range []string{"request_rows", "reports", "breakdowns", "resolutions", "runtime"} {
			delete(m, k)
		}
		se := m["selected_entries"].(map[string]any)
		for _, k := range []string{"coefficients", "implementations", "unread_files"} {
			delete(se, k)
		}
		b, _ := json.MarshalIndent(m, "", " ")
		must(t, os.MkdirAll(frontFitFixtures, 0o755))
		must(t, os.WriteFile(baseFile, append(b, '\n'), 0o644))
		for name, v := range fixtureVariants(t, m) {
			b, _ := json.MarshalIndent(v, "", " ")
			must(t, os.WriteFile(filepath.Join(frontFitFixtures, name+".json"), append(b, '\n'), 0o644))
		}
	}
	files, err := filepath.Glob(filepath.Join(frontFitFixtures, "*.json"))
	if err != nil || len(files) == 0 {
		t.Fatalf("no fixtures in %s: %v", frontFitFixtures, err)
	}
	got := map[string]fitFixturePoint{}
	for _, f := range files {
		fig := func(v float64) *float64 { return &v }
		c, err := readFrontPoint(f, map[string]caseContext{"*": {MTot: fig(4), MAct: fig(3), CHBM: fig(141), CBW: fig(4.8), CFP8: fig(1.98), LISL: fig(6.9), LOSL: fig(6.9)}}, nil)
		if err != nil {
			t.Fatalf("%s: %v", f, err)
		}
		p := c.Point
		got[c.Name] = fitFixturePoint{Name: c.Name, Simulated: c.Simulated, Configured: c.Configured,
			LogX: fnum(p.LogX), LogI: fnum(p.LogI), LogT: fnum(p.LogT), Kind: fnum(float64(p.Kind)), TP: fnum(p.TP), EP: fnum(p.EP),
			DP: fnum(p.DP), GPUs: fnum(p.GPUs), PD: fnum(p.PD), Spec: fnum(p.Spec), Seqs: fnum(p.Seqs), Btok: fnum(p.Btok),
			PDFrac: fnum(p.PDFrac), LConc: fnum(p.LConc), Engine: p.Engine}
	}
	if os.Getenv("FRONTFIT_UPDATE") == "1" {
		b, _ := json.MarshalIndent(got, "", " ")
		must(t, os.WriteFile(pointsFile, append(b, '\n'), 0o644))
	}
	raw, err := os.ReadFile(pointsFile)
	if err != nil {
		t.Fatal(err)
	}
	var want map[string]fitFixturePoint
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatal(err)
	}
	gb, _ := json.Marshal(got)
	wb, _ := json.Marshal(want)
	if string(gb) != string(wb) {
		t.Fatalf("blis front reads the fixture Results differently from points.json (regenerate with FRONTFIT_UPDATE=1 if the reading was meant to change):\n got %s\nwant %s", gb, wb)
	}
	// The fixtures cover each layout kind and both engines, so the tool's reading is compared on each.
	kinds := map[float64]bool{}
	for _, p := range got {
		if p.Kind != nil {
			kinds[*p.Kind] = true
		}
	}
	if len(kinds) < 4 || !strings.Contains(string(gb), `"Engine":1`) {
		t.Fatalf("the fixtures cover layout kinds %v and need all four and the second engine", kinds)
	}
}

func must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

// The command runs the tool with the arguments it is given, and refuses when the tool is not found.
func TestFrontFitRunsTheToolWithItsArguments(t *testing.T) {
	dir := t.TempDir()
	tool := filepath.Join(dir, "tool.py")
	must(t, os.WriteFile(tool, []byte("import sys\nprint('ARGS', *sys.argv[1:])\nsys.exit(3 if 'bad' in sys.argv else 0)\n"), 0o644))
	t.Setenv("BLIS_FRONTFIT", tool)
	var out, errOut strings.Builder
	if err := runFrontFit(&out, &errOut, []string{"--out", "x", "--measured", "m"}); err != nil {
		t.Fatalf("%v\n%s", err, errOut.String())
	}
	if strings.TrimSpace(out.String()) != "ARGS --out x --measured m" {
		t.Fatalf("the tool got %q", out.String())
	}
	if err := runFrontFit(&out, &errOut, []string{"bad"}); err == nil || !strings.Contains(err.Error(), "status 3") {
		t.Fatalf("a failing tool must fail the command with its status, got %v", err)
	}
	t.Setenv("BLIS_FRONTFIT", filepath.Join(dir, "absent.py"))
	if err := runFrontFit(&out, &errOut, nil); err == nil || !strings.Contains(err.Error(), "BLIS_FRONTFIT") {
		t.Fatalf("a missing tool must be refused, got %v", err)
	}
}
