// Package bytegate is the byte gate (design SIM-4, X6, X13): a fixed set of runs whose
// standard output must not change in a refactor. Each case in testdata/bytegate/cases.txt is
// run through a blis binary built from this checkout, at GOMAXPROCS 1 and 4, and its standard
// output is compared byte for byte with testdata/bytegate/golden/<case>.json.
//
// The comparison leaves out only the Result's top-level runtime member, the one part of the
// document that depends on the host and the wall clock (contracts/spec/result). It is cut
// out at its exact byte offsets; every other byte is compared as written.
//
// A change that moves a golden file is not a refactor. Regenerate with
//
//	go test ./internal/bytegate -update
//
// and put the diff, with the reason and the price-change report, in the pull request.
//
// TestStubPluginBinaryRunsTheCorpusAsStockBlis runs the same cases through a plugin binary built
// from a stub module outside this repository and through stock blis, and holds the two to the
// same bytes outside the revisions members that name the binary (#2888 H3); it also runs the
// stub's conformance suite with `blis plugins check` (H5, H6).
package bytegate

import (
	"bufio"
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/inference-sim/inference-sim/internal/substratedata"
)

var update = flag.Bool("update", false, "rewrite the golden files from this checkout's output")

// sharedBinDir holds the one blis binary every test in this package builds from, via buildBlis.
// TestMain creates it before any test runs and removes it after the last one, since no single
// test's t.TempDir() lives long enough to outlast its siblings: TestByteGate's own temp
// directory is gone by the time TestByteGateTrace would otherwise need the binary it built.
var sharedBinDir string

// TestMain gives every test in this package one shared temp directory for the blis binary
// buildBlis builds (see sharedBinDir), instead of each test's own t.TempDir(), and removes it
// once every test has run.
func TestMain(m *testing.M) {
	dir, err := os.MkdirTemp("", "bytegate-bin")
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	sharedBinDir = dir
	code := m.Run()
	_ = os.RemoveAll(dir)
	os.Exit(code)
}

// excluded are the top-level Result members the gate leaves out (X6).
var excluded = map[string]bool{"runtime": true}

// minCases is the fewest cases the gate accepts, so a truncated cases file cannot pass by
// running nothing (X22).
const minCases = 6

type gateCase struct {
	name string
	args []string
	// refused marks a case whose run must end in a refusal (a fatal message on standard error and
	// a non-zero exit). Its record is golden/<name>.refusal, the message with the scenarios
	// directory replaced by <scenarios>: a refusal's text is output too (SIM-4).
	refused bool
}

func repoRoot(t *testing.T) string {
	t.Helper()
	_, self, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("no caller information")
	}
	return filepath.Dir(filepath.Dir(filepath.Dir(self)))
}

// readCases reads cases.txt: one case per line, its name, a colon, and the blis arguments.
// Lines starting with # are comments.
func readCases(path string) ([]gateCase, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()
	var out []gateCase
	seen := map[string]bool{}
	sc := bufio.NewScanner(f)
	for n := 1; sc.Scan(); n++ {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		name, args, ok := strings.Cut(line, ":")
		name = strings.TrimSpace(name)
		if !ok || name == "" || strings.ContainsAny(name, " /") {
			return nil, fmt.Errorf("%s:%d: want <name>: <arguments>", path, n)
		}
		if seen[name] {
			return nil, fmt.Errorf("%s:%d: case %q appears twice", path, n, name)
		}
		seen[name] = true
		fields := strings.Fields(args)
		refused := len(fields) > 0 && fields[0] == "!"
		if refused {
			fields = fields[1:]
		}
		out = append(out, gateCase{name: name, args: fields, refused: refused})
	}
	return out, sc.Err()
}

// withoutMembers returns doc, a JSON object, with each excluded top-level member removed
// together with the comma that separates it from the member before it. It fails on anything
// but one object.
func withoutMembers(doc []byte, drop map[string]bool) ([]byte, error) {
	dec := json.NewDecoder(bytes.NewReader(doc))
	if tok, err := dec.Token(); err != nil || tok != json.Delim('{') {
		return nil, fmt.Errorf("standard output is not one JSON object")
	}
	type span struct{ from, to int64 }
	var cuts []span
	prevEnd := dec.InputOffset() // just past "{" or the previous member's value
	for dec.More() {
		tok, err := dec.Token()
		if err != nil {
			return nil, err
		}
		key, _ := tok.(string)
		var v json.RawMessage
		if err := dec.Decode(&v); err != nil {
			return nil, err
		}
		end := dec.InputOffset()
		if drop[key] {
			cuts = append(cuts, span{prevEnd, end})
		}
		prevEnd = end
	}
	if _, err := dec.Token(); err != nil {
		return nil, err
	}
	if dec.More() {
		return nil, fmt.Errorf("standard output holds more than one JSON value")
	}
	out := make([]byte, 0, len(doc))
	at := int64(0)
	for _, c := range cuts {
		out = append(out, doc[at:c.from]...)
		at = c.to
	}
	out = append(out, doc[at:]...)
	if len(cuts) > 0 && cuts[0].from == int64(bytes.IndexByte(doc, '{'))+1 {
		// The first member was cut: drop the comma that now leads the object.
		i := bytes.IndexByte(out, '{') + 1
		j := i
		for j < len(out) && (out[j] == ' ' || out[j] == '\n' || out[j] == '\t' || out[j] == '\r') {
			j++
		}
		if j < len(out) && out[j] == ',' {
			out = append(out[:j], out[j+1:]...)
		}
	}
	return out, nil
}

func TestWithoutMembersCutsOnlyTheMember(t *testing.T) {
	in := []byte("{\n  \"a\": 1,\n  \"runtime\": {\"x\": [1, 2]},\n  \"b\": \"runtime\"\n}\n")
	got, err := withoutMembers(in, excluded)
	if err != nil {
		t.Fatal(err)
	}
	if want := "{\n  \"a\": 1,\n  \"b\": \"runtime\"\n}\n"; string(got) != want {
		t.Errorf("got %q, want %q", got, want)
	}
	last := []byte("{\n  \"a\": 1,\n  \"runtime\": {}\n}\n")
	if got, _ := withoutMembers(last, excluded); string(got) != "{\n  \"a\": 1\n}\n" {
		t.Errorf("last member: got %q", got)
	}
	first := []byte("{\"runtime\": 1, \"a\": 2}")
	if got, _ := withoutMembers(first, excluded); string(got) != "{ \"a\": 2}" {
		t.Errorf("first member: got %q", got)
	}
	if _, err := withoutMembers([]byte("{} {}"), excluded); err == nil {
		t.Error("two documents must be refused")
	}
}

// TestByteGate runs every case and compares its output with the golden file.
func TestByteGate(t *testing.T) {
	if testing.Short() {
		t.Skip("builds and runs the blis binary")
	}
	root := repoRoot(t)
	gate := filepath.Join(root, "testdata", "bytegate")
	cases, err := readCases(filepath.Join(gate, "cases.txt"))
	if err != nil {
		t.Fatal(err)
	}
	if len(cases) < minCases {
		t.Fatalf("cases.txt holds %d cases; the gate needs at least %d", len(cases), minCases)
	}
	catalog, registry := substratedata.MustCatalog(), substratedata.MustRegistry()

	bin := buildBlis(t, root)

	golden := filepath.Join(gate, "golden")
	want := map[string]bool{}
	for _, c := range cases {
		if c.refused {
			want[c.name+".refusal"] = true
		} else {
			want[c.name+".json"] = true
		}
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			if c.refused {
				checkRefusal(t, bin, gate, golden, c, catalog, registry)
				return
			}
			var first []byte
			for _, procs := range []string{"1", "4"} {
				args := append([]string{}, c.args...)
				args = append(args, "--scenarios", filepath.Join(gate, "scenarios"),
					"--catalog", catalog, "--registry", registry)
				cmd := exec.Command(bin, args...)
				// Run outside the checkout, so no defaults.yaml in the working directory is read,
				// with only the environment the run needs (X25).
				cmd.Dir = t.TempDir()
				cmd.Env = []string{"GOMAXPROCS=" + procs, "HOME=" + cmd.Dir, "PATH=" + os.Getenv("PATH")}
				var stdout, stderr bytes.Buffer
				cmd.Stdout, cmd.Stderr = &stdout, &stderr
				if err := cmd.Run(); err != nil {
					t.Fatalf("GOMAXPROCS=%s blis %s: %v\n%s", procs, strings.Join(c.args, " "), err, tail(stderr.String()))
				}
				got, err := withoutMembers(stdout.Bytes(), excluded)
				if err != nil {
					t.Fatalf("GOMAXPROCS=%s: %v", procs, err)
				}
				if first == nil {
					first = got
				} else if !bytes.Equal(first, got) {
					t.Fatalf("output differs between GOMAXPROCS 1 and %s (X6)", procs)
				}
			}
			path := filepath.Join(golden, c.name+".json")
			if *update {
				if err := os.WriteFile(path, first, 0o644); err != nil {
					t.Fatal(err)
				}
				return
			}
			old, err := os.ReadFile(path)
			if err != nil {
				t.Fatalf("%v (run go test ./internal/bytegate -update to create it)", err)
			}
			if !bytes.Equal(old, first) {
				t.Errorf("output differs from %s at byte %d: a refactor must not change it (SIM-4). "+
					"If the change is meant, regenerate with -update and report it.", path, firstDiff(old, first))
			}
		})
	}
	if *update {
		return
	}
	files, err := filepath.Glob(filepath.Join(golden, "*"))
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range files {
		if !want[filepath.Base(f)] {
			t.Errorf("%s has no case in cases.txt; delete it or add the case", f)
		}
	}
}

var fatalMessage = regexp.MustCompile(`level=fatal msg="((?:[^"\\]|\\.)*)"`)

// checkRefusal runs a refused case at GOMAXPROCS 1 and 4 and compares the refusal's text with
// golden/<name>.refusal. A run that succeeds, or that fails without a fatal message, fails the
// case: the gate holds the reason an engine gives, not only that it refuses.
func checkRefusal(t *testing.T, bin, gate, golden string, c gateCase, catalog, registry string) {
	t.Helper()
	scenarios := filepath.Join(gate, "scenarios")
	var first string
	for _, procs := range []string{"1", "4"} {
		args := append(append([]string{}, c.args...), "--scenarios", scenarios, "--catalog", catalog, "--registry", registry)
		cmd := exec.Command(bin, args...)
		cmd.Dir = t.TempDir()
		cmd.Env = []string{"GOMAXPROCS=" + procs, "HOME=" + cmd.Dir, "PATH=" + os.Getenv("PATH")}
		var stdout, stderr bytes.Buffer
		cmd.Stdout, cmd.Stderr = &stdout, &stderr
		if err := cmd.Run(); err == nil {
			t.Fatalf("GOMAXPROCS=%s blis %s: the run succeeded, and the case states it is refused", procs, strings.Join(c.args, " "))
		}
		m := fatalMessage.FindStringSubmatch(stderr.String())
		if m == nil {
			t.Fatalf("GOMAXPROCS=%s: the run failed without a fatal message:\n%s", procs, tail(stderr.String()))
		}
		msg, err := strconv.Unquote(`"` + m[1] + `"`)
		if err != nil {
			msg = m[1]
		}
		msg = strings.ReplaceAll(msg, scenarios, "<scenarios>") + "\n"
		if first == "" {
			first = msg
		} else if first != msg {
			t.Fatalf("the refusal differs between GOMAXPROCS 1 and %s (X6)", procs)
		}
	}
	path := filepath.Join(golden, c.name+".refusal")
	if *update {
		if err := os.WriteFile(path, []byte(first), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	old, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("%v (run go test ./internal/bytegate -update to create it)", err)
	}
	if string(old) != first {
		t.Errorf("the refusal differs from %s:\n  was: %s  now: %s"+
			"If the change is meant, regenerate with -update and report it.", path, old, first)
	}
}

// traceCase is the byte-gate case whose trace the gate also compares: the trace format is
// output too (trace format version 4, contracts/spec/trace), and a refactor must not move it.
const traceCase = "moe-prefix"

// TestByteGateTrace writes traceCase's trace with --trace-output, at GOMAXPROCS 1 and 4, and
// compares the header and the data byte for byte with testdata/bytegate/trace. It then
// replays the trace and checks that the replay reads back every request (the round trip).
func TestByteGateTrace(t *testing.T) {
	if testing.Short() {
		t.Skip("builds and runs the blis binary")
	}
	root := repoRoot(t)
	gate := filepath.Join(root, "testdata", "bytegate")
	cases, err := readCases(filepath.Join(gate, "cases.txt"))
	if err != nil {
		t.Fatal(err)
	}
	var args []string
	for _, c := range cases {
		if c.name == traceCase {
			args = c.args
		}
	}
	if args == nil {
		t.Fatalf("cases.txt has no case %q", traceCase)
	}
	catalog, registry := substratedata.MustCatalog(), substratedata.MustRegistry()
	bin := buildBlis(t, root)
	data := []string{"--scenarios", filepath.Join(gate, "scenarios"), "--catalog", catalog, "--registry", registry}
	golden := filepath.Join(gate, "trace")
	var first map[string][]byte
	var prefix string
	for _, procs := range []string{"1", "4"} {
		dir := t.TempDir()
		prefix = filepath.Join(dir, traceCase)
		runBlis(t, bin, procs, append(append(append([]string{}, args...), data...), "--trace-output", prefix)...)
		got := map[string][]byte{}
		for _, ext := range []string{".yaml", ".csv"} {
			b, err := os.ReadFile(prefix + ext)
			if err != nil {
				t.Fatal(err)
			}
			got[ext] = b
		}
		if first == nil {
			first = got
			continue
		}
		for ext := range got {
			if !bytes.Equal(first[ext], got[ext]) {
				t.Fatalf("the trace's %s differs between GOMAXPROCS 1 and %s (X6)", ext, procs)
			}
		}
	}
	for ext, b := range first {
		path := filepath.Join(golden, traceCase+ext)
		if *update {
			if err := os.WriteFile(path, b, 0o644); err != nil {
				t.Fatal(err)
			}
			continue
		}
		old, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("%v (run go test ./internal/bytegate -update to create it)", err)
		}
		if !bytes.Equal(old, b) {
			t.Errorf("the trace's %s differs from %s at byte %d: a refactor must not change it (SIM-4)", ext, path, firstDiff(old, b))
		}
	}
	if !bytes.HasPrefix(first[".yaml"], []byte("trace_version: 4\n")) {
		t.Errorf("the trace header does not start with trace_version: 4:\n%s", first[".yaml"])
	}
	// The round trip: a replay of the golden trace reads back every request it records.
	out := runBlis(t, bin, "1", append([]string{"replay", "--scenario", args[indexOf(args, "--scenario")+1],
		"--trace-header", filepath.Join(golden, traceCase+".yaml"), "--trace-data", filepath.Join(golden, traceCase+".csv")}, data...)...)
	var r struct {
		Requests struct {
			Generated int `json:"generated"`
		} `json:"requests"`
	}
	if err := json.Unmarshal(out, &r); err != nil {
		t.Fatal(err)
	}
	if rows := bytes.Count(first[".csv"], []byte("\n")) - 1; r.Requests.Generated != rows || rows == 0 {
		t.Errorf("the replay generated %d requests; the trace holds %d", r.Requests.Generated, rows)
	}
}

// sharedBin and sharedBinErr cache buildBlis's one build for the whole test binary run;
// sharedBinOnce makes every caller (TestByteGate, TestByteGateTrace,
// TestByteGateRoutingCaseSurvivesAStepTimeShift) share it instead of each building its own.
var (
	sharedBin     string
	sharedBinErr  error
	sharedBinOnce sync.Once
)

// buildBlis returns the blis binary built from the checkout at root, building it at most once
// per test binary run (every caller in this package builds from the same root).
func buildBlis(t *testing.T, root string) string {
	t.Helper()
	sharedBinOnce.Do(func() {
		bin := filepath.Join(sharedBinDir, "blis")
		build := exec.Command("go", "build", "-buildvcs=false", "-trimpath", "-o", bin, ".")
		build.Dir = root
		if out, err := build.CombinedOutput(); err != nil {
			sharedBinErr = fmt.Errorf("go build: %w\n%s", err, out)
			return
		}
		sharedBin = bin
	})
	if sharedBinErr != nil {
		t.Fatal(sharedBinErr)
	}
	return sharedBin
}

// runBlis runs bin with args outside the checkout, with only the environment a run needs
// (X25), and returns its standard output.
func runBlis(t *testing.T, bin, procs string, args ...string) []byte {
	t.Helper()
	cmd := exec.Command(bin, args...)
	cmd.Dir = t.TempDir()
	cmd.Env = []string{"GOMAXPROCS=" + procs, "HOME=" + cmd.Dir, "PATH=" + os.Getenv("PATH")}
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		t.Fatalf("GOMAXPROCS=%s blis %s: %v\n%s", procs, strings.Join(args, " "), err, tail(stderr.String()))
	}
	return stdout.Bytes()
}

// stepShiftOverlay is a registry overlay that makes the h100 steps about half a percent slower:
// the committed hbm_derate (0.8) divided by 1.0066. It is the same size of change as the
// substrate refits that moved this gate's routing case before (inference-sim#2157, #2219).
const stepShiftOverlay = `kind: CoefficientSet
name: cost-model-primitives
coefficients:
  - hbm_derate:
      value: 0.79474
      units: dimensionless
      method: vendor_spec
      fitted: false
      scope: {hardware: [h100]}
      sources:
        - {kind: discussion, cite: "a half-percent step-time shift for the routing case's robustness test", role: supporting}
      rationale: "A test perturbation of the committed value, not a coefficient."
`

type routingOutcome struct {
	split    map[string]int
	tpotMean float64
	stepMean float64
}

func routingOutcomeOf(t *testing.T, out []byte) routingOutcome {
	t.Helper()
	var r struct {
		Metrics map[string]struct {
			Value float64 `json:"value"`
		} `json:"metrics"`
		Rows []struct {
			Instance string `json:"instance"`
		} `json:"request_rows"`
	}
	if err := json.Unmarshal(out, &r); err != nil {
		t.Fatal(err)
	}
	o := routingOutcome{split: map[string]int{}, tpotMean: r.Metrics["tpot_mean_ms"].Value,
		stepMean: r.Metrics["step_interval_mean_ms"].Value}
	for _, row := range r.Rows {
		o.split[row.Instance]++
	}
	return o
}

// TestByteGateRoutingCaseSurvivesAStepTimeShift: the moe-prefix case routes a shared prefix
// through the default router, whose choice is an argmax of weighted scores over scraped state, so
// for most seeds its split is a knife edge: a step-time shift of a fraction of a percent moves
// whole runs between 42/38 and 80/0 (inference-sim#2157, #2219). A golden recorded at such a seed
// breaks on any substrate refit that moves a step, and it proves nothing about routing when one
// instance takes every request. The case must serve both instances, and a half-percent slower
// step must move neither the busiest instance's count by more than five requests nor the mean
// TPOT by more than five percent.
func TestByteGateRoutingCaseSurvivesAStepTimeShift(t *testing.T) {
	if testing.Short() {
		t.Skip("builds and runs the blis binary")
	}
	root := repoRoot(t)
	gate := filepath.Join(root, "testdata", "bytegate")
	cases, err := readCases(filepath.Join(gate, "cases.txt"))
	if err != nil {
		t.Fatal(err)
	}
	var args []string
	for _, c := range cases {
		if c.name == traceCase {
			args = c.args
		}
	}
	if args == nil {
		t.Fatalf("cases.txt has no case %q", traceCase)
	}
	bin := buildBlis(t, root)
	data := []string{"--scenarios", filepath.Join(gate, "scenarios"),
		"--catalog", substratedata.MustCatalog(), "--registry", substratedata.MustRegistry()}
	overlay := filepath.Join(t.TempDir(), "overlay")
	if err := os.MkdirAll(filepath.Join(overlay, "coefficients"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(overlay, "coefficients", "cost-model-primitives.yaml"), []byte(stepShiftOverlay), 0o644); err != nil {
		t.Fatal(err)
	}
	base := routingOutcomeOf(t, runBlis(t, bin, "1", append(append([]string{}, args...), data...)...))
	slow := routingOutcomeOf(t, runBlis(t, bin, "1", append(append(append([]string{}, args...), data...), "--registry-overlay", overlay)...))

	if shift := slow.stepMean/base.stepMean - 1; shift < 0.002 || shift > 0.02 {
		t.Fatalf("the overlay moved the mean step interval by %.3f%%, want between 0.2%% and 2%%: the perturbation does not do what this test needs", 100*shift)
	}
	busiest := func(o routingOutcome) (most, least int) {
		most, least = 0, 1<<30
		for _, n := range o.split {
			most, least = max(most, n), min(least, n)
		}
		if len(o.split) < 2 {
			least = 0
		}
		return most, least
	}
	bMost, bLeast := busiest(base)
	sMost, sLeast := busiest(slow)
	if bLeast < 16 || sLeast < 16 {
		t.Errorf("the case must serve both instances (at least 20%% of the 80 requests each): base split %v, slower-step split %v", base.split, slow.split)
	}
	if d := bMost - sMost; d > 5 || d < -5 {
		t.Errorf("a half-percent slower step moved the busiest instance from %d to %d requests (base %v, slower %v); the case is a knife edge, choose another seed (inference-sim#2219)", bMost, sMost, base.split, slow.split)
	}
	if r := slow.tpotMean/base.tpotMean - 1; r > 0.05 || r < -0.05 {
		t.Errorf("a half-percent slower step moved the mean TPOT by %.1f%% (%.3f to %.3f ms); the case is a knife edge", 100*r, base.tpotMean, slow.tpotMean)
	}
}

func indexOf(s []string, v string) int {
	for i, x := range s {
		if x == v {
			return i
		}
	}
	return -1
}

func firstDiff(a, b []byte) int {
	for i := 0; i < len(a) && i < len(b); i++ {
		if a[i] != b[i] {
			return i
		}
	}
	return min(len(a), len(b))
}

func tail(s string) string {
	lines := strings.Split(strings.TrimRight(s, "\n"), "\n")
	if len(lines) > 5 {
		lines = lines[len(lines)-5:]
	}
	return strings.Join(lines, "\n")
}
