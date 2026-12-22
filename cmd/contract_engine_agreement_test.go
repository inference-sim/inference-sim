package cmd

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
	"sort"
	"strings"
	"sync"
	"testing"

	"gopkg.in/yaml.v3"
)

// Engine agreement (design X1, X9, §7.5): for every model the catalog holds, on every engine, BLIS
// starts exactly the scenarios the pinned engine starts, and refuses the others with the engine's
// own cause. It is the behavioural definition of coverage. A scenario the engine accepts and BLIS
// refuses is coverage left on the table; one the engine refuses and BLIS accepts is a defect, a
// simulation of a deployment that cannot exist.
//
// The space is each engine's oracle/agreement/cases.json: seeded all-pairs covering arrays over
// model x chip x layout x every option that decides start-up, with the engine's own choice lists
// at the pin (oracle/agreement/gen_cases.py). The oracle is the engine's own start-up code, run on
// a CPU with the chip's platform restored, as recorded in oracle/agreement/verdicts.json.gz at the
// pinned commit (oracle/agreement/record.py). The test checks the recording is of the pin and of
// these cases, that every catalog model is enrolled, and then runs blis on each case.
//
// A case the engine accepts and BLIS refuses for a rule the engine checks only when it builds the
// model's layers (a head count a tensor width does not divide), or for device memory, which a CPU
// oracle cannot see, is beyond the oracle's depth. It is counted and reported in a class of its
// own, never as agreement.
//
// The disagreements open on the head are a ratchet, oracle/agreement/known_causes.json: for each
// class of disagreement (a coverage gap, both refusing for different causes, beyond the oracle's
// depth) the BLIS causes it is refused for, each with its count of cases in the full space and in
// the pull request's subset. The test fails when a case is a defect (the engine refuses it and
// BLIS starts it), when a case disagrees for a cause the list does not hold, and when a cause has
// more cases than its count for the space run. The counts only fall: a full run whose count of a
// cause is below the committed one fails until the lower counts are committed
// (-update-agreement-gaps writes them), so a port that closes a gap lowers its counts in the same
// pull request. A catalog model with no recorded verdict (the oracle lacks its configuration
// code) is listed by name, and fails once it has verdicts.
//
// A pull request runs a stratified subset: the fewest cases that hold every model, every chip and
// every value of every factor, and each model's first case the engine starts
// (BLIS_AGREEMENT_FULL=1 runs every case, nightly).

// agreementEngines are the engines whose verdicts are recorded.
var agreementEngines = []string{"sglang", "vllm"}

var updateAgreementGaps = flag.Bool("update-agreement-gaps", false, "rewrite each engine's oracle/agreement/known_causes.json from a full run")

type agreementCase struct {
	Name  string `json:"name"`
	Model string `json:"model"`
	// Drafter is the separate drafter the case runs beside Model, or empty.
	Drafter string         `json:"drafter"`
	Chip    string         `json:"chip"`
	Layout  agreeLayout    `json:"layout"`
	Engine  map[string]any `json:"engine"`
	Args    map[string]any `json:"args"`
}

type agreeLayout struct {
	TP int  `json:"tp"`
	DP int  `json:"dp"`
	EP bool `json:"ep"`
	PP int  `json:"pp"`
}

type agreementCases struct {
	Chips map[string]struct {
		GPUsPerNode int `json:"gpus_per_node"`
	} `json:"chips"`
	Models map[string]any  `json:"models"`
	Cases  []agreementCase `json:"cases"`
}

type agreementVerdict struct {
	Name     string `json:"name"`
	Accepted bool   `json:"accepted"`
	Type     string `json:"type"`
	Message  string `json:"message"`
	Site     string `json:"site"`
	// InputMissing says the oracle's copy of the checkpoint, or its environment, lacked what the
	// engine needs to judge the case (record.py states which); the case has no verdict.
	InputMissing string `json:"oracle_input_missing"`
}

type agreementVerdicts struct {
	Provenance struct {
		Engine          string   `json:"engine"`
		Commit          string   `json:"commit"`
		CasesSHA256     string   `json:"cases_sha256"`
		NoConfiguration []string `json:"no_configuration"`
	} `json:"provenance"`
	Verdicts []agreementVerdict `json:"verdicts"`
}

// Agreement classes. The first is agreement; the rest are disagreements.
const (
	agreeSame        = "agrees"
	agreeGap         = "coverage_gap"        // the engine starts it, BLIS refuses
	agreeDefect      = "accepts_refused"     // the engine refuses it, BLIS starts it
	agreeCause       = "cause_differs"       // both refuse, for different causes
	agreeCauseGap    = "cause_is_blis_gap"   // both refuse; BLIS names a feature it does not model, not the engine's rule
	agreeBeyondDepth = "beyond_oracle_depth" // BLIS refuses for a rule the oracle does not run
	agreeNoVerdict   = "no_recorded_verdict" // the engine's verdict is not recorded
)

// beyondDepth are BLIS refusals of a rule the engines check only while building the model's layers,
// or of device memory: the start-up oracle does not run either. vLLM checks a stated attention backend
// against each attention layer as the layer is built (get_attn_backend, "Selected backend ... is not valid
// for this configuration", vllm/platforms/cuda.py:462-491@3b3ffc97).
var beyondDepth = regexp.MustCompile(`does not divide the \d+ KV heads|is not divisible by tensor_parallel_size|` +
	`is not valid for this configuration\. Reason: |` +
	`does not divide the \d+ heads of the|does not fit [\d.]+ GiB devices|No available memory for the cache blocks|` +
	`loaded weights leave no GPU memory for the KV cache|larger than the available KV c|per-rank fixed occupancy`)

// blisGap is a BLIS refusal of something it does not model or lower yet (a gap with its issue), as
// against a refusal of the engine's own rule.
var blisGap = regexp.MustCompile(`is not lowered|is not modelled|not modelled yet|not modeled|\(inference-sim/(inference-sim|blis-[a-z]+)#\d+\)`)

func readMaybeGz(t *testing.T, path string) []byte {
	t.Helper()
	if b, err := os.ReadFile(path); err == nil {
		return b
	}
	f, err := os.Open(path + ".gz")
	if err != nil {
		t.Fatalf("neither %s nor %s.gz: %v", path, path, err)
	}
	defer func() { _ = f.Close() }()
	z, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	b, err := io.ReadAll(z)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// stackCommit is the commit stack.json pins for an engine kind.
func stackCommit(t *testing.T, kind string) string {
	t.Helper()
	var s struct {
		Engines []struct{ Kind, Commit string } `json:"engines"`
	}
	b, err := os.ReadFile(filepath.Join("..", "stack.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &s); err != nil {
		t.Fatal(err)
	}
	for _, e := range s.Engines {
		if e.Kind == kind {
			return e.Commit
		}
	}
	t.Fatalf("stack.json pins no %s engine", kind)
	return ""
}

// agreementSpace reads an engine's cases and verdicts and checks the recording is fresh: of the
// commit stack.json pins and of the committed cases.
func agreementSpace(t *testing.T, engine string) (agreementCases, map[string]agreementVerdict, agreementVerdicts) {
	t.Helper()
	dir := agreementDir(engine)
	raw := readMaybeGz(t, filepath.Join(dir, "cases.json"))
	var cases agreementCases
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	var v agreementVerdicts
	if err := json.Unmarshal(readMaybeGz(t, filepath.Join(dir, "verdicts.json")), &v); err != nil {
		t.Fatal(err)
	}
	if pin := stackCommit(t, engine); v.Provenance.Commit != pin {
		t.Fatalf("the %s verdicts were recorded at %s; stack.json pins %s: re-record them (oracle/agreement/record.py)", engine, v.Provenance.Commit, pin)
	}
	sum := sha256.Sum256(raw)
	if got := hex.EncodeToString(sum[:]); v.Provenance.CasesSHA256 != got {
		t.Fatalf("the %s verdicts were recorded for cases %s; the committed cases are %s: re-record them", engine, v.Provenance.CasesSHA256, got)
	}
	by := map[string]agreementVerdict{}
	for _, x := range v.Verdicts {
		by[x.Name] = x
	}
	return cases, by, v
}

// agreementSubset is the fewest cases, chosen greedily in case order, that hold every model, every
// chip and every value of every layout factor and engine option; with them each model's first case
// the engine starts, and the cases known_causes.json lists as started by both (a case the greedy
// choice picks for its rare values is mostly one the engine refuses, and the prices method
// coverage reads come only from cases that start).
func agreementSubset(cases []agreementCase, verdicts map[string]agreementVerdict, started []string) []agreementCase {
	out := agreementCover(cases)
	in := map[string]bool{}
	startedBy := map[string]bool{}
	for _, c := range out {
		in[c.Name] = true
		if v, ok := verdicts[c.Name]; ok && v.Accepted && v.InputMissing == "" {
			startedBy[c.Model] = true
		}
	}
	for _, c := range cases {
		v, ok := verdicts[c.Name]
		accepted := ok && v.Accepted && v.InputMissing == ""
		listed, firstStart := contains(started, c.Name), accepted && !startedBy[c.Model]
		if in[c.Name] || (!listed && !firstStart) {
			continue
		}
		in[c.Name] = true
		if accepted {
			startedBy[c.Model] = true
		}
		out = append(out, c)
	}
	return out
}

// agreementCover is the greedy cover of agreementSubset.
func agreementCover(cases []agreementCase) []agreementCase {
	keys := func(c agreementCase) []string {
		k := []string{"model=" + c.Model, "chip=" + c.Chip, fmt.Sprintf("tp=%d", c.Layout.TP), fmt.Sprintf("dp=%d", c.Layout.DP),
			fmt.Sprintf("ep=%v", c.Layout.EP), fmt.Sprintf("pp=%d", c.Layout.PP), "kind=" + strings.SplitN(c.Name, "-", 2)[0]}
		for o, v := range c.Engine {
			k = append(k, fmt.Sprintf("%s=%v", o, v))
		}
		return k
	}
	need := map[string]bool{}
	for _, c := range cases {
		for _, k := range keys(c) {
			need[k] = true
		}
	}
	var out []agreementCase
	for len(need) > 0 {
		best, score := -1, 0
		for i, c := range cases {
			s := 0
			for _, k := range keys(c) {
				if need[k] {
					s++
				}
			}
			if s > score {
				best, score = i, s
			}
		}
		if best < 0 {
			break
		}
		for _, k := range keys(cases[best]) {
			delete(need, k)
		}
		out = append(out, cases[best])
	}
	return out
}

// agreementScenario is the Scenario and Deployment of a case: one colocated pool of the case's
// layout on the case's chip, with the case's options as its engine block.
func agreementScenario(engine string, c agreementCase, gpusPerNode int) (string, error) {
	tp, dp, pp := max(c.Layout.TP, 1), max(c.Layout.DP, 1), max(c.Layout.PP, 1)
	gpus := tp * dp * pp
	gpn := max(gpusPerNode, 1)
	nodes := (gpus + gpn - 1) / gpn
	// A drafter is named by its catalog entry, as a scenario names it; the oracle reads its configuration
	// from the directory "<models>/" stands for.
	var raw bytes.Buffer
	enc := json.NewEncoder(&raw)
	enc.SetEscapeHTML(false) // so "<models>/" is written as it reads, and is found
	if err := enc.Encode(c.Engine); err != nil {
		return "", err
	}
	var engineBlock map[string]any
	if err := json.Unmarshal([]byte(strings.ReplaceAll(raw.String(), "<models>/", "")), &engineBlock); err != nil {
		return "", err
	}
	block, err := yaml.Marshal(engineBlock)
	if err != nil {
		return "", err
	}
	var eng strings.Builder
	if len(c.Engine) > 0 {
		eng.WriteString("    engine:\n")
		for _, line := range strings.Split(strings.TrimRight(string(block), "\n"), "\n") {
			eng.WriteString("      " + line + "\n")
		}
	}
	statesGPN := ""
	if gpusPerNode == 8 {
		statesGPN = "  gpus_per_node: 8\n"
	}
	fabric := "ib-400g"
	if c.Chip == "b300" || c.Chip == "gb300" {
		fabric = "ib-800g"
	}
	return fmt.Sprintf(`kind: Scenario
name: %s
engine: {kind: %s}
model: %s
coefficients: [cost-model-primitives, cost-model-collectives, cost-model-host-overheads, cost-model-attention, cost-model-recurrent, cost-model-memory, cost-model-fabric]
cluster:
  hardware: %s
  fabric: %s
  nodes: %d
%s---
kind: Deployment
name: %s
pools:
  - role: colocated
    nodes: %d
    parallel: {tp: %d, pp: %d, dp: %d, enable_expert_parallel: %v}
%s`, c.Name, engine, c.Model, c.Chip, fabric, nodes, statesGPN, c.Name, nodes, tp, pp, dp, c.Layout.EP, eng.String()), nil
}

// blisVerdict runs blis on a case: accepted, with the Result it printed, or refused with its cause.
// A parity leg (BLIS_CHECK_PARITY=1) runs the case again with --check and compares the verdicts.
func blisVerdict(blis, dir string, engine string, c agreementCase, gpn int, parity *checkParity) (bool, string, []byte) {
	doc, err := agreementScenario(engine, c, gpn)
	if err != nil {
		return false, "writing the scenario: " + err.Error(), nil
	}
	file := c.Name + ".yaml"
	if err := os.WriteFile(filepath.Join(dir, file), []byte(doc), 0o644); err != nil {
		return false, "writing the scenario: " + err.Error(), nil
	}
	defer func() { _ = os.Remove(filepath.Join(dir, file)) }()
	args := []string{"run", "--scenarios", dir, "--scenario", file, "--rate", "4", "--num-requests", "1",
		"--prompt-tokens", "64", "--output-tokens", "2"}
	cmd := exec.Command(blis, args...)
	var out, errBuf bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &errBuf
	err = cmd.Run()
	var runtime string
	if m := matrixEngineRefused.FindStringSubmatch(errBuf.String()); err == nil && m != nil {
		runtime = m[1]
	}
	parity.leg(engine+"/"+c.Name, blis, args, err, errBuf.String(), runtime)
	if err != nil {
		return false, refusalReason(errBuf.String()), nil
	}
	if runtime != "" {
		return false, runtime, nil
	}
	return true, "", out.Bytes()
}

// agreementOutcome is BLIS's verdict on one case of the space.
type agreementOutcome struct {
	c        agreementCase
	accepted bool
	cause    string
	result   []byte // the Result, when blis accepted the case
}

type agreementRun struct {
	cases    agreementCases
	verdicts map[string]agreementVerdict
	rec      agreementVerdicts
	selected []agreementCase
	outcomes []agreementOutcome
	parity   *checkParity // the --check leg, nil unless BLIS_CHECK_PARITY=1
}

var (
	agreementRunsMu sync.Mutex
	agreementRuns   = map[string]*agreementRun{}
)

// agreementOutcomes runs blis once on each selected case of an engine's space (the stratified subset,
// or every case under BLIS_AGREEMENT_FULL=1), for every test that reads the outcomes.
func agreementOutcomes(t *testing.T, engine string) *agreementRun {
	t.Helper()
	agreementRunsMu.Lock()
	defer agreementRunsMu.Unlock()
	if r, ok := agreementRuns[engine]; ok {
		return r
	}
	cases, verdicts, rec := agreementSpace(t, engine)
	known := readAgreementCauses(t, engine)
	selected := cases.Cases
	if os.Getenv("BLIS_AGREEMENT_FULL") != "1" && !*updateAgreementGaps {
		selected = agreementSubset(cases.Cases, verdicts, known.Started)
	}
	blis, dir := builtBlis(t), t.TempDir()
	parity := newCheckParity()
	results := make([]agreementOutcome, len(selected))
	next := make(chan int)
	var wg sync.WaitGroup
	for w := 0; w < clusterMatrixWorkers(t); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range next {
				c := selected[i]
				ok, cause, res := blisVerdict(blis, dir, engine, c, cases.Chips[c.Chip].GPUsPerNode, parity)
				results[i] = agreementOutcome{c, ok, cause, res}
			}
		}()
	}
	for i := range selected {
		next <- i
	}
	close(next)
	wg.Wait()
	r := &agreementRun{cases: cases, verdicts: verdicts, rec: rec, selected: selected, outcomes: results, parity: parity}
	agreementRuns[engine] = r
	return r
}

// sameCause says whether BLIS's refusal states the engine's: the engine's first message line, with
// the model's path ("<model>") standing for any path, appears in BLIS's refusal.
func sameCause(engineMsg, blisMsg string) bool {
	msg := strings.TrimSpace(engineMsg)
	if msg == "" {
		return false
	}
	parts := strings.Split(msg, "<model>")
	for i := range parts {
		parts[i] = regexp.QuoteMeta(parts[i])
	}
	re, err := regexp.Compile(strings.Join(parts, `\S*`))
	if err != nil {
		return false
	}
	return re.MatchString(strings.NewReplacer(`\"`, `"`, `\\`, `\`).Replace(blisMsg))
}

// classifyAgreement is a case's class from the engine's verdict and BLIS's.
func classifyAgreement(v agreementVerdict, ok bool, blisAccepted bool, blisCause string) string {
	switch {
	case !ok || v.InputMissing != "":
		return agreeNoVerdict
	case v.Accepted && blisAccepted:
		return agreeSame
	case v.Accepted && beyondDepth.MatchString(blisCause):
		return agreeBeyondDepth
	case v.Accepted:
		return agreeGap
	case blisAccepted:
		return agreeDefect
	case sameCause(v.Message, blisCause):
		return agreeSame
	case blisGap.MatchString(blisCause):
		return agreeCauseGap
	}
	return agreeCause
}

// agreementCountErrors compares a run's counts with known_causes.json. Any run fails on a cause the
// file does not hold or a count above the one it holds (pr_cases on the PR subset, cases on a full
// run). A full run of the committed space also fails on any count, cases or pr_cases, below or
// beside the file's, on the classes and on the started list, so every number the file commits is
// the code's; a full run of another space (agreementSpaceEnv) holds the head only from above, and
// a head that improves on that space passes.
func agreementCountErrors(known agreementCauses, seen, prSeen map[[2]string]int, counts map[string]int, started []string, example map[[2]string]string, full, other bool) []string {
	var errs []string
	limit, prLimit := map[[2]string]int{}, map[[2]string]int{}
	for _, c := range known.Causes {
		key := [2]string{c.Class, c.Cause}
		limit[key], prLimit[key] = c.Cases, c.PRCases
		if !full {
			limit[key] = c.PRCases
		}
	}
	for key, n := range seen {
		max, listed := limit[key]
		switch {
		case !listed:
			errs = append(errs, fmt.Sprintf("%s for a cause known_causes.json does not hold, %d cases, e.g. %s\n  BLIS: %s", key[0], n, example[key], key[1]))
		case n > max:
			errs = append(errs, fmt.Sprintf("%s: %d cases, more than the %d known_causes.json holds, e.g. %s\n  BLIS: %s", key[0], n, max, example[key], key[1]))
		}
	}
	if !full || other {
		sort.Strings(errs)
		return errs
	}
	for key, max := range limit {
		if n := seen[key]; n < max {
			errs = append(errs, fmt.Sprintf("%s: %d cases now, below the %d known_causes.json holds: commit the lower count (-update-agreement-gaps)\n  BLIS: %s", key[0], n, max, key[1]))
		}
		if n := prSeen[key]; n != prLimit[key] {
			errs = append(errs, fmt.Sprintf("%s: %d cases in the PR subset, and known_causes.json holds %d: commit the counts (-update-agreement-gaps)\n  BLIS: %s", key[0], n, prLimit[key], key[1]))
		}
	}
	if !reflect.DeepEqual(counts, known.Classes) {
		errs = append(errs, fmt.Sprintf("cases by class are %v, and known_causes.json states %v: commit them (-update-agreement-gaps)", counts, known.Classes))
	}
	if !reflect.DeepEqual(sortedCopy(started), sortedCopy(known.Started)) {
		errs = append(errs, fmt.Sprintf("%d cases started by both, and known_causes.json lists %d others: commit them (-update-agreement-gaps)", len(started), len(known.Started)))
	}
	sort.Strings(errs)
	return errs
}

func sortedCopy(s []string) []string {
	c := append([]string{}, s...)
	sort.Strings(c)
	return c
}

// agreementSpaceEnv names a directory holding another agreement space for each engine,
// <dir>/<engine>/{cases.json.gz,verdicts.json.gz,known_causes.json}, that the test reads in place of
// the committed one. internal/ratchetcheck writes the base's space there to hold the head's code to
// the base's counts over the base's cases when a pull request re-draws the space at the pin.
const agreementSpaceEnv = "BLIS_AGREEMENT_SPACE"

// agreementClassesEnv names a file the agreement test writes each case's class and cause to, by case
// name, over every case (BLIS_AGREEMENT_FULL=1). internal/ratchetcheck compares the base's and the
// head's code case by case with it.
const agreementClassesEnv = "BLIS_AGREEMENT_CLASSES"

// agreementClass is one case's class and, for a disagreement, its cause key.
type agreementClass struct {
	Class string `json:"class"`
	Cause string `json:"cause,omitempty"`
}

// writeAgreementClasses writes each case's agreementClass, by case name, to path. It needs every case.
func writeAgreementClasses(t *testing.T, path string, full bool, results []agreementOutcome, verdicts map[string]agreementVerdict) {
	t.Helper()
	if !full {
		t.Fatalf("%s needs every case (BLIS_AGREEMENT_FULL=1)", agreementClassesEnv)
	}
	out := make(map[string]agreementClass, len(results))
	for _, r := range results {
		v, ok := verdicts[r.c.Name]
		c := agreementClass{Class: classifyAgreement(v, ok, r.accepted, r.cause)}
		if c.Class != agreeSame && c.Class != agreeNoVerdict {
			c.Cause = causeKey("refused: " + r.cause)
		}
		out[r.c.Name] = c
	}
	b, err := json.Marshal(out)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
}

func agreementDir(engine string) string {
	if d := os.Getenv(agreementSpaceEnv); d != "" {
		return filepath.Join(d, engine)
	}
	return filepath.Join("..", "engines", engine, "oracle", "agreement")
}

func agreementCausesPath(engine string) string {
	return filepath.Join(agreementDir(engine), "known_causes.json")
}

// agreementCause is one line of known_causes.json: a class of disagreement, the BLIS cause, and
// the count of cases it holds in the full space and in the pull request's subset.
type agreementCause struct {
	Class   string `json:"class"`
	Cause   string `json:"cause"`
	Cases   int    `json:"cases"`
	PRCases int    `json:"pr_cases"`
}

// agreementCauses is an engine's committed ratchet: the counts by class and cause, and the catalog
// models listed as having no recorded verdict.
type agreementCauses struct {
	Causes     []agreementCause `json:"causes"`
	Unenrolled []string         `json:"unenrolled"`
	// Started are the cases both the engine and BLIS start, which the subset always holds, so a pull
	// request runs every price method coverage reads.
	Started []string `json:"started"`
	// Classes are the full space's cases by class, accepts_refused included, so the ratchet check
	// (internal/ratchetcheck) can hold a re-recorded space to no defect without running BLIS.
	Classes map[string]int `json:"classes"`
	// UnenrolledCauses are the reasons, with their file:line in the engine at its pin, that an
	// unenrolled model has no verdict; the ratchet check admits a newly unenrolled model only with
	// one, and only when the base's catalog lacks it.
	UnenrolledCauses map[string]string `json:"unenrolled_causes,omitempty"`
}

// unenrolledCauses are the causes -update-agreement-gaps commits, one per model still unenrolled: its
// stated cause, or, for a model unenrolled for the first time with none stated, one this change adds to
// the catalog, the reason gen writes. A model the run enrolled loses its cause, as the agreement test
// requires. The causes land in the committed file, so the ratchet (internal/ratchetcheck) still sees
// every new model, and still refuses one the base's catalog holds.
func unenrolledCauses(known agreementCauses, unenrolled []string, gen func(string) string) map[string]string {
	causes := map[string]string{}
	for _, m := range unenrolled {
		switch why, stated := known.UnenrolledCauses[m]; {
		case stated:
			causes[m] = why
		case !contains(known.Unenrolled, m):
			causes[m] = gen(m)
		}
	}
	if len(causes) == 0 {
		return nil
	}
	return causes
}

// newToTheCatalogCause is the unenrolled cause of a model new to the catalog, written from its graph's
// architecture, its model.yaml targets (a drafter) and the engine's pin, so no one types it.
func newToTheCatalogCause(t *testing.T, engine, m string) string {
	t.Helper()
	dir := filepath.Join(testCatalogDir(), "models", m)
	var g struct {
		Global struct {
			Architecture string `yaml:"architecture"`
		} `yaml:"global"`
	}
	var y struct {
		Targets []string `yaml:"targets"`
	}
	for _, f := range []struct {
		name string
		into any
	}{{"graph.yaml", &g}, {"model.yaml", &y}} {
		b, err := os.ReadFile(filepath.Join(dir, f.name))
		if err != nil {
			t.Fatalf("%s: %v", m, err)
		}
		if err := yaml.Unmarshal(b, f.into); err != nil {
			t.Fatalf("%s/%s: %v", m, f.name, err)
		}
	}
	if g.Global.Architecture == "" {
		t.Fatalf("%s: graph.yaml states no global.architecture", m)
	}
	served := ""
	if len(y.Targets) > 0 {
		served = ", served only beside its targets (model.yaml targets: " + strings.Join(y.Targets, ", ") + "),"
	}
	return fmt.Sprintf("%s (graph.yaml global.architecture)%s is new to the catalog in this change, and the agreement "+
		"space was not re-recorded with it: enrolment needs gen_cases.py run over the whole catalog, which changes "+
		"the committed cases' sha256, and record.py then re-records every case's verdict at %s %s, including the "+
		"hash-pinned configs fetched with the access token", g.Global.Architecture, served, engine, stackCommit(t, engine))
}

func readAgreementCauses(t *testing.T, engine string) agreementCauses {
	t.Helper()
	var k agreementCauses
	b, err := os.ReadFile(agreementCausesPath(engine))
	if err != nil {
		if *updateAgreementGaps {
			return k
		}
		t.Fatalf("%s: no ratchet of open disagreements (%v): write it with -update-agreement-gaps on a full run", engine, err)
	}
	if err := json.Unmarshal(b, &k); err != nil {
		t.Fatal(err)
	}
	return k
}

// causeKey is a BLIS refusal with what names the case taken out: the scenario's file, the pool's
// index, the engine's build, the line of the scenario a field is on, and each stated memory figure, so cases refused for one rule
// share a key.
var causeCaseParts = regexp.MustCompile(`^refused: |scenario "[^"]*":? |\S+\.yaml: |pool \d+: |engine \w+ \S+\+\S+: (\w+ engine: )?|line \d+: `)
var causeDecimal = regexp.MustCompile(`(=|above |fit )\d+\.\d+`)

func causeKey(blis string) string {
	return causeDecimal.ReplaceAllString(causeCaseParts.ReplaceAllString(blis, ""), "$1<x>")
}

func TestEngineAgreement(t *testing.T) {
	if testing.Short() {
		t.Skip("runs blis on each case of the engine-agreement space")
	}
	for _, engine := range agreementEngines {
		t.Run(engine, func(t *testing.T) { runEngineAgreement(t, engine) })
	}
}

func runEngineAgreement(t *testing.T, engine string) {
	run := agreementOutcomes(t, engine)
	run.parity.report(t, "engine agreement ("+engine+")")
	cases, verdicts, selected, results := run.cases, run.verdicts, run.selected, run.outcomes
	full := len(selected) == len(cases.Cases)
	known := readAgreementCauses(t, engine)
	// Enrolment: every catalog model (a separate drafter beside a target) has a recorded verdict.
	// Another space (agreementSpaceEnv) was enrolled against its own catalog: only its counts bind.
	other := os.Getenv(agreementSpaceEnv) != ""
	enrolled := map[string]bool{}
	for _, c := range cases.Cases {
		if v, ok := verdicts[c.Name]; ok && v.InputMissing == "" {
			enrolled[c.Model] = true
			if c.Drafter != "" {
				enrolled[c.Drafter] = true
			}
		}
	}
	var unenrolled []string
	for _, m := range matrixCatalogModels(t) {
		listed := contains(known.Unenrolled, m)
		if !enrolled[m] {
			unenrolled = append(unenrolled, m)
		}
		switch {
		case *updateAgreementGaps, other:
		case !enrolled[m] && !listed:
			t.Errorf("%s: the catalog model has no recorded %s verdict (no configuration: %v)", m, engine, contains(run.rec.Provenance.NoConfiguration, m))
		case enrolled[m] && listed:
			t.Errorf("%s: listed as unenrolled in known_causes.json, now has verdicts: take it off the list", m)
		}
	}
	// The update drops the cause of a model this run enrolled (unenrolledCauses), as it takes the model
	// off the list above.
	for m := range known.UnenrolledCauses {
		if !*updateAgreementGaps && !other && !contains(unenrolled, m) {
			t.Errorf("%s: known_causes.json states why it is unenrolled, and it is not: drop the cause", m)
		}
	}

	inSubset := map[string]bool{}
	for _, c := range agreementSubset(cases.Cases, verdicts, known.Started) {
		inSubset[c.Name] = true
	}
	prSeen := map[[2]string]int{}
	keyOf := map[string][2]string{}
	var started []string
	counts := map[string]int{}
	seen := map[[2]string]int{}
	example := map[[2]string]string{}
	for _, r := range results {
		v, ok := verdicts[r.c.Name]
		class := classifyAgreement(v, ok, r.accepted, r.cause)
		counts[class]++
		if class == agreeSame && r.accepted {
			started = append(started, r.c.Name)
		}
		switch class {
		case agreeSame, agreeNoVerdict:
			continue
		case agreeDefect:
			// Never listed: a simulation of a deployment the engine refuses.
			t.Errorf("%s (%s on %s, %+v, engine block %v): BLIS starts what %s refuses: %s", r.c.Name, r.c.Model, r.c.Chip, r.c.Layout, r.c.Engine, engine, v.Message)
			continue
		}
		key := [2]string{class, causeKey("refused: " + r.cause)}
		seen[key]++
		keyOf[r.c.Name] = key
		if inSubset[r.c.Name] {
			prSeen[key]++
		}
		if _, ok := example[key]; !ok {
			ev := "accepted"
			if !v.Accepted {
				ev = "refused: " + v.Message
			}
			example[key] = fmt.Sprintf("%s (%s on %s, %+v, engine block %v); %s: %s", r.c.Name, r.c.Model, r.c.Chip, r.c.Layout, r.c.Engine, engine, ev)
		}
	}
	if p := os.Getenv(agreementClassesEnv); p != "" {
		writeAgreementClasses(t, p, full, results, verdicts)
	}
	if !*updateAgreementGaps {
		for _, e := range agreementCountErrors(known, seen, prSeen, counts, started, example, full, other) {
			t.Error(e)
		}
	}
	var classes []string
	for k := range counts {
		classes = append(classes, k)
	}
	sort.Strings(classes)
	var mix []string
	for _, k := range classes {
		mix = append(mix, fmt.Sprintf("%s=%d", k, counts[k]))
	}
	t.Logf("%s: %d of %d cases run: %s", engine, len(selected), len(cases.Cases), strings.Join(mix, " "))
	if *updateAgreementGaps {
		if !full {
			t.Fatal("-update-agreement-gaps needs the full space")
		}
		// The subset's counts are of the subset the new list of started cases selects.
		prSeen = map[[2]string]int{}
		for _, c := range agreementSubset(cases.Cases, verdicts, started) {
			if key, ok := keyOf[c.Name]; ok {
				prSeen[key]++
			}
		}
		causes := unenrolledCauses(known, unenrolled, func(m string) string { return newToTheCatalogCause(t, engine, m) })
		out := agreementCauses{Unenrolled: unenrolled, Started: started, Classes: counts, UnenrolledCauses: causes}
		for key, n := range seen {
			out.Causes = append(out.Causes, agreementCause{Class: key[0], Cause: key[1], Cases: n, PRCases: prSeen[key]})
		}
		sort.Slice(out.Causes, func(i, j int) bool {
			a, b := out.Causes[i], out.Causes[j]
			if a.Class != b.Class {
				return a.Class < b.Class
			}
			if a.Cases != b.Cases {
				return a.Cases > b.Cases
			}
			return a.Cause < b.Cause
		})
		var b bytes.Buffer
		enc := json.NewEncoder(&b)
		enc.SetEscapeHTML(false)
		enc.SetIndent("", " ")
		if err := enc.Encode(out); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(agreementCausesPath(engine), b.Bytes(), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

// A model unenrolled for the first time gets a written cause; a stated cause is kept while its model
// is unenrolled and dropped once the run enrolls it; a model already listed as unenrolled is not given
// one. The cause names the architecture, a drafter's targets and the engine's pin.
func TestUnenrolledCausesAreWrittenForNewModels(t *testing.T) {
	known := agreementCauses{Unenrolled: []string{"old"}, UnenrolledCauses: map[string]string{"stated": "by hand",
		"enrolled": "was new to the catalog"}}
	got := unenrolledCauses(known, []string{"old", "stated", "new"}, func(m string) string { return "gen " + m })
	want := map[string]string{"stated": "by hand", "new": "gen new"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("causes %v, want %v", got, want)
	}
	if got := unenrolledCauses(agreementCauses{}, nil, nil); got != nil {
		t.Errorf("no unenrolled model gives causes %v, want none", got)
	}
	for _, engine := range agreementEngines {
		why := newToTheCatalogCause(t, engine, "laguna-s-2.1-dflash")
		for _, part := range []string{"DFlashLagunaForCausalLM", "laguna-s-2.1-nvfp4", stackCommit(t, engine), "new to the catalog"} {
			if !strings.Contains(why, part) {
				t.Errorf("%s: cause %q does not name %s", engine, why, part)
			}
		}
	}
}

// A full run of the committed space pins every number known_causes.json commits; a full run of
// another space (the ratchet's hold over the base's space) and a PR-subset run bound it only from
// above.
func TestAgreementCountErrorsPinTheCommittedCounts(t *testing.T) {
	x, y := [2]string{"coverage_gap", "x"}, [2]string{"coverage_gap", "y"}
	known := agreementCauses{
		Causes:  []agreementCause{{Class: "coverage_gap", Cause: "x", Cases: 10, PRCases: 2}},
		Classes: map[string]int{"agrees": 5, "coverage_gap": 10},
		Started: []string{"a", "b"},
	}
	type run struct {
		seen, pr map[[2]string]int
		counts   map[string]int
		started  []string
	}
	same := run{map[[2]string]int{x: 10}, map[[2]string]int{x: 2}, map[string]int{"agrees": 5, "coverage_gap": 10}, []string{"b", "a"}}
	with := func(edit func(*run)) run {
		r := run{map[[2]string]int{x: 10}, map[[2]string]int{x: 2}, map[string]int{"agrees": 5, "coverage_gap": 10}, []string{"b", "a"}}
		edit(&r)
		return r
	}
	for _, c := range []struct {
		name        string
		r           run
		full, other bool
		want        string // substring of the errors; "" passes
	}{
		{"full, equal", same, true, false, ""},
		{"full, a rise", with(func(r *run) { r.seen[x] = 11 }), true, false, "11 cases, more than the 10"},
		{"full, a new cause", with(func(r *run) { r.seen[y] = 1 }), true, false, "does not hold, 1 cases"},
		{"full, a fall", with(func(r *run) { r.seen[x] = 9 }), true, false, "below the 10"},
		{"full, pr_cases off", with(func(r *run) { r.pr[x] = 1 }), true, false, "1 cases in the PR subset, and known_causes.json holds 2"},
		{"full, classes off", with(func(r *run) { r.counts["agrees"] = 6 }), true, false, "cases by class"},
		{"full, started off", with(func(r *run) { r.started = []string{"a"} }), true, false, "started by both"},
		{"subset, within pr_cases", with(func(r *run) { r.seen[x] = 2; r.pr[x] = 0 }), false, false, ""},
		{"subset, above pr_cases", with(func(r *run) { r.seen[x] = 3 }), false, false, "3 cases, more than the 2"},
		{"other space, improved", with(func(r *run) { r.seen[x] = 4; r.pr[x] = 0; r.counts["agrees"] = 9; r.started = nil }), true, true, ""},
		{"other space, a rise", with(func(r *run) { r.seen[x] = 11 }), true, true, "11 cases, more than the 10"},
		{"other space, a new cause", with(func(r *run) { r.seen[y] = 1 }), true, true, "does not hold"},
	} {
		t.Run(c.name, func(t *testing.T) {
			got := strings.Join(agreementCountErrors(known, c.r.seen, c.r.pr, c.r.counts, c.r.started, map[[2]string]string{}, c.full, c.other), "\n")
			if c.want == "" && got != "" || c.want != "" && !strings.Contains(got, c.want) {
				t.Errorf("errors %q, want %q", got, c.want)
			}
		})
	}
}

// BLIS_AGREEMENT_SPACE moves every file of the space the test reads; unset, the committed one.
func TestAgreementDirReadsAnotherSpace(t *testing.T) {
	committed := filepath.Join("..", "engines", "sglang", "oracle", "agreement")
	if got := agreementDir("sglang"); got != committed {
		t.Errorf("unset: %s, want %s", got, committed)
	}
	t.Setenv(agreementSpaceEnv, "/base")
	if got, want := agreementDir("sglang"), filepath.Join("/base", "sglang"); got != want {
		t.Errorf("set: %s, want %s", got, want)
	}
	if got, want := agreementCausesPath("sglang"), filepath.Join("/base", "sglang", "known_causes.json"); got != want {
		t.Errorf("causes: %s, want %s", got, want)
	}
}
