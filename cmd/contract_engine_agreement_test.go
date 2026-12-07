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
// own, never as agreement. Every disagreement on the head is listed by case in the engine's
// oracle/agreement/known_gaps.json with its class: the list only shrinks (a listed case that
// agrees fails the test, so its line is deleted with the fix), and a disagreement not listed
// fails, so no new gap or defect can land.
//
// A pull request runs a stratified subset: the fewest cases that hold every model, every chip and
// every value of every factor (BLIS_AGREEMENT_FULL=1 runs every case, nightly).

var updateAgreementGaps = flag.Bool("update-agreement-gaps", false, "rewrite each engine's oracle/agreement/known_gaps.json from a full run")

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
// or of device memory: the start-up oracle does not run either.
var beyondDepth = regexp.MustCompile(`does not divide the \d+ KV heads|is not divisible by tensor_parallel_size|` +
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
	dir := filepath.Join("..", "engines", engine, "oracle", "agreement")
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
// chip and every value of every layout factor and engine option.
func agreementSubset(cases []agreementCase) []agreementCase {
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
	raw, err := json.Marshal(c.Engine)
	if err != nil {
		return "", err
	}
	var engineBlock map[string]any
	if err := json.Unmarshal([]byte(strings.ReplaceAll(string(raw), "<models>/", "")), &engineBlock); err != nil {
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
func blisVerdict(blis, dir string, engine string, c agreementCase, gpn int) (bool, string, []byte) {
	doc, err := agreementScenario(engine, c, gpn)
	if err != nil {
		return false, "writing the scenario: " + err.Error(), nil
	}
	file := c.Name + ".yaml"
	if err := os.WriteFile(filepath.Join(dir, file), []byte(doc), 0o644); err != nil {
		return false, "writing the scenario: " + err.Error(), nil
	}
	defer func() { _ = os.Remove(filepath.Join(dir, file)) }()
	cmd := exec.Command(blis, "run", "--scenarios", dir, "--scenario", file, "--rate", "4", "--num-requests", "1",
		"--prompt-tokens", "64", "--output-tokens", "2")
	var out, errBuf bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &errBuf
	if err := cmd.Run(); err != nil {
		return false, refusalReason(errBuf.String()), nil
	}
	if m := matrixEngineRefused.FindStringSubmatch(errBuf.String()); m != nil {
		return false, m[1], nil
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
	selected := cases.Cases
	if os.Getenv("BLIS_AGREEMENT_FULL") != "1" && !*updateAgreementGaps {
		selected = agreementSubset(cases.Cases)
	}
	blis, dir := builtBlis(t), t.TempDir()
	results := make([]agreementOutcome, len(selected))
	next := make(chan int)
	var wg sync.WaitGroup
	for w := 0; w < clusterMatrixWorkers(t); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range next {
				c := selected[i]
				ok, cause, res := blisVerdict(blis, dir, engine, c, cases.Chips[c.Chip].GPUsPerNode)
				results[i] = agreementOutcome{c, ok, cause, res}
			}
		}()
	}
	for i := range selected {
		next <- i
	}
	close(next)
	wg.Wait()
	r := &agreementRun{cases: cases, verdicts: verdicts, rec: rec, selected: selected, outcomes: results}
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

func agreementGapsPath(engine string) string {
	return filepath.Join("..", "engines", engine, "oracle", "agreement", "known_gaps.json")
}

// readAgreementGaps is the engine's list of known disagreements, by case (or "model:<name>").
func readAgreementGaps(t *testing.T, engine string) map[string]agreementGap {
	t.Helper()
	known := map[string]agreementGap{}
	b, err := os.ReadFile(agreementGapsPath(engine))
	if err != nil {
		return known
	}
	var list []agreementGap
	if err := json.Unmarshal(b, &list); err != nil {
		t.Fatal(err)
	}
	for _, g := range list {
		known[g.Case] = g
	}
	return known
}

type agreementGap struct {
	Case   string `json:"case"`
	Class  string `json:"class"`
	Engine string `json:"engine_verdict"`
	BLIS   string `json:"blis_verdict"`
}

func TestEngineAgreement(t *testing.T) {
	if testing.Short() {
		t.Skip("runs blis on each case of the engine-agreement space")
	}
	for _, engine := range []string{"sglang", "vllm"} {
		t.Run(engine, func(t *testing.T) { runEngineAgreement(t, engine) })
	}
}

func runEngineAgreement(t *testing.T, engine string) {
	run := agreementOutcomes(t, engine)
	cases, verdicts, rec, selected, results := run.cases, run.verdicts, run.rec, run.selected, run.outcomes
	// Enrolment: every catalog model (a separate drafter beside a target) has a recorded verdict.
	enrolled := map[string]bool{}
	for _, c := range cases.Cases {
		if v, ok := verdicts[c.Name]; ok && v.InputMissing == "" {
			enrolled[c.Model] = true
			if c.Drafter != "" {
				enrolled[c.Drafter] = true
			}
		}
	}
	known := readAgreementGaps(t, engine)
	for _, m := range matrixCatalogModels(t) {
		key := "model:" + m
		_, listed := known[key]
		switch {
		case !enrolled[m] && !listed && !*updateAgreementGaps:
			t.Errorf("%s: the catalog model has no recorded %s verdict (no configuration: %v)", m, engine, contains(rec.Provenance.NoConfiguration, m))
		case enrolled[m] && listed && !*updateAgreementGaps:
			t.Errorf("%s: listed as unenrolled in known_gaps.json, now has verdicts: delete its line", m)
		}
	}

	counts := map[string]int{}
	var found []agreementGap
	for _, m := range matrixCatalogModels(t) {
		if !enrolled[m] {
			found = append(found, agreementGap{Case: "model:" + m, Class: agreeNoVerdict, Engine: "no recorded verdict", BLIS: "-"})
		}
	}
	for _, r := range results {
		v, ok := verdicts[r.c.Name]
		class := classifyAgreement(v, ok, r.accepted, r.cause)
		counts[class]++
		if class == agreeSame {
			if _, listed := known[r.c.Name]; listed && !*updateAgreementGaps {
				t.Errorf("%s: listed as %s in known_gaps.json, now agrees: delete its line", r.c.Name, known[r.c.Name].Class)
			}
			continue
		}
		ev := "accepted"
		if v.InputMissing != "" {
			ev = "no verdict: " + v.InputMissing
		} else if !v.Accepted {
			ev = "refused: " + v.Message
		}
		bv := "accepted"
		if !r.accepted {
			bv = "refused: " + r.cause
		}
		g := agreementGap{Case: r.c.Name, Class: class, Engine: ev, BLIS: bv}
		found = append(found, g)
		if k, listed := known[r.c.Name]; !*updateAgreementGaps && (!listed || k.Class != class) {
			t.Errorf("%s (%s on %s, %+v, engine block %v): %s\n  %s: %s\n  BLIS: %s", r.c.Name, r.c.Model, r.c.Chip, r.c.Layout, r.c.Engine,
				class, engine, ev, bv)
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
		gapsPath := agreementGapsPath(engine)
		sort.Slice(found, func(i, j int) bool { return found[i].Case < found[j].Case })
		b, err := json.MarshalIndent(found, "", " ")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(gapsPath, append(b, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}
