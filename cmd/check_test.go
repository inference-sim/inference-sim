package cmd

// blis run --check and blis replay --check (#3012): the start-up's verdict without a simulated
// step. The parity legs of the engine-agreement and cluster-matrix harnesses (checkParity) hold
// --check to the full run's verdict and first refusal text on every case they run; the tests here
// hold the exit status, the document's shape, that no step runs, and replay.

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

// checkParityEnv, set to 1, makes the engine-agreement and cluster-matrix harnesses run each case a
// second time with --check.
const checkParityEnv = "BLIS_CHECK_PARITY"

// checkParity is the --check leg of a harness that runs blis on each of its cases: the tally of
// cases, identical verdicts and identical refusal texts, and each disagreement.
type checkParity struct {
	mu                     sync.Mutex
	cases, verdicts, texts int
	runtimeOnly            []string
	disagreements          []string
}

// newCheckParity is the leg when checkParityEnv is 1, nil otherwise.
func newCheckParity() *checkParity {
	if os.Getenv(checkParityEnv) != "1" {
		return nil
	}
	return &checkParity{}
}

// checkRun is what `blis <verb> --check` printed and its exit status.
type checkRun struct {
	doc    checkDocument
	raw    string
	stderr string
	exit   int
}

// runCheckLeg runs `blis <args with --check after the verb>`.
func runCheckLeg(blis string, args []string) (checkRun, error) {
	withCheck := append([]string{args[0], "--check"}, args[1:]...)
	c := exec.Command(blis, withCheck...)
	var out, errBuf bytes.Buffer
	c.Stdout, c.Stderr = &out, &errBuf
	err := c.Run()
	r := checkRun{raw: out.String(), stderr: errBuf.String()}
	var exit *exec.ExitError
	switch {
	case err == nil:
	case errors.As(err, &exit):
		r.exit = exit.ExitCode()
	default:
		return r, err
	}
	if err := strictCheckDocument(out.Bytes(), &r.doc); err != nil {
		return r, fmt.Errorf("stdout is not one check document: %v: %q", err, out.String())
	}
	return r, nil
}

// strictCheckDocument decodes stdout as exactly one check document with exactly its three keys.
func strictCheckDocument(b []byte, doc *checkDocument) error {
	var keys map[string]json.RawMessage
	if err := json.Unmarshal(b, &keys); err != nil {
		return err
	}
	var names []string
	for k, v := range keys {
		names = append(names, k)
		if string(v) == "null" {
			return fmt.Errorf("%s is null", k)
		}
	}
	sort.Strings(names)
	if strings.Join(names, ",") != "refusals,valid,warnings" {
		return fmt.Errorf("keys %v, want refusals, valid, warnings", names)
	}
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(doc); err != nil {
		return err
	}
	if dec.More() {
		return errors.New("more than one document")
	}
	return nil
}

// fatalMessage is the message of the last fatal line of a stderr, as the run logged it (logrus's
// text form, unquoted), or "".
var fatalLine = regexp.MustCompile(`(?m)^time="[^"]*" level=fatal msg=("(?:[^"\\]|\\.)*"|\S*)`)

func fatalMessage(stderr string) string {
	all := fatalLine.FindAllStringSubmatch(stderr, -1)
	if len(all) == 0 {
		return ""
	}
	m := all[len(all)-1][1]
	if s, err := strconv.Unquote(m); err == nil {
		return s
	}
	return m
}

// leg runs the case with --check and compares it with the full run: fullErr and fullStderr are the
// full run's, runtime the refusal a full run reports only while it runs (an engine refusing a
// request), "" when it reported none.
func (p *checkParity) leg(name, blis string, args []string, fullErr error, fullStderr, runtime string) {
	if p == nil {
		return
	}
	r, err := runCheckLeg(blis, args)
	p.mu.Lock()
	defer p.mu.Unlock()
	p.cases++
	if err != nil {
		p.disagreements = append(p.disagreements, fmt.Sprintf("%s: %v", name, err))
		return
	}
	fullValid := fullErr == nil
	switch {
	case fullValid && runtime != "":
		// A rule that acts only during the run: --check cannot see it (#3012, Limits).
		if r.doc.Valid {
			p.verdicts++
			p.runtimeOnly = append(p.runtimeOnly, name+": "+runtime)
			return
		}
	case fullValid == r.doc.Valid:
		p.verdicts++
	}
	if fullValid != r.doc.Valid {
		p.disagreements = append(p.disagreements, fmt.Sprintf("%s: the full run valid=%v, --check valid=%v (exit %d): %v",
			name, fullValid, r.doc.Valid, r.exit, r.doc.Refusals))
		return
	}
	if fullValid {
		if r.exit != checkExitValid || len(r.doc.Refusals) != 0 {
			p.disagreements = append(p.disagreements, fmt.Sprintf("%s: a valid check exits %d with refusals %v", name, r.exit, r.doc.Refusals))
		}
		return
	}
	want := fatalMessage(fullStderr)
	if len(r.doc.Refusals) == 1 && r.doc.Refusals[0] == want && want != "" {
		p.texts++
	} else {
		p.disagreements = append(p.disagreements, fmt.Sprintf("%s: refusal text differs\n  run:     %q\n  --check: %q", name, want, r.doc.Refusals))
	}
	if r.exit != checkExitRefused && r.exit != checkExitCouldNotRun {
		p.disagreements = append(p.disagreements, fmt.Sprintf("%s: a refused check exits %d", name, r.exit))
	}
}

// report fails the test on each disagreement and logs the tally.
func (p *checkParity) report(t *testing.T, harness string) {
	t.Helper()
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	t.Logf("%s --check parity: %d cases, %d identical verdicts, %d identical refusal texts, %d runtime-only refusals",
		harness, p.cases, p.verdicts, p.texts, len(p.runtimeOnly))
	for _, n := range p.runtimeOnly {
		t.Logf("runtime-only (not visible to --check): %s", n)
	}
	for _, d := range p.disagreements {
		t.Errorf("--check disagrees with the run: %s", d)
	}
	if p.cases == 0 {
		t.Errorf("non-vacuity: %s ran no --check leg", harness)
	}
}

// The exit status and the document: 0 valid, 1 refused with the full run's message, 2 could not
// run (as `blis schema validate`), and the warnings the full run logs. Each refusal stage is one
// case: the scenario's model, the kernel's memory fit, the MegaMoE lowering, the pool-topology gate
// and a flag value. Also compare the input errors a full run raises after its loop.
// Usage and an unreadable file exit 2.
func TestRunCheck_ExitStatusAndDocument(t *testing.T) {
	if testing.Short() {
		t.Skip("runs the blis binary")
	}
	blis, dir := builtBlis(t), t.TempDir()
	write := func(name, model, chip, parallel, engine string) {
		doc := fmt.Sprintf(`kind: Scenario
name: %s
engine: {kind: vllm}
model: %s
coefficients: [cost-model-primitives, cost-model-collectives, cost-model-host-overheads, cost-model-attention, cost-model-recurrent, cost-model-memory, cost-model-fabric]
cluster:
  hardware: %s
  fabric: ib-800g
  nodes: 1
  gpus_per_node: 8
---
kind: Deployment
name: %s
pools:
  - role: colocated
    nodes: 1
    parallel: %s
%s`, name, model, chip, name, parallel, engine)
		if err := os.WriteFile(filepath.Join(dir, name+".yaml"), []byte(doc), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("unknown-model", "no-such-model", "b300", "{tp: 1, pp: 1, dp: 1}", "")
	write("does-not-fit", "llama-3.1-70b-instruct", "h100", "{tp: 1, pp: 1, dp: 1}", "")
	write("megamoe-no-ep", "kimi-k3", "b300", "{tp: 8, pp: 1, dp: 1, enable_expert_parallel: false}", "    engine:\n      moe_backend: deep_gemm_mega_moe\n")
	// Two refusals of the cluster's own start-up (ClusterSimulator.Run before its first event),
	// each a variant of the example scenario: construction's recorded refusal (startupErr) and
	// the gateway's start.
	base, err := os.ReadFile("../examplescenarios/gpt-oss-120b-h100-fp4-vllm-tp2.yaml")
	if err != nil {
		t.Fatal(err)
	}
	variant := func(name, doc string) {
		if err := os.WriteFile(filepath.Join(dir, name+".yaml"), []byte(doc), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	variant("collector-window", strings.Replace(string(base), "kind: Deployment\n",
		"kind: Deployment\ncontrol_loops:\n  autoscaler:\n    interval_us: 1000000\n    collector_window_size: -1\n", 1))
	variant("unknown-router-plugin", string(base)+"\nrouter:\n  endpoint_picker_config: router/bad.yaml\n")
	b60Doc, err := os.ReadFile("../examplescenarios/qwen3-8b-b60-vllm-tp2.yaml")
	if err != nil {
		t.Fatal(err)
	}
	header, pool, found := strings.Cut(string(b60Doc), "\npools:\n")
	if !found {
		t.Fatal("B60 example is missing pools")
	}
	extendedB60 := strings.NewReplacer(
		"block_size: 64", "block_size: 32",
		"max_num_batched_tokens: 2048", "max_num_batched_tokens: 8192",
		"max_num_seqs: 16", "max_num_seqs: 32",
		"max_model_len: 9216", "max_model_len: 12288",
	).Replace(string(b60Doc))
	variant("b60-explicit-low-util", extendedB60+"      gpu_memory_utilization: 0.15\n")
	variant("b60-insufficient-kv", strings.Replace(extendedB60, "kv_cache_memory_bytes: 13037469696", "kv_cache_memory_bytes: 67108864", 1))
	autoB60 := strings.Replace(string(b60Doc), "      kv_cache_memory_bytes: 13037469696\n", "", 1)
	for _, tp := range []int{1, 2, 4} {
		config := strings.NewReplacer("gpus_per_node: 2", fmt.Sprintf("gpus_per_node: %d", tp),
			"tp: 2,", fmt.Sprintf("tp: %d,", tp)).Replace(autoB60)
		if tp == 4 {
			config = strings.Replace(config, "max_num_batched_tokens: 2048", "max_num_batched_tokens: 8192", 1)
		}
		variant(fmt.Sprintf("b60-auto-tp%d", tp), config)
	}
	variant("b60-auto-insufficient", autoB60+"      gpu_memory_utilization: 0.15\n")
	variant("b60-auto-extensible", autoB60+"      enable_extensible_kv_cache: true\n")
	variant("b60-explicit-zero", autoB60+"      kv_cache_memory_bytes: 0\n")
	variant("b60-pd", strings.Replace(header, "gpus_per_node: 2", "gpus_per_node: 2\n  fabric: ib-800g", 1)+
		"\npd_transfer: {connector: NixlConnector}\npools:\n"+
		strings.Replace(pool, "role: colocated", "role: prefill\n    gpu_placements: [{node: 0, gpu: 0}]", 1)+
		strings.Replace(pool, "role: colocated", "role: decode\n    gpu_placements: [{node: 0, gpu: 1}]", 1))
	if err := os.MkdirAll(filepath.Join(dir, "router"), 0o755); err != nil {
		t.Fatal(err)
	}
	variant(filepath.Join("router", "bad"), `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: no-such-plugin-type
- type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: no-such-plugin-type
  - pluginRef: max-score-picker
`)
	const multimodal = `version: "2"
aggregate_rate: 5
num_requests: 2
clients:
  - id: mm
    slo_class: batch
    rate_fraction: 1
    arrival: {process: poisson}
    input_distribution: {type: constant, params: {value: 128}}
    output_distribution: {type: constant, params: {value: 16}}
    multimodal:
      text_distribution: {type: %s, params: {value: 128}}
`
	variant("bad-sampler", fmt.Sprintf(multimodal, "bogus"))
	variant("sampler", fmt.Sprintf(multimodal, "constant"))
	variant("warmup", closedLoopSpecBody("warmup_requests: 5\n"))
	variant("long-warmup", closedLoopSpecBody(fmt.Sprintf("warmup_requests: %d\n", checkGeneratorRequests)))
	variant("open-warmup", "version: \"2\"\naggregate_rate: 5\nnum_requests: 4\nwarmup_requests: 4\nclients:\n"+
		capClient("open", "standard", 1, 128, 16, ""))
	variant("mixed-warmup", closedLoopSpecBody("aggregate_rate: 5\nwarmup_requests: 30\n")+
		capClient("multi", "standard", 1, 128, 16, "    reasoning:\n      multi_turn: {max_rounds: 3, think_time_us: 1000}\n"))
	warmup := filepath.Join(dir, "warmup.yaml")
	missingResult := filepath.Join(dir, "missing", "result.json")
	blocked := filepath.Join(dir, "blocked")
	if err := os.Mkdir(blocked+".csv", 0o755); err != nil {
		t.Fatal(err)
	}
	linked := filepath.Join(dir, "linked")
	if err := os.Symlink(filepath.Join("missing", "header"), linked+".yaml"); err != nil {
		t.Fatal(err)
	}
	example := []string{"--scenarios", "../examplescenarios", "--scenario", "gpt-oss-120b-h100-fp4-vllm-tp2.yaml"}
	in := func(name string) []string { return []string{"--scenarios", dir, "--scenario", name + ".yaml"} }
	with := func(base []string, rest ...string) []string { return append(append([]string{"run"}, base...), rest...) }
	for _, tc := range []struct {
		name     string
		args     []string
		exit     int
		refusal  string // a substring of the refusal; the full run's message is compared whole
		fullRuns bool   // the full run refuses with the same message
	}{
		{"valid", with(example, "--num-requests", "2"), 0, "", true},
		{"B60 extended settings with explicit KV overriding low utilization", with(in("b60-explicit-low-util"), "--num-requests", "2"), 0, "", true},
		{"B60 extended context needs enough KV capacity", with(in("b60-insufficient-kv")), 1, "max seq len (12288)", true},
		{"B60 estimated TP1", with(in("b60-auto-tp1"), "--num-requests", "2"), 0, "", true},
		{"B60 estimated TP2", with(in("b60-auto-tp2")), 0, "", false},
		{"B60 estimated TP4 off-track batch", with(in("b60-auto-tp4")), 0, "", false},
		{"B60 estimated budget cannot fit", with(in("b60-auto-insufficient")), 1, "B60 estimate:", true},
		{"B60 refuses extensible KV", with(in("b60-auto-extensible")), 1, "only supported on CUDA and ROCm", true},
		{"B60 refuses zero explicit budget", with(in("b60-explicit-zero")), 1, "kv_cache_memory_bytes", true},
		{"B60 refuses P/D", with(in("b60-pd"), "--num-instances", "2", "--prefill-instances", "1", "--decode-instances", "1"), 1, "P/D disaggregation is not supported", true},
		{"adopt: the scenario's model", with(in("unknown-model")), 1, `model "no-such-model" is not in the data in use`, true},
		{"kernel: the memory fit", with(in("does-not-fit")), 1, "does not fit", true},
		{"lowering: MegaMoE", with(in("megamoe-no-ep")), 1, "Kimi K3 MegaMoE requires expert parallel", true},
		{"gate: the pool topology", with(example, "--prefill-instances", "1"), 1, "Invalid PD pool topology", true},
		{"flag value", with(example, "--prefill-instances", "-1"), 1, "--prefill-instances must be >= 0", true},
		{"cluster start-up: construction's refusal", with(in("collector-window"), "--num-requests", "2"), 1,
			"Simulation failed: autoscaler collector_window_size must be >= 0, got -1", true},
		{"cluster start-up: the gateway's start", with(in("unknown-router-plugin"), "--num-requests", "2"), 1,
			"Simulation failed: gateway: llm-d router", true},
		{"sampler", with(example, "--workload-spec", filepath.Join(dir, "bad-sampler.yaml")), 1, `unknown distribution type "bogus"`, true},
		{"valid sampler", with(example, "--workload-spec", filepath.Join(dir, "sampler.yaml")), 0, "", true},
		{"open loop before warmup cap", with(example, "--workload-spec", filepath.Join(dir, "open-warmup.yaml")), 1,
			"no client states a concurrency", true},
		{"mixed clients before warmup cap", with(example, "--workload-spec", filepath.Join(dir, "mixed-warmup.yaml")), 1,
			"concurrency clients and multi-turn clients cannot be mixed", true},
		{"warmup exceeds cap", with(example, "--workload-spec", warmup, "--num-requests", "4"), 1, "warmup_requests 5: the run is limited to 4", true},
		{"warmup equals cap", with(example, "--workload-spec", warmup, "--num-requests", "5"), 1, "none is left after the warm-up", true},
		{"warmup covers cap even with a horizon", with(example, "--workload-spec", warmup, "--num-requests", "5", "--horizon", "1"), 1,
			"none is left after the warm-up", true},
		{"warmup leaves one", with(example, "--workload-spec", warmup, "--num-requests", "6"), 0, "", true},
		{"warmup uses the full run cap", with(example, "--workload-spec", filepath.Join(dir, "long-warmup.yaml"),
			"--num-requests", strconv.Itoa(checkGeneratorRequests+1)), 0, "", false},
		{"warmup with horizon only", with(example, "--workload-spec", warmup, "--num-requests", "0", "--horizon", "1000000"), 0, "", true},
		{"fitness weights", with(example, "--num-requests", "2", "--fitness-weights", "bogus"), 1, "Invalid fitness weights", true},
		{"fitness metric", with(example, "--num-requests", "2", "--fitness-weights", "bogus:1"), 1, "unknown fitness metric key", true},
		{"valid weights", with(example, "--num-requests", "2", "--fitness-weights", "throughput:1"), 0, "", true},
		{"result output", with(example, "--num-requests", "2", "--output", missingResult), 1, "--output " + missingResult, true},
		{"fitness before result", with(example, "--num-requests", "2", "--fitness-weights", "bogus", "--output", missingResult), 1,
			"Invalid fitness weights", true},
		{"trace before result", with(example, "--num-requests", "2", "--trace-output", filepath.Join(dir, "missing", "t"),
			"--output", missingResult), 1, "Trace export failed: writing trace header", true},
		{"trace header", with(example, "--num-requests", "2", "--trace-output", filepath.Join(dir, "missing", "t")), 1,
			"Trace export failed: writing trace header", true},
		{"trace data before fitness", with(example, "--num-requests", "2", "--trace-output", blocked, "--fitness-weights", "bogus"), 1,
			"Trace export failed: creating trace data file", true},
		{"trace link to missing directory", with(example, "--num-requests", "2", "--trace-output", linked), 1,
			"Trace export failed: writing trace header", true},
		{"usage: an unknown flag", with(example, "--no-such-flag"), 2, "unknown flag: --no-such-flag", false},
		{"usage: replications", with(example, "--replications", "5"), 2, "does not take replications", false},
		{"usage: replications below the interval's minimum", with(example, "--replications", "3"), 2, "does not take replications", false},
		{"usage: no --scenario", []string{"run", "--scenarios", "../examplescenarios"}, 2, "blis run requires --scenario", true},
		{"usage: a log level", with(example, "--log", "bogus"), 2, "Invalid log level: bogus", true},
		{"could not read the scenario", with([]string{"--scenarios", dir, "--scenario", "absent.yaml"}), 2, "no such file or directory", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, err := runCheckLeg(blis, tc.args)
			if err != nil {
				t.Fatal(err)
			}
			if r.exit != tc.exit {
				t.Fatalf("exit %d, want %d: %s\n%s", r.exit, tc.exit, r.raw, lastLines(r.stderr, 5))
			}
			if r.doc.Valid != (tc.exit == 0) {
				t.Fatalf("valid=%v at exit %d", r.doc.Valid, r.exit)
			}
			if tc.exit == 0 {
				if len(r.doc.Refusals) != 0 {
					t.Fatalf("a valid check has refusals %v", r.doc.Refusals)
				}
				if strings.HasPrefix(tc.name, "B60 estimated") &&
					!strings.Contains(strings.Join(r.doc.Warnings, "\n"), "kv_cache_memory_bytes = estimated") {
					t.Fatalf("estimated KV provenance missing from warnings: %q", r.doc.Warnings)
				}
				if tc.name == "B60 estimated TP4 off-track batch" &&
					!strings.Contains(strings.Join(r.doc.Warnings, "\n"), "outside calibration track") {
					t.Fatalf("off-track KV estimate missing from warnings: %q", r.doc.Warnings)
				}
			} else if len(r.doc.Refusals) != 1 || !strings.Contains(r.doc.Refusals[0], tc.refusal) {
				t.Fatalf("refusals %q, want one containing %q", r.doc.Refusals, tc.refusal)
			}
			if !tc.fullRuns {
				return
			}
			full := exec.Command(blis, tc.args...)
			var out, errBuf bytes.Buffer
			full.Stdout, full.Stderr = &out, &errBuf
			fullErr := full.Run()
			if (fullErr == nil) != r.doc.Valid {
				t.Fatalf("the full run's error is %v, --check valid=%v", fullErr, r.doc.Valid)
			}
			if fullErr != nil {
				if want := fatalMessage(errBuf.String()); r.doc.Refusals[0] != want {
					t.Fatalf("refusal\n  run:     %q\n  --check: %q", want, r.doc.Refusals[0])
				}
				return
			}
			switch tc.name {
			case "B60 extended settings with explicit KV overriding low utilization":
				pm := memoryOf(t, out.String())["colocated"]
				if pm.PerGPU.KVPool != 13037469696 {
					t.Fatalf("explicit KV pool = %d, want exactly 13037469696 bytes", pm.PerGPU.KVPool)
				}
			case "B60 estimated TP1":
				pm := memoryOf(t, out.String())["colocated"]
				if pm.PerGPU.KVPool <= 0 || pm.PerGPU.ActivationPeak <= 0 || pm.PerGPU.EngineBuffers <= 0 ||
					pm.PerGPU.SlackBytes != 0 || pm.PerGPU.partsSum(pm.CUDAGraphInBudget) != pm.PerGPU.Budget {
					t.Fatalf("estimated memory breakdown does not account for the budget: %+v", pm.PerGPU)
				}
			}
			// The warnings are the ones the full run logs before its first step, in order: the
			// start-up's, then the skipped-rule findings.
			runWarnings := warningMessages(errBuf.String())
			if len(r.doc.Warnings) == 0 || len(r.doc.Warnings) > len(runWarnings) {
				t.Fatalf("--check warnings %q, the run's %q", r.doc.Warnings, runWarnings)
			}
			for i, w := range r.doc.Warnings {
				if runWarnings[i] != w {
					t.Fatalf("warning %d: --check %q, the run %q", i, w, runWarnings[i])
				}
			}
			skipped := 0
			for _, w := range runWarnings {
				if strings.HasPrefix(w, "skipped rule ") {
					skipped++
					if !contains(r.doc.Warnings, w) {
						t.Errorf("the run's %q is not in the check's warnings", w)
					}
				}
			}
			if tc.name == "valid" && skipped == 0 {
				t.Error("non-vacuity: the scenario's run logs no skipped rule")
			}
		})
	}
}

func TestRunCheck_LeavesTraceFilesUntouched(t *testing.T) {
	if testing.Short() {
		t.Skip("runs the blis binary")
	}
	dir := t.TempDir()
	prefix := filepath.Join(dir, "trace")
	if err := os.WriteFile(prefix+".yaml", []byte("original"), 0o600); err != nil {
		t.Fatal(err)
	}
	r, err := runCheckLeg(builtBlis(t), []string{"run", "--scenarios", "../examplescenarios",
		"--scenario", "gpt-oss-120b-h100-fp4-vllm-tp2.yaml", "--num-requests", "2", "--trace-output", prefix,
		"--output", filepath.Join(dir, "result.json")})
	if err != nil || r.exit != 0 || !r.doc.Valid {
		t.Fatalf("check of a writable prefix: %v, exit %d, %s", err, r.exit, r.raw)
	}
	if got, err := os.ReadFile(prefix + ".yaml"); err != nil || string(got) != "original" {
		t.Errorf("check changed the header: %q, %v", got, err)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 || entries[0].Name() != "trace.yaml" {
		t.Errorf("check should leave only the original header, got %v", entries)
	}
}

// warningMessages is the message of each warning line of a stderr, in order.
var warningLine = regexp.MustCompile(`(?m)^time="[^"]*" level=warning msg=("(?:[^"\\]|\\.)*"|\S*)`)

func warningMessages(stderr string) []string {
	var out []string
	for _, m := range warningLine.FindAllStringSubmatch(stderr, -1) {
		s, err := strconv.Unquote(m[1])
		if err != nil {
			s = m[1]
		}
		out = append(out, s)
	}
	return out
}

// --check runs no simulated step: with run's event loop replaced by a stub that panics
// (eventLoopStubEnv), a check of a valid scenario of 1e9 requests is valid, prints no Result and
// ends in under 10 s; the same leg without --check reaches the stub, so the stub is live.
func TestRunCheck_RunsNoSimulatedStep(t *testing.T) {
	if testing.Short() {
		t.Skip("re-execs the test binary")
	}
	args := []string{"--scenario", smallDenseScenario, "--rate", "10"}
	start := time.Now()
	out, errs, err := blisLegEnv(t, []string{eventLoopStubEnv + "=1"}, "run", append([]string{"--check", "--num-requests", "1000000000"}, args...)...)
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("--check: %v\n%s\n%s", err, out, lastLines(errs, 5))
	}
	if strings.Contains(errs, eventLoopStubPanic) {
		t.Fatal("--check called the event loop")
	}
	var doc checkDocument
	if err := strictCheckDocument([]byte(out), &doc); err != nil || !doc.Valid {
		t.Fatalf("stdout %q (%v), want one valid check document", out, err)
	}
	if elapsed >= 10*time.Second {
		t.Fatalf("a check of 1e9 requests took %v, want under 10 s", elapsed)
	}
	t.Logf("a check of 1e9 requests: %v", elapsed)
	_, errs, err = blisLegEnv(t, []string{eventLoopStubEnv + "=1"}, "run", append([]string{"--num-requests", "2"}, args...)...)
	if err == nil || !strings.Contains(errs, eventLoopStubPanic) {
		t.Fatalf("control: the full run did not reach the stubbed event loop (%v)", err)
	}
}

// replay --check on the byte gate's replay fixture: valid, with the skipped-rule findings a full
// replay now logs as a run does, and no step; a refused replay states the full replay's refusal.
func TestReplayCheck_Fixtures(t *testing.T) {
	if testing.Short() {
		t.Skip("runs the blis binary")
	}
	blis := builtBlis(t)
	trace := []string{"--trace-header", "../testdata/bytegate/trace/moe-prefix.yaml", "--trace-data", "../testdata/bytegate/trace/moe-prefix.csv"}
	base := append([]string{"replay", "--scenarios", "../testdata/bytegate/scenarios", "--seed", "21"}, trace...)
	resultPath := filepath.Join(t.TempDir(), "result.json")
	if err := os.WriteFile(resultPath, []byte("original"), 0o600); err != nil {
		t.Fatal(err)
	}
	// A trace whose recorded router names a plugin type the router does not register: the cluster's
	// gateway refuses it when the replay starts, before its first event.
	header, err := os.ReadFile("../testdata/bytegate/trace/moe-prefix.yaml")
	if err != nil {
		t.Fatal(err)
	}
	const badRouter = `    - "--config-text=apiVersion: llm-d.ai/v1\nkind: EndpointPickerConfig\nplugins:\n- type: no-such-plugin-type\n- type: max-score-picker\nschedulingProfiles:\n- name: default\n  plugins:\n  - pluginRef: no-such-plugin-type\n  - pluginRef: max-score-picker\n"` + "\n"
	badHeader := filepath.Join(t.TempDir(), "bad-router.yaml")
	if err := os.WriteFile(badHeader, []byte(strings.Replace(string(header), "    - --endpoint-target-ports=8000\n",
		"    - --endpoint-target-ports=8000\n"+badRouter, 1)), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name string
		args []string
		exit int
	}{
		{"refused: the gateway's start", []string{"replay", "--scenarios", "../testdata/bytegate/scenarios", "--seed", "21",
			"--trace-header", badHeader, "--trace-data", "../testdata/bytegate/trace/moe-prefix.csv",
			"--scenario", "gpt-oss-120b-h100-fp4-vllm-tp2.yaml", "--num-instances", "2"}, 1},
		{"valid", append(append([]string{}, base...), "--scenario", "gpt-oss-120b-h100-fp4-vllm-tp2.yaml",
			"--num-instances", "2", "--output", resultPath), 0},
		{"refused: trace output", append(append([]string{}, base...), "--scenario", "gpt-oss-120b-h100-fp4-vllm-tp2.yaml",
			"--num-instances", "2", "--trace-output", filepath.Join(t.TempDir(), "missing", "t")), 1},
		{"refused: result output", append(append([]string{}, base...), "--scenario", "gpt-oss-120b-h100-fp4-vllm-tp2.yaml",
			"--num-instances", "2", "--output", filepath.Join(t.TempDir(), "missing", "result.json")), 1},
		{"refused: result before trace", append(append([]string{}, base...), "--scenario", "gpt-oss-120b-h100-fp4-vllm-tp2.yaml",
			"--num-instances", "2", "--output", t.TempDir(), "--trace-output", filepath.Join(t.TempDir(), "missing", "t")), 1},
		{"refused: the pool topology", append(append([]string{}, base...), "--scenario", "gpt-oss-120b-h100-fp4-vllm-tp2.yaml", "--prefill-instances", "1"), 1},
		{"could not run: the trace", []string{"replay", "--scenarios", "../testdata/bytegate/scenarios", "--scenario", "gpt-oss-120b-h100-fp4-vllm-tp2.yaml",
			"--trace-header", filepath.Join(t.TempDir(), "absent.yaml"), "--trace-data", filepath.Join(t.TempDir(), "absent.csv")}, 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, err := runCheckLeg(blis, tc.args)
			if err != nil {
				t.Fatal(err)
			}
			if r.exit != tc.exit || r.doc.Valid != (tc.exit == 0) {
				t.Fatalf("exit %d valid=%v, want exit %d: %s\n%s", r.exit, r.doc.Valid, tc.exit, r.raw, lastLines(r.stderr, 5))
			}
			if tc.exit == 0 {
				if got, err := os.ReadFile(resultPath); err != nil || string(got) != "original" {
					t.Fatalf("check changed the Result file: %q, %v", got, err)
				}
			}
			full := exec.Command(blis, tc.args...)
			var out, errBuf bytes.Buffer
			full.Stdout, full.Stderr = &out, &errBuf
			fullErr := full.Run()
			if (fullErr == nil) != r.doc.Valid {
				t.Fatalf("the full replay's error is %v, --check valid=%v", fullErr, r.doc.Valid)
			}
			if fullErr != nil {
				if want := fatalMessage(errBuf.String()); len(r.doc.Refusals) != 1 || r.doc.Refusals[0] != want {
					t.Fatalf("refusal\n  replay:  %q\n  --check: %q", want, r.doc.Refusals)
				}
				return
			}
			skipped := 0
			for _, w := range warningMessages(errBuf.String()) {
				if strings.HasPrefix(w, "skipped rule ") {
					skipped++
					if !contains(r.doc.Warnings, w) {
						t.Errorf("the full replay's %q is not in the check's warnings %q", w, r.doc.Warnings)
					}
				}
			}
			if skipped == 0 {
				t.Error("the full replay logs no skipped rule; it logs the findings its Result records, as run does")
			}
		})
	}
	// No step: the replay leg with the event loop stubbed out is valid.
	out, errs, err := blisLegEnv(t, []string{eventLoopStubEnv + "=1"}, "replay", append([]string{"--check", "--scenario", smallDenseScenario,
		"--num-instances", "2", "--seed", "21"}, trace...)...)
	var doc checkDocument
	if err != nil || strings.Contains(errs, eventLoopStubPanic) || strictCheckDocument([]byte(out), &doc) != nil || !doc.Valid {
		t.Fatalf("replay --check with the event loop stubbed: %v %q\n%s", err, out, lastLines(errs, 5))
	}
}
