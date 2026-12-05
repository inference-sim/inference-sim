package cmd

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/fields"
	"github.com/inference-sim/inference-sim/substrate/load"
)

func sglangTestSpec(t *testing.T, scenario string) (engine.Spec, *load.Data) {
	t.Helper()
	path, err := filepath.Abs(filepath.Join("..", "testdata", "kernel", "sglang", scenario))
	if err != nil {
		t.Fatal(err)
	}
	data, err := load.Open(load.Options{Catalog: testCatalogDir(), Registry: testRegistryDir()})
	if err != nil {
		t.Fatal(err)
	}
	return engine.Spec{Kind: engineKindSGLang, UpstreamVersion: "1.0.0+c4af57ff93f3", Roots: contractRoots(path), Seed: 1}, data
}

// A SGLang scenario selects the sglang engine, which builds over the run's data, reports its own
// field list (the h200 recipe's fields classified), and runs a request through the engine
// contract: schedule a prefill, price it, finish the request.
func TestSGLangScenarioRunsEndToEnd(t *testing.T) {
	spec, data := sglangTestSpec(t, "glm-5-h200-fp8-sglang-tp8.yaml")
	ref, err := selectEngine(spec.Roots["scenario"])
	if err != nil || ref.Kind != "sglang" || ref.Version != "1.0.0+c4af57ff93f3" {
		t.Fatalf("selectEngine = %v, %v", ref, err)
	}
	e, err := newContractEngine(spec, data)
	if err != nil {
		t.Fatalf("building the engine: %v", err)
	}
	status := map[string]fields.Status{}
	for _, f := range e.Fields().Fields {
		status[f.Name] = f.Status
	}
	// SGLang main removed enable_flashinfer_allreduce_fusion for flashinfer_allreduce_fusion_backend,
	// which a recipe leaves at its default. The list names the removed flag only so that a run recorded on an
	// older release is read with a named substitution; it is never a modelled field of this release.
	if status["mem_fraction_static"] != fields.StatusModelled {
		t.Errorf("the recipe's field mem_fraction_static is not classified modelled: %v", status["mem_fraction_static"])
	}
	if st, ok := status["enable_flashinfer_allreduce_fusion"]; ok && st == fields.StatusModelled {
		t.Error("the field list models enable_flashinfer_allreduce_fusion, which SGLang main removed")
	}
	if status["flashinfer_allreduce_fusion_backend"] == "" {
		t.Error("the field list does not name flashinfer_allreduce_fusion_backend")
	}
	if err := e.Add(engine.Request{ID: "a", Prompt: make([]int32, 1000), Output: []int32{5, 6, 7, 8}}, 0); err != nil {
		t.Fatal(err)
	}
	b, err := e.Schedule(0)
	if err != nil {
		t.Fatal(err)
	}
	if b.Empty() || b.Tokens() != 1000 {
		t.Fatalf("first pass %+v, want the 1000-token prompt", b)
	}
	if d := e.StepTime(b); d <= 0 {
		t.Errorf("step time %d, want a priced pass", d)
	} else {
		t.Logf("prefill of 1000 tokens: %d us", d)
	}
}

// blis run adopts an SGLang scenario: the Result names the sglang engine, every request completes,
// and a scenario that omits context_length (the catalog graph carries none) is refused by name.
func TestRunCmd_ASGLangScenarioRuns(t *testing.T) {
	for _, name := range []string{"glm-5-h200-fp8-sglang-tp8.yaml", "deepseek-r1-h200-fp8-sglang-tp8.yaml"} {
		t.Run(name, func(t *testing.T) { runSGLangScenario(t, name) })
	}
}

func TestSGLangExplicitGPUPlacement(t *testing.T) {
	const name = "glm-5-h200-fp8-sglang-tp8.yaml"
	dir := sglangScenarioCopy(t, name, func(body string) string {
		var devices []string
		for _, node := range []int{2, 0} {
			for gpu := range 8 {
				devices = append(devices, fmt.Sprintf("{node: %d, gpu: %d}", node, gpu))
			}
		}
		return strings.NewReplacer(
			"  nodes: 1\n", "  nodes: 3\n  fabric: ib-400g\n",
			"    nodes: 1\n", "    nodes: 2\n    gpu_placements: ["+strings.Join(devices, ", ")+"]\n",
		).Replace(body)
	})
	spec, data := sglangTestSpec(t, name)
	spec.Roots = contractRoots(filepath.Join(dir, name))
	spec.Replica = 1
	if _, err := newContractEngine(spec, data); err != nil {
		t.Fatalf("building the second explicitly placed SGLang replica: %v", err)
	}
	spec.Replica = 2
	if _, err := newContractEngine(spec, data); err == nil || !strings.Contains(err.Error(), "2 explicitly placed replicas") {
		t.Fatalf("building an unallocated SGLang replica: got %v, want explicit capacity refusal", err)
	}
	stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name,
		"--num-instances", "2", "--rate", "4", "--num-requests", "4", "--seed", "1")
	if err != nil || !completedIs(stdout, 4) {
		t.Fatalf("explicit SGLang CLI run: want 4 completed requests, got %v\n%s\n%s", err, lastLines(stderr, 5), lastLines(stdout, 5))
	}
}

func runSGLangScenario(t *testing.T, name string) {
	dir, err := filepath.Abs(filepath.Join("..", "testdata", "kernel", "sglang"))
	if err != nil {
		t.Fatal(err)
	}
	stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name,
		"--rate", "4", "--num-requests", "4", "--seed", "1")
	if err != nil {
		t.Fatalf("an SGLang scenario must run: %v\n%s", err, lastLines(stderr, 5))
	}
	if !completedIs(stdout, 4) {
		t.Errorf("want 4 completed requests; stdout:\n%s", stdout)
	}
	if !strings.Contains(stdout, `"kind": "sglang"`) && !strings.Contains(stdout, `kind: sglang`) {
		t.Errorf("the Result does not name the sglang engine")
	}
}

// sglangScenarioCopy copies the SGLang scenario name into a fresh directory with edit applied to
// its text, and returns the directory.
func sglangScenarioCopy(t *testing.T, name string, edit func(string) string) string {
	t.Helper()
	src, err := os.ReadFile(filepath.Join("..", "testdata", "kernel", "sglang", name))
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, name), []byte(edit(string(src))), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

func sglangResult(t *testing.T, stdout string) map[string]any {
	t.Helper()
	var doc map[string]any
	if err := json.Unmarshal([]byte(stdout), &doc); err != nil {
		t.Fatalf("the Result is not JSON: %v", err)
	}
	return doc
}

// A run of an SGLang scenario, and the replay of its exported trace, agree (INV-13), and the
// Result names the SGLang engine release, its module, SGLang's own kernel evidence, and the one
// gap that remains between the run and its scenario as a named substitution.
func TestSGLangRunAndReplayAreOneResult(t *testing.T) {
	const name = "deepseek-r1-h200-fp8-sglang-tp8.yaml"
	dir, err := filepath.Abs(filepath.Join("..", "testdata", "kernel", "sglang"))
	if err != nil {
		t.Fatal(err)
	}
	common := []string{"--scenarios", dir, "--scenario", name, "--seed", "1", "--horizon", "600000000"}
	prefix := filepath.Join(t.TempDir(), "trace")
	runOut, stderr, err := runKernelCLI(t, append([]string{"run", "--trace-output", prefix, "--rate", "4", "--num-requests", "6"}, common...)...)
	if err != nil {
		t.Fatalf("run: %v\n%s", err, lastLines(stderr, 5))
	}
	repOut, stderr, err := runKernelCLI(t, append([]string{"replay", "--trace-header", prefix + ".yaml", "--trace-data", prefix + ".csv"}, common...)...)
	if err != nil {
		t.Fatalf("replay: %v\n%s", err, lastLines(stderr, 5))
	}
	if a, b := inv13View(t, runOut), inv13View(t, repOut); a != b {
		t.Errorf("INV-13: the replay's Result differs from the run's")
	}
	for leg, out := range map[string]string{"run": runOut, "replay": repOut} {
		doc := sglangResult(t, out)
		eng, _ := doc["engine"].(map[string]any)
		if eng["kind"] != "sglang" || eng["version"] != "1.0.0+c4af57ff93f3" {
			t.Errorf("%s: Result engine = %v, want sglang 1.0.0+c4af57ff93f3", leg, eng)
		}
		reports, _ := doc["reports"].(map[string]any)
		kern, _ := reports["kernel"].(map[string]any)
		pool, _ := kern["colocated"].(map[string]any)
		subs, _ := pool["substitutions"].([]any)
		var named []string
		for _, s := range subs {
			named = append(named, fmt.Sprint(s.(map[string]any)["setting"]))
		}
		if slices.Contains(named, "host_side_facts") || slices.Contains(named, "host_overheads") {
			t.Errorf("%s: the Result names a vLLM-form twin the host no longer reads; substitutions: %v", leg, named)
		}
		raw, _ := json.Marshal(pool["assumptions"])
		if strings.Contains(string(raw), "vLLM v0.31.0's default (vllm/config") {
			t.Errorf("%s: the kernel evidence is the vLLM twin's, not SGLang's", leg)
		}
	}
}

// An SGLang pool's engine setting that SGLang's rules do not model is refused by name, and the
// run does not start.
func TestSGLangUnsupportedFlagIsRefusedByName(t *testing.T) {
	const name = "glm-5-h200-fp8-sglang-tp8.yaml"
	dir := sglangScenarioCopy(t, name, func(s string) string {
		return s + "      enable_hierarchical_cache_v9: true\n"
	})
	_, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name, "--rate", "4", "--num-requests", "2", "--seed", "1")
	if err == nil {
		t.Fatal("a run with an unknown SGLang engine setting must be refused")
	}
	if !strings.Contains(stderr, "enable_hierarchical_cache_v9") {
		t.Errorf("the refusal does not name the setting:\n%s", lastLines(stderr, 5))
	}
}

// stream_interval is read by the host (the tokens the API server holds before streaming them), so
// an SGLang pool's value must reach the run: a pool that states 10 and one that states nothing
// deliver tokens in different chunks.
func TestSGLangStreamIntervalReachesTheRun(t *testing.T) {
	const name = "deepseek-r1-h200-fp8-sglang-tp8.yaml"
	icl := func(edit func(string) string) float64 {
		dir := sglangScenarioCopy(t, name, edit)
		out, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name, "--rate", "4", "--num-requests", "6", "--seed", "1")
		if err != nil {
			t.Fatalf("run: %v\n%s", err, lastLines(stderr, 5))
		}
		m, _ := sglangResult(t, out)["metrics"].(map[string]any)
		v, _ := m["icl_mean_ms"].(map[string]any)
		f, _ := v["value"].(float64)
		return f
	}
	stated := icl(func(s string) string { return s })
	if !strings.Contains(sglangScenarioText(t, name), "stream_interval: 10") {
		t.Fatal("the fixture no longer states stream_interval: 10")
	}
	unstated := icl(func(s string) string { return strings.ReplaceAll(s, "stream_interval: 10", "") })
	if stated == unstated {
		t.Errorf("mean inter-chunk latency is %v with stream_interval 10 and without it: the pool's value never reached the host", stated)
	}
}

func sglangScenarioText(t *testing.T, name string) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("..", "testdata", "kernel", "sglang", name))
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// A Result's substrate and engine_module revisions are the simulator's own build for either
// engine: both engines are packages of its module; the router fork is the only other revision.
func TestResultRevisionsAreOneModuleAndTheRouterFork(t *testing.T) {
	saved := scenarioEngine
	defer func() { scenarioEngine = saved }()
	info := &debug.BuildInfo{
		Main: debug.Module{Version: "v0.19.0"},
		Deps: []*debug.Module{{Path: "github.com/llm-d/llm-d-router", Version: "v1.0.0",
			Replace: &debug.Module{Path: "github.com/inference-sim/llm-d-router", Version: "v1.0.0-blis.5"}}},
	}
	for _, kind := range []string{"vllm", "sglang"} {
		scenarioEngine = engineRef{Kind: kind}
		got := revisionsFrom(info)
		if got.Simulator != "v0.19.0" || got.Substrate != "v0.19.0" || got.EngineModule != "v0.19.0" || got.Router != "v1.0.0-blis.5" {
			t.Errorf("%s run revisions = %+v", kind, got)
		}
	}
}

// A file the scenario names relative to its own directory (here the router's endpoint-picker
// configuration, as the accuracy harness writes it beside every point's scenario) is found by an
// SGLang run, although the host adopts the scenario through a twin in another directory.
func TestSGLangScenarioFindsItsCompanionFiles(t *testing.T) {
	const name = "glm-5-h200-fp8-sglang-tp8.yaml"
	dir := sglangScenarioCopy(t, name, func(s string) string {
		return s + "\nrouter:\n  endpoint_picker_config: lb.epp.yaml\n"
	})
	// The router block belongs to the Deployment document, which is the last one.
	epp := `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: inflight-load-producer
- type: active-request-scorer
- type: max-score-picker
- type: single-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: active-request-scorer
    weight: 1
  - pluginRef: max-score-picker
`
	if err := os.WriteFile(filepath.Join(dir, "lb.epp.yaml"), []byte(epp), 0o644); err != nil {
		t.Fatal(err)
	}
	stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name, "--rate", "4", "--num-requests", "4", "--seed", "1")
	if err != nil {
		t.Fatalf("an SGLang scenario with a router file beside it must run: %v\n%s", err, lastLines(stderr, 3))
	}
	if !completedIs(stdout, 4) {
		t.Errorf("want 4 completed requests")
	}
}

// The registered SGLang engine prices a batch of decode requests as decode (the kernel's
// DecodeThreshold 1), not as the prefill path. 16 requests of 4096 computed tokens, one token each,
// on GLM-5 H200 TP8 cost exactly what kernel.StepTime charges the same batch with
// DecodeThreshold 1 (25145 us in this scenario at the first decode step); priced as the prefill path the same batch costs 25503 us. A regression pin
// for blis-sglang#96's DecodeThreshold fix: a pin without it fails this test.
func TestSGLangEnginePricesDecodeAsDecode(t *testing.T) {
	spec, data := sglangTestSpec(t, "glm-5-h200-fp8-sglang-tp8.yaml")
	sglangKernels.reset()
	e, err := newContractEngine(spec, data)
	if err != nil {
		t.Fatal(err)
	}
	const n, prompt = 16, 4096
	for i := 0; i < n; i++ {
		out := make([]int32, 64)
		for j := range out {
			out[j] = int32(5 + j)
		}
		if err := e.Add(engine.Request{ID: fmt.Sprintf("r%d", i), Prompt: make([]int32, prompt), Output: out}, 0); err != nil {
			t.Fatal(err)
		}
	}
	var decode engine.Batch
	now := int64(0)
	for step := 0; step < 200 && decode.Empty(); step++ {
		b, err := e.Schedule(now)
		if err != nil {
			t.Fatal(err)
		}
		if b.Empty() {
			t.Fatalf("step %d: nothing scheduled before all %d requests decoded", step, n)
		}
		now += e.StepTime(b)
		if _, err := e.Complete(b.ID, engine.Outcome{}, now); err != nil {
			t.Fatal(err)
		}
		if len(b.Reqs) == n {
			all := true
			for _, r := range b.Reqs {
				all = all && r.Tokens == 1 && r.Computed >= prompt
			}
			if all {
				decode = b
			}
		}
	}
	if decode.Empty() {
		t.Fatalf("no batch of %d single-token decodes within 200 steps", n)
	}
	k := sglangKernels.get(0)
	if k == nil {
		t.Fatal("the engine opened no kernel")
	}
	shape := make([]kernel.ReqShape, len(decode.Reqs))
	for i, r := range decode.Reqs {
		shape[i] = kernel.ReqShape{Scheduled: r.Tokens, Computed: r.Computed, PromptLen: r.PromptLen}
	}
	want := k.StepTime(kernel.Batch{Reqs: shape, DecodeThreshold: 1}).NoOverlap.Microseconds()
	asPrefill := k.StepTime(kernel.Batch{Reqs: shape}).NoOverlap.Microseconds()
	if want == asPrefill {
		t.Fatalf("the kernel prices decode and prefill alike (%d us): the test would pass without the fix", want)
	}
	got := e.StepTime(decode)
	if got != want {
		t.Errorf("the engine charges a %d-request decode batch %d us; the kernel charges %d us as decode (%d us as prefill)",
			n, got, want, asPrefill)
	}
	t.Logf("decode batch: engine %d us, kernel decode %d us, kernel prefill path %d us", got, want, asPrefill)
}

// The DSA attention backends the lowering resolved (flashmla_sparse for prefill and fa3 for decode on an H200
// with a bf16 cache) are priced as the substrate's part-wide sparse-MLA attention pair, not as those kernels.
// The Result names each as a machine-readable substitution on the point, where a grade reads it, with the
// backend as the stated value; a DeepSeek-R1 pool, which has no DSA layer, states none.
func TestSGLangResultNamesTheDSAAttentionBackendsAsSubstitutions(t *testing.T) {
	subs := func(scenario string) map[string]map[string]any {
		dir, err := filepath.Abs(filepath.Join("..", "testdata", "kernel", "sglang"))
		if err != nil {
			t.Fatal(err)
		}
		out, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", scenario, "--rate", "4", "--num-requests", "4", "--seed", "1")
		if err != nil {
			t.Fatalf("%s: %v\n%s", scenario, err, lastLines(stderr, 5))
		}
		doc := sglangResult(t, out)
		reports, _ := doc["reports"].(map[string]any)
		kern, _ := reports["kernel"].(map[string]any)
		pool, _ := kern["colocated"].(map[string]any)
		list, _ := pool["substitutions"].([]any)
		by := map[string]map[string]any{}
		for _, s := range list {
			m := s.(map[string]any)
			by[fmt.Sprint(m["setting"])] = m
		}
		return by
	}
	glm := subs("glm-5-h200-fp8-sglang-tp8.yaml")
	dec, pre := glm["dsa_decode_backend"], glm["dsa_prefill_backend"]
	if dec == nil || dec["stated"] != "fa3" || !strings.Contains(fmt.Sprint(dec["priced"]), "sparse-MLA attention pair") {
		t.Errorf("the decode backend fa3 is not a substitution on the Result: %v", dec)
	}
	if pre == nil || pre["stated"] != "flashmla_sparse" {
		t.Errorf("the prefill backend flashmla_sparse is not a substitution on the Result: %v", pre)
	}
	if glm["host_side_facts"] != nil || glm["host_overheads"] != nil {
		t.Error("the Result names a vLLM-form twin the host no longer reads")
	}
	r1 := subs("deepseek-r1-h200-fp8-sglang-tp8.yaml")
	if r1["dsa_decode_backend"] != nil || r1["dsa_prefill_backend"] != nil {
		t.Errorf("a pool with no DSA layer states DSA backends: %v", r1)
	}
}

// The memory a pool starts from is what SGLang itself reads free before it loads the weights: the
// `Load weight begin. avail mem=` line of SGLang's own start-up, against the nvidia-smi total of the same job
// (SGLang nightly job logs, the median over the runs on each part). It is SGLang's figure, not the
// catalog's total less another engine's hold: on the H100 SGLang reads 78.50 GiB free, where vLLM's
// start-up line reads 76.0 GiB of the driver's 79.19. A part with no SGLang log of its own takes a
// transferred or assumed hold (engines/sglang/lower preLoadHolds), each named.
func TestSGLangPreModelLoadMemoryIsWhatSGLangReadsFree(t *testing.T) {
	const name = "glm-5-h200-fp8-sglang-tp8.yaml"
	tests := []struct {
		chip    string
		smiMiB  float64
		free    float64 // GiB SGLang reads free (measured), or nvidia-smi less the named hold
		perNode int
		fabric  string
	}{
		{chip: "h100", smiMiB: 81559, free: 78.50},
		{chip: "h200", smiMiB: 143771, free: 137.96},
		{chip: "b200", smiMiB: 183359, free: 176.22},
		{chip: "b300", smiMiB: 275040, free: 265.58},
		{chip: "gb300", smiMiB: 284208, free: 274.41, perNode: 4, fabric: "800g"},
		// No SGLang log: GB300's hold, transferred (the same Grace-Blackwell tray).
		{chip: "gb200-nvl72", smiMiB: 189471, free: 189471.0/1024 - 3.14, perNode: 4, fabric: "400g"},
	}
	for _, tc := range tests {
		t.Run(tc.chip, func(t *testing.T) {
			dir := sglangScenarioCopy(t, name, func(s string) string {
				s = strings.Replace(s, "hardware: h200", "hardware: "+tc.chip, 1)
				if tc.perNode == 4 {
					s = strings.Replace(s, "  gpus_per_node: 8\n", "  fabric: ib-"+tc.fabric+"\n", 1)
					s = strings.ReplaceAll(s, "nodes: 1", "nodes: 2")
				}
				return s
			})
			_, data := sglangTestSpec(t, name)
			spec := engine.Spec{Kind: engineKindSGLang, UpstreamVersion: "1.0.0+c4af57ff93f3", Roots: contractRoots(filepath.Join(dir, name)), Seed: 1}
			pool, err := sglangHost{data: data}.Open(spec)
			if err != nil {
				t.Fatalf("opening the pool on %s: %v", tc.chip, err)
			}
			if pool.Chip.MemoryMiB != tc.smiMiB {
				t.Fatalf("%s: SGLang reads %v MiB, nvidia-smi reports %v", tc.chip, pool.Chip.MemoryMiB, tc.smiMiB)
			}
			if math.Abs(pool.PreModelLoadGiB-tc.free) > 0.01 {
				t.Errorf("%s: the pool starts from %.3f GiB free; SGLang reads %.2f GiB", tc.chip, pool.PreModelLoadGiB, tc.free)
			}
		})
	}
}

// SGLang starts on the A100 (SM80) and the L40S (SM89), and the pool BLIS opens there starts from
// nvidia-smi's total less an assumed 1.155 GiB hold, the mean of SGLang's own figures on the H100 (1.15)
// and the RTX 5090 (1.16): no SGLang log covers these parts. The L40S's catalog states 48 GiB where its
// nvidia-smi total is 46068 MiB; the free figure is the device's, not the catalog's.
func TestSGLangOpensOnSM80AndSM89WithTheirFreeMemory(t *testing.T) {
	// The tp-8 scenario with its model swapped for a dense bf16 one, which every part lowers.
	const name = "gpt-oss-120b-h200-sglang-tp8.yaml"
	for _, tc := range []struct {
		chip     string
		smiMiB   float64
		capMajor int
	}{
		{chip: "a100-80", smiMiB: 81920, capMajor: 8},
		{chip: "a100-sxm", smiMiB: 81920, capMajor: 8},
		{chip: "l40s", smiMiB: 46068, capMajor: 8},
	} {
		t.Run(tc.chip, func(t *testing.T) {
			dir := sglangScenarioCopy(t, name, func(s string) string {
				s = strings.Replace(s, "model: gpt-oss-120b", "model: llama-3.1-70b-instruct", 1)
				return strings.Replace(s, "hardware: h200", "hardware: "+tc.chip, 1)
			})
			_, data := sglangTestSpec(t, name)
			spec := engine.Spec{Kind: engineKindSGLang, UpstreamVersion: "1.0.0+c4af57ff93f3", Roots: contractRoots(filepath.Join(dir, name)), Seed: 1}
			pool, err := sglangHost{data: data}.Open(spec)
			if err != nil {
				t.Fatalf("SGLang starts Llama-3.1-70B at tp 8 on %s; BLIS refused it: %v", tc.chip, err)
			}
			if pool.Chip.Capability[0] != tc.capMajor || pool.Chip.MemoryMiB != tc.smiMiB {
				t.Errorf("chip as SGLang reads it = %+v, want capability major %d and nvidia-smi %v MiB", pool.Chip, tc.capMajor, tc.smiMiB)
			}
			if want := tc.smiMiB/1024 - 1.155; math.Abs(pool.PreModelLoadGiB-want) > 1e-6 {
				t.Errorf("free before the weights load = %.4f GiB, want %.4f (nvidia-smi total less 1.155 GiB held)", pool.PreModelLoadGiB, want)
			}
		})
	}
}

// A host KV tier in the deployment's offload block is HiCache's host tier, which the SGLang engine
// runs: the scenario starts with the tier, as it does without, and the run answers. (It was refused by
// name, citing inference-sim/inference-sim#2719, while the tier was not ported.)
func TestSGLangScenarioWithAHostKVTierStartsAndRuns(t *testing.T) {
	const name = "glm-5-h200-fp8-sglang-tp8.yaml"
	build := func(withTier bool) error {
		dir := sglangScenarioCopy(t, name, func(s string) string {
			if withTier {
				s = strings.Replace(s, "cost-model-memory]", "cost-model-memory, cost-model-fabric, cost-model-offload-tiers]", 1)
				s = strings.TrimRight(s, "\n") + "\noffload:\n  tiers:\n    - {tier: cpu_dram, bytes: 884763262976}\n"
			}
			return s
		})
		_, data := sglangTestSpec(t, name)
		spec := engine.Spec{Kind: engineKindSGLang, UpstreamVersion: "1.0.0+c4af57ff93f3", Roots: contractRoots(filepath.Join(dir, name)), Seed: 1}
		_, err := newContractEngine(spec, data)
		return err
	}
	for _, withTier := range []bool{false, true} {
		if err := build(withTier); err != nil {
			t.Errorf("the scenario (host tier %v) does not start: %v", withTier, err)
		}
	}
}

// A run states max_total_tokens (a server log's max_total_num_tokens) and the pool is that size, never
// larger than what the memory budget gives: SGLang's user limit caps the profiled capacity
// (kv_cache_configurator.py _apply_token_constraints, c4af57ff). It was refused as a setting the engine did not model.
func TestSGLangMaxTotalTokensSizesThePool(t *testing.T) {
	const name = "glm-5-h200-fp8-sglang-tp8.yaml"
	pool := func(extra string) int {
		dir := sglangScenarioCopy(t, name, func(s string) string { return strings.TrimRight(s, "\n") + "\n" + extra })
		out, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name, "--rate", "4", "--num-requests", "2", "--seed", "1")
		if err != nil {
			t.Fatalf("run (%q): %v\n%s", extra, err, lastLines(stderr, 5))
		}
		doc := sglangResult(t, out)
		reports, _ := doc["reports"].(map[string]any)
		kern, _ := reports["kernel"].(map[string]any)
		col, _ := kern["colocated"].(map[string]any)
		mem, _ := col["memory"].(map[string]any)
		blocks, _ := mem["kv_blocks"].(float64)
		size, _ := mem["block_size_tokens"].(float64)
		return int(blocks * size)
	}
	full := pool("")
	capped := pool("      max_total_tokens: 100000\n")
	if full <= 100000 || capped > 100000 || capped < 100000-128 {
		t.Errorf("pool %d tokens with no limit and %d with max_total_tokens 100000; want the limit (within a page) under a larger profiled pool", full, capped)
	}
	if over := pool("      max_total_tokens: 900000000\n"); over != full {
		t.Errorf("a limit above the profiled capacity changed the pool: %d, want %d", over, full)
	}
}

// Little's law holds in a run with a host tier: a closed loop of C clients with no think time keeps C
// requests in the system, so the throughput times the mean latency is C (the edges of the window cost
// a few percent at most). The tier's backups and load-backs are part of every latency, so one that
// took time from a request without charging it would break the law.
func TestSGLangHostTierRunObeysLittlesLaw(t *testing.T) {
	const clients = 4
	dir, err := filepath.Abs(filepath.Join("..", "testdata", "bytegate", "scenarios"))
	if err != nil {
		t.Fatal(err)
	}
	out, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "sglang-llama-offload.yaml", "--concurrency", fmt.Sprint(clients),
		"--num-requests", "400", "--prompt-tokens", "512", "--output-tokens", "32", "--seed", "1")
	if err != nil {
		t.Fatalf("run: %v\n%s", err, lastLines(stderr, 5))
	}
	var doc struct {
		Window struct {
			DurationS float64 `json:"duration_s"`
		} `json:"window"`
		Rows []struct {
			Fate string  `json:"fate"`
			E2E  float64 `json:"e2e_us"`
		} `json:"request_rows"`
	}
	if err := json.Unmarshal([]byte(out), &doc); err != nil {
		t.Fatal(err)
	}
	var n int
	var sum float64
	for _, r := range doc.Rows {
		if r.Fate == "completed" {
			n++
			sum += r.E2E / 1e6
		}
	}
	if n < 300 || doc.Window.DurationS <= 0 {
		t.Fatalf("%d requests completed over %v s", n, doc.Window.DurationS)
	}
	lambda, w := float64(n)/doc.Window.DurationS, sum/float64(n)
	if l := lambda * w; l < 0.95*clients || l > 1.05*clients {
		t.Errorf("throughput %.3f/s x mean latency %.3f s = %.3f requests in the system, want %d", lambda, w, l, clients)
	}
}

// Under attention data parallelism the language-model head is sharded over the whole tensor-parallel
// group, not one attention group, unless enable_dp_lm_head (glm4_moe.py:996@c4af57ff). The nightly runs
// of GLM-5.2-FP8 at TP8 with DP attention log 101.79 GiB of target weights per rank
// ("Load weight end ... mem usage"); a head held whole on every group's rank put the pool at 103.62 GiB,
// 1.8 GiB over, which left an EAGLE pool at the default memory fraction (0.758, minimum viable 0.7635)
// with no room for KV and refused it though the real run served.
func TestSGLangDPAttentionHeadIsShardedOverTheWholeGroup(t *testing.T) {
	const logged = 101.79 // GiB per rank, the nightly job logs
	run := func(name string) map[string]any {
		dir, err := filepath.Abs(filepath.Join("..", "testdata", "kernel", "sglang"))
		if err != nil {
			t.Fatal(err)
		}
		args := []string{"run", "--scenarios", dir, "--scenario", name, "--rate", "4", "--num-requests", "2", "--seed", "1"}
		if strings.Contains(name, "eagle") {
			args = append(args, "--speculative-acceptance-length", "2.5")
		}
		out, stderr, err := runKernelCLI(t, args...)
		if err != nil {
			t.Fatalf("%s: %v\n%s", name, err, lastLines(stderr, 3))
		}
		return sglangResult(t, out)
	}
	weights := func(doc map[string]any) float64 {
		reports, _ := doc["reports"].(map[string]any)
		kern, _ := reports["kernel"].(map[string]any)
		col, _ := kern["colocated"].(map[string]any)
		mem, _ := col["memory"].(map[string]any)
		gpu, _ := mem["per_gpu"].(map[string]any)
		w, _ := gpu["weights_bytes"].(float64)
		return w / (1 << 30)
	}
	if w := weights(run("glm-5.2-fp8-h200-sglang-dpa.yaml")); w < logged-1 || w > logged+1 {
		t.Errorf("target weights per rank %.2f GiB with DP attention, the job logs say %.2f: want within 1 GiB", w, logged)
	}
	// The EAGLE scenario with no memory fraction stated is refused by the memory rule without the shard.
	run("glm-5.2-fp8-h200-sglang-dpa-eagle.yaml")
}

// An engine block that states speculative_draft_model_path as the target's own checkpoint is the
// default SGLang gives an MTP/EAGLE head shipped inside the target (_handle_eagle_family sets the path to
// model_path and the revision to the target's, speculative_hook.py:1332-1342@c4af57ff); it was refused as
// a field the engine does not model, which turned 67 nightly runs of GLM-5.2 into refusals. A draft path
// that names another checkpoint is still refused.
func TestSGLangDraftPathNamingTheTargetCheckpointIsTheDefault(t *testing.T) {
	const name = "glm-5.2-fp8-b200-sglang-draftpath.yaml"
	dir, err := filepath.Abs(filepath.Join("..", "testdata", "kernel", "sglang"))
	if err != nil {
		t.Fatal(err)
	}
	if _, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name, "--rate", "4", "--num-requests", "2", "--seed", "1",
		"--speculative-acceptance-length", "2.5"); err != nil {
		t.Fatalf("the draft path of the target's own checkpoint is refused: %v\n%s", err, lastLines(stderr, 3))
	}
	other := sglangScenarioCopyIn(t, dir, name, func(s string) string {
		return strings.Replace(s, "zai-org/GLM-5.2-FP8", "someone/an-eagle3-draft", 1)
	})
	_, stderr, err := runKernelCLI(t, "run", "--scenarios", other, "--scenario", name, "--rate", "4", "--num-requests", "2", "--seed", "1",
		"--speculative-acceptance-length", "2.5")
	if err == nil || !strings.Contains(stderr, "speculative_draft_model_path") {
		t.Fatalf("a draft path naming another checkpoint must still be refused by name; got %v\n%s", err, lastLines(stderr, 3))
	}
}

// The draft path is the default only when it is the target's path. A block that states its model_path is
// compared by the path itself (SGLang's default is model_path, speculative_hook.py:1332-1342@c4af57ff): the
// same base name in another directory is another checkpoint and stays refused; the same path is the default.
// A block with no model_path (the catalog names the model) is compared by base name, the limit pinned here.
func TestSGLangDraftPathIsComparedWithTheStatedModelPath(t *testing.T) {
	const name = "glm-5.2-fp8-b200-sglang-draftpath.yaml"
	dir, err := filepath.Abs(filepath.Join("..", "testdata", "kernel", "sglang"))
	if err != nil {
		t.Fatal(err)
	}
	run := func(edit func(string) string) error {
		d := sglangScenarioCopyIn(t, dir, name, edit)
		_, _, err := runKernelCLI(t, "run", "--scenarios", d, "--scenario", name, "--rate", "4", "--num-requests", "2", "--seed", "1",
			"--speculative-acceptance-length", "2.5")
		return err
	}
	withModelPath := func(mp, dp string) func(string) string {
		return func(s string) string {
			s = strings.Replace(s, "zai-org/GLM-5.2-FP8", dp, 1)
			return strings.Replace(s, "    engine:\n", "    engine:\n      model_path: \""+mp+"\"\n", 1)
		}
	}
	if err := run(withModelPath("zai-org/GLM-5.2-FP8", "zai-org/GLM-5.2-FP8")); err != nil {
		t.Errorf("a draft path equal to the stated model_path is the default and must run: %v", err)
	}
	if err := run(withModelPath("zai-org/GLM-5.2-FP8", "other-org/GLM-5.2-FP8")); err == nil {
		t.Error("a draft path with the target's base name in another directory is another checkpoint: it must stay refused when model_path is stated")
	}
	if err := run(withModelPath("zai-org/GLM-5.2-FP8", "someone/an-eagle3-draft")); err == nil {
		t.Error("a draft path with another name must stay refused")
	}
	if err := run(func(s string) string { return strings.Replace(s, "zai-org/GLM-5.2-FP8", "other-org/GLM-5.2-FP8", 1) }); err != nil {
		t.Errorf("with no model_path stated the base name is compared (the limit of the lowering): %v", err)
	}
}

// sglangScenarioCopyIn is sglangScenarioCopy for a scenario file in dir.
func sglangScenarioCopyIn(t *testing.T, dir, name string, edit func(string) string) string {
	t.Helper()
	src, err := os.ReadFile(filepath.Join(dir, name))
	if err != nil {
		t.Fatal(err)
	}
	out := t.TempDir()
	if err := os.WriteFile(filepath.Join(out, name), []byte(edit(string(src))), 0o644); err != nil {
		t.Fatal(err)
	}
	return out
}

// A SGLang pool that drafts, for a model whose drafter the graph states as DSpark (DeepSeek V4.1 Flash),
// is not judged by vLLM v0.31.0's rule that V4.1 refuses MTP. The host adopts a vLLM-form twin of the
// scenario, which named "mtp" for every drafting pool, so the vLLM lowering of the twin refused the
// scenario with a rule of another engine. The twin now names the method the graph states; what SGLang
// cannot run of this scenario is refused by SGLang's own lowering, by name.
func TestSGLangDraftingPoolIsNotJudgedByVLLMsMTPRule(t *testing.T) {
	dir, err := filepath.Abs(filepath.Join("..", "testdata", "kernel", "sglang"))
	if err != nil {
		t.Fatal(err)
	}
	_, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "deepseek-v4.1-flash-b200-sglang-eagle.yaml",
		"--rate", "4", "--num-requests", "4", "--seed", "1", "--speculative-acceptance-length", "2")
	out := ""
	if err != nil {
		out = err.Error()
	}
	out += stderr
	if strings.Contains(out, "refuses MTP") || strings.Contains(out, "its drafter is DSpark") {
		t.Fatalf("a SGLang scenario is refused by vLLM's rule on MTP for V4.1:\n%s", lastLines(stderr, 3))
	}
}

// A GPT-OSS pool runs learned attention sinks on trtllm_mha (B200) or fa3 (H200). The sinks are priced (the graph
// states them), so the Result names no sink substitution; the backend is not what is priced, so the Result names it
// as a machine-readable substitution on the point, with the backend the engine resolved as the stated value.
func TestSGLangResultNamesTheSinkAttentionBackendAsASubstitution(t *testing.T) {
	dir, err := filepath.Abs(filepath.Join("..", "testdata", "kernel", "sglang"))
	if err != nil {
		t.Fatal(err)
	}
	for scenario, backend := range map[string]string{"gpt-oss-120b-b200-sglang-tp8.yaml": "trtllm_mha", "gpt-oss-120b-h200-sglang-tp8.yaml": "fa3"} {
		out, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", scenario, "--rate", "4", "--num-requests", "4", "--seed", "1")
		if err != nil {
			t.Fatalf("%s: %v\n%s", scenario, err, lastLines(stderr, 5))
		}
		doc := sglangResult(t, out)
		reports, _ := doc["reports"].(map[string]any)
		kern, _ := reports["kernel"].(map[string]any)
		pool, _ := kern["colocated"].(map[string]any)
		list, _ := pool["substitutions"].([]any)
		by := map[string]map[string]any{}
		for _, s := range list {
			m := s.(map[string]any)
			by[fmt.Sprint(m["setting"])] = m
		}
		if b := by["attention_backend"]; b == nil || b["stated"] != backend {
			t.Errorf("%s: the attention backend %s is not a substitution on the Result: %v", scenario, backend, b)
		}
		if s, ok := by["attention_sinks"]; ok {
			t.Errorf("%s: the Result names the priced sink term as a substitution: %v", scenario, s)
		}
	}
}

// GPT-OSS with EAGLE3 and a separate draft checkpoint (lmsys/EAGLE3-gpt-oss-120b-bf16) drafts with that checkpoint's
// catalog graph: the drafter's weights are resident beside the target's and its passes are priced, so the Result
// states no unpriced speculator, holds more weight bytes than the plain pool, and at an acceptance length of one (no
// token gained) a step costs more than the plain pool's.
func TestSGLangEagle3SeparateDrafterIsPriced(t *testing.T) {
	dir, err := filepath.Abs(filepath.Join("..", "testdata", "kernel", "sglang"))
	if err != nil {
		t.Fatal(err)
	}
	type point struct {
		weights, tpot float64
		unpriced      bool
	}
	run := func(scenario string, extra ...string) point {
		args := append([]string{"run", "--scenarios", dir, "--scenario", scenario, "--rate", "4", "--num-requests", "8", "--seed", "1"}, extra...)
		out, stderr, err := runKernelCLI(t, args...)
		if err != nil {
			t.Fatalf("%s: %v\n%s", scenario, err, lastLines(stderr, 5))
		}
		doc := sglangResult(t, out)
		var p point
		metrics, _ := doc["metrics"].(map[string]any)
		tpot, _ := metrics["tpot_mean_ms"].(map[string]any)
		p.tpot, _ = tpot["value"].(float64)
		reports, _ := doc["reports"].(map[string]any)
		kern, _ := reports["kernel"].(map[string]any)
		pool, _ := kern["colocated"].(map[string]any)
		mem, _ := pool["memory"].(map[string]any)
		perGPU, _ := mem["per_gpu"].(map[string]any)
		p.weights, _ = perGPU["weights_bytes"].(float64)
		list, _ := pool["assumptions"].([]any)
		for _, a := range list {
			if m, ok := a.(map[string]any); ok && m["Name"] == "speculator" {
				p.unpriced = true
			}
		}
		return p
	}
	plain := run("gpt-oss-120b-b200-sglang-tp8.yaml")
	e3 := run("gpt-oss-120b-b200-sglang-eagle3.yaml", "--speculative-acceptance-length", "1.0")
	if e3.unpriced {
		t.Error("the EAGLE3 pool states its speculator unpriced: the separate drafter's graph was not grafted")
	}
	if !(e3.weights > plain.weights) {
		t.Errorf("weights per GPU: EAGLE3 %.0f, plain %.0f; the drafter's weights are not resident", e3.weights, plain.weights)
	}
	if !(e3.tpot > plain.tpot) {
		t.Errorf("TPOT at acceptance length 1: EAGLE3 %.3f ms, plain %.3f ms; the draft passes cost nothing", e3.tpot, plain.tpot)
	}
}

// An EAGLE3 draft path whose repository names no catalog model is refused by that cause, naming the drafter the
// path names, before anything is priced: the drafter's graph is what prices its passes.
func TestSGLangEagle3UnknownDrafterIsRefusedByName(t *testing.T) {
	src, err := os.ReadFile(filepath.Join("..", "testdata", "kernel", "sglang", "gpt-oss-120b-b200-sglang-eagle3.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	body := strings.Replace(string(src), "lmsys/EAGLE3-gpt-oss-120b-bf16", "org/EAGLE3-Unknown-Head", 1)
	if body == string(src) {
		t.Fatal("the scenario states no draft path to replace")
	}
	if err := os.WriteFile(filepath.Join(dir, "unknown.yaml"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	_, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "unknown.yaml", "--rate", "4", "--num-requests", "4",
		"--seed", "1", "--speculative-acceptance-length", "1.0")
	if err == nil {
		t.Fatal("a draft path naming no catalog model was run")
	}
	if msg := string(stderr); !strings.Contains(msg, "draft model") || !strings.Contains(msg, "eagle3-unknown-head") || !strings.Contains(msg, "is not in the data") {
		t.Errorf("the refusal does not name the missing drafter: %s", lastLines(stderr, 3))
	}
}

// A model whose vocabulary is smaller than the synthetic id range (Mixtral: 32000 ids) runs under SGLang:
// the workload's prompt ids are folded into the model's vocabulary, so SGLang's scheduler is never handed an
// id its embedding table has no row for. Before, every request was refused with "a prompt token outside the
// vocabulary". The replay of the run's trace draws the same ids, so the two Results agree (INV-13).
func TestSGLangRunsAModelWithASmallVocabulary(t *testing.T) {
	const name = "mixtral-8x7b-h200-sglang-tp2.yaml"
	dir, err := filepath.Abs(filepath.Join("..", "testdata", "kernel", "sglang"))
	if err != nil {
		t.Fatal(err)
	}
	stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name,
		"--rate", "4", "--num-requests", "4", "--seed", "1")
	if err != nil {
		t.Fatalf("a Mixtral SGLang scenario must run: %v\n%s", err, lastLines(stderr, 5))
	}
	if !completedIs(stdout, 4) {
		t.Errorf("want 4 completed requests; stdout:\n%s", stdout)
	}
}
