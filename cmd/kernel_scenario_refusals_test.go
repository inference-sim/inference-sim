package cmd

import (
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	blisvllm "github.com/inference-sim/inference-sim/engines/vllm"
	"github.com/inference-sim/inference-sim/internal/substratedata"
	"github.com/spf13/cobra"
)

// colocatedFixture is the vendored colocated kernel scenario the variants below edit.
const colocatedFixture = "llama-3.1-70b-instruct-h200-fp8-vllm-tp4.yaml"

// writeColocatedVariant writes colocatedFixture, edited by each old->new pair, into a fresh
// scenario directory as variant.yaml, so each case is driven by one stated difference.
func writeColocatedVariant(t *testing.T, edits ...string) string {
	t.Helper()
	scenarios, _, _ := kernelRepos(t)
	body := readFile(t, filepath.Join(scenarios, colocatedFixture))
	for i := 0; i+1 < len(edits); i += 2 {
		if !strings.Contains(body, edits[i]) {
			t.Fatalf("fixture has no %q to edit", edits[i])
		}
		body = strings.Replace(body, edits[i], edits[i+1], 1)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "variant.yaml"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// colocatedVariant is colocatedFixture with the typed edits applied (writeVariant).
func colocatedVariant(t *testing.T, edits ...scenarioEdit) string {
	t.Helper()
	scenarios, _, _ := kernelRepos(t)
	return writeVariant(t, filepath.Join(scenarios, colocatedFixture), edits...)
}

// colocatedEngine is the path of a field of the fixture's colocated pool's engine block.
func colocatedEngine(field string) []string {
	return []string{"pools", "role=colocated", "engine", field}
}

// writeNodePoolBundle writes a --policy-config bundle with one node pool of gpuType GPUs,
// stating gpuMemGiB.
func writeNodePoolBundle(t *testing.T, gpuType, gpuMemGiB string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "bundle.yaml")
	body := "node_pools:\n  - name: pool-a\n    gpu_type: " + gpuType + "\n    gpus_per_node: 8\n" +
		"    gpu_memory_gib: " + gpuMemGiB + "\n    initial_nodes: 1\n    min_nodes: 1\n    max_nodes: 4\n" +
		"    cost_per_hour: 32.0\n"
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

// What a colocated kernel run refuses, each named, rather than simulating an engine or device
// the scenario does not describe -- and, for every refusal, the nearest accepted input runs, so
// the refusal is the stated difference and not a broken fixture.
func TestRunCmd_KernelBackend_ScenarioRefusals(t *testing.T) {
	run := func(dir string, extra ...string) []string {
		return append([]string{"run", "--scenarios", dir, "--scenario", "variant.yaml",
			"--num-requests", "4", "--rate", "2"}, extra...)
	}
	plain := writeColocatedVariant(t)
	pool := "  - role: colocated\n"
	scenario := readFile(t, filepath.Join(plain, "variant.yaml"))
	secondPool := scenario[strings.Index(scenario, pool):]
	for _, tt := range []struct {
		name, want string
		args       []string
	}{
		{"two colocated pools", "states 2 colocated pools",
			run(writeColocatedVariant(t,
				"  nodes: 1\n  # gpus_per_node: 8 assumed: the corpus states none; every chip in it is an 8-GPU HGX board.\n  gpus_per_node: 8\n", "  nodes: 2\n  gpus_per_node: 8\n  fabric: ib-400g\n",
				"      max_model_len: 32768\n", "      max_model_len: 32768\n"+secondPool))},
		// vLLM refuses to start an engine whose window one request cannot fit in its KV, with
		// its start-up message (vllm/v1/core/kv_cache_planning.py:118-138@3b3ffc97).
		{"a window larger than the KV budget", "To serve at least one request with the model's max seq len (4000000)",
			run(colocatedVariant(t, setField("Deployment", "4000000", colocatedEngine("max_model_len")...)))},
		{"an unsimulated scheduling policy", `engine.scheduling_policy \"lifo\"`,
			run(colocatedVariant(t, setField("Deployment", "lifo", colocatedEngine("scheduling_policy")...)))},
		// A shared-only or encode+shared topology states no dedicated prefill or decode
		// instance yet is disaggregated; it is refused, not run into a missing handoff pricer.
		{"shared prefill-decode instances only", "--prefill-decode-instances and --encode-instances are not supported",
			run(plain, "--num-instances", "2", "--prefill-decode-instances", "1")},
		{"encode with shared instances", "--prefill-decode-instances and --encode-instances are not supported",
			run(plain, "--num-instances", "2", "--prefill-decode-instances", "1", "--encode-instances", "1")},
		// Encode alone is refused earlier, by the topology check (no decode-capable pool).
		{"encode instances only", "requires a decode-capable pool",
			run(plain, "--num-instances", "2", "--encode-instances", "1")},
		{"a node pool of another GPU", "for that pool",
			run(plain, "--policy-config", writeNodePoolBundle(t, "H100", "141"))},
		{"a node pool stating other GPU memory", "states gpu_memory_gib 80",
			run(plain, "--policy-config", writeNodePoolBundle(t, "h200", "80"))},
		// vLLM's own floor on the batch caps (ge=1, vllm/config/scheduler.py:47,61@3b3ffc97) is the
		// engine's to apply: the vLLM engine's kernel model refuses a deployment that states none
		// (engines/vllm/core/kernelmodel Model.Engine), when the build site sizes the pool, and cmd keeps no
		// copy of the check. The fixture states neither, so each case states the zero.
		{"max_num_seqs 0", "max_num_seqs",
			run(colocatedVariant(t, setField("Deployment", "0", colocatedEngine("max_num_seqs")...)))},
		{"max_num_batched_tokens 0", "max_num_batched_tokens",
			run(colocatedVariant(t, setField("Deployment", "0", colocatedEngine("max_num_batched_tokens")...)))},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, stderr, err := runKernelCLI(t, tt.args...)
			if err == nil || !strings.Contains(stderr, tt.want) {
				t.Errorf("want a refusal naming %q, got err=%v\n%s", tt.want, err, lastLines(stderr, 3))
			}
		})
	}
	// The accepted neighbours: the plain fixture, and a node pool of the scenario's chip at
	// the catalog chip's memory.
	for _, args := range [][]string{run(plain), run(plain, "--policy-config", writeNodePoolBundle(t, "h200", "139.80072021"))} {
		if out, stderr, err := runKernelCLI(t, args...); err != nil || !completedIs(out, 4) {
			t.Errorf("%v was not served: %v\n%s", args, err, lastLines(stderr, 3))
		}
	}
}

// A DP engine vLLM refuses to start is refused before anything runs, exit status 1
// and vLLM's start-up message as the fatal line, whether the window is too long for one rank's
// KV or no memory is left for KV at all; the same DEP8 deployment at a utilization whose rank
// holds one max_model_len request starts and serves.
func TestRunCmd_KernelBackend_RefusesAnEngineVLLMWouldNotStart(t *testing.T) {
	src := readFile(t, filepath.Join("..", "testdata", "scenarios", "deepseek-v4.1-flash-h100-2n-dep8-dspark5.yaml"))
	variant := func(gmu string) string {
		dir := t.TempDir()
		body := strings.Replace(src, "gpu_memory_utilization: 0.85", "gpu_memory_utilization: "+gmu, 1)
		if err := os.WriteFile(filepath.Join(dir, "variant.yaml"), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		return dir
	}
	run := func(dir string) []string {
		return []string{"run", "--scenarios", dir, "--scenario", "variant.yaml", "--num-instances", "2",
			"--num-requests", "2", "--rate", "1", "--speculative-acceptance-length", "3.5"}
	}
	for _, tt := range []struct{ gmu, want string }{
		{"0.74", "To serve at least one request with the model's max seq len (262144)"},
		{"0.70", "No available memory for the cache blocks"},
	} {
		_, stderr, err := runKernelCLI(t, run(variant(tt.gmu))...)
		var exit *exec.ExitError
		if !errors.As(err, &exit) || exit.ExitCode() != 1 || !strings.Contains(stderr, "level=fatal") ||
			!strings.Contains(stderr, tt.want) {
			t.Errorf("gmu %s: want exit 1 with a fatal %q, got err=%v\n%s", tt.gmu, tt.want, err, lastLines(stderr, 4))
		}
	}
	if out, stderr, err := runKernelCLI(t, run(variant("0.85"))...); err != nil || !completedAny(out) {
		t.Errorf("gmu 0.85 on the vendored pins holds one window and must start: %v\n%s", err, lastLines(stderr, 3))
	}
}

// The scenario's engine.scheduling_policy sets the instance scheduler: vLLM's priority is BLIS's
// priority-fcfs, and an unstated policy leaves the default. No flag overrides it (#2037). The
// adoption alone is checked here; the order a priority run serves is
// TestReplayCmd_PrioritySchedulingServesTheQueueBySLOClass.
func TestAdoptKernelDeployment_TakesTheScenariosSchedulingPolicy(t *testing.T) {
	_, catalog, registry := kernelRepos(t)
	setupKernelTestFixtures(t)
	savedScheduler, savedModel, savedGPU := scheduler, model, gpu
	saved := []any{totalKVBlocks, blockSizeTokens, maxNumSeqs, maxNumBatchedTokens, maxModelLen,
		tensorParallelism}
	t.Cleanup(func() {
		scheduler, model, gpu = savedScheduler, savedModel, savedGPU
		totalKVBlocks, blockSizeTokens, maxNumSeqs = saved[0].(int64), saved[1].(int64), saved[2].(int64)
		maxNumBatchedTokens, maxModelLen, tensorParallelism = saved[3].(int64), saved[4].(int64), saved[5].(int)
	})
	priority := writeColocatedVariant(t, "      max_model_len: 32768\n",
		"      max_model_len: 32768\n      scheduling_policy: priority\n")
	plain := writeColocatedVariant(t)
	for _, tt := range []struct {
		name, dir string
		extra     []string
		want      string
	}{
		{"priority becomes priority-fcfs", priority, nil, "priority-fcfs"},
		{"an unstated policy keeps the default", plain, nil, "fcfs"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cmd := &cobra.Command{}
			registerSimConfigFlags(cmd)
			if err := cmd.ParseFlags(append([]string{"--scenario", "variant.yaml", "--scenarios", tt.dir,
				"--registry", registry, "--catalog", catalog}, tt.extra...)); err != nil {
				t.Fatal(err)
			}
			adoptKernelDeployment(cmd)
			if scheduler != tt.want {
				t.Errorf("the run schedules with %q, want %q", scheduler, tt.want)
			}
		})
	}
}

// The scheduling policy is the scenario's alone (#2037): a run of a scenario that states one
// records no scheduler or preemption override in the Result, and a policy bundle that still
// states a scheduler is refused before anything runs, naming engine.scheduling_policy. The same
// bundle without the key runs (SIM-9).
func TestRunCmd_TheSchedulingPolicyIsTheScenariosAlone(t *testing.T) {
	fcfs := writeColocatedVariant(t, "      max_model_len: 32768\n",
		"      max_model_len: 32768\n      scheduling_policy: fcfs\n")
	args := []string{"run", "--scenarios", fcfs, "--scenario", "variant.yaml", "--num-requests", "4", "--rate", "2"}
	stdout, stderr, err := runKernelCLI(t, args...)
	if err != nil {
		t.Fatalf("%v\n%s", err, lastLines(stderr, 3))
	}
	for _, o := range parseResult(t, stdout).Overrides {
		if strings.HasPrefix(o.Setting, "scheduler") || strings.HasPrefix(o.Setting, "preemption_policy") {
			t.Errorf("a run taking its scenario's policy recorded the override %+v", o)
		}
	}
	dir := t.TempDir()
	withKey, without := filepath.Join(dir, "with.yaml"), filepath.Join(dir, "without.yaml")
	if err := os.WriteFile(withKey, []byte("priority:\n  policy: constant\nscheduler: sjf\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(without, []byte("priority:\n  policy: constant\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	_, stderr, err = runKernelCLI(t, append(args, "--policy-config", withKey)...)
	if err == nil || !strings.Contains(stderr, "scheduler was removed from the policy bundle") ||
		!strings.Contains(stderr, "engine.scheduling_policy") {
		t.Errorf("a bundle stating scheduler: want a refusal naming engine.scheduling_policy, got %v\n%s", err, lastLines(stderr, 3))
	}
	if out, stderr, err := runKernelCLI(t, append(args, "--policy-config", without)...); err != nil || !completedIs(out, 4) {
		t.Errorf("the same bundle without scheduler must run: %v\n%s", err, lastLines(stderr, 3))
	}
}

// LIF-6, per engine kind: a scenario states no engine release, the build fixes it. A scenario
// stating one is refused before anything runs, with a message naming the field and the commit
// this build runs; one naming a kind this build does not register is refused too. The closest
// accepted scenario, the same file naming the kind alone, runs (SIM-9). Each case replaces the
// fixture's engine block with its own statement (engine_select.go).
func TestRunCmd_RefusesAStatedEngineRelease(t *testing.T) {
	built := builtEngines()["vllm"]
	cases := []struct {
		name, edit string
		want       []string
	}{
		{"the release this build runs", `engine: {kind: vllm, version: "` + built.Version + `"}`,
			[]string{"field engine.version", "not found in type scenario.Engine", built.Commit}},
		{"another release", `engine: {kind: vllm, version: "0.29.0"}`,
			[]string{`engine.version \"0.29.0\"`, "the inference-sim release that runs it"}},
		{"a kind this build does not register", `engine: {kind: tensorrt-llm}`,
			[]string{`names engine kind \"tensorrt-llm\"`, "this build runs the kinds sglang, vllm"}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			dir := writeColocatedVariant(t, "engine:\n  kind: vllm\n", c.edit+"\n")
			_, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "variant.yaml",
				"--rate", "4", "--num-requests", "4", "--seed", "1")
			if err == nil {
				t.Fatalf("a scenario stating %s ran", c.edit)
			}
			for _, w := range c.want {
				if !strings.Contains(stderr, w) {
					t.Errorf("refusal must contain %q; stderr:\n%s", w, lastLines(stderr, 3))
				}
			}
		})
	}
	t.Run("the closest accepted scenario runs", func(t *testing.T) {
		dir := writeColocatedVariant(t)
		stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "variant.yaml",
			"--rate", "4", "--num-requests", "4", "--seed", "1")
		if err != nil || !completedIs(stdout, 4) {
			t.Fatalf("a scenario naming the kind alone must run: %v\n%s", err, lastLines(stderr, 3))
		}
	})
}

// A vLLM scenario runs the vLLM engine, translated at the pinned release, through blis-schemas'
// engine.Engine contract: every request completes, the engine discloses its assumptions on
// stderr, and, as the behaviour it encodes is the pin's (blisvllm.BehaviourVersion is
// upstream.Version), it states no other release's behaviour (lowering.go's engine_version note).
func TestRunCmd_A032ScenarioRunsThroughTheEngineContract(t *testing.T) {
	dir := writeColocatedVariant(t)
	stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "variant.yaml",
		"--rate", "4", "--num-requests", "4", "--seed", "1")
	if err != nil {
		t.Fatalf("a vLLM scenario must run through the contract: %v\nstderr:\n%s", err, lastLines(stderr, 5))
	}
	if !completedIs(stdout, 4) {
		t.Errorf("want 4 completed requests; stdout:\n%s", stdout)
	}
	if !strings.Contains(stderr, "engine assumption: ") {
		t.Errorf("the engine built through the contract discloses its assumptions; stderr:\n%s", lastLines(stderr, 6))
	}
	if strings.Contains(stderr, "engine assumption: engine_version = ") {
		t.Errorf("the behaviour encoded is the pin's (%s), so no other release's is disclosed; stderr:\n%s",
			blisvllm.BehaviourVersion, lastLines(stderr, 6))
	}
}

// The Result records the engine the scenario selected, by kind, and the upstream release and
// commit the build runs (SIM-1, LIF-6).
func TestRunCmd_TheResultRecordsTheSelectedEngine(t *testing.T) {
	{
		dir := writeColocatedVariant(t)
		stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "variant.yaml",
			"--rate", "4", "--num-requests", "4", "--seed", "1")
		if err != nil {
			t.Fatalf("%v\n%s", err, lastLines(stderr, 3))
		}
		built := builtEngines()["vllm"]
		if e := parseResult(t, stdout).Engine; e.Kind != "vllm" || e.Version != built.Version || e.Commit != built.Commit {
			t.Errorf("engine = %+v, want vllm %s at %s", e, built.Version, built.Commit)
		}
	}
}

// INV-13 for a contract-built release: a vLLM run's exported trace, replayed with the same
// flags, reproduces the run byte for byte. blis replay must build the same engine through the
// engine contract.
func TestReplayCmd_A032ScenarioReproducesTheRun(t *testing.T) {
	dir := writeColocatedVariant(t)
	prefix := filepath.Join(t.TempDir(), "trace")
	common := []string{"--scenarios", dir, "--scenario", "variant.yaml", "--seed", "7", "--horizon", "600000000"}
	runOut, runErr, err := runKernelCLI(t, append([]string{"run", "--num-requests", "24", "--rate", "15",
		"--trace-output", prefix}, common...)...)
	if err != nil {
		t.Fatalf("run: %v\nstderr:\n%s", err, lastLines(runErr, 5))
	}
	repOut, repErr, err := runKernelCLI(t, append([]string{"replay", "--trace-header", prefix + ".yaml",
		"--trace-data", prefix + ".csv"}, common...)...)
	if err != nil {
		t.Fatalf("replay: %v\nstderr:\n%s", err, lastLines(repErr, 5))
	}
	built := builtEngines()["vllm"]
	if e := parseResult(t, repOut).Engine; e.Kind != "vllm" || e.Version != built.Version || e.Commit != built.Commit ||
		!strings.Contains(repErr, "engine assumption: ") {
		t.Errorf("a vLLM replay must run the engine built through the contract (engine %+v, want vllm %s at %s, "+
			"its assumptions disclosed); stderr:\n%s", e, built.Version, built.Commit, lastLines(repErr, 6))
	}
	if inv13View(t, runOut) != inv13View(t, repOut) {
		t.Errorf("a vLLM replay does not reproduce its run (INV-13):\nrun:\n%s\nreplay:\n%s",
			lastLines(runOut, 30), lastLines(repOut, 30))
	}
}

// A vLLM run reports its prefix cache's hit rate: each request's first admission's lookup,
// from the engine (engine.Scheduled.PrefixLookup). On a workload whose requests share prefixes,
// the engine hits.
func TestRunCmd_A032ScenarioReportsItsPrefixCacheHitRate(t *testing.T) {
	dir := writeColocatedVariant(t)
	stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "variant.yaml",
		"--workload-spec", "../examples/prefix-affinity-demo.yaml", "--seed", "1", "--num-requests", "60")
	if err != nil {
		t.Fatalf("%v\nstderr:\n%s", err, lastLines(stderr, 5))
	}
	if resultNum(t, stdout, "engine.cluster.cache_hit_rate_whole_run") == 0 {
		t.Fatal("the vLLM engine's prefix cache reported no hits on a workload of shared prefixes")
	}
}

// --server-series-interval-s adds a vLLM run's server_series block to the engine report: the engine bins its own
// vllm:* series, and it counts prefix-cache hits on a workload of shared prefixes.
func TestRunCmd_A032ScenarioWritesItsServerSeries(t *testing.T) {
	dir := writeColocatedVariant(t)
	stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "variant.yaml",
		"--workload-spec", "../examples/prefix-affinity-demo.yaml", "--seed", "1", "--num-requests", "60",
		"--server-series-interval-s", "1")
	if err != nil {
		t.Fatalf("%v\nstderr:\n%s", err, lastLines(stderr, 5))
	}
	eng, _ := resultDoc(t, stdout)["reports"].(map[string]any)["engine"].(map[string]any)
	cluster, _ := eng["cluster"].(map[string]any)
	raw, ok := cluster["server_series"]
	if !ok {
		t.Fatal("the engine report carries no server_series")
	}
	enc, err := json.Marshal(raw)
	if err != nil {
		t.Fatal(err)
	}
	var out struct {
		Engines []struct {
			Bins         int       `json:"bins"`
			PromptTokens []float64 `json:"prompt_tokens"`
			Hits         []float64 `json:"prefix_cache_hits"`
		} `json:"engines"`
	}
	if err := json.Unmarshal(enc, &out); err != nil {
		t.Fatal(err)
	}
	if len(out.Engines) != 1 {
		t.Fatalf("want one engine's server_series, got %d", len(out.Engines))
	}
	e := out.Engines[0]
	var prompt, hits float64
	for i := range e.PromptTokens {
		prompt += e.PromptTokens[i]
		hits += e.Hits[i]
	}
	if e.Bins == 0 || prompt == 0 || hits == 0 {
		t.Fatalf("server_series has %d bins, %v prompt tokens and %v prefix-cache hits on a workload of shared prefixes",
			e.Bins, prompt, hits)
	}
}

// A vLLM run keeps the host's API-server front end (INV-R1): requests that arrive together
// queue for the render threads (vLLM's default, --renderer-num-workers 4) before they reach
// the engine, and --renderer-num-workers 0 turns the queue off.
func TestRunCmd_A032ScenarioRendersOnTheHostFrontEnd(t *testing.T) {
	dir := writeColocatedVariant(t)
	ttft := func(extra ...string) float64 {
		args := append([]string{"run", "--scenarios", dir, "--scenario", "variant.yaml",
			"--concurrency", "128", "--num-requests", "128", "--prompt-tokens", "1024", "--output-tokens", "8",
			"--seed", "7"}, extra...)
		stdout, stderr, err := runKernelCLI(t, args...)
		if err != nil {
			t.Fatalf("%v: %v\nstderr:\n%s", extra, err, lastLines(stderr, 5))
		}
		return metric(t, stdout, "ttft_mean_ms")
	}
	queued, free := ttft(), ttft("--renderer-num-workers", "0")
	if queued-free <= 0.05*free {
		t.Errorf("the render queue adds %.1f ms of mean TTFT to %.1f ms; the host front end must queue "+
			"requests that arrive together", queued-free, free)
	}
}

// A MultiConnector P/D run states its assumption about the connector's children however opening
// the pools ends: refused for counts that do not add up, the warning still reaches stderr, ahead
// of the refusal, as it did before the pools moved to the vLLM engine.
func TestRunCmd_MultiConnectorWarningSurvivesARefusal(t *testing.T) {
	_, stderr, err := runKernelCLI(t, "run", "--scenarios", pdScenarios,
		"--scenario", "deepseek-v4.1-flash-h100-1p1d-dspark5-cpu1t.yaml",
		"--num-instances", "3", "--prefill-instances", "1", "--decode-instances", "1",
		"--rate", "4", "--num-requests", "4", "--seed", "1")
	if err == nil {
		t.Fatal("counts that do not add up must be refused")
	}
	warn := strings.Index(stderr, "pd_transfer.connector MultiConnector is simulated as NixlConnector")
	refusal := strings.Index(stderr, "the counts must add up")
	if warn < 0 || refusal < 0 || warn > refusal {
		t.Errorf("want the MultiConnector warning, then the refusal; stderr:\n%s", lastLines(stderr, 4))
	}
}

// A vLLM deployment the vLLM engine cannot build (here a DeepSeek-V4.1 checkpoint stating
// max_model_len auto, a window the engine takes only as stated) is refused at the build site:
// exit 1 with the engine's message naming the missing piece, not a panic out of the cluster's
// construction.
func TestRunCmd_A032ScenarioTheEngineCannotBuildIsRefusedByName(t *testing.T) {
	body := readFile(t, filepath.Join("..", "testdata", "scenarios", "deepseek-v4.1-flash-h100-tp8-dspark5.yaml"))
	if !strings.Contains(body, "      max_model_len: 1048576\n") {
		t.Fatal("fixture states no max_model_len 1048576 to edit")
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "auto.yaml"),
		[]byte(strings.Replace(body, "      max_model_len: 1048576\n", "      max_model_len: auto\n", 1)), 0o644); err != nil {
		t.Fatal(err)
	}
	_, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "auto.yaml",
		"--catalog", substratedata.MustCatalog(), "--speculative-acceptance-rate", "0.7",
		"--rate", "4", "--num-requests", "4", "--seed", "1")
	if err == nil {
		t.Fatal("a vLLM deployment stating max_model_len auto ran")
	}
	if strings.Contains(stderr, "goroutine ") || strings.Contains(stderr, "panic:") {
		t.Errorf("the refusal must be a clean CLI error, not a panic; stderr:\n%s", lastLines(stderr, 8))
	}
	if !strings.Contains(stderr, "engine vllm "+modelledVLLMVersion(t)+": vllm: max_model_len must be stated") {
		t.Errorf("the refusal must be the engine's, naming the missing piece; stderr:\n%s", lastLines(stderr, 4))
	}
}

// dp032Variant writes the dp 2 MoE scenario (dpScenario: minimax-m2.5 on B200, TP2 x DP2 with
// expert parallelism), with extra engine lines, into a fresh scenario directory as v032-dp2.yaml.
func dp032Variant(t *testing.T, extra string) string {
	t.Helper()
	scenarios, _, _ := kernelRepos(t)
	body := readFile(t, filepath.Join(scenarios, dpScenario))
	const anchor = "      max_model_len: 32768\n"
	if !strings.Contains(body, anchor) {
		t.Fatalf("fixture %s has no %q to edit", dpScenario, anchor)
	}
	body = strings.Replace(body, anchor, anchor+extra, 1)
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "v032-dp2.yaml"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// A vLLM data-parallel deployment reaches the engine as one instance: the host places no rank
// replicas (the engine is the whole DP group, its balancer, waves and lockstep its own), and the
// build site no longer refuses dp > 1. With async scheduling off, which vLLM's DP group then
// runs with a queue of one batch per rank, the deployment runs to completion.
func TestRunCmd_A032DataParallelDeploymentIsOneEngineGroup(t *testing.T) {
	dir := dp032Variant(t, "      async_scheduling: false\n")
	stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "v032-dp2.yaml",
		"--rate", "4", "--num-requests", "8", "--seed", "1")
	if err != nil {
		t.Fatalf("the vLLM dp 2 deployment did not run: %v; stderr:\n%s", err, lastLines(stderr, 6))
	}
	if strings.Contains(stderr, "DP-as-placement") {
		t.Errorf("a vLLM DP group must not be expanded into rank replicas; stderr:\n%s", lastLines(stderr, 6))
	}
	if !completedIs(stdout, 8) {
		t.Errorf("want all 8 requests completed; stdout:\n%s", lastLines(stdout, 30))
	}
}

// A vLLM data-parallel group is vLLM's internal balancer: one endpoint whose engine routes to
// its ranks (core/vllm.DPGroup). Under external balancing each rank is its own router-visible
// endpoint and the router picks the rank (inference-sim#2699); a colocated deployment now builds
// one instance per rank (the deployment's parallel.data_parallel_load_balancing: external reaches
// the engine's data_parallel_external_lb). This dp=2 colocated pool stating external runs with 2
// per-rank instances; the same pool stating internal runs as one collapsed instance.
func TestRunCmd_A032DataParallelGroupRunsAnExternalBalancer(t *testing.T) {
	balanced := func(mode string) string {
		t.Helper()
		dir := dp032Variant(t, "")
		path := filepath.Join(dir, "v032-dp2.yaml")
		body := readFile(t, path)
		const anchor = "      enable_expert_parallel: true\n"
		if !strings.Contains(body, anchor) {
			t.Fatalf("fixture %s has no %q to edit", dpScenario, anchor)
		}
		body = strings.Replace(body, anchor, anchor+"      data_parallel_load_balancing: "+mode+"\n", 1)
		if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		return dir
	}
	extOut, stderr, err := runKernelCLI(t, "run", "--scenarios", balanced("external"), "--scenario", "v032-dp2.yaml",
		"--rate", "4", "--num-requests", "4", "--seed", "1")
	if err != nil {
		t.Fatalf("a vLLM dp 2 colocated deployment did not run under external balancing: %v\nstderr:\n%s", err, lastLines(stderr, 4))
	}
	if ids := instanceIDs(t, extOut); len(ids) != 2 {
		t.Errorf("external dp 2 built %v, want 2 per-rank instances (one router endpoint per rank)", ids)
	}
	if _, stderr, err := runKernelCLI(t, "run", "--scenarios", balanced("internal"), "--scenario", "v032-dp2.yaml",
		"--rate", "4", "--num-requests", "4", "--seed", "1"); err != nil {
		t.Errorf("the internal balancer must still run as one collapsed instance: %v\nstderr:\n%s", err, lastLines(stderr, 4))
	}
}

// A vLLM data-parallel group's endpoint renders on vLLM's default API servers for the internal
// balancer: one per rank (api_server_count = data_parallel_size, vllm/entrypoints/cli/serve.py:
// 124-131@3b3ffc97), as sim.ReplicaAPIServers computes. With one
// server instead, requests that arrive together queue for its render thread twice as long, so
// the group's mean TTFT would be well above the stated-two-servers run, which it must match.
func TestRunCmd_A032DataParallelGroupRendersOnOneAPIServerPerRank(t *testing.T) {
	dir := dp032Variant(t, "")
	ttft := func(extra ...string) float64 {
		// One render thread a server, so the server count decides the render contention.
		args := append([]string{"run", "--scenarios", dir, "--scenario", "v032-dp2.yaml",
			"--concurrency", "128", "--num-requests", "128", "--prompt-tokens", "1024", "--output-tokens", "8",
			"--seed", "7", "--renderer-num-workers", "1"}, extra...)
		stdout, stderr, err := runKernelCLI(t, args...)
		if err != nil {
			t.Fatalf("%v: %v\nstderr:\n%s", extra, err, lastLines(stderr, 5))
		}
		return metric(t, stdout, "ttft_mean_ms")
	}
	byDefault, stated := ttft(), ttft("--api-server-count", "2")
	if byDefault != stated {
		t.Errorf("mean TTFT %.3f ms with the default API servers against %.3f ms with 2 stated; a dp 2 "+
			"group's default is one API server per rank", byDefault, stated)
	}
	if one := ttft("--api-server-count", "1"); one <= stated {
		t.Fatalf("one API server gives %.3f ms against %.3f ms with 2; the workload no longer exercises "+
			"render contention", one, stated)
	}
}

// With EPLB on, vLLM refuses an expert-parallel width that does not divide the experts plus the
// redundant ones ("EPLB currently only supports even distribution of experts across ranks",
// vllm/model_executor/layers/fused_moe/layer.py:283-291@0fda86a35419). The dp 2 MoE scenario's
// 256 experts with 1 redundant are 257 over width 4: refused with exit 1 and the rule's message.
// The closest accepted layout, 4 redundant (260 over 4), runs (SIM-9). The same 4 redundant
// with EPLB off is refused.
func TestRunCmd_RefusesAnEPLBLayoutWhoseExpertsDoNotDivide(t *testing.T) {
	eplb := func(redundant string) string {
		return dp032Variant(t, "      async_scheduling: false\n      enable_eplb: true\n"+
			"      eplb_config:\n        num_redundant_experts: "+redundant+"\n")
	}
	run := func(dir string) []string {
		return []string{"run", "--scenarios", dir, "--scenario", "v032-dp2.yaml",
			"--rate", "4", "--num-requests", "4", "--seed", "1"}
	}
	const want = "256 experts plus 1 redundant is 257, which expert-parallel width 4 does not divide; " +
		"3 more redundant experts would make it divide"
	_, stderr, err := runKernelCLI(t, run(eplb("1"))...)
	var exit *exec.ExitError
	if !errors.As(err, &exit) || exit.ExitCode() != 1 || !strings.Contains(stderr, "level=fatal") ||
		!strings.Contains(stderr, want) {
		t.Errorf("want exit 1 with a fatal %q, got err=%v\n%s", want, err, lastLines(stderr, 4))
	}
	if out, stderr, err := runKernelCLI(t, run(eplb("4"))...); err != nil || !completedIs(out, 4) {
		t.Errorf("260 experts over width 4 divide and must run: %v\n%s", err, lastLines(stderr, 4))
	}
	// Redundant experts with EPLB off are refused at startup too
	// (eplb-needs-expert-parallelism, vllm/config/parallel.py@0fda86a35419).
	off := dp032Variant(t, "      async_scheduling: false\n      eplb_config:\n        num_redundant_experts: 4\n")
	const wantOff = "num_redundant_experts is 4 but enable_eplb is off"
	_, stderr, err = runKernelCLI(t, run(off)...)
	if !errors.As(err, &exit) || exit.ExitCode() != 1 || !strings.Contains(stderr, wantOff) {
		t.Errorf("want exit 1 with %q, got err=%v\n%s", wantOff, err, lastLines(stderr, 4))
	}
}

// SIM-1: a scenario that names its engine with engine_version, a field no scenario has, is
// refused before anything runs, with a message naming the field and the engine block that
// replaces it. The fixture states engine: {kind} and runs (the closest accepted scenario,
// SIM-9); this variant adds the removed field.
func TestRunCmd_EngineVersionIsRefusedNamingTheEngineBlock(t *testing.T) {
	dir := writeColocatedVariant(t, "engine:\n  kind: vllm\n", "engine:\n  kind: vllm\nengine_version: \"0.35.0\"\n")
	stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "variant.yaml",
		"--rate", "4", "--num-requests", "4", "--seed", "1")
	if err == nil {
		t.Fatalf("a scenario stating engine_version ran:\n%s", lastLines(stdout, 5))
	}
	for _, want := range []string{"field engine_version not found", "engine: {kind: vllm}"} {
		if !strings.Contains(stderr, want) {
			t.Errorf("the refusal must contain %q; stderr:\n%s", want, lastLines(stderr, 6))
		}
	}
	accepted := writeColocatedVariant(t)
	if out, accErr, err := runKernelCLI(t, "run", "--scenarios", accepted, "--scenario", "variant.yaml",
		"--rate", "4", "--num-requests", "4", "--seed", "1"); err != nil || !completedIs(out, 4) {
		t.Fatalf("the same scenario stating engine: {kind} must run: %v\n%s", err, lastLines(accErr, 5))
	}
}

// modelledVLLMVersion is the vLLM version this build models, as stack.json states it.
func modelledVLLMVersion(t *testing.T) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("..", "stack.json"))
	if err != nil {
		t.Fatal(err)
	}
	var s struct {
		Engines []struct {
			Kind    string `json:"kind"`
			Version string `json:"version"`
		} `json:"engines"`
	}
	if err := json.Unmarshal(b, &s); err != nil {
		t.Fatal(err)
	}
	for _, e := range s.Engines {
		if e.Kind == "vllm" && e.Version != "" {
			return e.Version
		}
	}
	t.Fatal("stack.json names no vllm engine version")
	return ""
}
