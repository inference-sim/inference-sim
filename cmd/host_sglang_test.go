package cmd

import (
	"encoding/json"
	blissglang "github.com/inference-sim/inference-sim/engines/sglang"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/spf13/cobra"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// The host adopts an SGLang run from the engine it built (design SIM-21, inference-sim#2587):
// what it holds of the pool is what SGLang resolved, and no rule of another engine judges the
// scenario.

// sglangGateScenarios copies the named scenarios of the byte gate into a directory of their own,
// with edit applied to each text, and returns the directory.
func sglangGateScenarios(t *testing.T, edit func(name, text string) string, names ...string) string {
	t.Helper()
	dir := t.TempDir()
	for _, n := range names {
		raw, err := os.ReadFile(filepath.Join("..", "testdata", "bytegate", "scenarios", n+".yaml"))
		if err != nil {
			t.Fatal(err)
		}
		text := string(raw)
		if edit != nil {
			text = edit(n, text)
		}
		if err := os.WriteFile(filepath.Join(dir, n+".yaml"), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

// adoptedSizing adopts the scenario in process, as `blis run` does, and returns what the host
// holds of the pool afterwards.
func adoptedSizing(t *testing.T, dir, scenario string) sizedKnobs {
	t.Helper()
	_, catalog, registry := kernelRepos(t)
	setupKernelTestFixtures(t)
	saved := currentSizedKnobs()
	savedModel, savedGPU, savedTP, savedEP := model, gpu, tensorParallelism, enableExpertParallel
	t.Cleanup(func() {
		totalKVBlocks, blockSizeTokens, maxNumSeqs = saved.kvBlocks, saved.blockSize, saved.maxNumSeqs
		maxNumBatchedTokens, maxModelLen, numSpeculativeTokens = saved.maxBatched, saved.maxModelLen, saved.specTokens
		dataParallelism, noEnablePrefixCaching = saved.dp, saved.noPrefixCaching
		model, gpu, tensorParallelism, enableExpertParallel = savedModel, savedGPU, savedTP, savedEP
		adoptedSGLang = nil
	})
	cmd := &cobra.Command{}
	registerSimConfigFlags(cmd)
	if err := cmd.ParseFlags([]string{"--scenario", scenario + ".yaml", "--scenarios", dir, "--registry", registry, "--catalog", catalog}); err != nil {
		t.Fatal(err)
	}
	adoptKernelDeployment(cmd)
	return currentSizedKnobs()
}

// engineAdopted builds the scenario's engine as the host does and returns what it states.
func engineAdopted(t *testing.T, dir, scenario string) engine.Adopted {
	t.Helper()
	_, catalog, registry := kernelRepos(t)
	setupKernelTestFixtures(t)
	_ = catalog
	_ = registry
	spec, data := sglangTestSpec(t, "glm-5-h200-fp8-sglang-tp8.yaml")
	spec.Roots = contractRoots(filepath.Join(dir, scenario+".yaml"))
	e, err := newContractEngine(spec, data)
	if err != nil {
		t.Fatal(err)
	}
	a, err := engine.Adopt(e)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

// A pool that states no page is paged as SGLang pages it (1 on a CUDA chip for a model with no
// page rule of its own), never a number the host picks; a stated page reaches the host as stated.
func TestSGLangHostPageSizeIsTheEnginesResolvedPage(t *testing.T) {
	dir := sglangGateScenarios(t, nil, "sglang-llama-default", "sglang-llama-stated", "sglang-glm5-h200-tp8")
	for _, tc := range []struct {
		scenario string
		want     int64
	}{{"sglang-llama-default", 1}, {"sglang-llama-stated", 1}} {
		if got := adoptedSizing(t, dir, tc.scenario).blockSize; got != tc.want {
			t.Errorf("%s: the host's KV block is %d tokens, want SGLang's %d", tc.scenario, got, tc.want)
		}
	}
	// Whatever the engine resolves for a sparse-attention model, the host holds exactly that.
	want := int64(engineAdopted(t, dir, "sglang-glm5-h200-tp8").Plan.PageTokens)
	if got := adoptedSizing(t, dir, "sglang-glm5-h200-tp8").blockSize; got != want || want <= 0 {
		t.Errorf("the host's KV block is %d tokens and the engine resolved %d", got, want)
	}
}

// The batch bound the router and the autoscaler read is SGLang's max_running_requests, stated
// or resolved, not vLLM's default for the chip.
func TestSGLangHostBatchBoundIsMaxRunningRequests(t *testing.T) {
	dir := sglangGateScenarios(t, nil, "sglang-llama-max-running", "sglang-llama-default")
	if got := adoptedSizing(t, dir, "sglang-llama-max-running").maxNumSeqs; got != 48 {
		t.Errorf("max_running_requests 48 states the bound; the host holds %d", got)
	}
	want := int64(engineAdopted(t, dir, "sglang-llama-default").Plan.Batch.Requests)
	if got := adoptedSizing(t, dir, "sglang-llama-default").maxNumSeqs; got != want || want == 256 {
		t.Errorf("an unstated bound is SGLang's resolved %d; the host holds %d", want, got)
	}
}

// Every call from the host into engine code crosses the registry handle of the pool's engine kind,
// where it is attributed (design X30, rule 4). Adopting an SGLang scenario attributes its calls to
// SGLang and to no other engine; building a vLLM pool attributes its calls to vLLM.
func TestEveryCallIntoAnEngineIsAttributedToTheEngineOfThePoolItServed(t *testing.T) {
	scenarios, _, _ := kernelRepos(t)
	sgDir := sglangGateScenarios(t, nil, "sglang-llama-default", "sglang-llama-stated", "sglang-glm-eagle")
	for _, s := range []string{"sglang-llama-default", "sglang-llama-stated"} {
		engineCalls.Reset()
		adoptedSizing(t, sgDir, s)
		calls := engineCalls.Calls()
		if len(calls) == 0 {
			t.Fatalf("%s: adopting the pool made no call through the handle", s)
		}
		for _, c := range calls {
			if c.Kind != engineKindSGLang || c.Pool != 0 || !strings.HasSuffix(c.Scenario, s+".yaml") {
				t.Errorf("%s: call %+v is not an SGLang call for pool 0 of this scenario", s, c)
			}
		}
	}
	// A vLLM pool built through the same host: attributed to vLLM.
	const vl = "llama-3.1-70b-instruct-h200-fp8-vllm-tp4"
	adoptedSizing(t, scenarios, vl)
	engineCalls.Reset()
	ref, err := selectEngine(filepath.Join(scenarios, vl+".yaml"))
	if err != nil {
		t.Fatal(err)
	}
	spec := engine.Spec{Kind: ref.Kind, UpstreamVersion: ref.Version, Roots: contractRoots(filepath.Join(scenarios, vl+".yaml")), Pool: 0, Seed: 1}
	if _, err := newContractEngine(spec, mustRunData()); err != nil {
		t.Fatal(err)
	}
	if k := engineCalls.Kinds(); len(k) != 1 || k[0] != "vllm" {
		t.Errorf("building a vLLM pool attributed calls to %v", k)
	}
}

// Engines of different kinds do not affect each other: what the host adopts of a vLLM pool, and of
// an SGLang pool, is the same whichever is adopted first and however often the other was adopted
// between. (Pools in separate deployments, SIM-16, are not yet a thing a run can hold; this checks
// what a single process can: no state one engine's adoption leaves is read by the other's.)
func TestAdoptingOneEnginesPoolLeavesAnothersAdoptionUnchanged(t *testing.T) {
	scenarios, _, _ := kernelRepos(t)
	sgDir := sglangGateScenarios(t, nil, "sglang-llama-default")
	const vl = "llama-3.1-70b-instruct-h200-fp8-vllm-tp4"
	vAlone := adoptedSizing(t, scenarios, vl)
	sAlone := adoptedSizing(t, sgDir, "sglang-llama-default")
	for round := 0; round < 2; round++ {
		if got := adoptedSizing(t, scenarios, vl); got != vAlone {
			t.Errorf("round %d: the vLLM pool adopts as %+v after an SGLang pool, %+v alone", round, got, vAlone)
		}
		if got := adoptedSizing(t, sgDir, "sglang-llama-default"); got != sAlone {
			t.Errorf("round %d: the SGLang pool adopts as %+v after a vLLM pool, %+v alone", round, got, sAlone)
		}
	}
}

// A stated SGLang page that vLLM's sparse-attention rule would refuse is SGLang's to judge: the run
// is answered, and its text names no vLLM rule.
func TestSGLangPageVLLMsRuleWouldRefuseIsJudgedBySGLang(t *testing.T) {
	dir := sglangGateScenarios(t, func(_, s string) string {
		return strings.Replace(s, "context_length: 202752", "context_length: 202752\n      page_size: 16", 1)
	},
		"sglang-glm5-h200-tp8")
	out, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "sglang-glm5-h200-tp8.yaml", "--rate", "4", "--num-requests", "4", "--seed", "1")
	if err != nil || strings.Contains(stderr, "block_size") {
		t.Fatalf("the scenario is judged by vLLM's block rule: %v\n%s", err, lastLines(stderr, 3))
	}
	if !completedIs(out, 4) {
		t.Errorf("want 4 completed requests")
	}
}

// SGLang's context length, when the block states none, is the one SGLang derives from the
// checkpoint's position facts (get_context_length; for llama-3.1-8b-instruct, its 131072 positions
// under llama3 RoPE), so the run starts. A stated context_length above that derived length is refused
// by the engine, as SGLang refuses it (_derive_context_length, model_config.py:1488-1510@c4af57ff).
// The host demands nothing itself.
func TestSGLangContextLengthIsTheEnginesToDeriveAndRefuse(t *testing.T) {
	for _, c := range []struct {
		line    string
		refused bool
	}{{"", false}, {"      context_length: 131072", false}, {"      context_length: 131073", true}} {
		dir := sglangGateScenarios(t, func(_, s string) string {
			var keep []string
			for _, l := range strings.Split(s, "\n") {
				if strings.Contains(l, "context_length:") {
					if c.line == "" {
						continue
					}
					l = c.line
				}
				keep = append(keep, l)
			}
			return strings.Join(keep, "\n")
		}, "sglang-llama-stated")
		_, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "sglang-llama-stated.yaml", "--rate", "4", "--num-requests", "4", "--seed", "1")
		if (err != nil) != c.refused {
			t.Errorf("context_length line %q: refused %v, want %v\n%s", c.line, err != nil, c.refused, lastLines(stderr, 3))
			continue
		}
		if c.refused && (!strings.Contains(stderr, "engine sglang "+blissglang.Upstream.Version) ||
			!strings.Contains(stderr, "greater than the derived context_length (131072)")) {
			t.Errorf("the refusal is not the engine's, for the derived length:\n%s", lastLines(stderr, 3))
		}
	}
}

// The Result names no twin: the host no longer reads the pool through another engine.
func TestSGLangResultCarriesNoTwinSubstitution(t *testing.T) {
	dir := sglangGateScenarios(t, nil, "sglang-llama-stated")
	out, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "sglang-llama-stated.yaml", "--rate", "4", "--num-requests", "4", "--seed", "1")
	if err != nil {
		t.Fatalf("%v\n%s", err, lastLines(stderr, 3))
	}
	for _, name := range []string{"host_side_facts", "host_overheads", "vLLM-form twin"} {
		if strings.Contains(out, name) {
			t.Errorf("the Result still names %q", name)
		}
	}
}

// A prefill/decode pair is answered: each request's two legs run on SGLang's own prefill and decode nodes, the
// decode node's first token is the client's, and every request reaches a fate (SIM-7).
func TestSGLangDisaggregatedPairIsAnswered(t *testing.T) {
	dir := sglangGateScenarios(t, nil, "sglang-llama-pd")
	copyRouterFragment(t, dir)
	out, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "sglang-llama-pd.yaml", "--num-instances", "2",
		"--prefill-instances", "1", "--decode-instances", "1", "--rate", "4", "--num-requests", "6", "--seed", "1")
	if err != nil {
		t.Fatalf("the pair was refused: %v\n%s", err, lastLines(stderr, 3))
	}
	if !completedIs(out, 6) {
		t.Errorf("not every request completed:\n%s", lastLines(stderr, 3))
	}
	if strings.Contains(stderr, "dropping request") {
		t.Errorf("requests were dropped:\n%s", lastLines(stderr, 3))
	}
}

func TestSGLangDisaggregatedPairRefusesExplicitGPUPlacement(t *testing.T) {
	dir := sglangGateScenarios(t, func(_, text string) string {
		return strings.NewReplacer(
			"- role: prefill\n", "- role: prefill\n    gpu_placements: [{node: 0, gpu: 0}]\n",
			"- role: decode\n", "- role: decode\n    gpu_placements: [{node: 0, gpu: 1}]\n",
		).Replace(text)
	}, "sglang-llama-pd")
	copyRouterFragment(t, dir)
	out, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "sglang-llama-pd.yaml", "--num-instances", "2",
		"--prefill-instances", "1", "--decode-instances", "1", "--rate", "4", "--num-requests", "6", "--seed", "1")
	if err == nil || !strings.Contains(stderr, "SGLang P/D does not support gpu_placements") || out != "" {
		t.Fatalf("want a named startup refusal with no Result, got %v\n%s\n%s", err, lastLines(stderr, 3), lastLines(out, 1))
	}
}

// A decode node whose KV pool runs out while its requests decode would retract one to its backup, which the engine does
// not model. The run ends cleanly at that moment: no panic, a Result, every request with a fate (dropped as unservable),
// and the cause named, not an issue number. Saturating the pair (rate 400, 1,500-token prompts, 3,000-token outputs)
// reaches it after about 15 s of simulated time.
func TestSGLangDecodeKVExhaustionEndsTheRunByNameNotByPanic(t *testing.T) {
	dir := sglangGateScenarios(t, nil, "sglang-llama-pd")
	copyRouterFragment(t, dir)
	out, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "sglang-llama-pd.yaml", "--num-instances", "2",
		"--prefill-instances", "1", "--decode-instances", "1", "--rate", "400", "--num-requests", "600",
		"--prompt-tokens", "1500", "--output-tokens", "3000", "--seed", "1")
	if err != nil {
		t.Fatalf("the run did not end cleanly: %v\n%s", err, lastLines(stderr, 4))
	}
	if strings.Contains(stderr, "panic:") {
		t.Fatalf("the run panicked:\n%s", lastLines(stderr, 6))
	}
	var res struct {
		Requests struct {
			Generated, Completed int
			Dropped              struct{ Unservable int }
		}
		EngineRefusals []struct {
			Member  string `json:"member"`
			Pool    string `json:"pool"`
			AtUs    int64  `json:"at_us"`
			Cause   string `json:"cause"`
			Held    int    `json:"held_requests"`
			Dropped int    `json:"dropped_requests"`
		} `json:"engine_refusals"`
	}
	if err := json.Unmarshal([]byte(out), &res); err != nil {
		t.Fatalf("no Result: %v", err)
	}
	// The refusal is in the Result (design DEV-9's dropped fate, SIM-7, SIM-9): the engine, its pool, the
	// simulated time and the named cause, not only a warning on stderr.
	if len(res.EngineRefusals) != 1 {
		t.Fatalf("the Result carries %d engine refusals, want 1 (the decode instance)", len(res.EngineRefusals))
	}
	ref := res.EngineRefusals[0]
	if ref.Pool != "decode" || ref.Member == "" || ref.AtUs <= 0 || ref.Dropped == 0 {
		t.Errorf("the refusal does not name its engine, pool, time and held requests: %+v", ref)
	}
	for _, want := range []string{"decode KV exhaustion needs retraction", "not modelled"} {
		if !strings.Contains(ref.Cause, want) {
			t.Errorf("the refusal's cause does not say %q: %q", want, ref.Cause)
		}
	}
	if strings.Contains(ref.Cause, "#2352") || strings.Contains(ref.Cause, "refused:") {
		t.Errorf("the cause names an issue number or carries the sentinel's prefix: %q", ref.Cause)
	}
	// The run's only unservable drops are this refusal's, so its count of dropped requests (held and later
	// arrivals) is the number of requests whose fate in the Result is dropped as unservable.
	if ref.Dropped != res.Requests.Dropped.Unservable {
		t.Errorf("the refusal counts %d dropped requests but the Result's fates drop %d as unservable", ref.Dropped, res.Requests.Dropped.Unservable)
	}
	if ref.Held == 0 || ref.Held > ref.Dropped {
		t.Errorf("the refusal held %d requests and dropped %d: it drops each it held", ref.Held, ref.Dropped)
	}
	if got := res.Requests.Completed + res.Requests.Dropped.Unservable; got != res.Requests.Generated || res.Requests.Dropped.Unservable == 0 {
		t.Errorf("%d generated, %d completed, %d dropped: every request must reach a fate and the refused ones are dropped as unservable",
			res.Requests.Generated, res.Requests.Completed, res.Requests.Dropped.Unservable)
	}
}

// A decider that sends some requests to the decode pool alone cannot work with SGLang: its decode node serves no
// request without a prefill leg (llm-d's SGLang guide). The run is answered and each such request reaches a fate:
// dropped, named by the engine's refusal, and none is completed as if it had been prefilled.
func TestSGLangDecodeOnlyRequestIsDroppedByName(t *testing.T) {
	dir := sglangGateScenarios(t, nil, "sglang-llama-pd")
	copyRouterFragment(t, dir)
	raw, err := os.ReadFile(filepath.Join(dir, "router", "pd-always.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	prefix := strings.NewReplacer("- type: always-disagg-pd-decider", "- type: prefix-based-pd-decider\n  parameters:\n    nonCachedTokens: 100000",
		"prefill: always-disagg-pd-decider", "prefill: prefix-based-pd-decider").Replace(string(raw))
	if err := os.WriteFile(filepath.Join(dir, "router", "pd-prefix.yaml"), []byte(prefix), 0o644); err != nil {
		t.Fatal(err)
	}
	sc, err := os.ReadFile(filepath.Join(dir, "sglang-llama-pd.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "sglang-llama-pd.yaml"), []byte(strings.Replace(string(sc), "router/pd-always.yaml", "router/pd-prefix.yaml", 1)), 0o644); err != nil {
		t.Fatal(err)
	}
	out, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "sglang-llama-pd.yaml", "--num-instances", "2",
		"--prefill-instances", "1", "--decode-instances", "1", "--rate", "4", "--num-requests", "6", "--seed", "1")
	if err != nil {
		t.Fatalf("%v\n%s", err, lastLines(stderr, 3))
	}
	if !strings.Contains(stderr, "a decode node cannot serve a request alone") || completedIs(out, 6) {
		t.Errorf("decode-only requests were not dropped by name:\n%s", lastLines(stderr, 3))
	}
}

func copyRouterFragment(t *testing.T, dir string) {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("..", "testdata", "bytegate", "scenarios", "router", "pd-always.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(dir, "router"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "router", "pd-always.yaml"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
}

// An SGLang run whose policy bundle places instances in node pools of two chips is answered, each
// instance priced on its pool's chip (SIM-17): the variant for the second chip is opened through
// the engine, once, and no pool is refused for carrying another chip than the scenario's.
func TestSGLangRunWithNodePoolsOfTwoChipsIsAnswered(t *testing.T) {
	dir := sglangGateScenarios(t, func(_, s string) string {
		s = strings.Replace(s, "  nodes: 1\n", "  nodes: 2\n  pools:\n    - name: fast\n      hardware: h100\n    - name: older\n      hardware: h200\n", 1)
		return strings.Replace(s, "    nodes: 1\n", "    nodes: 2\n", 1)
	}, "sglang-llama-stated")
	bundle := filepath.Join(dir, "bundle.yaml")
	text := "node_pools:\n" +
		"  - {name: fast, gpu_type: h100, gpus_per_node: 8, gpu_memory_gib: 79.1895752, initial_nodes: 1, min_nodes: 1, max_nodes: 1, cost_per_hour: 20}\n" +
		"  - {name: older, gpu_type: h200, gpus_per_node: 8, gpu_memory_gib: 139.80072021, initial_nodes: 1, min_nodes: 1, max_nodes: 1, cost_per_hour: 32}\n" +
		"instance_lifecycle:\n  warm_start_initial_instances: true\n"
	if err := os.WriteFile(bundle, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	out, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "sglang-llama-stated.yaml", "--policy-config", bundle,
		"--num-instances", "2", "--rate", "4", "--num-requests", "8", "--seed", "1")
	if err != nil || !completedIs(out, 8) {
		t.Fatalf("a run with node pools of two chips is answered: %v\n%s", err, lastLines(stderr, 3))
	}
}

// A prefill/decode pair of different widths reports each pool under its own role: the memory of
// the prefill pool (one GPU a replica) and of the decode pool (two), and the kernel evidence of
// each, not one block under "colocated" that holds the last pool's evidence.
func TestSGLangPDPairReportsEachPoolsMemoryAndEvidenceUnderItsRole(t *testing.T) {
	dir := sglangGateScenarios(t, func(_, s string) string {
		i := strings.Index(s, "  - role: decode")
		return s[:i] + strings.Replace(s[i:], "tp: 1", "tp: 2", 1)
	}, "sglang-llama-pd")
	copyRouterFragment(t, dir)
	out, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "sglang-llama-pd.yaml", "--num-instances", "2",
		"--prefill-instances", "1", "--decode-instances", "1", "--rate", "4", "--num-requests", "6", "--seed", "2")
	if err != nil {
		t.Fatalf("%v\n%s", err, lastLines(stderr, 3))
	}
	var doc struct {
		Reports struct {
			Kernel map[string]struct {
				Total  int `json:"total"`
				Memory struct {
					GPUsPerReplica int `json:"gpus_per_replica"`
				} `json:"memory"`
			} `json:"kernel"`
		} `json:"reports"`
	}
	if err := json.Unmarshal([]byte(out), &doc); err != nil {
		t.Fatal(err)
	}
	k := doc.Reports.Kernel
	if _, held := k["colocated"]; held || len(k) != 2 {
		t.Fatalf("the kernel section holds %d roles (colocated held: %v); want prefill and decode", len(k), held)
	}
	if got := k["prefill"].Memory.GPUsPerReplica; got != 1 {
		t.Errorf("prefill memory: %d GPUs a replica, want 1", got)
	}
	if got := k["decode"].Memory.GPUsPerReplica; got != 2 {
		t.Errorf("decode memory: %d GPUs a replica, want 2", got)
	}
	if k["prefill"].Total == 0 || k["decode"].Total == 0 {
		t.Errorf("a role carries no kernel evidence: prefill %d, decode %d", k["prefill"].Total, k["decode"].Total)
	}
}

// A trace exported by an SGLang push-model P/D run, replayed with the same flags, reproduces the run
// (design DEV-7: run, export and replay under the same configuration give an identical Result; INV-13).
// The replay builds the same placement, dual dispatch and peer WRITE pricing as the run, so nothing is
// silently dropped: the per-request rows and the cluster figures match, and the P/D legs are really there.
func TestSGLangPDReplayReproducesTheRun(t *testing.T) {
	dir := sglangGateScenarios(t, nil, "sglang-llama-pd")
	copyRouterFragment(t, dir)
	prefix := filepath.Join(t.TempDir(), "trace")
	flags := []string{"--scenarios", dir, "--scenario", "sglang-llama-pd.yaml", "--num-instances", "2",
		"--prefill-instances", "1", "--decode-instances", "1", "--seed", "1", "--horizon", "9223372036854775807"}
	runOut, stderr, err := runKernelCLI(t, append([]string{"run", "--rate", "4", "--num-requests", "12",
		"--prompt-tokens", "512", "--output-tokens", "32", "--trace-output", prefix}, flags...)...)
	if err != nil {
		t.Fatalf("run: %v\n%s", err, lastLines(stderr, 3))
	}
	replayOut, stderr, err := runKernelCLI(t, append([]string{"replay", "--trace-header", prefix + ".yaml",
		"--trace-data", prefix + ".csv"}, flags...)...)
	if err != nil {
		t.Fatalf("replay: %v\n%s", err, lastLines(stderr, 3))
	}
	if n := clusterMetricInt(t, runOut, "completed_requests"); n != 12 {
		t.Fatalf("the parity check would be vacuous: the run completed %d of 12 requests", n)
	}
	for name, out := range map[string]string{"run": runOut, "replay": replayOut} {
		if !strings.Contains(out, "decode") || !strings.Contains(out, "prefill") {
			t.Errorf("the %s's Result names no prefill and decode pools: the disaggregated placement was not built", name)
		}
	}
	if a, b := inv13View(t, runOut), inv13View(t, replayOut); a != b {
		t.Errorf("the replay of an SGLang P/D run differs from the run\n--- run\n%s\n--- replay\n%s", a, b)
	}
}
