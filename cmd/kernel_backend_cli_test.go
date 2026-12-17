package cmd

import (
	"bytes"
	"fmt"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/build"
	"github.com/inference-sim/inference-sim/engines/vllm/core/kernelmodel"
	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/sim/cluster"
	"github.com/inference-sim/inference-sim/sim/workload"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"
	"pgregory.net/rapid"
)

// Behavioral contract for the blis-latency-kernel backend -- the only latency backend --
// on `blis run` and `blis replay`.
//
// The kernel prices every step of `blis run` and `blis replay`, with every serving knob
// on the CLI -- P/D roles, dp placement, speculative tokens, workload specs -- driven
// against it. These tests pin that behaviour at the CLI boundary rather than on the wiring.
//
// Each leg re-execs this test binary as a real `blis` invocation so the cobra tree
// executes and a logrus.Fatalf surfaces as a non-zero exit, following
// cmd/catalog_cli_test.go.
//
//	C1 — a kernel run completes and reports metrics.
//	C3 — a scenario stating dp > 1 and expert parallelism runs.
//	C5 — a missing scenario is refused naming what could not be resolved, never
//	     silently served by another backend.

const kernelLegEnv = "BLIS_KERNEL_LEG"

// kernelRepos is the three artifact roots a kernel scenario resolves against: the cost model's
// generated fixtures (testdata/kernel/aisimulate) and the catalog and registry of the pinned
// the substrate.
func kernelRepos(t *testing.T) (scenarios, catalog, registry string) {
	t.Helper()
	return testScenariosDir(t), testCatalogDir(), testRegistryDir()
}

// testScenariosDir is testScenarios as an absolute path.
func testScenariosDir(t *testing.T) string {
	t.Helper()
	dir, err := filepath.Abs(testScenarios)
	if err != nil {
		t.Fatal(err)
	}
	return dir
}

// testScenarios is the cost model's generated fixtures, relative to this package's directory,
// for a subprocess leg that has no *testing.T. The fixtures name no engine version and state only
// what their corpus states (X19).
const testScenarios = "../testdata/kernel/aisimulate"

func runKernelLeg(t *testing.T, leg string, extra ...string) (stdout, stderr string, err error) {
	t.Helper()
	cmd := exec.Command(os.Args[0], "-test.run=^TestRunCmd_KernelBackend$")
	env := append(os.Environ(), kernelLegEnv+"="+leg)
	if len(extra) > 0 {
		env = append(env, "BLIS_KERNEL_EXTRA="+strings.Join(extra, "\x1f"))
	}
	cmd.Env = env
	var out, errBuf bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &errBuf
	err = cmd.Run()
	return out.String(), errBuf.String(), err
}

// TestRunCmd_KernelBackend drives the real CLI on the kernel backend.
func TestRunCmd_KernelBackend(t *testing.T) {
	if leg := os.Getenv(kernelLegEnv); leg != "" {
		args := []string{
			"run",
			"--scenario", os.Getenv("BLIS_KERNEL_SCENARIO"),
			"--scenarios", os.Getenv("BLIS_KERNEL_SCENARIOS"),
			"--catalog", os.Getenv("BLIS_KERNEL_CATALOG"),
			"--registry", os.Getenv("BLIS_KERNEL_REGISTRY"),
			"--seed", "42", "--num-requests", "8", "--concurrency", "2",
			"--defaults-filepath", "../defaults.yaml",
		}
		if e := os.Getenv("BLIS_KERNEL_EXTRA"); e != "" {
			args = append(args, strings.Split(e, "\x1f")...)
		}
		rootCmd.SetArgs(args)
		if execErr := rootCmd.Execute(); execErr != nil {
			os.Exit(1)
		}
		os.Exit(0)
	}

	scenarios, catalog, registry := kernelRepos(t)
	t.Setenv("BLIS_KERNEL_SCENARIOS", scenarios)
	t.Setenv("BLIS_KERNEL_CATALOG", catalog)
	t.Setenv("BLIS_KERNEL_REGISTRY", registry)

	tests := []struct {
		name      string
		scenario  string
		extra     []string
		wantFatal bool
		wantMsg   string
	}{
		{
			// C1: the run completes on the kernel and prints metrics.
			name:     "a kernel run reports metrics",
			scenario: "gpt-oss-120b-h200-fp4-vllm-tp4.yaml",
		},
		{
			// The deployment has one source. Re-supplying a fact the scenario states is
			// refused naming both, rather than reconciled by precedence logic.
			name:      "a duplicated deployment flag is refused",
			scenario:  "gpt-oss-120b-h200-fp4-vllm-tp4.yaml",
			extra:     []string{"--tp", "2"},
			wantFatal: true,
			wantMsg:   "unknown flag: --tp",
		},
		{
			// The engine knobs that size admission and the KV pool are the kernel's answers
			// for the pool. A flag restating one would run a scheduler sized differently from
			// the engine the kernel priced, so it is refused naming where the answer comes from.
			name:      "a restated engine knob is refused",
			scenario:  "gpt-oss-120b-h200-fp4-vllm-tp4.yaml",
			extra:     []string{"--total-kv-blocks", "100"},
			wantFatal: true,
			wantMsg:   "unknown flag: --total-kv-blocks",
		},
		{
			// C3: the kernel models DP/EP step time, so a scenario that states expert
			// parallelism runs.
			name:     "a scenario with expert parallelism runs",
			scenario: "minimax-m2.5-b200-fp4-vllm-tp2-ep4-dp2.yaml",
		},
		{
			// C5: an unresolvable scenario is refused naming it, not served by a
			// fallback backend.
			name:      "a missing scenario is refused",
			scenario:  "no-such-scenario.yaml",
			wantFatal: true,
			wantMsg:   "no-such-scenario",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("BLIS_KERNEL_SCENARIO", tt.scenario)
			stdout, stderr, err := runKernelLeg(t, "go", tt.extra...)

			if tt.wantFatal {
				if err == nil {
					t.Fatalf("expected refusal for scenario %q\nstdout:\n%s", tt.scenario, stdout)
				}
				if tt.wantMsg != "" && !strings.Contains(stderr, tt.wantMsg) {
					t.Errorf("refusal should name %q, got stderr:\n%s", tt.wantMsg, stderr)
				}
				return
			}
			if err != nil {
				t.Fatalf("expected the run to succeed, got %v\nstderr:\n%s", err, stderr)
			}
			// Non-vacuity: a silently-empty run would otherwise satisfy "no error".
			if !completedAny(stdout) {
				t.Errorf("expected simulation metrics on stdout, got:\n%s", stdout)
			}
		})
	}
}

// A kernel run's Result must attribute the result to the catalog it read, as every other
// backend's does (#1900): the catalog supplies the model graph, the chip and the fabric, so a
// result without a catalog record cannot be reproduced. The Result's data.catalog names the
// source and the content hash.
func TestRunCmd_KernelBackend_RecordsCatalogProvenance(t *testing.T) {
	scenarios, catalog, registry := kernelRepos(t)
	t.Setenv("BLIS_KERNEL_SCENARIOS", scenarios)
	t.Setenv("BLIS_KERNEL_CATALOG", catalog)
	t.Setenv("BLIS_KERNEL_REGISTRY", registry)
	t.Setenv("BLIS_KERNEL_SCENARIO", "gpt-oss-120b-h200-fp4-vllm-tp4.yaml")

	stdout, stderr, err := runKernelLeg(t, "go")
	if err != nil {
		t.Fatalf("kernel run failed: %v\nstderr:\n%s", err, stderr)
	}
	got := parseResult(t, stdout).Data.Catalog
	if got.Source != result.SourcePath {
		t.Errorf("data.catalog.source is %q, want %q (the catalog the run read)", got.Source, result.SourcePath)
	}
	if len(got.Hash) != 64 || got.CombinedHash == "" {
		t.Errorf("data.catalog carries no content hash: %+v", got)
	}
}

// The run is sized from the kernel and from nothing else: every engine knob the simulated
// scheduler reads is the kernel's Settings answer for the pool, per data-parallel rank.
// Checked on a dense deployment and on a dp=2 MoE one, where the per-rank budget and the
// aggregate differ -- the case a mix-up between them would get wrong.
func TestAdoptKernelDeployment_SizesTheRunFromTheKernel(t *testing.T) {
	scenarios, catalog, registry := kernelRepos(t)
	saved := []any{kernelScenario, kernelScenarioDir, registryPath,
		catalogPath, totalKVBlocks, blockSizeTokens, maxNumSeqs, maxNumBatchedTokens, maxModelLen,
		noEnablePrefixCaching, numSpeculativeTokens, speculativeMethod, model, gpu,
		tensorParallelism, dataParallelism, enableExpertParallel, kernelOpened,
		kernelDeploymentExperts, kernelDeploymentTopK}
	defer func() {
		kernelScenario, kernelScenarioDir, registryPath = saved[0].(string), saved[1].(string), saved[2].(string)
		catalogPath, totalKVBlocks, blockSizeTokens = saved[3].(string), saved[4].(int64), saved[5].(int64)
		maxNumSeqs, maxNumBatchedTokens, maxModelLen = saved[6].(int64), saved[7].(int64), saved[8].(int64)
		noEnablePrefixCaching, numSpeculativeTokens = saved[9].(bool), saved[10].(int)
		speculativeMethod, model, gpu = saved[11].(string), saved[12].(string), saved[13].(string)
		tensorParallelism, dataParallelism, enableExpertParallel = saved[14].(int), saved[15].(int), saved[16].(bool)
		kernelOpened, _ = saved[17].(*kernelmodel.Model)
		kernelDeploymentExperts, kernelDeploymentTopK = saved[18].(int), saved[19].(int)
	}()

	for _, scenario := range []string{
		"llama-3.1-70b-instruct-h200-fp8-vllm-tp4.yaml",
		"minimax-m2.5-b200-fp4-vllm-tp2-ep4-dp2.yaml",
	} {
		t.Run(scenario, func(t *testing.T) {
			cmd := &cobra.Command{}
			registerSimConfigFlags(cmd)
			if err := cmd.ParseFlags([]string{
				"--scenario", scenario,
				"--scenarios", scenarios, "--registry", registry, "--catalog", catalog,
			}); err != nil {
				t.Fatal(err)
			}
			adoptKernelDeployment(cmd)

			// The oracle is the scenario opened independently, not the model adoption kept:
			// were adoption to open the wrong pool, the two would disagree.
			independent, err := kernelmodel.Open(scenario,
				reposOf(scenarios, catalog, registry))
			if err != nil {
				t.Fatal(err)
			}
			st, err := independent.Settings()
			if err != nil {
				t.Fatal(err)
			}
			for _, c := range []struct {
				name      string
				got, want int64
			}{
				{"KV blocks per replica", totalKVBlocks, st.KVBlocks},
				{"block size", blockSizeTokens, int64(st.BlockSize)},
				{"max_num_seqs", maxNumSeqs, int64(st.MaxNumSeqs)},
				{"max_num_batched_tokens", maxNumBatchedTokens, int64(st.MaxNumBatchedTokens)},
				{"max_model_len", maxModelLen, int64(st.MaxModelLen)},
				{"speculative tokens", int64(numSpeculativeTokens), int64(st.SpeculativeTokens)},
				{"dp", int64(dataParallelism), int64(st.DataParallel)},
			} {
				if c.got != c.want {
					t.Errorf("%s: the run uses %d, the kernel answers %d", c.name, c.got, c.want)
				}
			}
			if noEnablePrefixCaching != st.PrefixCachingDisabled {
				t.Errorf("prefix caching disabled: run %t, kernel %t", noEnablePrefixCaching, st.PrefixCachingDisabled)
			}
			if st.DataParallel > 1 && st.AggregateKVBlocks <= st.KVBlocks {
				t.Errorf("dp %d: aggregate %d is not above per-rank %d, so this case does not "+
					"distinguish them", st.DataParallel, st.AggregateKVBlocks, st.KVBlocks)
			}
		})
	}
}

// kernelCLIArgsEnv carries a full blis command line, \x1f-separated, to the re-exec'd leg.
const kernelCLIArgsEnv = "BLIS_KERNEL_CLI_ARGS"

// TestKernelCLILeg is the re-exec target for runKernelCLI: it executes the command line it is
// handed as a real `blis` invocation, so a logrus.Fatalf surfaces as a non-zero exit.
func TestKernelCLILeg(t *testing.T) {
	raw := os.Getenv(kernelCLIArgsEnv)
	if raw == "" {
		t.Skip("re-exec target only; driven by runKernelCLI")
	}
	installTransferLog()
	// A test names the control loops the leg's binary carries (controlLoopNames): the test
	// binary links no control-loop contract, as stock blis does not.
	if v := os.Getenv(testControlLoopsEnv); v != "" {
		controlLoopNames = func() []string { return strings.Split(v, ",") }
	}
	// A replication the driver starts is this same leg, handed the replication's command line.
	replicationCommand = func(args []string) (*exec.Cmd, error) {
		c := exec.Command(os.Args[0], "-test.run=^TestKernelCLILeg$")
		c.Env = append(os.Environ(), kernelCLIArgsEnv+"="+strings.Join(args, "\x1f"))
		return c, nil
	}
	rootCmd.SetArgs(strings.Split(raw, "\x1f"))
	if err := rootCmd.Execute(); err != nil {
		os.Exit(1)
	}
	os.Exit(0)
}

// runKernelCLI runs `blis <args...>` on the kernel backend against the pinned scenario
// fixtures and the vendored catalog and registry.
func runKernelCLI(t *testing.T, args ...string) (stdout, stderr string, err error) {
	t.Helper()
	scenarios, catalog, registry := kernelRepos(t)
	full := append(args,
		"--catalog", catalog, "--registry", registry, "--defaults-filepath", "../defaults.yaml")
	if !slices.Contains(args, "--scenarios") {
		// A run that offloads to a storage tier (or replays a trace that did) prices the tier from
		// registry entries, which the scenario lists as the set cost-model-offload-tiers: the
		// fixtures do not, so the scenario is run from a copy that does.
		if i := slices.Index(args, "--scenario"); i >= 0 && i+1 < len(args) {
			scenarios = scenarioWithOffloadSet(t, scenarios, args[i+1])
		}
		full = append(full, "--scenarios", scenarios)
	}
	cmd := exec.Command(os.Args[0], "-test.run=^TestKernelCLILeg$")
	cmd.Env = append(os.Environ(), kernelCLIArgsEnv+"="+strings.Join(full, "\x1f"))
	var out, errBuf bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &errBuf
	err = cmd.Run()
	return out.String(), errBuf.String(), err
}

// A run's exported trace, replayed on the same scenario and horizon, reproduces the run
// (INV-13 is stated for identical flags including --horizon, since replay otherwise derives
// its horizon from the trace): the
// replay prices with the same kernel and sizes itself from the same Settings, so its stdout
// is byte-identical. Replay could not run the kernel at all before this; this pins run/replay
// parity (INV-13).
func TestReplayCmd_KernelBackend_ReproducesTheRun(t *testing.T) {
	const scenario = "llama-3.1-70b-instruct-h200-fp8-vllm-tp4.yaml"
	prefix := filepath.Join(t.TempDir(), "trace")
	common := []string{"--scenario", scenario, "--seed", "7", "--horizon", "600000000"}
	runOut, runErr, err := runKernelCLI(t, append([]string{"run", "--num-requests", "40", "--rate", "15",
		"--trace-output", prefix}, common...)...)
	if err != nil {
		t.Fatalf("run: %v\n%s", err, runErr)
	}
	repOut, repErr, err := runKernelCLI(t, append([]string{"replay", "--trace-header", prefix + ".yaml",
		"--trace-data", prefix + ".csv"}, common...)...)
	if err != nil {
		t.Fatalf("replay: %v\n%s", err, repErr)
	}
	if !completedIs(runOut, 40) {
		t.Fatalf("the run did not complete its 40 requests; the comparison would be vacuous:\n%s", runOut)
	}
	if inv13View(t, repOut) != inv13View(t, runOut) {
		t.Errorf("the replay's Result differs from the run it replays\n--- run\n%s\n--- replay\n%s", runOut, repOut)
	}
}

// An agentic trace -- the path the Weka, Exgentic and OpenTelemetry corpora take today --
// replays on the kernel as closed-loop sessions: every round of every session completes, and
// a second replay at the same seed is byte-identical (INV-6).
func TestReplayCmd_KernelBackend_ReplaysAnAgenticTrace(t *testing.T) {
	dir := t.TempDir()
	in := filepath.Join(dir, "weka.jsonl")
	var sessions []string
	for s := 0; s < 6; s++ {
		sessions = append(sessions, fmt.Sprintf(`{"id":"sess-%d","models":["m"],"requests":[`+
			`{"type":"n","t":0.0,"in":%d,"out":40,"api_time":1.0},`+
			`{"type":"n","t":4.0,"in":%d,"out":30,"api_time":1.0},`+
			`{"type":"n","t":9.0,"in":%d,"out":20,"api_time":1.0}]}`, s, 900+s*50, 1400+s*50, 2000+s*50))
	}
	if err := os.WriteFile(in, []byte(strings.Join(sessions, "\n")+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	prefix := filepath.Join(dir, "agentic")
	if err := runConvertWeka(in, prefix, workload.WekaConvertOptions{ContextGrowth: "accumulate", MinRounds: 1}); err != nil {
		t.Fatal(err)
	}
	args := []string{"replay", "--trace-header", prefix + ".yaml", "--trace-data", prefix + ".csv",
		"--scenario", "gpt-oss-120b-h200-fp4-vllm-tp4.yaml", "--session-mode", "closed-loop", "--seed", "3"}
	first, stderr, err := runKernelCLI(t, args...)
	if err != nil {
		t.Fatalf("replay: %v\n%s", err, stderr)
	}
	if !completedIs(first, 18) {
		t.Errorf("6 sessions x 3 rounds should complete 18 requests:\n%s", first)
	}
	second, _, err := runKernelCLI(t, args...)
	if err != nil {
		t.Fatal(err)
	}
	if withoutRuntime(t, second) != withoutRuntime(t, first) {
		t.Error("two replays at one seed differ outside runtime (INV-6)")
	}
}

// pdScenarios is this repository's disaggregated scenario fixtures: every vendored kernel
// scenario is colocated.
const pdScenarios = "../testdata/scenarios"

// A disaggregated scenario runs as its pools: three prefill and one decode instance complete
// every request, and the topology is checked against what the pools hold and what a scenario
// states -- a P/D topology over a colocated scenario, more instances than a pool's nodes hold,
// and a per-role flag restating the scenario are each refused.
func TestRunCmd_KernelBackend_Disaggregated(t *testing.T) {
	pd := []string{"--scenarios", pdScenarios, "--scenario", "glm-5-h200-3p1d-ib.yaml",
		"--num-requests", "30", "--rate", "6", "--seed", "1"}
	for _, tt := range []struct {
		name    string
		args    []string
		wantErr string
	}{
		{name: "3P1D completes every request",
			args: append([]string{"run", "--num-instances", "4", "--prefill-instances", "3", "--decode-instances", "1"}, pd...)},
		{name: "more prefill instances than the pool holds",
			args:    append([]string{"run", "--num-instances", "5", "--prefill-instances", "4", "--decode-instances", "1"}, pd...),
			wantErr: "prefill pool holds 3 data-parallel group(s)"},
		{name: "a per-role flag restating the scenario",
			args:    append([]string{"run", "--num-instances", "4", "--prefill-instances", "3", "--decode-instances", "1", "--prefill-tp", "4"}, pd...),
			wantErr: "unknown flag: --prefill-tp"},
		{name: "a P/D topology over a colocated scenario",
			args: []string{"run", "--scenario", "llama-3.1-70b-instruct-h200-fp8-vllm-tp4.yaml", "--num-instances", "2",
				"--prefill-instances", "1", "--decode-instances", "1", "--num-requests", "4", "--rate", "2"},
			wantErr: "states no prefill pool"},
		{name: "more colocated instances than the pool holds",
			args: []string{"run", "--scenario", "llama-3.1-70b-instruct-h200-fp8-vllm-tp4.yaml", "--num-instances", "3",
				"--num-requests", "4", "--rate", "2"},
			wantErr: "colocated pool holds 2 data-parallel group(s)"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			stdout, stderr, err := runKernelCLI(t, tt.args...)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(stderr, tt.wantErr) {
					t.Fatalf("want a refusal naming %q, got err=%v\nstderr:\n%s", tt.wantErr, err, stderr)
				}
				return
			}
			if err != nil {
				t.Fatalf("%v\n%s", err, stderr)
			}
			if !completedIs(stdout, 30) {
				t.Errorf("the cluster did not complete its 30 requests:\n%s", stdout)
			}
		})
	}
}

// An instance's rank in its pool is a bijection onto each pool's ranks: under the cluster's own
// numbering, the prefill instances are prefill ranks 0..P-1 and the decode instances decode
// ranks 0..D-1, each once.
func TestRankInPool_IsABijectionOntoEachPoolsRanks(t *testing.T) {
	rapid.Check(t, func(rt *rapid.T) {
		p := rapid.IntRange(1, 64).Draw(rt, "prefill")
		d := rapid.IntRange(1, 64).Draw(rt, "decode")
		seen := map[cluster.PoolRole]map[int]bool{cluster.PoolRolePrefill: {}, cluster.PoolRoleDecode: {}}
		for id, role := range cluster.BuildPoolMembershipFromIndices(p+d, p, d, 0, 0) {
			r := rankInPool(cluster.InstanceID(id), p)
			if seen[role][r] {
				rt.Fatalf("%s: rank %d of the %v pool assigned twice", id, r, role)
			}
			seen[role][r] = true
		}
		for role, want := range map[cluster.PoolRole]int{cluster.PoolRolePrefill: p, cluster.PoolRoleDecode: d} {
			for r := 0; r < want; r++ {
				if !seen[role][r] {
					rt.Fatalf("no instance is rank %d of the %v pool (%d ranks)", r, role, want)
				}
			}
		}
	})
}

// scenarioWithOffloadSet returns a directory holding the scenario of dir with the registry set
// cost-model-offload-tiers added to its coefficients: a storage tier's read rate, write rate and
// base latency are registry entries, so a run that offloads to a tier needs the set.
func scenarioWithOffloadSet(t *testing.T, dir, scenario string) string {
	t.Helper()
	out, err := scenarioDirWithOffloadSet(dir, scenario)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(out) })
	return out
}

// scenarioDirWithOffloadSet is scenarioWithOffloadSet for a caller with no *testing.T (the CLI
// legs): it writes the scenario with the set into a fresh temporary directory.
func scenarioDirWithOffloadSet(dir, scenario string) (string, error) {
	raw, err := os.ReadFile(filepath.Join(dir, scenario))
	if err != nil {
		return "", err
	}
	body := string(raw)
	if !strings.Contains(body, "cost-model-offload-tiers") {
		re := regexp.MustCompile(`(?m)^(coefficients: \[[^\]]*)\]`)
		if !re.MatchString(body) {
			return "", fmt.Errorf("%s: no coefficients list to add the offload set to", scenario)
		}
		body = re.ReplaceAllString(body, "${1}, cost-model-offload-tiers]")
	}
	out, err := os.MkdirTemp("", "offload-scenario-")
	if err != nil {
		return "", err
	}
	return out, os.WriteFile(filepath.Join(out, scenario), []byte(body), 0o644)
}

func readFile(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// KV offload on the kernel: a run whose scenario states a CPU tier completes, its trace replays
// byte-identically, and an eviction policy the offload cache does not simulate is refused at
// config time, never by a panic.
func TestRunCmd_KernelBackend_KVOffload(t *testing.T) {
	const scenario = "llama-3.1-70b-instruct-h200-fp8-vllm-tp4.yaml"
	block := "offload:\n  connector: OffloadingConnector\n  spec: CPUOffloadingSpec\n  tiers:\n    - tier: cpu_dram\n      bytes: 4294967296\n"
	scenarios := writeOffloadScenario(t, testScenarios, scenario, "", block)
	common := []string{"--scenarios", scenarios, "--scenario", scenario, "--seed", "4", "--horizon", "600000000"}
	base := append([]string{"--num-requests", "30", "--rate", "10"}, common...)

	prefix := filepath.Join(t.TempDir(), "trace")
	runOut, stderr, err := runKernelCLI(t, append([]string{"run", "--trace-output", prefix}, base...)...)
	if err != nil {
		t.Fatalf("offload run: %v\n%s", err, stderr)
	}
	if !completedIs(runOut, 30) {
		t.Fatalf("the offload run did not complete its 30 requests:\n%s", runOut)
	}
	repOut, stderr, err := runKernelCLI(t, append([]string{"replay", "--trace-header", prefix + ".yaml",
		"--trace-data", prefix + ".csv"}, common...)...)
	if err != nil {
		t.Fatalf("offload replay: %v\n%s", err, stderr)
	}
	if inv13View(t, repOut) != inv13View(t, runOut) {
		t.Errorf("the offload run's replay differs from the run\n--- run\n%s\n--- replay\n%s", runOut, repOut)
	}

	// The offload cache models LRU and ARC (#2481): an arc eviction policy runs rather than being
	// refused, and never panics.
	arc := writeOffloadScenario(t, testScenarios, scenario, "", strings.Replace(block, "  tiers:\n", "  eviction_policy: arc\n  tiers:\n", 1))
	arcOut, stderr, err := runKernelCLI(t, "run", "--num-requests", "30", "--rate", "10",
		"--scenarios", arc, "--scenario", scenario, "--seed", "4", "--horizon", "600000000")
	if err != nil {
		t.Errorf("an arc eviction policy: want it to run (arc is modelled, #2481), got err=%v\n%s", err, lastLines(stderr, 3))
	}
	if strings.Contains(stderr, "panic:") {
		t.Errorf("arc eviction ran into a panic:\n%s", lastLines(stderr, 10))
	}
	// A run that exits 0 having completed nothing is the eviction-drops-everything failure mode; the
	// arc arm must complete its 30 requests like the lru arm, not merely avoid an error.
	if err == nil && !completedIs(arcOut, 30) {
		t.Errorf("an arc eviction run did not complete its 30 requests:\n%s", arcOut)
	}
}

// isWholeTicksRoundedUp states the rounding rule for a kernel duration of ns nanoseconds
// charged as ticks microsecond ticks: at least one tick, enough ticks to cover the duration,
// and one fewer would not -- a transfer is not done until its last byte lands, and a zero-tick
// transfer would complete in the instant it starts.
func isWholeTicksRoundedUp(ticks, ns int64) bool {
	return ticks >= 1 && ticks*1000 >= ns && (ticks == 1 || (ticks-1)*1000 < ns)
}

// The offload prices are the kernel's: the attached tier pricer is TierTime in whole ticks
// rounded up (isWholeTicksRoundedUp), and moving more bytes never costs less.
func TestApplyKernelOffloadPricing_IsTheKernelsTierTime(t *testing.T) {
	scenarios, catalog, registry := kernelRepos(t)
	saved := []any{kernelOpened, blockSizeTokens}
	defer func() {
		kernelOpened, _ = saved[0].(*kernelmodel.Model)
		blockSizeTokens = saved[1].(int64)
	}()
	const pricedScenario = "gpt-oss-120b-h200-fp4-vllm-tp4.yaml"
	m, err := kernelmodel.Open(pricedScenario,
		reposOf(scenarioWithOffloadSet(t, scenarios, pricedScenario), catalog, registry))
	if err != nil {
		t.Fatal(err)
	}
	kernelOpened, blockSizeTokens = m, 16
	cfg := kvOffloadConfig{Enabled: true, Tiers: []kvOffloadTier{{DeviceClass: "nvme_gen4", DirectIO: true}}}
	applyKernelOffloadPricing(&cfg)

	ns := func(tier string, dir kernel.Direction, bytes int64, q int) int64 {
		return m.Kernel().TierTime(tier, dir, bytes, q).Nanoseconds()
	}
	price := cfg.Tiers[0].ServiceTime
	if price == nil {
		t.Fatal("no pricer attached to the tier")
	}
	var prev int64
	for _, bytes := range []int64{1 << 10, 1 << 20, 1 << 26, 1 << 30} {
		for _, q := range []int{1, 4} {
			for _, write := range []bool{false, true} {
				dir := kernel.DirectionFromTier
				if write {
					dir = kernel.DirectionToTier
				}
				if got, d := price(write, bytes, q), ns("nvme_gen4", dir, bytes, q); !isWholeTicksRoundedUp(got, d) {
					t.Errorf("%d bytes q=%d write=%t: priced %d ticks, not the kernel's %d ns rounded up", bytes, q, write, got, d)
				}
			}
		}
		if got := price(false, bytes, 1); got < prev {
			t.Errorf("%d bytes priced %d, below a smaller transfer's %d", bytes, got, prev)
		} else {
			prev = got
		}
	}
	// Laws over the whole domain, both directions: more bytes or a deeper queue never makes a
	// transfer cheaper.
	rapid.Check(t, func(rt *rapid.T) {
		write := rapid.Bool().Draw(rt, "write")
		a := rapid.Int64Range(0, 1<<32).Draw(rt, "bytes")
		b := rapid.Int64Range(a, 1<<32).Draw(rt, "more")
		q := rapid.IntRange(1, 64).Draw(rt, "q")
		r := rapid.IntRange(q, 64).Draw(rt, "deeper")
		if price(write, b, q) < price(write, a, q) {
			rt.Fatalf("write=%t: %d bytes cheaper than %d at depth %d", write, b, a, q)
		}
		if price(write, a, r) < price(write, a, q) {
			rt.Fatalf("write=%t: %d bytes cheaper at depth %d than %d", write, a, r, q)
		}
	})
}

// A LoRA adapter reservation shrinks each P/D pool's KV budget, as it does a colocated one's:
// both pools' overrides hold strictly fewer blocks with the reservation than without.
func TestPoolOverrides_TheLoRAReservationShrinksBothPools(t *testing.T) {
	_, catalog, registry := kernelRepos(t)
	saved := []any{kernelScenario, kernelScenarioDir, registryPath, kernelOpened,
		prefillInstances, decodeInstances, loraReservedBytesForKV, numInstances}
	defer func() {
		kernelScenario, kernelScenarioDir, registryPath = saved[0].(string), saved[1].(string), saved[2].(string)
		kernelOpened, _ = saved[3].(*kernelmodel.Model)
		prefillInstances, decodeInstances, loraReservedBytesForKV = saved[4].(int), saved[5].(int), saved[6].(int64)
		numInstances = saved[7].(int)
	}()
	kernelScenario, kernelScenarioDir, registryPath = "glm-5-h200-3p1d-ib.yaml", pdScenarios, registry
	m, err := kernelmodel.Open(kernelScenario, reposOf(pdScenarios, catalog, registry))
	if err != nil {
		t.Fatal(err)
	}
	kernelOpened, prefillInstances, decodeInstances, numInstances = m, 3, 1, 4
	pools := openKernelPools()

	loraReservedBytesForKV = 0
	p0, d0 := pools.overrides()
	loraReservedBytesForKV = 4 << 30
	p1, d1 := pools.overrides()
	if *p1.TotalKVBlocks >= *p0.TotalKVBlocks || *d1.TotalKVBlocks >= *d0.TotalKVBlocks {
		t.Errorf("a 4 GiB reservation left prefill %d -> %d and decode %d -> %d blocks; both must shrink",
			*p0.TotalKVBlocks, *p1.TotalKVBlocks, *d0.TotalKVBlocks, *d1.TotalKVBlocks)
	}
}

// A LoRA adapter reservation re-sizes a kernel run's KV pool to the kernel's budget with the
// reservation set aside -- strictly smaller than without it -- and no reservation leaves the
// pool the kernel's plain answer.
func TestApplyKernelLoRAReservation_ShrinksThePoolByTheKernelsAnswer(t *testing.T) {
	scenarios, catalog, registry := kernelRepos(t)
	saved := []any{kernelOpened, totalKVBlocks, loraReservedBytesForKV, kernelScenario}
	defer func() {
		kernelOpened, _ = saved[0].(*kernelmodel.Model)
		totalKVBlocks, loraReservedBytesForKV, kernelScenario = saved[1].(int64), saved[2].(int64), saved[3].(string)
	}()
	kernelScenario = "llama-3.1-70b-instruct-h200-fp8-vllm-tp4.yaml"
	m, err := kernelmodel.Open(kernelScenario, reposOf(scenarios, catalog, registry))
	if err != nil {
		t.Fatal(err)
	}
	plain, _ := m.Settings()
	kernelOpened = m

	totalKVBlocks, loraReservedBytesForKV = plain.KVBlocks, 0
	applyKernelLoRAReservation()
	if totalKVBlocks != plain.KVBlocks {
		t.Errorf("no reservation moved the pool from %d to %d blocks", plain.KVBlocks, totalKVBlocks)
	}
	loraReservedBytesForKV = 8 << 30
	applyKernelLoRAReservation()
	want, _ := m.SettingsReserving(8 << 30)
	if totalKVBlocks != want.KVBlocks || totalKVBlocks >= plain.KVBlocks {
		t.Errorf("an 8 GiB reservation sized the pool at %d blocks; the kernel says %d (plain %d)",
			totalKVBlocks, want.KVBlocks, plain.KVBlocks)
	}
}

// e2eMean reads the cluster's mean end-to-end latency from a run's stdout.
func e2eMean(t *testing.T, stdout string) float64 {
	t.Helper()
	return metric(t, stdout, "e2e_mean_ms")
}

// Speculation comes from the scenario: a scenario that drafts tokens needs an acceptance (a
// property of the workload, not the deployment) and, with no layer stating one -- the vendored
// registry has no acceptance profiles -- is refused naming the scenario's draft; with it, accepting more of each draft never makes requests slower -- every step
// pays the same verify width and advances further.
func TestRunCmd_KernelBackend_SpeculationFromTheScenario(t *testing.T) {
	base := []string{"run", "--scenarios", pdScenarios, "--scenario", "glm-5-h200-tp8-mtp3.yaml",
		"--num-requests", "24", "--rate", "6", "--seed", "2"}
	if _, stderr, err := runKernelCLI(t, base...); err == nil || !strings.Contains(stderr, "drafts 3 ") ||
		!strings.Contains(stderr, "its acceptance does not resolve") {
		t.Fatalf("a drafting scenario without an acceptance rate was not refused naming it: %v\n%s", err, stderr)
	}
	var prev, first float64
	for i, acc := range []string{"0.0", "0.4", "0.8", "1.0"} {
		out, stderr, err := runKernelCLI(t, append(base, "--speculative-acceptance-rate", acc)...)
		if err != nil {
			t.Fatalf("acceptance %s: %v\n%s", acc, err, stderr)
		}
		e2e := e2eMean(t, out)
		if i > 0 && e2e > prev {
			t.Errorf("raising acceptance to %s lengthened mean E2E from %.3f to %.3f ms", acc, prev, e2e)
		}
		if i == 0 {
			first = e2e
		}
		prev = e2e
	}
	// Non-vacuity: accepting every draft advances each decode step by 1 + 3 tokens at the same
	// verify width, so it is strictly faster than accepting none; a run that ignored the
	// acceptance rate would price every rate alike and pass the monotonicity above.
	if prev >= first {
		t.Errorf("acceptance 1.0 left mean E2E at %.3f ms against %.3f at 0.0; speculation is not advancing requests",
			prev, first)
	}
}

// writeScenarioVariant writes the committed 3P1D fixture, edited by each old->new pair, into a
// fresh scenario directory, so each refusal below is driven by one stated difference.
func writeScenarioVariant(t *testing.T, edits ...string) string {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(pdScenarios, "glm-5-h200-3p1d-ib.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	body := string(raw)
	for i := 0; i+1 < len(edits); i += 2 {
		if !strings.Contains(body, edits[i]) {
			t.Fatalf("fixture has no %q to edit", edits[i])
		}
		body = strings.Replace(body, edits[i], edits[i+1], 1)
	}
	// The fixture's router block names its configuration relative to the fixture; the variant
	// lives elsewhere, so it names the same file by absolute path.
	body = strings.Replace(body, "endpoint_picker_config: "+pdAlwaysEPPConfig,
		"endpoint_picker_config: "+absPath(t, filepath.Join(pdScenarios, pdAlwaysEPPConfig)), 1)
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "variant.yaml"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// What a disaggregated kernel run refuses, each named, rather than simulating an engine the
// scenario did not describe; and what it accepts at the boundary.
func TestRunCmd_KernelBackend_DisaggregatedRefusals(t *testing.T) {
	pd := func(dir string, extra ...string) []string {
		return append([]string{"run", "--scenarios", dir, "--scenario", "variant.yaml",
			"--num-requests", "6", "--rate", "3"}, extra...)
	}
	topology := []string{"--num-instances", "4", "--prefill-instances", "3", "--decode-instances", "1"}
	plain := writeScenarioVariant(t)
	for _, tt := range []struct {
		name, want string
		args       []string
	}{
		// --num-instances alone is no topology: the counts must name both roles.
		{"a disaggregated scenario run with only --num-instances", "needs a P/D topology",
			pd(plain, "--num-instances", "4")},
		// The decode pool caching bf16 behind an fp8 prefill pool: the handoff would move pages
		// the decode engine does not hold.
		{"pools caching KV in different formats", "caches KV as cache_dtype",
			pd(writeScenarioVariant(t, "      kv_cache_dtype: fp8\n      block_size: 64\n      max_num_batched_tokens: 8192\n      max_num_seqs: 256\n      max_model_len: 32768\n      gpu_memory_utilization: 0.9\n      compilation_config: {cudagraph_mode: PIECEWISE}\n\npd_transfer",
				"      kv_cache_dtype: auto\n      block_size: 64\n      max_num_batched_tokens: 8192\n      max_num_seqs: 256\n      max_model_len: 32768\n      gpu_memory_utilization: 0.9\n      compilation_config: {cudagraph_mode: PIECEWISE}\n\npd_transfer"), topology...)},
		{"pools with no fabric between them", "cluster.fabric",
			pd(writeScenarioVariant(t, "  fabric: ib-400g\n", ""), topology...)},
		{"a per-role MoE comm flag", "unknown flag: --decode-moe-comm-backend",
			pd(plain, append(topology, "--decode-moe-comm-backend", "naive")...)},
		// The scenario's offload block is read (#1910); a field the offload model does not
		// implement is refused by name rather than dropped.
		{"a scenario offload block with a prefetch depth", "offload.prefetch_depth",
			pd(writeScenarioVariant(t, "cost-model-fabric]", "cost-model-fabric, cost-model-offload-tiers]", "pd_transfer:", "offload:\n  prefetch_depth: 2\n  tiers:\n    - tier: cpu_dram\n      bytes: 107374182400\npd_transfer:"), topology...)},
		{"more decode instances than the pool holds", "decode pool holds 1 data-parallel group(s)",
			pd(plain, "--num-instances", "5", "--prefill-instances", "3", "--decode-instances", "2")},
		{"pools paging in different block sizes", "a P/D handoff moves whole blocks",
			pd(writeScenarioVariant(t, "      block_size: 64\n      max_num_batched_tokens: 8192\n      max_num_seqs: 256\n      max_model_len: 32768\n      gpu_memory_utilization: 0.9\n      compilation_config: {cudagraph_mode: PIECEWISE}\n\npd_transfer",
				"      block_size: 128\n      max_num_batched_tokens: 8192\n      max_num_seqs: 256\n      max_model_len: 32768\n      gpu_memory_utilization: 0.9\n      compilation_config: {cudagraph_mode: PIECEWISE}\n\npd_transfer"), topology...)},
		{"shared prefill-decode instances", "--prefill-decode-instances and --encode-instances are not supported",
			pd(plain, "--num-instances", "5", "--prefill-instances", "3", "--decode-instances", "1", "--prefill-decode-instances", "1")},
		{"encode instances", "--prefill-decode-instances and --encode-instances are not supported",
			pd(plain, "--num-instances", "5", "--prefill-instances", "3", "--decode-instances", "1", "--encode-instances", "1")},
		{"instances belonging to no pool", "the counts must add up",
			pd(plain, "--num-instances", "5", "--prefill-instances", "3", "--decode-instances", "1")},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, stderr, err := runKernelCLI(t, tt.args...)
			if err == nil || !strings.Contains(stderr, tt.want) {
				t.Errorf("want a refusal naming %q, got err=%v\n%s", tt.want, err, lastLines(stderr, 3))
			}
		})
	}
	// The pools hold exactly 3 prefill and 1 decode rank: that topology runs.
	if out, stderr, err := runKernelCLI(t, pd(plain, topology...)...); err != nil ||
		!completedIs(out, 6) {
		t.Errorf("a topology exactly filling the pools was not served: %v\n%s", err, lastLines(stderr, 3))
	}
	// A pool stating no max_model_len serves the window its model graph states, as vLLM takes
	// it from the checkpoint's config (engines/vllm/core/build.RequireWindowFits refuses only a
	// graph with no window either).
	noWindow := writeScenarioVariant(t, "      max_model_len: 32768\n      gpu_memory_utilization: 0.9\n      compilation_config: {cudagraph_mode: PIECEWISE}\n  - role: decode",
		"      gpu_memory_utilization: 0.9\n      compilation_config: {cudagraph_mode: PIECEWISE}\n  - role: decode")
	if out, stderr, err := runKernelCLI(t, pd(noWindow, topology...)...); err != nil ||
		!completedIs(out, 6) {
		t.Errorf("a pool stating no max_model_len was not served from its graph's window: %v\n%s", err, lastLines(stderr, 3))
	}
	// qwen3.5's linear-attention layers carry recurrent state, which the engine maps to a Mamba
	// cache spec. The P/D decode engine's recompute of the last prompt token is modelled
	// (inference-sim#2322), so the same topology serves a recurrent model.
	recurrent := writeScenarioVariant(t, "model: glm-5\n", "model: qwen3.5-397b-a17b\n")
	if out, stderr, err := runKernelCLI(t, pd(recurrent, topology...)...); err != nil ||
		!completedIs(out, 6) {
		t.Errorf("a P/D run of a recurrent model was not served: %v\n%s", err, lastLines(stderr, 3))
	}
}

// The scenario's pools state the P/D topology: a disaggregated scenario run with no topology flag
// takes the instances each pool holds, and serves exactly as the same run with the counts stated
// (inference-sim#2126). A flag keeps the command line's word.
func TestRunCmd_KernelBackend_PDTopologyIsTakenFromThePools(t *testing.T) {
	plain := writeScenarioVariant(t)
	args := func(extra ...string) []string {
		return append([]string{"run", "--scenarios", plain, "--scenario", "variant.yaml",
			"--num-requests", "6", "--rate", "3"}, extra...)
	}
	fromPools, stderr, err := runKernelCLI(t, args()...)
	if err != nil || !completedIs(fromPools, 6) {
		t.Fatalf("no topology flag: %v\n%s", err, lastLines(stderr, 3))
	}
	if !strings.Contains(stderr, "P/D topology taken from the scenario's pools: 3 prefill and 1 decode") {
		t.Errorf("the run did not say it took the topology from the pools:\n%s", lastLines(stderr, 6))
	}
	stated, stderr, err := runKernelCLI(t, args("--num-instances", "4", "--prefill-instances", "3", "--decode-instances", "1")...)
	if err != nil || !completedIs(stated, 6) {
		t.Fatalf("stated topology: %v\n%s", err, lastLines(stderr, 3))
	}
	if a, b := e2eMean(t, fromPools), e2eMean(t, stated); a != b {
		t.Errorf("the pools' topology gave mean E2E %v ms, the same counts stated gave %v ms", a, b)
	}
	// A replay of that run states no topology either, and takes the same pools'.
	prefix := filepath.Join(t.TempDir(), "trace")
	if _, stderr, err := runKernelCLI(t, args("--trace-output", prefix, "--seed", "9")...); err != nil {
		t.Fatalf("run with a trace: %v\n%s", err, lastLines(stderr, 3))
	}
	rep, stderr, err := runKernelCLI(t, "replay", "--trace-header", prefix+".yaml", "--trace-data", prefix+".csv",
		"--scenarios", plain, "--scenario", "variant.yaml", "--seed", "9")
	if err != nil || !completedIs(rep, 6) {
		t.Errorf("replay with no topology flag: %v\n%s", err, lastLines(stderr, 3))
	}
	// A smaller topology stated on the command line is the command line's.
	smaller, stderr, err := runKernelCLI(t, args("--num-instances", "2", "--prefill-instances", "1", "--decode-instances", "1")...)
	if err != nil || !completedIs(smaller, 6) || strings.Contains(stderr, "taken from the scenario's pools") {
		t.Errorf("a stated topology was replaced by the pools': %v\n%s", err, lastLines(stderr, 3))
	}
}

func lastLines(s string, n int) string {
	lines := strings.Split(strings.TrimRight(s, "\n"), "\n")
	return strings.Join(lines[max(0, len(lines)-n):], "\n")
}

// writeSimpleCPUScenario writes the tp4 scenario with synchronous scheduling (the connector's
// scope) and a SimpleCPUOffloadConnector offload block on the given tier (cpu_dram -> cpu backend;
// a local disk device -> disk backend), into a fresh directory.
func writeSimpleCPUScenario(t *testing.T, device string, bytes int64) (dir, name string) {
	t.Helper()
	name = "llama-3.1-70b-instruct-h200-fp8-vllm-tp4.yaml"
	raw, err := os.ReadFile(filepath.Join(testScenarios, name))
	if err != nil {
		t.Fatal(err)
	}
	body := string(raw)
	// Synchronous scheduling: the SimpleCPUOffloadConnector is modelled for sync only.
	body = strings.Replace(body, "      max_model_len: 32768\n",
		"      max_model_len: 32768\n      async_scheduling: false\n", 1)
	body += fmt.Sprintf("    offload:\n      connector: SimpleCPUOffloadConnector\n      tiers:\n        - tier: %s\n          bytes: %d\n", device, bytes)
	if !strings.Contains(body, "cost-model-offload-tiers") {
		re := regexp.MustCompile(`(?m)^(coefficients: \[[^\]]*)\]`)
		body = re.ReplaceAllString(body, "${1}, cost-model-offload-tiers]")
	}
	dir = t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir, name
}

// A SimpleCPUOffloadConnector run (cpu AND disk backend) is no longer refused (#3114): it completes
// its requests and its exported trace replays byte-identically (INV-13). The disk backend prices
// its CPU-mediated transfers at the sourced nvme_gen4_local coefficient; the run grades G2 because
// that timing has no oracle (blis-design v10.0.0 §9/§11.3).
func TestRunCmd_KernelBackend_SimpleCPUOffload(t *testing.T) {
	for _, tc := range []struct {
		name, device string
		bytes        int64
	}{
		{"cpu backend", "cpu_dram", 4294967296},
		{"disk backend", "nvme_gen4_local", 107374182400},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir, name := writeSimpleCPUScenario(t, tc.device, tc.bytes)
			common := []string{"--scenarios", dir, "--scenario", name, "--seed", "4", "--horizon", "600000000"}
			base := append([]string{"--num-requests", "30", "--rate", "10"}, common...)
			prefix := filepath.Join(t.TempDir(), "trace")
			runOut, stderr, err := runKernelCLI(t, append([]string{"run", "--trace-output", prefix}, base...)...)
			if err != nil {
				t.Fatalf("simplecpu %s run: %v\n%s", tc.name, err, lastLines(stderr, 5))
			}
			if !completedIs(runOut, 30) {
				t.Fatalf("simplecpu %s run did not complete its 30 requests:\n%s", tc.name, runOut)
			}
			repOut, stderr, err := runKernelCLI(t, append([]string{"replay", "--trace-header", prefix + ".yaml",
				"--trace-data", prefix + ".csv"}, common...)...)
			if err != nil {
				t.Fatalf("simplecpu %s replay: %v\n%s", tc.name, err, lastLines(stderr, 5))
			}
			if inv13View(t, repOut) != inv13View(t, runOut) {
				t.Errorf("simplecpu %s: replay differs from run (INV-13)\n--- run\n%s\n--- replay\n%s", tc.name, runOut, repOut)
			}
			// INV-6: a second run with identical args at the same seed is byte-identical outside
			// runtime timing. The worker iterates maps (inflight, completedStores) whose order
			// determinism rests on the sort in started/take, which INV-13 parity (both legs share the
			// code) cannot catch. The args match the first run exactly (same --trace-output prefix, so
			// the recorded trace-output input and the artifacts digests are the same on both sides);
			// the replay above already consumed the trace, so rewriting it here is harmless.
			runOut2, stderr, err := runKernelCLI(t, append([]string{"run", "--trace-output", prefix}, base...)...)
			if err != nil {
				t.Fatalf("simplecpu %s second run: %v\n%s", tc.name, err, lastLines(stderr, 5))
			}
			if withoutRuntime(t, runOut2) != withoutRuntime(t, runOut) {
				t.Errorf("simplecpu %s: a second run at the same seed is not byte-identical (INV-6)\n--- first\n%s\n--- second\n%s", tc.name, runOut, runOut2)
			}
		})
	}
}

// A disaggregated run's exported trace, replayed on the same scenario, reproduces the run
// (INV-13): replay opens the same pools, prices the same handoffs, and places the same ranks.
func TestReplayCmd_KernelBackend_ReproducesADisaggregatedRun(t *testing.T) {
	prefix := filepath.Join(t.TempDir(), "trace")
	common := []string{"--scenarios", pdScenarios, "--scenario", "glm-5-h200-3p1d-ib.yaml",
		"--num-instances", "4", "--prefill-instances", "3", "--decode-instances", "1", "--seed", "9",
		"--horizon", "600000000"}
	runOut, stderr, err := runKernelCLI(t, append([]string{"run", "--num-requests", "24", "--rate", "6",
		"--trace-output", prefix}, common...)...)
	if err != nil || !completedIs(runOut, 24) {
		t.Fatalf("run: %v\n%s\n%s", err, runOut, lastLines(stderr, 3))
	}
	repOut, stderr, err := runKernelCLI(t, append([]string{"replay", "--trace-header", prefix + ".yaml",
		"--trace-data", prefix + ".csv"}, common...)...)
	if err != nil {
		t.Fatalf("replay: %v\n%s", err, lastLines(stderr, 3))
	}
	if inv13View(t, repOut) != inv13View(t, runOut) {
		t.Errorf("the disaggregated run's replay differs from the run\n--- run\n%s\n--- replay\n%s", runOut, repOut)
	}
}

// A disaggregated scenario whose pools both draft tokens: the decode sub-request carries the
// run's speculative configuration. Its exported trace replays byte-identically (INV-13), the
// output-token total is the workload's at every acceptance rate (speculation changes how many
// steps a request takes, never how many tokens it emits), and accepting more of each draft
// never lengthens mean E2E.
func TestRunCmd_KernelBackend_DisaggregatedSpeculation(t *testing.T) {
	const draft = "      compilation_config: {cudagraph_mode: PIECEWISE}\n      speculative_config: {method: mtp, num_speculative_tokens: 3}\n"
	dir := writeScenarioVariant(t,
		"      compilation_config: {cudagraph_mode: PIECEWISE}\n  - role: decode", draft+"  - role: decode",
		"      compilation_config: {cudagraph_mode: PIECEWISE}\n\npd_transfer", draft+"\npd_transfer")
	common := []string{"--scenarios", dir, "--scenario", "variant.yaml",
		"--num-instances", "4", "--prefill-instances", "3", "--decode-instances", "1", "--seed", "4",
		"--horizon", "600000000"}
	var prevE2E, firstE2E float64
	var tokens int
	for i, acc := range []string{"0.0", "0.5", "1.0"} {
		prefix := filepath.Join(t.TempDir(), "trace")
		args := append([]string{"run", "--num-requests", "16", "--rate", "4", "--trace-output", prefix,
			"--speculative-acceptance-rate", acc}, common...)
		runOut, stderr, err := runKernelCLI(t, args...)
		if err != nil || !completedIs(runOut, 16) {
			t.Fatalf("acceptance %s: %v\n%s", acc, err, lastLines(stderr, 3))
		}
		repOut, stderr, err := runKernelCLI(t, append([]string{"replay", "--trace-header", prefix + ".yaml",
			"--trace-data", prefix + ".csv", "--speculative-acceptance-rate", acc}, common...)...)
		if err != nil {
			t.Fatalf("acceptance %s replay: %v\n%s", acc, err, lastLines(stderr, 3))
		}
		if inv13View(t, repOut) != inv13View(t, runOut) {
			t.Errorf("acceptance %s: the replay differs from the run\n--- run\n%s\n--- replay\n%s", acc, runOut, repOut)
		}
		got := clusterMetricInt(t, runOut, "total_output_tokens")
		e2e := e2eMean(t, runOut)
		if i > 0 {
			if got != tokens {
				t.Errorf("acceptance %s emitted %d output tokens, acceptance 0.0 emitted %d", acc, got, tokens)
			}
			if e2e > prevE2E {
				t.Errorf("raising acceptance to %s lengthened mean E2E from %.3f to %.3f ms", acc, prevE2E, e2e)
			}
		}
		if i == 0 {
			firstE2E = e2e
		}
		tokens, prevE2E = got, e2e
	}
	// Non-vacuity: a decode pool that ignored the draft would price every acceptance alike.
	if prevE2E >= firstE2E {
		t.Errorf("accepting every draft left mean E2E at %.3f ms against %.3f with none; the "+
			"decode pool is not speculating", prevE2E, firstE2E)
	}
}

// Each pool is priced from its OWN offload description: a decode pool's tier of another size is the
// decode pool's, an inert decode config leaves the decode pool with no tier, and neither is the
// prefill pool's. A decode pool given the prefill pool's description fails each assertion.
func TestKernelPools_ApplyOffload_EachPoolFromItsOwnDescription(t *testing.T) {
	_, catalog, registry := kernelRepos(t)
	dir := writeScenarioVariant(t, "cost-model-fabric]", "cost-model-fabric, cost-model-offload-tiers]", "pd_transfer", "pd_transfer")
	repos := reposOf(dir, catalog, registry)
	pools := &kernelPools{connector: "MultiConnector", decodeConnector: "MultiConnector"}
	for _, c := range []struct {
		role deployment.Role
		dst  **kernelmodel.Model
	}{{deployment.RolePrefill, &pools.prefill}, {deployment.RoleDecode, &pools.decode}} {
		m, err := kernelmodel.OpenRole("variant.yaml", repos, c.role)
		if err != nil {
			t.Fatal(err)
		}
		*c.dst = m
	}
	saved := blockSizeTokens
	defer func() { blockSizeTokens = saved }()
	blockSizeTokens = 64

	tier := func(cpu int64) kvOffloadConfig {
		return kvOffloadConfig{Enabled: true, CPUBytesToUse: cpu, PerBlockBytes: 1,
			Tiers: []kvOffloadTier{{DeviceClass: "nvme_gen4", DirectIO: true}}}
	}
	var pre, dec poolOverrides
	pools.applyOffload(tier(1<<32), tier(1<<31), &pre, &dec)
	if pre.KVOffload == nil || dec.KVOffload == nil ||
		pre.KVOffload.CPUBytesToUse != 1<<32 || dec.KVOffload.CPUBytesToUse != 1<<31 {
		t.Fatalf("CPU tier bytes prefill %v decode %v, want each pool's own %d and %d", pre.KVOffload, dec.KVOffload, int64(1)<<32, int64(1)<<31)
	}

	pre, dec = poolOverrides{}, poolOverrides{}
	pools.applyOffload(tier(1<<32), kvOffloadConfig{}, &pre, &dec)
	if pre.KVOffload == nil || !pre.KVOffload.IsEnabled() {
		t.Errorf("prefill pool %+v, want its tier", pre.KVOffload)
	}
	if dec.KVOffload == nil || dec.KVOffload.IsEnabled() || len(dec.KVOffload.Tiers) != 0 {
		t.Errorf("decode pool %+v, want the inert description (an override that is nil would inherit the run's)", dec.KVOffload)
	}
}

// Each pool of a disaggregated run sizes and prices the run's one offload description by its
// own kernel. The fixture's decode pool caches in bf16 and its prefill pool in fp8, so their
// blocks hold different bytes, and a pool priced by the other's kernel cannot pass:
//
//   - per-block bytes and every tier's service time are each the pool's own kernel's answer;
//   - the run's description is not mutated, and the pools share no tier slice.
func TestKernelPools_ApplyOffload_EachPoolByItsOwnKernel(t *testing.T) {
	_, catalog, registry := kernelRepos(t)
	dir := writeScenarioVariant(t, "cost-model-fabric]", "cost-model-fabric, cost-model-offload-tiers]",
		"      kv_cache_dtype: fp8\n      block_size: 64\n      max_num_batched_tokens: 8192\n      max_num_seqs: 256\n      max_model_len: 32768\n      gpu_memory_utilization: 0.9\n      compilation_config: {cudagraph_mode: PIECEWISE}\n\npd_transfer",
		"      kv_cache_dtype: auto\n      block_size: 64\n      max_num_batched_tokens: 8192\n      max_num_seqs: 256\n      max_model_len: 32768\n      gpu_memory_utilization: 0.9\n      compilation_config: {cudagraph_mode: PIECEWISE}\n\npd_transfer")
	repos := reposOf(dir, catalog, registry)
	pools := &kernelPools{connector: "MultiConnector"} // a tier under P/D runs through a MultiConnector
	for _, c := range []struct {
		role deployment.Role
		dst  **kernelmodel.Model
	}{{deployment.RolePrefill, &pools.prefill}, {deployment.RoleDecode, &pools.decode}} {
		m, err := kernelmodel.OpenRole("variant.yaml", repos, c.role)
		if err != nil {
			t.Fatal(err)
		}
		*c.dst = m
	}
	saved := blockSizeTokens
	defer func() { blockSizeTokens = saved }()
	blockSizeTokens = 64

	run := kvOffloadConfig{Enabled: true, CPUBytesToUse: 1 << 32, PerBlockBytes: 1,
		Tiers: []kvOffloadTier{{DeviceClass: "nvme_gen4", DirectIO: true}}}
	var pre, dec poolOverrides
	pools.applyOffload(run, run, &pre, &dec)

	if run.Tiers[0].ServiceTime != nil || run.PerBlockBytes != 1 {
		t.Error("applyOffload mutated the run's offload description")
	}
	ns := func(m *kernelmodel.Model, tier string, dir kernel.Direction, bytes int64) int64 {
		return m.Kernel().TierTime(tier, dir, bytes, 1).Nanoseconds()
	}
	bytesOf := map[string]int64{}
	for _, c := range []struct {
		name string
		m    *kernelmodel.Model
		o    poolOverrides
	}{{"prefill", pools.prefill, pre}, {"decode", pools.decode, dec}} {
		if c.o.KVOffload == nil {
			t.Fatalf("%s pool: no offload override", c.name)
		}
		want := c.m.Kernel().SequenceVariableBytes(64)
		bytesOf[c.name] = want
		if got := c.o.KVOffload.PerBlockBytes; got != want {
			t.Errorf("%s pool: %d bytes per block, its kernel says %d", c.name, got, want)
		}
		for _, b := range []int64{want, 1 << 20, 1 << 28} {
			if got, d := c.o.KVOffload.Tiers[0].ServiceTime(false, b, 1), ns(c.m, "nvme_gen4", kernel.DirectionFromTier, b); !isWholeTicksRoundedUp(got, d) {
				t.Errorf("%s pool: %d-byte read priced %d ticks, not its kernel's %d ns rounded up", c.name, b, got, d)
			}
		}
		if !c.o.KVOffload.IsEnabled() || c.o.KVOffload.PerBlockBytes <= 0 {
			t.Errorf("%s pool: an enabled offload must state its bytes per block, got %d", c.name, c.o.KVOffload.PerBlockBytes)
		}
	}
	if bytesOf["prefill"] == bytesOf["decode"] {
		t.Fatalf("fixture lost its point: both pools hold %d bytes per block", bytesOf["prefill"])
	}
	if &pre.KVOffload.Tiers[0] == &dec.KVOffload.Tiers[0] {
		t.Error("the pools share one tier slice, so one pool's pricer overwrites the other's")
	}
}

// The first pool's adoption (adoptFirstPoolEngine) takes the rest of its engine from the kernel
// too: the bounded per-sequence state the KV store charges, the prefix-hit layout under the
// pool's engine.swa_bounded_replay, and the startup note that reports the sequence charge.
// DeepSeek-V4.1-Flash holds a bounded sequence state and its bounded replay changes the layout,
// so neither check is vacuous. The scenario is the only source of swa_bounded_replay (#2037): a
// pool stating false cuts prefix hits as the model does with the replay off, which is what the
// removed --swa-bounded-replay false did.
func TestAdoptKernelDeployment_TakesTheSequenceStateAndPrefixHitFromTheKernel(t *testing.T) {
	_, catalog, registry := kernelRepos(t)
	orig := captureCmdLevelVars()
	saved := []any{kernelScenario, kernelScenarioDir, registryPath, catalogPath, kernelOpened,
		sequenceState, prefixHit, prefixCacheRecords}
	t.Cleanup(func() {
		orig.restore()
		kernelScenario, kernelScenarioDir, registryPath = saved[0].(string), saved[1].(string), saved[2].(string)
		catalogPath = saved[3].(string)
		kernelOpened, _ = saved[4].(*kernelmodel.Model)
		sequenceState, prefixHit = saved[5].(kvSequenceState), saved[6].(kvPrefixHit)
		prefixCacheRecords, _ = saved[7].(map[string]sim.PrefixCacheRecord)
	})
	m, err := kernelmodel.Open(dsparkScenario, reposOf(pdScenarios, catalog, registry))
	if err != nil {
		t.Fatal(err)
	}
	st, err := m.Settings()
	if err != nil {
		t.Fatal(err)
	}
	if st.SequenceState.Hold == nil {
		t.Fatal("non-vacuity: the DeepSeek-V4.1 fixture holds no bounded sequence state")
	}
	offDir := dsparkScenariosWithoutBoundedReplay(t)
	off := false
	for _, c := range []struct {
		name, dir string
		replay    *bool
	}{{"the scenario as stated", pdScenarios, nil}, {"swa_bounded_replay: false", offDir, &off}} {
		var logBuf bytes.Buffer
		logrus.SetOutput(&logBuf)
		origLevel := logrus.GetLevel()
		logrus.SetLevel(logrus.InfoLevel)
		cmd := &cobra.Command{}
		registerSimConfigFlags(cmd)
		if err := cmd.ParseFlags([]string{"--scenario", dsparkScenario, "--scenarios", c.dir, "--registry", registry, "--catalog", catalog}); err != nil {
			t.Fatal(err)
		}
		adoptKernelDeployment(cmd)
		logrus.SetOutput(os.Stderr)
		logrus.SetLevel(origLevel)

		if sequenceState.Hold == nil || sequenceState.Gate == nil {
			t.Errorf("%s: the run holds no sequence state; the kernel states one", c.name)
		} else if got, want := sequenceState.Hold(4096, 0), st.SequenceState.Hold(4096, 0); got != want {
			t.Errorf("%s: the run's sequence state holds %d blocks at 4096 tokens, the kernel's %d", c.name, got, want)
		}
		if want := m.PrefixHit(c.replay).Hit; prefixHit != want {
			t.Errorf("%s: the run cuts prefix hits as %+v, the model as %+v", c.name, prefixHit, want)
		}
		if note := build.SequenceFixedCharge("first pool", st); !strings.Contains(logBuf.String(), note) {
			t.Errorf("%s: the startup log lacks the sequence charge note %q", c.name, note)
		}
	}
	if m.PrefixHit(nil).Hit == m.PrefixHit(&off).Hit {
		t.Fatal("non-vacuity: the bounded replay must change DeepSeek-V4.1's layout")
	}
}
