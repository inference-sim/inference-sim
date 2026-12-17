package cmd

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// A vLLM data-parallel group whose ranks each run a CPU tier beside a p2p secondary tier
// (inference-sim#2926). vLLM gives every DP replica its own p2p tier and side channel, at the base
// port plus its index (vllm/v1/kv_offload/tiering/p2p/manager.py:285-287, 361-362@3b3ffc97).

// dpP2PScenario is the issue's colocated DeepSeek-V4.1-Flash pool, TP1 x DP8 on one H200 node with a
// 1 TiB CPU tier and a p2p tier, under the given DP load balancing; dp4 makes it two DP4 groups' node.
func dpP2PScenario(balancing string, dp4 bool) string {
	dp := 8
	if dp4 {
		dp = 4
	}
	return fmt.Sprintf(`kind: Scenario
name: dp-p2p-%[1]s-%[2]d
engine: {kind: vllm}
model: deepseek-v4.1-flash
coefficients: [cost-model-primitives, cost-model-collectives, cost-model-host-overheads, cost-model-attention, cost-model-recurrent, cost-model-memory, cost-model-fabric, cost-model-offload-tiers]
cluster: {hardware: h200, fabric: ib-400g, nodes: 1, gpus_per_node: 8}
---
kind: Deployment
name: dp-p2p-%[1]s-%[2]d
pools:
  - role: colocated
    nodes: 1
    parallel: {tp: 1, pp: 1, dp: %[2]d, enable_expert_parallel: true, data_parallel_load_balancing: %[1]s}
    offload:
      connector: OffloadingConnector
      spec: TieringOffloadingSpec
      eviction_policy: lru
      tiers:
        - {tier: cpu_dram, bytes: 1099511627776}
      connector_options:
        secondary_tiers: [{type: p2p, port: 5710}]
    engine: {block_size: 64, kv_cache_dtype: fp8, max_num_seqs: 256, max_num_batched_tokens: 8192, max_model_len: 131072, gpu_memory_utilization: 0.8}
`, balancing, dp)
}

// The issue's group ends when its last request completes, under internal and external balancing.
// Before, under internal balancing it polled idle for ever once every request had completed (a rank
// whose p2p tier reports pending work keeps one empty schedule queued under async scheduling), and
// under external balancing the run failed at build, a rank view's peer endpoint being looked up as a
// group's. The run states a horizon so that a regression fails here, its simulated time at the
// horizon, rather than hanging the suite.
//
// Two DP4 groups on one node take distinct ports under external balancing as under internal: each rank
// states the base port plus its rank, and the second group's ranks take the next ports free on the
// node. Before, the node's count of ports was added to each rank's own offset, and the second group's
// rank 0 collided with the first's rank 2.
func TestRunCmd_ADPGroupWithAP2PTierEndsAtItsLastCompletion(t *testing.T) {
	for _, c := range []struct {
		balancing string
		dp4       bool
	}{{"internal", false}, {"external", false}, {"internal", true}, {"external", true}} {
		name := c.balancing
		args := []string{"--rate", "2", "--num-requests", "20", "--seed", "1", "--horizon", "120000000"}
		if c.dp4 {
			name += ", two DP4 groups on one node"
			args = append(args, "--num-instances", "2")
		}
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			file := "dp-p2p-" + c.balancing + ".yaml"
			if err := os.WriteFile(filepath.Join(dir, file), []byte(dpP2PScenario(c.balancing, c.dp4)), 0o644); err != nil {
				t.Fatal(err)
			}
			stdout, stderr, err := runKernelCLI(t, append([]string{"run", "--scenarios", dir, "--scenario", file}, args...)...)
			if err != nil {
				t.Fatalf("%v\n%s", err, lastLines(stderr, 5))
			}
			r := parseResult(t, stdout)
			if r.Requests.Completed != 20 {
				t.Fatalf("requests %+v: want all 20 completed", r.Requests)
			}
			if ended, last := clusterFigures(t, stdout)["simulated_duration_s"], float64(r.Window.EndUs)/1e6; ended > last+1 {
				t.Errorf("the simulation ran to %.3f s, its last completion at %.3f s: it did not end when its requests did", ended, last)
			}
		})
	}
}

// A P/D handoff over the p2p tier between DP8 groups (inference-sim#2926): the decode fetches each
// prompt from the prefill rank that computed it, at that rank's address, and every request completes.
// The deployment is examples/capabilities/pd-p2p.yaml's, with DeepSeek-V4.1-Flash at TP1 x DP8 on one
// node per pool. Before, a DP group answered at no address, so the handoff fell back to a NIXL pull
// the p2p deployment's engines cannot take, and the run failed.
func TestRunCmd_AP2PHandoffBetweenDPGroupsFetchesFromThePrefillRank(t *testing.T) {
	src, err := os.ReadFile(filepath.Join(capExamplesDir, "pd-p2p.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	s := strings.NewReplacer(
		"model: llama-3.1-70b-instruct", "model: deepseek-v4.1-flash",
		"parallel: {tp: 8, pp: 1, dp: 1, enable_expert_parallel: false}", "parallel: {tp: 1, pp: 1, dp: 8, enable_expert_parallel: true}",
		"      quantization: fp8\n", "",
		"      block_size: 16\n", "      block_size: 64\n",
		"      max_model_len: 32768\n", "      max_model_len: 131072\n",
		"  nodes: 3\n", "  nodes: 2\n",
		"  - role: prefill\n    nodes: 2\n", "  - role: prefill\n    nodes: 1\n",
	).Replace(string(src))
	if strings.Count(s, "dp: 8") != 2 || !strings.Contains(s, "  nodes: 2\n") {
		t.Fatal("pd-p2p.yaml no longer has the shape this test edits")
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "pd-p2p-dp8.yaml"), []byte(s), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.CopyFS(filepath.Join(dir, "router"), os.DirFS(filepath.Join(capExamplesDir, "router"))); err != nil {
		t.Fatal(err)
	}
	stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", "pd-p2p-dp8.yaml",
		"--rate", "2", "--num-requests", "20", "--seed", "1", "--horizon", "120000000")
	if err != nil {
		t.Fatalf("%v\n%s", err, lastLines(stderr, 5))
	}
	if !completedIs(stdout, 20) {
		t.Fatalf("the run did not complete its 20 requests:\n%s", lastLines(stdout, 20))
	}
	pd, _ := resultDoc(t, stdout)["breakdowns"].(map[string]any)["pd"].(map[string]any)
	if writes, _ := pd["p2p_writes"].(float64); writes < 10 {
		t.Errorf("the handoffs made %v p2p WRITEs, want most of the 20 prompts fetched over the p2p tier", pd["p2p_writes"])
	}
}
