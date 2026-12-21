package kernelmodel

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	latencykernel "github.com/inference-sim/inference-sim/substrate/kernel"
)

// hostBudgetScenario is DeepSeek-V4.1-Flash colocated at TP8 on one 8-GPU H100 node whose Engram
// tables are in host memory (about 189 GiB across two layers), with a CPU KV tier of tierGiB and a
// cluster that states hostGiB of host memory per node (0 states none).
func hostBudgetScenario(t *testing.T, tierGiB, hostGiB int) (name string, r Repos) {
	t.Helper()
	host := ""
	if hostGiB > 0 {
		host = fmt.Sprintf("  host_memory_gib: %d\n", hostGiB)
	}
	doc := fmt.Sprintf(`kind: Scenario
name: hostbudget
engine: {kind: vllm}
model: deepseek-v4.1-flash
coefficients: [cost-model-primitives, cost-model-collectives, cost-model-host-overheads, cost-model-attention, cost-model-recurrent, cost-model-memory, cost-model-fabric, cost-model-offload-tiers]
cluster:
  hardware: h100
  nodes: 1
  gpus_per_node: 8
%s---
kind: Deployment
name: hostbudget
pools:
  - role: colocated
    nodes: 1
    parallel: {tp: 8, pp: 1, dp: 1, enable_expert_parallel: true}
    engine:
      block_size: 64
      kv_cache_dtype: fp8
      max_num_seqs: 1024
      max_num_batched_tokens: 8192
      max_model_len: 262144
      gpu_memory_utilization: 0.8
      engram_config: {cpu_offload: true}
offload:
  connector: OffloadingConnector
  tiers:
    - {tier: cpu_dram, bytes: %d}
`, host, int64(tierGiB)<<30)
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "hostbudget.yaml"), []byte(doc), 0o644); err != nil {
		t.Fatal(err)
	}
	r = repos()
	r.Scenarios = dir
	return "hostbudget.yaml", r
}

// A 1 GiB table split across four TP ranks fits twice on an eight-GPU node
// with 2 GiB of host memory. Only non-Flash Engram can share a single copy.
func TestFlashEngramHostBudgetCountsEachLocalReplica(t *testing.T) {
	in, err := latencykernel.OpenInputs("llama-3.1-70b-instruct-h200-fp8-vllm-tp4.yaml", repos(), 0)
	if err != nil {
		t.Fatal(err)
	}
	g := *in.Model
	g.Stack.Repeat = 1
	g.LayerKinds = slices.Clone(g.LayerKinds)
	g.LayerKinds[0].Nodes = append(slices.Clone(g.LayerKinds[0].Nodes), model.Node{
		Op: model.OpGather, Role: "engram_lookup", Rows: 1 << 23, RowBytes: 128,
		RowsPerToken: 16, OutBytesPerToken: 2048, Shard: model.ShardHeads,
		Residency: model.ResidencyHost, ResidencyControl: model.ResidencyEngramCPUOffload,
	})
	in.Model = &g
	in.Deployment.Pools[0].Parallel.DP = 2
	g.Global.Architecture = "HYV4FlashForConditionalGeneration"
	in.Scenario.Cluster.HostMemoryGiB = 2
	if _, err := fromInputs(in); err != nil {
		t.Fatalf("two private copies should fit exactly: %v", err)
	}
	in.Scenario.Cluster.HostMemoryGiB = 1
	if _, err := fromInputs(in); err == nil || !strings.Contains(err.Error(), "2.0 GiB of host-resident Engram tables") {
		t.Errorf("want a refusal naming both private copies, got %v", err)
	}
	g.Global.Architecture = "Qwen4MoeForConditionalGeneration"
	if _, err := fromInputs(in); err != nil {
		t.Errorf("one shared copy should fit: %v", err)
	}
}

// A CPU tier and the Engram tables share the node's host memory (#1924): 1 TiB of tier beside
// about 189 GiB of tables fits a 2 TiB node, 2 TiB of tier does not, and a node whose memory
// nothing states is not checked.
func TestACPUTierAndEngramTablesMustFitTheNodesHostMemory(t *testing.T) {
	cases := []struct {
		name         string
		tier, host   int
		wantRefusal  bool
		refusalNames []string
	}{
		{"fits", 1024, 2048, false, nil},
		{"tier alone fits but the tables push it over", 1900, 2048, true, []string{"2048 GiB", "Engram tables", "host_memory_gib"}},
		{"does not fit", 2048, 2048, true, []string{"CPU KV tier"}},
		{"the cluster states a larger node", 2048, 4096, false, nil},
		{"no source states the node's memory: nothing is checked", 2048, 0, false, nil},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			name, r := hostBudgetScenario(t, c.tier, c.host)
			_, err := Open(name, r)
			if !c.wantRefusal {
				if err != nil {
					t.Fatalf("refused: %v", err)
				}
				return
			}
			if err == nil {
				t.Fatalf("a %d GiB tier and the Engram tables on a %d GiB node opened", c.tier, c.host)
			}
			for _, n := range c.refusalNames {
				if !strings.Contains(err.Error(), n) {
					t.Errorf("the refusal %q does not name %q", err, n)
				}
			}
		})
	}
}

// The tables are counted by the shards the node's ranks read: at TP8 on a four-GPU node a node
// holds half the copy, so a tier that overflows a node holding the whole copy fits.
func TestHostBudgetCountsOnlyTheTableShardsTheNodesRanksRead(t *testing.T) {
	const copyGiB = 189.0
	tables := hostTables{copyBytes: copyGiB * (1 << 30), shards: 8}
	whole := hostBudgetOf(clusterWithHost(1000), nil, par(8, 1, 1), nil, 8, tables)
	half := hostBudgetOf(clusterWithHost(1000), nil, par(8, 1, 1), nil, 4, tables)
	if whole.TablesGiB < copyGiB-0.01 || whole.TablesGiB > copyGiB+0.01 {
		t.Errorf("a node reading all 8 shards holds %.1f GiB of tables, want the whole copy %.1f", whole.TablesGiB, copyGiB)
	}
	if half.TablesGiB < copyGiB/2-0.01 || half.TablesGiB > copyGiB/2+0.01 {
		t.Errorf("a node reading 4 of 8 shards holds %.1f GiB of tables, want half %.1f", half.TablesGiB, copyGiB/2)
	}
	tables.private = true
	wide := hostBudgetOf(clusterWithHost(1000), nil, par(8, 1, 4), nil, 4, tables)
	if wide.TablesGiB != copyGiB/2 {
		t.Errorf("a node holding half a replica needs %.1f GiB of private tables, want %.1f", wide.TablesGiB, copyGiB/2)
	}
	packed := hostBudgetOf(clusterWithHost(1000), nil, par(8, 1, 4), nil, 16, tables)
	if packed.TablesGiB != 2*copyGiB {
		t.Errorf("a node holding two of four replicas needs %.1f GiB of private tables, want %.1f", packed.TablesGiB, 2*copyGiB)
	}
}

// An engine's tier is its own: four data-parallel engines on a node keep four tiers there, and an
// engine spanning two nodes keeps half its tier on each.
func TestHostBudgetMultipliesTheTierByTheEnginesOnTheNode(t *testing.T) {
	tiers := tierOf(100)
	dp4 := hostBudgetOf(clusterWithHost(1000), nil, par(1, 1, 4), tiers, 4, hostTables{})
	if got := dp4.TierGiB; got < 399.9 || got > 400.1 {
		t.Errorf("four TP1 engines on a node keep %.1f GiB of tier there, want 400", got)
	}
	wide := hostBudgetOf(clusterWithHost(1000), nil, par(16, 1, 1), tiers, 8, hostTables{})
	if got := wide.TierGiB; got < 49.9 || got > 50.1 {
		t.Errorf("one TP16 engine over two 8-GPU nodes keeps %.1f GiB of tier on each, want 50", got)
	}
}
