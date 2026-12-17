package cmd

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kernelmodel"
	"github.com/inference-sim/inference-sim/sim/cluster"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
)

type recordingPlacement struct {
	engine.Engine
	at plan.Endpoint
}

func (e *recordingPlacement) PlaceAt(at plan.Endpoint) error {
	e.at = at
	return nil
}

func TestInstanceEndpoint_ExplicitSparseNodes(t *testing.T) {
	const name = "glm-5-h200-3p1d-ib.yaml"
	body := readFile(t, filepath.Join(pdScenarios, name))
	body = strings.NewReplacer(
		"model: glm-5\n", "model: llama-3.1-8b-instruct\n",
		"      quantization: fp8\n", "",
		"  nodes: 4\n", "  nodes: 3\n",
		"    nodes: 3\n", "    nodes: 2\n    gpu_placements: [{node: 2, gpu: 0}, {node: 0, gpu: 0}]\n",
		"    nodes: 1\n", "    nodes: 1\n    gpu_placements: [{node: 0, gpu: 1}]\n",
		"      tp: 8\n", "      tp: 1\n",
	).Replace(body)
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.CopyFS(filepath.Join(dir, "router"), os.DirFS(filepath.Join(pdScenarios, "router"))); err != nil {
		t.Fatal(err)
	}
	_, catalog, registry := kernelRepos(t)
	repos := reposOf(dir, catalog, registry)
	prefill, err := kernelmodel.OpenRole(name, repos, deployment.RolePrefill)
	if err != nil {
		t.Fatal(err)
	}
	decode, err := kernelmodel.OpenRole(name, repos, deployment.RoleDecode)
	if err != nil {
		t.Fatal(err)
	}
	oldPrefill := prefillInstances
	t.Cleanup(func() { prefillInstances = oldPrefill })
	prefillInstances = 2
	pools := &kernelPools{prefill: prefill, decode: decode}
	endpoint := pools.instanceEndpoint()
	for index, physical := range []int{2, 0} {
		id := cluster.InstanceID(fmt.Sprintf("instance_%d", index))
		at := endpoint(id)
		if want := prefill.EngineGroupPlacementOf(index).Node; at.Node != want || at.Node != index {
			t.Fatalf("%s endpoint node = %d, want index %d (engine node %d)", id, at.Node, index, want)
		}
		engine := &recordingPlacement{}
		if err := placeInstance(engine, pools, index); err != nil || engine.at != at {
			t.Fatalf("placing %s: got %+v, %v; want %+v", id, engine.at, err, at)
		}
		got, err := placement(prefill, at)
		if err != nil || got != prefill.GroupPlacementOf(index) || got.Node != physical {
			t.Fatalf("%s physical placement = %+v, %v; want node %d", id, got, err, physical)
		}
	}
	at := endpoint("instance_2")
	if got, err := placement(decode, at); err != nil || at.Node != 0 || got.Node != 0 {
		t.Fatalf("decode endpoint %+v maps to %+v, %v; want local 0, physical 0", at, got, err)
	}

	stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name,
		"--num-instances", "3", "--prefill-instances", "2", "--decode-instances", "1",
		"--rate", "5", "--num-requests", "8", "--seed", "3", "--pd-transfer-contention")
	if err != nil || !completedIs(stdout, 8) {
		t.Fatalf("explicit P/D run: %v\n%s\n%s", err, stdout, lastLines(stderr, 5))
	}
	pd, _ := resultDoc(t, stdout)["breakdowns"].(map[string]any)["pd"].(map[string]any)
	var links []string
	for key := range pd {
		if link, ok := strings.CutPrefix(key, "link_peak_concurrent_transfers_"); ok {
			links = append(links, link)
		}
	}
	slices.Sort(links)
	if want := []string{"nic-egress-node-2", "nic-ingress-node-0", "nvlink-node-0"}; !slices.Equal(links, want) {
		t.Errorf("explicit P/D transfer links = %v, want %v", links, want)
	}
}

// The engine builds one instance for a whole data-parallel group, so the host places and counts
// instances by group, not by rank. The fixture's prefill pool is TP2 x DP2 on four-GPU trays (a
// group is one tray) and its decode pool TP4 x DP2 (a group is eight GPUs, two trays).

// The second pod of a pool is placed after the first pod's trays, in each pool. Counted by rank it
// would sit inside the first pod: a decode pod is two trays wide, so its second pod is on tray 2
// and not tray 1.
func TestInstanceEndpoint_PodsOfAPoolLandOnDistinctNodes(t *testing.T) {
	dir, _ := dpPoolScenarios(t, 4, 4)
	pools, _ := openDPPools(t, dir, 2, 2)
	at := pools.instanceEndpoint()
	for _, c := range []struct {
		id   cluster.InstanceID
		node int
	}{
		{"instance_0", 0}, {"instance_1", 1}, // prefill pods: one tray each
		{"instance_2", 0}, {"instance_3", 2}, // decode pods: two trays each, from the decode pool's first tray
	} {
		if got := at(c.id).Node; got != c.node {
			t.Errorf("%s is placed on node %d of its pool, want %d", c.id, got, c.node)
		}
	}
}

// The router is told the same places the engines and the transfer price use: the node of each pod's
// first tray, and for a pod that spans two trays no single host. Counted by rank, the second decode
// pod would be given tray 1 while its engine sits on tray 2.
func TestScenarioEndpointTopology_IsThePlacementTheEnginesUse(t *testing.T) {
	dir, _ := dpPoolScenarios(t, 4, 4)
	pools, _ := openDPPools(t, dir, 2, 2)
	got, err := scenarioEndpointTopology(kernelOpened, pools, 4, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	at := pools.instanceEndpoint()
	for _, id := range []cluster.InstanceID{"instance_0", "instance_1"} {
		m := pools.prefill
		want := fmt.Sprintf("blis-node-%d", poolOrigin(m).Node+at(id).Node)
		if got[id].Hostname != want || got[id].NodeCount != 1 {
			t.Errorf("%s: the router is given %+v, the engine is on %s", id, got[id], want)
		}
	}
	for _, id := range []cluster.InstanceID{"instance_2", "instance_3"} {
		if got[id].NodeCount != 2 || got[id].Hostname != "" {
			t.Errorf("%s spans two trays, and the router is given %+v", id, got[id])
		}
	}
}

// A pool of four trays holds four one-tray prefill groups and two two-tray decode groups. A fifth
// prefill or a third decode instance is refused naming the groups; counted by rank the pools would
// hold more and accept them.
func TestCapacity_AGroupThatDoesNotFitIsRefused(t *testing.T) {
	dir, name := dpPoolScenarios(t, 4, 4)
	total := func(p, d string) string { a, _ := strconv.Atoi(p); b, _ := strconv.Atoi(d); return strconv.Itoa(a + b) }
	run := func(prefill, decode string) (string, error) {
		_, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name,
			"--num-instances", total(prefill, decode), "--prefill-instances", prefill, "--decode-instances", decode,
			"--rate", "5", "--num-requests", "4", "--seed", "3")
		return stderr, err
	}
	for _, c := range []struct{ prefill, decode, want string }{
		{"5", "1", "holds 4 data-parallel group(s)"},
		{"1", "3", "holds 2 data-parallel group(s)"},
	} {
		stderr, err := run(c.prefill, c.decode)
		if err == nil {
			t.Errorf("%s prefill and %s decode instances were accepted", c.prefill, c.decode)
		} else if !strings.Contains(stderr, c.want) {
			t.Errorf("%s+%s: the refusal does not name %q:\n%s", c.prefill, c.decode, c.want, lastLines(stderr, 3))
		}
	}
	if stderr, err := run("4", "2"); err != nil {
		t.Errorf("the groups the pools hold were refused: %v\n%s", err, lastLines(stderr, 4))
	}
}

// The Result shows where the pods sit: with transfer contention on it reports a peak for each link
// a pull used, named by node. Two prefill pods on distinct trays send over the egress links of
// nodes 0 and 1; counted by rank the second pod would share node 0's link and node 1 would not appear.
func TestResult_PullsLeaveFromEachPrefillPodsOwnNode(t *testing.T) {
	dir, name := dpPoolScenarios(t, 4, 4)
	stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name,
		"--num-instances", "4", "--prefill-instances", "2", "--decode-instances", "2",
		"--rate", "5", "--num-requests", "8", "--seed", "3", "--pd-transfer-contention")
	if err != nil {
		t.Fatalf("%v\n%s", err, lastLines(stderr, 5))
	}
	pd, _ := resultDoc(t, stdout)["breakdowns"].(map[string]any)["pd"].(map[string]any)
	var egress []string
	for k := range pd {
		if n, ok := strings.CutPrefix(k, "link_peak_concurrent_transfers_"); ok && strings.Contains(n, "egress-node-") {
			egress = append(egress, n[strings.LastIndex(n, "-")+1:])
		}
	}
	slices.Sort(egress)
	if !slices.Equal(egress, []string{"0", "1"}) {
		t.Errorf("pulls left from the egress links of nodes %v, want the two prefill pods' nodes 0 and 1", egress)
	}
}

// The external DP counterpart: under external DP load balancing every rank is its own instance
// (inference-sim#2699), so the host places an instance at its rank's node, as the router's endpoint
// topology does, and not as the pool's group of the instance's number (inference-sim#2921). The
// fixture is the poolkv 1P1D deployment with both pools external (poolKVExternalScenario), one DP8
// group on one 8-GPU node per pool; made 2P2D, each pool has two such groups on two nodes.

// twoGroupsPerPool makes poolKVExternalScenario 2P2D: four nodes, two for each pool.
func twoGroupsPerPool(t *testing.T) func(string) string {
	return func(s string) string {
		out := strings.Replace(s, "\n  nodes: 2\n", "\n  nodes: 4\n", 1)
		out = strings.ReplaceAll(out, "\n    nodes: 1\n", "\n    nodes: 2\n")
		if strings.Count(out, "\n    nodes: 2\n") != 2 || !strings.Contains(out, "\n  nodes: 4\n") {
			t.Fatal("the scenario no longer has the shape this test edits")
		}
		return out
	}
}

// pullLinks are the links the Result names a peak for (--pd-transfer-contention), sorted, other than
// the offload tiers': the links the run's pulls used.
func pullLinks(t *testing.T, stdout string) []string {
	t.Helper()
	pd, _ := resultDoc(t, stdout)["breakdowns"].(map[string]any)["pd"].(map[string]any)
	var links []string
	for k := range pd {
		if n, ok := strings.CutPrefix(k, "link_peak_concurrent_transfers_"); ok && !strings.HasPrefix(n, "tier-") {
			links = append(links, n)
		}
	}
	slices.Sort(links)
	return links
}

// In the 1P1D deployment every prefill rank sits on node 0 and every decode rank on node 1, so every
// pull leaves node 0's NIC for node 1's. Placed as groups, prefill rank r was put on node r: a pull
// from rank 1 was priced over node 1's NVLink, the decode pool's own node, and one from ranks 2 to 7
// over the NIC of a node the cluster does not have. In the 2P2D deployment instance 8, the second
// prefill group's first rank, was placed on node 8 of a 2-node pool and the run was refused at build
// time; it runs, its pulls leaving both prefill nodes for both decode nodes.
func TestResult_ExternalDPPullsRunBetweenTheirRanksOwnNodes(t *testing.T) {
	for _, c := range []struct {
		name, dir string
		links     []string
	}{
		{"1P1D", filepath.Join("..", "testdata", "scenarios", "poolkv"),
			[]string{"nic-egress-node-0", "nic-ingress-node-1"}},
		{"2P2D", variantDirOf(t, poolKVExternalScenario, twoGroupsPerPool(t)),
			[]string{"nic-egress-node-0", "nic-egress-node-1", "nic-ingress-node-2", "nic-ingress-node-3"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", c.dir, "--scenario", poolKVExternalScenario,
				"--rate", "4", "--num-requests", "40", "--seed", "1", "--pd-transfer-contention")
			if err != nil {
				t.Fatalf("%v\n%s", err, lastLines(stderr, 5))
			}
			if !completedIs(stdout, 40) {
				t.Fatalf("the run did not complete its 40 requests:\n%s", lastLines(stdout, 20))
			}
			if got := pullLinks(t, stdout); !slices.Equal(got, c.links) {
				t.Errorf("pulls used links %v, want %v", got, c.links)
			}
		})
	}
}

// A replay places the instances as the run does (INV-13): the 2P2D external deployment's exported
// trace, replayed on the same scenario, seed and horizon, reproduces the run's Result. Replay was
// refused at build time as the run was. A trace header holds one offload block, so the pools state
// the tier at the deployment level (poolKVDeploymentOffload) and both run it. Both state the same
// --horizon, since INV-13 is stated for identical flags.
func TestReplayCmd_ExternalDPTwoGroupsPerPoolReproducesTheRun(t *testing.T) {
	two := twoGroupsPerPool(t)
	dir := variantDirOf(t, poolKVExternalScenario, func(s string) string { return poolKVDeploymentOffload(two(s)) })
	prefix := filepath.Join(t.TempDir(), "trace")
	common := []string{"--scenarios", dir, "--scenario", poolKVExternalScenario, "--seed", "1", "--horizon", "60000000",
		"--pd-transfer-contention"}
	runOut, runErr, err := runKernelCLI(t, append([]string{"run", "--rate", "4", "--num-requests", "40",
		"--trace-output", prefix}, common...)...)
	if err != nil {
		t.Fatalf("run: %v\n%s", err, lastLines(runErr, 5))
	}
	repOut, repErr, err := runKernelCLI(t, append([]string{"replay", "--trace-header", prefix + ".yaml",
		"--trace-data", prefix + ".csv"}, common...)...)
	if err != nil {
		t.Fatalf("replay: %v\n%s", err, lastLines(repErr, 5))
	}
	if !completedIs(runOut, 40) {
		t.Fatalf("the run did not complete its 40 requests; the comparison would be vacuous:\n%s", lastLines(runOut, 20))
	}
	if inv13View(t, repOut) != inv13View(t, runOut) {
		t.Errorf("the replay's Result differs from the run it replays\n--- run\n%s\n--- replay\n%s", runOut, repOut)
	}
}

// A group that would start inside a node is refused under external DP load balancing
// (Model.RankTilingError): each rank is placed at its own GPUs, packed across the pool, and the engine
// places a group from a node's first GPU, so such a group would sit where its instances do not. Here
// each pool is two 6-GPU nodes at DP4: with two groups a pool, group 1 would start at GPU 4 of node 0.
// The closest deployment that is not refused runs one group a pool, which starts at a node (SIM-9).
func TestRunCmd_ExternalDPGroupThatStartsInsideANodeIsRefused(t *testing.T) {
	sixGPUNodes := func(s string) string {
		out := twoGroupsPerPool(t)(s)
		out = strings.Replace(out, "\n  gpus_per_node: 8\n", "\n  gpus_per_node: 6\n", 1)
		out = strings.ReplaceAll(out, "dp: 8,", "dp: 4,")
		if !strings.Contains(out, "gpus_per_node: 6") || strings.Count(out, "dp: 4,") != 2 {
			t.Fatal("the scenario no longer has the shape this test edits")
		}
		return out
	}
	dir := variantDirOf(t, poolKVExternalScenario, sixGPUNodes)
	run := func(groups string) (string, string, error) {
		n := map[string]string{"1": "2", "2": "4"}[groups]
		return runKernelCLI(t, "run", "--scenarios", dir, "--scenario", poolKVExternalScenario,
			"--num-instances", n, "--prefill-instances", groups, "--decode-instances", groups,
			"--rate", "4", "--num-requests", "8", "--seed", "1")
	}
	_, stderr, err := run("2")
	if err == nil {
		t.Fatal("an external DP4 group starting at GPU 4 of a 6-GPU node ran")
	}
	if !strings.Contains(stderr, "group 1 of 4 GPUs would start at GPU 4 of 6-GPU node 0 and run past its end") {
		t.Errorf("the refusal does not name the group and where it would start:\n%s", lastLines(stderr, 3))
	}
	stdout, stderr, err := run("1")
	if err != nil {
		t.Fatalf("one DP4 group a pool starts at a node and was refused: %v\n%s", err, lastLines(stderr, 2))
	}
	if !completedIs(stdout, 8) {
		t.Errorf("the one-group run did not complete its 8 requests:\n%s", lastLines(stdout, 20))
	}
	// Two DP4 groups that share an 8-GPU node each sit inside it: the second starts at GPU 4 and ends at
	// the node's last, where its ranks' instances sit too. It runs, as on main.
	eightGPUNodes := variantDirOf(t, poolKVExternalScenario, func(s string) string {
		out := strings.ReplaceAll(s, "dp: 8,", "dp: 4,")
		if strings.Count(out, "dp: 4,") != 2 {
			t.Fatal("the scenario no longer has the shape this test edits")
		}
		return out
	})
	stdout, stderr, err = runKernelCLI(t, "run", "--scenarios", eightGPUNodes, "--scenario", poolKVExternalScenario,
		"--num-instances", "4", "--prefill-instances", "2", "--decode-instances", "2",
		"--rate", "4", "--num-requests", "8", "--seed", "1")
	if err != nil {
		t.Fatalf("two DP4 groups on an 8-GPU node were refused: %v\n%s", err, lastLines(stderr, 2))
	}
	if !completedIs(stdout, 8) {
		t.Errorf("the two-group run did not complete its 8 requests:\n%s", lastLines(stdout, 20))
	}
}
