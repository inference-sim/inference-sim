package latencykernel

import (
	"fmt"
	"os"
	"slices"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// Contract SUB-3 (design §5): a graph node exists only if it launches GPU work. So each node of
// each catalog graph, once more in its layer, costs at least one more kernel launch in every layer
// of its kind. The test reads the launch count from prices alone: the host's per-launch cost is
// charged once per kernel a step launches and adds to the step's no-overlap time, so scaling that
// one coefficient moves the step by the launch count times the change.

// launchCoefficient is the registry entry the per-launch host cost is read from.
const launchCoefficient = "host_launch_per_kernel"

// withLaunchCost is sets with every per-launch host cost entry set to v microseconds, its interval
// kept around it.
func withLaunchCost(sets []*coefficient.Set, v float64) []*coefficient.Set {
	out := make([]*coefficient.Set, len(sets))
	for i, s := range sets {
		c := *s
		c.Coefficients = append([]coefficient.Entry(nil), s.Coefficients...)
		for j := range c.Coefficients {
			if c.Coefficients[j].Name == launchCoefficient {
				c.Coefficients[j].Value = v
				if c.Coefficients[j].CI95 != nil {
					c.Coefficients[j].CI95 = &coefficient.Interval{Low: v / 2, High: 2 * v}
				}
			}
		}
		out[i] = &c
	}
	return out
}

// launchesOf is the kernels a single-request prefill step of in launches, read from the step's
// price alone: the step is priced with the per-launch cost at 10 and at 20 microseconds, and the
// difference over 10 microseconds is the launch count. ok is false when the kernel does not
// build or its prices rest on no per-launch cost (its Provenance names none).
func launchesOf(in Inputs) (float64, bool) {
	const lo, hi = 10.0, 20.0 // microseconds, the registry entry's units (us_per_transfer)
	price := func(v float64) (time.Duration, bool) {
		at := in
		at.Coefficients = withLaunchCost(in.Coefficients, v)
		k, err := New(at)
		if err != nil {
			return 0, false
		}
		if !slices.ContainsFunc(k.Provenance(), func(o kernel.CoefficientOrigin) bool { return o.Name == launchCoefficient }) {
			return 0, false
		}
		// A prefill step launches every kernel, the prefill-only ones included (stepKernels).
		step := kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 256, Computed: 0, PromptLen: 256}}}
		return k.StepTime(step).NoOverlap, true
	}
	a, ok1 := price(lo)
	b, ok2 := price(hi)
	if !ok1 || !ok2 {
		return 0, false
	}
	return (b - a).Seconds() / ((hi - lo) * 1e-6), true
}

// withNodeTwice is in with node i of layer kind lk stated a second time beside it.
func withNodeTwice(in Inputs, lk, i int) Inputs {
	g := *in.Model
	g.LayerKinds = slices.Clone(g.LayerKinds)
	kind := g.LayerKinds[lk]
	nodes := slices.Clone(kind.Nodes)
	dup := nodes[i]
	dup.Role = dup.Role + "_again"
	kind.Nodes = slices.Insert(nodes, i+1, dup)
	g.LayerKinds[lk] = kind
	in.Model = &g
	// A collective node runs as the plan decides (Plan.Collectives.Runs): the copy runs as the
	// original does.
	low := cloneLowered(*in.Lowered)
	for _, r := range in.Lowered.Plan.Collectives.Runs {
		if r.Section == "layer:"+kind.ID && r.Role == nodes[i].Role {
			r.Role = dup.Role
			low.Plan.Collectives.Runs = append(low.Plan.Collectives.Runs, r)
		}
	}
	in.Lowered = &low
	return in
}

// isCollective reports whether op is a collective, which this test leaves to the plan's decision.
func isCollective(op model.Op) bool {
	switch op {
	case "AllReduce", "AllGather", "ReduceScatter", "All2All":
		return true
	}
	return false
}

// noLaunchFile lists the graph nodes known to launch nothing, as "<model> <layer kind> <role>"; a
// ratchet that may only shrink.
const noLaunchFile = "testdata/nodes_without_a_launch.list"

func readNoLaunch(t *testing.T) map[string]bool {
	t.Helper()
	b, err := os.ReadFile(noLaunchFile)
	if err != nil {
		t.Fatal(err)
	}
	out := map[string]bool{}
	for _, l := range strings.Split(string(b), "\n") {
		if l = strings.TrimSpace(l); l != "" && !strings.HasPrefix(l, "#") {
			k, _, _ := strings.Cut(l, " # ")
			out[strings.TrimSpace(k)] = true
		}
	}
	return out
}

func TestContract_EveryGraphNodeLaunchesGPUWork(t *testing.T) {
	if testing.Short() {
		t.Skip("prices every node of every catalog graph twice")
	}
	_, cases := contractCases(t)
	listed := readNoLaunch(t)
	var mu sync.Mutex
	seen, tested := map[string]bool{}, map[model.Op]bool{}
	ops := map[model.Op]bool{}
	eachCase(t, cases, func(c perturbationCase) []string {
		base, ok := launchesOf(c.in)
		if !ok {
			return nil
		}
		counts := map[string]int{}
		for _, id := range c.in.Model.Stack.Expand() {
			counts[id]++
		}
		var out []string
		for lk, kind := range c.in.Model.LayerKinds {
			for i, n := range kind.Nodes {
				if isCollective(n.Op) {
					// A collective runs, or does not, as the plan decides for the layout
					// (Plan.Collectives.Runs), and the cost model prices it as fabric time, not as
					// a counted launch: this test does not reach it.
					continue
				}
				mu.Lock()
				ops[n.Op] = true
				mu.Unlock()
				got, ok := launchesOf(withNodeTwice(c.in, lk, i))
				if !ok {
					continue
				}
				id := fmt.Sprintf("%s %s %s", c.in.Model.Name, kind.ID, n.Role)
				mu.Lock()
				tested[n.Op] = true
				mu.Unlock()
				// At least one launch in each layer of the kind; the 0.5 absorbs rounding of
				// the nanosecond durations.
				if got-base < float64(counts[kind.ID])-0.5 {
					mu.Lock()
					seen[id] = true
					mu.Unlock()
					if !listed[id] {
						out = append(out, fmt.Sprintf("%s: a %s node stated twice adds %.1f launches over %d layers; a node that launches nothing is not a graph node",
							id, n.Op, got-base, counts[kind.ID]))
					}
				}
			}
		}
		return out
	})
	for id := range listed {
		if !seen[id] {
			t.Errorf("%s is listed in %s but launches GPU work; delete its line", id, noLaunchFile)
		}
	}
	var missing []string
	for op := range ops {
		if !tested[op] {
			missing = append(missing, string(op))
		}
	}
	sort.Strings(missing)
	if len(missing) > 0 {
		t.Errorf("no catalog graph prices a second node of kind %v, so their launches are untested", missing)
	}
}
