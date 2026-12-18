package latencykernel

import (
	"math"
	"slices"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// fusedSharedCase is Ergo on B300 at TP 8 with expert parallelism and the model's own sequence
// parallelism, its shared expert token-sharded with the whole weight and widened to width, and the
// shared expert's GEMMs named fused when fused is set.
func fusedSharedCase(t *testing.T, d *load.Data, width int, fused ...string) *Kernel {
	t.Helper()
	in := planCase(t, d, "ergo", "b300", 1, "tp: 8, pp: 1, dp: 1, enable_expert_parallel: true", func(l *plan.Lowered) {
		l.Plan.Collectives.SequenceParallelModel = true
		l.Plan.TokenShardedRoles = []string{"shared_up", "shared_down"}
		l.Plan.FusedGEMMRoles = fused
	})
	g := *in.Model
	g.LayerKinds = slices.Clone(g.LayerKinds)
	for i, lk := range g.LayerKinds {
		lk.Nodes = slices.Clone(lk.Nodes)
		for j, n := range lk.Nodes {
			switch {
			case n.Op == model.OpGEMM && n.Role == "shared_up":
				lk.Nodes[j].N = width
			case n.Op == model.OpGEMM && n.Role == "shared_down":
				lk.Nodes[j].K = width
			}
		}
		g.LayerKinds[i] = lk
	}
	in.Model = &g
	return mustKernel(t, in)
}

// decodeRows is a decode step of rows requests, one token each.
func decodeRows(rows int) kernel.Batch {
	b := kernel.Batch{DecodeThreshold: 1}
	for range rows {
		b.Reqs = append(b.Reqs, kernel.ReqShape{Scheduled: 1, Computed: 1024, PromptLen: 1024})
	}
	return b
}

// SUB-11, SUB-15: a GEMM the plan names fused (plan.PoolPlan.FusedGEMMRoles) costs the longer of its
// compute and its weight read, even in a layer with routed experts, whose other GEMMs keep the sum.
// Naming it lowers the price; naming no role, or a role no node has, changes nothing.
func TestAFusedGEMMThePlanNamesCostsTheLongerOfItsComputeAndItsWeightRead(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	b := decodeRows(64)
	none := fusedSharedCase(t, d, 8192).StepTime(b).NoOverlap
	if got := fusedSharedCase(t, d, 8192, "no_such_role").StepTime(b).NoOverlap; got != none {
		t.Errorf("a role no node has prices a step %v, but %v with none named", got, none)
	}
	if got := fusedSharedCase(t, d, 8192, "shared_up", "shared_down").StepTime(b).NoOverlap; got >= none {
		t.Errorf("naming the shared expert's GEMMs fused prices a step %v, not below the summed %v", got, none)
	}
}

// The fused shared expert's price is its weight read, as DeepGEMM's fused MoE kernel measures it. On
// B300 at hidden 8192, top-8 of 256, EP8, the kernel with a 4096-wide BF16 shared expert takes 241.56,
// 253.30 and 271.17 us a launch and without one 220.75, 233.63 and 249.00 us, at 16, 64 and 128 tokens a
// rank (vllm-project/DeepGEMM#84, merged as 11deefd99297c2a9ec4a85d209c50efcc0425cee). Widening Ergo's
// shared expert from 4096 to 8192 adds one more 4096-wide expert's GEMMs, so with the GEMMs fused that
// increment, per MoE layer, is within 15% of each measured increment. With them summed it is not: the
// compute is added on top of the read.
func TestAFusedSharedExpertIsPricedAsDeepGEMMMeasuresIt(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	// Ergo's MoE layers: 15 x (swa_moe, swa_moe, full_moe, swa_moe) and three more (graph.yaml stack).
	const moeLayers = 63
	fused := []string{"shared_up", "shared_down"}
	narrow, wide := fusedSharedCase(t, d, 4096, fused...), fusedSharedCase(t, d, 8192, fused...)
	for _, c := range []struct {
		perRank       int
		with, without float64
	}{{16, 241.56, 220.75}, {64, 253.30, 233.63}, {128, 271.17, 249.00}} {
		b := decodeRows(8 * c.perRank)
		got := (wide.StepTime(b).NoOverlap - narrow.StepTime(b).NoOverlap).Seconds() * 1e6 / moeLayers
		want := c.with - c.without
		if math.Abs(got/want-1) > 0.15 {
			t.Errorf("%d tokens a rank: a 4096-wide fused shared expert costs %.2f us a layer, measured %.2f us", c.perRank, got, want)
		}
	}
}
