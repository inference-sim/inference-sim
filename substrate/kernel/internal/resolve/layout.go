package resolve

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/scenario"
)

// Layout is one pool's resolved parallelism and the engine decisions that follow from it.
//
// Resolution is where a requested setting becomes the setting that will run. A scenario
// states what a deployment asked for; the layout may not permit it. Recording both, and
// the reason, is what lets a prediction be read without re-deriving this logic.
type Layout struct {
	TP, PP, DP  int
	PCP, DCP    int
	ExpertWidth int
	// MoEGroupWidth is how many ranks an MoE layer's dispatch and combine span, as the engine's
	// plan states it (plan.CollectivePlan.MoEGroupWidth); zero reads as the expert width.
	MoEGroupWidth int
	// MoEDispatch is whether an MoE layer runs a dispatch and combine at all, as the plan states
	// it (plan.CollectivePlan.MoEDispatches). No rule of an engine decides it here (SUB-6).
	MoEDispatch bool
	// MoERoutedAll2All is whether the dispatch moves routed bytes point to point, as the plan
	// states it (plan.CollectivePlan.MoERoutedAll2All).
	MoERoutedAll2All bool
	// MoEDispatchInKernel is whether the MoE kernel moves the dense dispatch and combine itself, with
	// no collective launch, as the plan states it (plan.CollectivePlan.MoEDispatchInKernel).
	MoEDispatchInKernel bool

	GPUsPerNode int
	GPUsPerRack int
	// NodesSpanned is how many nodes the widest collective group covers. It selects
	// which coefficients apply and whether a cross-node penalty is charged at all.
	NodesSpanned int

	// SequenceParallelMoE is whether the engine makes the MoE input sequence-parallel.
	// When it does, a layer's tensor-parallel reduction is replaced by a reduce-scatter
	// and all-gather pair, so the two are alternatives rather than both running.
	SequenceParallelMoE bool

	// ModelSequenceParallel is whether the model's own sequence parallelism is on, as the
	// rules pack decides it for the architecture the graph names. DeepSeek-V4.1 then shards
	// its residual stream by token across the tensor-parallel ranks, and replaces each
	// attention all-reduce with an all-gather and a reduce-scatter
	// (vllm/models/deepseek_v41/nvidia/model.py:313-322@3b3ffc97, _use_sequence_parallel, and
	// 739-746@3b3ffc97; the pin's _use_sequence_parallel no longer requires pp == 1).
	ModelSequenceParallel bool

	// CustomAllReduce is whether the SM-consuming reduction kernel will run. A request
	// for it is declined when the group spans nodes without multi-node NVLink, or when
	// the rank count is one the kernel does not support — in which case the cost moves
	// from SMs to the NIC.
	CustomAllReduce bool
}

// MoEGroup is the width an MoE layer's dispatch spans: MoEGroupWidth, which is never
// narrower than the expert group. Taking the larger of the two keeps a Layout built
// field by field, as a test does, consistent with one ResolveLayout returns.
func (l Layout) MoEGroup() int {
	if l.MoEGroupWidth > l.ExpertWidth {
		return l.MoEGroupWidth
	}
	return l.ExpertWidth
}

// MoEDispatches reports whether an MoE layer runs a dispatch and combine at all, as the engine's
// plan states it. Whether it does is the engine's rule, not the cost model's.
func (l Layout) MoEDispatches() bool { return l.MoEDispatch }

// Fabric is the hardware facts a layout needs. They come from the catalog rather than from
// an engine rules pack, because whether a rack is one NVLink domain is a property of the
// part and not of the software running on it.
type Fabric struct {
	// RackIsOneDomain is true where multi-node NVLink spans the rack, so a group inside
	// it crosses no boundary a collective must pay for.
	RackIsOneDomain bool
	// IntraNodeBwGBps and InterNodeBwGBps give the ratio a cross-node collective is
	// scaled by. The ratio belongs to the (chip, fabric) pairing rather than to either
	// alone, which is why both arrive together.
	IntraNodeBwGBps float64
	InterNodeBwGBps float64
	// InterNodeEfficiency is the measured fraction of InterNodeBwGBps a transfer over the
	// fabric achieves (blis-registry fabric_bandwidth_efficiency); zero reads as one, the
	// nominal rate.
	InterNodeEfficiency float64
}

// EffectiveInterNodeBwGBps is the fabric's nominal per-GPU rate corrected by its measured
// efficiency.
func (f Fabric) EffectiveInterNodeBwGBps() float64 {
	if f.InterNodeEfficiency > 0 {
		return f.InterNodeBwGBps * f.InterNodeEfficiency
	}
	return f.InterNodeBwGBps
}

// Ratio returns the intra-to-inter bandwidth ratio a collective's span is scaled by. One
// when no fabric is stated, which is the single-node case: nothing crosses, so nothing is
// scaled. The inter-node side is the effective rate, so a fabric that achieves less of its
// line rate scales a crossing collective's bytes by more.
func (f Fabric) Ratio() float64 {
	inter := f.EffectiveInterNodeBwGBps()
	if inter <= 0 || f.IntraNodeBwGBps <= 0 {
		return 1
	}
	return f.IntraNodeBwGBps / inter
}

// ResolveGeometry is the part of a pool's layout that follows from its parallel widths, the
// cluster's packaging and the fabric alone: the widths, the MoE group, and the nodes the widest
// group spans. The engine decisions that follow from them (SequenceParallelMoE,
// ModelSequenceParallel, CustomAllReduce, the MoE dispatch) are the engine's lowering's to state,
// and the result leaves them false. The width the MoE group spans is stated by the engine
// (moeGroupWidth, plan.CollectivePlan.MoEGroupWidth) and read here only to count the nodes the
// widest group covers.
func ResolveGeometry(pk scenario.Packaging, pool deployment.Pool, fab Fabric, moeGroupWidth int) (Layout, error) {
	pl := pool.Parallel
	if pl.TP < 1 || pl.DP < 1 {
		return Layout{}, fmt.Errorf("tensor- and data-parallel widths must be at least 1")
	}
	l := Layout{
		TP: pl.TP, PP: pl.PP, DP: pl.DP, PCP: pl.PCP, DCP: pl.DCP,
		ExpertWidth: pl.ExpertParallelWidth(),
		GPUsPerNode: pk.GPUsPerNode,
		GPUsPerRack: pk.GPUsPerRack,
	}

	// The widest group decides how many nodes a collective spans. Expert parallelism is
	// usually the widest; tensor parallelism spans nodes only where it exceeds a node.
	//
	// A prefill-context group is narrow but SPREAD: its members are tp ranks apart, since
	// the engine numbers ranks DP x PP x PCP x TP with TP innermost
	// (vllm/distributed/parallel_state.py:2206-2212, :2333-2338@3b3ffc97), so it covers
	// the whole tp x pcp block. At tp=8 and pcp=2 that is two nodes for a two-rank group,
	// which counting its width alone would call one. The decode-context group never
	// covers more than that block either (vllm/config/parallel.py:765-780@3b3ffc97), so the block bounds both.
	l.MoEGroupWidth = max(moeGroupWidth, l.ExpertWidth)
	widest := max(l.TP, l.MoEGroupWidth, l.TP*max(l.PCP, 1))
	if l.GPUsPerNode > 0 {
		l.NodesSpanned = (widest + l.GPUsPerNode - 1) / l.GPUsPerNode
	} else {
		l.NodesSpanned = 1
	}
	// Multi-node NVLink makes a rack one domain, so a group inside it spans no node
	// boundary a collective has to pay for.
	if l.GPUsPerRack > 0 && widest <= l.GPUsPerRack && fab.RackIsOneDomain {
		l.NodesSpanned = 1
	}
	return l, nil
}
