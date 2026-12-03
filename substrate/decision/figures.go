package decision

import (
	"fmt"
	"math"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// The seven case figures of the decision stage (design §15.3, "Of the case"): the log total and
// active parameters of the model in billions, the HBM size, HBM bandwidth and dense FP8 rate of
// the chip, and the log input and output lengths of the workload. Each is derived from a document
// that already states it, the catalog's model graph and chip, and the workload, by the functions of
// this file. The training table's writer and `blis front` both call them, so a model, chip or
// workload has the same figures in training and in use (#2776, SIM-19).

// GiBToGB is the number of decimal gigabytes in a gibibyte, the one conversion between the catalog's
// MemoryGiB and the stage's c_hbm in GB.
const GiBToGB = (1 << 30) / 1e9

// CaseFigures are the seven figures of one point. A figure that cannot be derived is NaN, and
// CaseFigures.Missing names it.
type CaseFigures struct {
	MTot, MAct, CHBM, CBW, CFP8, LISL, LOSL float64
}

// FigureNames are the figures' names, in the order Values returns them.
var FigureNames = []string{"m_tot", "m_act", "c_hbm", "c_bw", "c_fp8", "lisl", "losl"}

// Values returns the figures in the order of FigureNames.
func (f CaseFigures) Values() []float64 {
	return []float64{f.MTot, f.MAct, f.CHBM, f.CBW, f.CFP8, f.LISL, f.LOSL}
}

// Missing names the figures that are NaN.
func (f CaseFigures) Missing() []string {
	var out []string
	for i, v := range f.Values() {
		if math.IsNaN(v) {
			out = append(out, FigureNames[i])
		}
	}
	return out
}

// Apply writes the figures into a point.
func (f CaseFigures) Apply(p *Point) {
	p.MTot, p.MAct, p.CHBM, p.CBW, p.CFP8, p.LISL, p.LOSL = f.MTot, f.MAct, f.CHBM, f.CBW, f.CFP8, f.LISL, f.LOSL
}

// ParametersOfGraph counts a model's total and active parameters, in billions, from its catalog
// graph, the way the training table counts them: every GEMM's n x k; three n x k matrices (gate, up
// and down) for each expert of a grouped GEMM; the head's GEMMs; and the embedding table once
// (vocabulary size x hidden size), over the layers of the stack (prologue, pattern repeated,
// epilogue). A node that aliases another's weights adds none. The active count takes a grouped
// GEMM's experts at top_k of experts, and leaves out the embedding table, which is a lookup. It
// reproduces the training table's figures for every model the table holds (the test of this
// package holds it to them), for example 671.0 and 36.6 billion for DeepSeek-R1-0528.
func ParametersOfGraph(g *model.Graph) (total, active float64, err error) {
	kinds := map[string]model.LayerKind{}
	for _, k := range g.LayerKinds {
		kinds[k.ID] = k
	}
	count := func(n model.Node) {
		if n.Aliases != "" {
			return
		}
		switch n.Op {
		case model.OpGEMM:
			w := float64(n.N) * float64(n.K)
			total += w
			active += w
		case model.OpGroupedGEMM:
			w := 3 * float64(n.N) * float64(n.K) * float64(n.Experts)
			total += w
			if n.Experts > 0 {
				active += w * float64(n.TopK) / float64(n.Experts)
			}
		}
	}
	for _, id := range g.Stack.Expand() {
		k, ok := kinds[id]
		if !ok {
			return 0, 0, fmt.Errorf("the graph's stack names the layer kind %q, which it does not define", id)
		}
		for _, n := range k.Nodes {
			count(n)
		}
	}
	for _, n := range g.Head {
		count(n)
	}
	total += float64(g.Global.VocabSize) * float64(g.Global.HiddenSize)
	if !(total > 0) || !(active > 0) {
		return 0, 0, fmt.Errorf("the graph %q has no countable parameters", g.Name)
	}
	return total / 1e9, active / 1e9, nil
}

// ModelFigures are the log total and active parameters of a catalog model, derived from its graph.
func LogParameters(g *model.Graph) (mTot, mAct float64, err error) {
	t, a, err := ParametersOfGraph(g)
	if err != nil {
		return math.NaN(), math.NaN(), err
	}
	return math.Log(t), math.Log(a), nil
}

// ChipFiguresOf are a catalog chip's HBM in decimal GB (its MemoryGiB, converted by GiBToGB),
// HBM bandwidth in TB/s and dense FP8 rate in PFLOP/s.
func ChipFiguresOf(c *hardware.Chip) (ChipFigures, error) {
	f := ChipFigures{HBMGB: c.MemoryGiB * GiBToGB, BWTBs: c.MemoryBandwidthTBs, FP8PFlops: c.FP8Peak / 1000}
	for _, v := range []float64{f.HBMGB, f.BWTBs, f.FP8PFlops} {
		if !(v > 0) || math.IsInf(v, 0) {
			return ChipFigures{}, fmt.Errorf("the catalog's chip %q states no positive memory, bandwidth and FP8 rate", c.Name)
		}
	}
	return f, nil
}
