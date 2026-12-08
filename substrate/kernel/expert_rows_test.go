package latencykernel

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/kernel/internal/price"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// A per-expert resident table the plan lays out as plan.TPExpertRows is held, on each rank, only for
// the experts that rank holds: under expert parallelism its share of the slots, so a 256-expert
// table at EP8 is an eighth; without expert parallelism the whole table. Redundant copies count
// as slots the rank holds.
func TestAPerExpertTableFollowsTheExperts(t *testing.T) {
	g := price.PlannedGather{Rows: 63 * 256, RowBytes: 8192 * 4}
	whole := float64(g.Rows) * float64(g.RowBytes)
	rows := g
	rows.ExpertRows = true
	for _, c := range []struct {
		name                    string
		total, redundant        int
		perRank, want, plainTab float64
	}{
		{"ep8", 256, 0, 32, whole / 8, whole},
		{"ep16", 256, 0, 16, whole / 16, whole},
		{"no ep", 256, 0, 256, whole, whole},
		{"ep8 with 16 redundant", 272, 16, 34, whole * 34 / 256, whole},
		{"no routed experts", 0, 0, 0, whole, whole},
	} {
		k := &Kernel{tp: 4, expertTensorShards: 1, totalExperts: c.total, expertsPerRank: c.perRank}
		k.low.MoE.RedundantExperts = c.redundant
		if got := k.residentBytes(price.PlannedLayer{Gathers: []price.PlannedGather{rows}}); got != c.want {
			t.Errorf("%s: a per-expert table holds %v B a rank, want %v", c.name, got, c.want)
		}
		if got := k.residentBytes(price.PlannedLayer{Gathers: []price.PlannedGather{g}}); got != c.plainTab {
			t.Errorf("%s: a replicated table holds %v B a rank, want %v", c.name, got, c.plainTab)
		}
	}
}

// The plan's layout reaches the resident figure: Ergo's expert_output_norm_scale laid out as
// expert_rows (as the fixture's recorded layouts state it, testdata/graph-sharding/pre-strip.tsv) at
// TP4 DP2 with expert parallelism (EP8) holds an eighth of its 504 MiB on each rank; with that one
// layout removed the rank holds it whole, seven eighths more.
func TestThePlansExpertRowsLayoutDividesTheResidentTable(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	weights := func(rows bool) int64 {
		in := planCase(t, d, "ergo", "gb200-nvl72", 2, "tp: 4, pp: 1, dp: 2, enable_expert_parallel: true", nil)
		l := cloneLowered(*in.Lowered)
		found := false
		var kept []plan.NodeLayout
		for _, nl := range l.Plan.Sharding {
			if nl.Op == "Gather" && nl.TP == plan.TPExpertRows {
				found = true
				if !rows {
					continue
				}
			}
			kept = append(kept, nl)
		}
		if !found {
			t.Fatal("the fixture's layouts state no expert_rows Gather for Ergo")
		}
		l.Plan.Sharding = kept
		in.Lowered = &l
		return mustKernel(t, in).FixedBytes().Weights
	}
	table := int64(63 * 256 * 8192 * 4)
	if whole, divided := weights(false), weights(true); whole-divided != table*7/8 {
		t.Errorf("expert_rows moved the weights from %d to %d B a rank (%d), want down by %d", whole, divided,
			whole-divided, table*7/8)
	}
}
