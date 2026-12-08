package latencykernel

import (
	"path/filepath"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/kernel/internal/artifacttest"
	"github.com/inference-sim/inference-sim/substrate/kernel/internal/price"
	"github.com/inference-sim/inference-sim/substrate/kernel/internal/resolve"
)

// A 12-rank expert group on a GB200 NVL72 (three 4-GPU trays) is priced from the committed registry, not
// refused: the part carries a transferred 12-rank alltoall triple, interpolated from its own measured 8-
// and 16-rank figures, so the price lies between those two widths' prices (design §9.2, VAL-2).
func TestATwelveRankAlltoallOnGB200NVL72IsPricedBetweenItsMeasuredNeighbours(t *testing.T) {
	var sets []*coefficient.Set
	for _, n := range []string{"cost-model-primitives", "cost-model-collectives"} {
		path := filepath.Join(registryRoot, "coefficients", n+".yaml")
		s, err := contracts.LoadCoefficientSet(path)
		artifacttest.RequireArtifact(t, registryRoot, path, "registry", err)
		sets = append(sets, s)
	}
	const chip = "gb200-nvl72"
	c, err := resolve.Load(sets, resolve.Scope{Hardware: chip})
	if err != nil {
		t.Fatalf("resolve.Load: %v", err)
	}
	for _, key := range []collKey{{Op: model.OpAll2All, Group: price.GroupExpert}, {Op: model.OpAllGather, Group: price.GroupTP}} {
		lane := map[model.Op]string{model.OpAll2All: "alltoall", model.OpAllGather: "all_gather"}[key.Op]
		for _, dtype := range []string{"fp16", "int8"} {
			triple := func(width int) collectiveTriple {
				k := &Kernel{chip: hardware.Chip{Name: chip}}
				k.layout.TP = width
				k.layout.ExpertWidth = width
				tr, err := k.collectiveTriple(c, key, lane, dtype, "gb200_nvl72")
				if err != nil {
					t.Fatalf("%s %d-rank alltoall on %s: %v", dtype, width, chip, err)
				}
				return tr
			}
			lo, mid, hi := triple(8), triple(12), triple(16)
			if mid.ranks != 12 {
				t.Errorf("%s: a 12-rank group priced at %d ranks", dtype, mid.ranks)
			}
			between := func(x, a, b float64) bool { return (x >= a && x <= b) || (x >= b && x <= a) }
			if !between(float64(mid.floor), float64(lo.floor), float64(hi.floor)) {
				t.Errorf("%s %s: 12-rank floor %v outside the measured 8- and 16-rank floors %v, %v", lane, dtype, mid.floor, lo.floor, hi.floor)
			}
			if !between(mid.transition, lo.transition, hi.transition) || !between(mid.rate, lo.rate, hi.rate) {
				t.Errorf("%s %s: 12-rank rates (%v, %v) outside the 8- and 16-rank ones", lane, dtype, mid.rate, mid.transition)
			}
		}
	}
}
