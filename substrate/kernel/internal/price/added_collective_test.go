package price

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// addingEmitter runs every graph collective and adds the stated collectives to one layer kind.
type addingEmitter struct {
	emitAll
	added map[string][]plan.AddedCollective
}

func (a addingEmitter) Added(section string) []plan.AddedCollective { return a.added[section] }

// A collective the engine adds to a layer kind (plan.CollectivePlan.Added) is planned once per layer of
// that kind, over the tensor-parallel group, at the bytes the engine states, with one launch; a kind it
// adds nothing to, and an emitter that adds nothing, plan exactly as before.
func TestAnAddedCollectiveIsPlannedOnceALayerOfItsKind(t *testing.T) {
	g := hybridGraph()
	base, err := BuildPlan(g, emitAll{}, 2, 4)
	if err != nil {
		t.Fatal(err)
	}
	target := base.Layers[0].ID
	em := addingEmitter{added: map[string][]plan.AddedCollective{
		plan.LayerSection(target): {{Section: plan.LayerSection(target), Op: "AllReduce", BytesPerToken: 8}},
	}}
	got, err := BuildPlan(g, em, 2, 4)
	if err != nil {
		t.Fatal(err)
	}
	for i, l := range got.Layers {
		b := base.Layers[i]
		if l.ID != target {
			if len(l.Collectives) != len(b.Collectives) || l.Kernels != b.Kernels {
				t.Errorf("%s: collectives %d kernels %d, want %d %d (nothing added)", l.ID, len(l.Collectives), l.Kernels, len(b.Collectives), b.Kernels)
			}
			continue
		}
		if len(l.Collectives) != len(b.Collectives)+1 || l.Kernels != b.Kernels+1 {
			t.Fatalf("%s: collectives %d kernels %d, want %d %d", l.ID, len(l.Collectives), l.Kernels, len(b.Collectives)+1, b.Kernels+1)
		}
		c := l.Collectives[len(l.Collectives)-1]
		if c.Op != model.OpAllReduce || c.Group != GroupTP || c.BytesPerToken != 8 {
			t.Errorf("%s: added collective %+v, want an 8-byte tensor-parallel all-reduce", l.ID, c)
		}
	}
	if got.TotalKernels != base.TotalKernels+base.Layers[0].Count {
		t.Errorf("total kernels %d, want %d + one a layer of %s (%d)", got.TotalKernels, base.TotalKernels, target, base.Layers[0].Count)
	}
}
