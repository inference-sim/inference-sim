package lowering

import "testing"

// Ergo's shared-expert all-reduce runs exactly when the attention group is tensor-parallel and the
// routed experts are whole on a rank (expert parallelism); without expert parallelism the shared
// rows ride the routes' all-reduce (vllm/models/ergo/nvidia/moe.py:170-178,222-229@3b3ffc97).
func TestErgoSharedOutRunsUnderTPWithEP(t *testing.T) {
	for _, c := range []struct {
		name string
		lay  layout
		want bool
	}{
		{"tp4 ep8 (gb200_dep2_tp4)", layout{TP: 4, DP: 2, ExpertWidth: 8}, true},
		{"tp4 ep16 (gb200_dep4_tp4)", layout{TP: 4, DP: 4, ExpertWidth: 16}, true},
		{"tp8 without ep", layout{TP: 8, DP: 1, ExpertWidth: 1}, false},
		{"tp1 ep8", layout{TP: 1, DP: 8, ExpertWidth: 8}, false},
	} {
		got, err := c.lay.emits(emitTensorParallelWithExpertParallel)
		if err != nil || got != c.want {
			t.Errorf("%s: shared_out runs = %t (%v), want %t", c.name, got, err, c.want)
		}
	}
	g, err := data.Model("ergo")
	if err != nil {
		t.Fatal(err)
	}
	s := shardingOf(nil, g)
	for _, n := range g.LayerKinds[1].Nodes {
		if n.Role == "shared_out" {
			if c, err := s.emitCondition("layer", true, n); err != nil || c != emitTensorParallelWithExpertParallel {
				t.Errorf("shared_out's condition is %q (%v)", c, err)
			}
		}
	}
}
