// Original to blis-vllm.
package lowering

import (
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"reflect"
	"testing"
)

// These sizes follow the tensor allocations in the pinned compressor/attention
// code, including padded tail rows and invalid rows in the BF16 latent tensor.
func TestV41PCPExchangeShapesMatchTheOwnedCaches(t *testing.T) {
	g, err := data.Model("deepseek-v4.1-flash")
	if err != nil {
		t.Fatal(err)
	}
	exchanges := v41PrefillExchanges(g, vllmsettings.Settings{MaxNumSeqs: 64})
	if got := v41PrefillMetadata(g); !reflect.DeepEqual(got, []int{8, 8, 8}) {
		t.Fatalf("metadata gathers %v, want positions plus main and indexer ratio-2 slots", got)
	}
	for i, e := range exchanges {
		kind := g.LayerKinds[i]
		compressed, state, swa := false, false, false
		for _, n := range kind.Nodes {
			compressed = compressed || n.Role == "compressor_fused_wkv_wgate"
			swa = swa || n.Role == "q_rope_kv_insert"
			for _, c := range n.Caches {
				state = state || (c.Owned && c.Kind == model.CacheState)
			}
		}
		var want []int
		if swa {
			want = append(want, 1024)
		}
		if compressed {
			want = append(want, 1024)
		}
		if !reflect.DeepEqual(e.TokenBytes, want) {
			t.Errorf("%s gathers %v, want %v", kind.ID, e.TokenBytes, want)
		}
		if state {
			if !reflect.DeepEqual(e.TailBytes, []int{4096}) || e.SegmentLimit != 128 {
				t.Errorf("%s tails %+v", kind.ID, e)
			}
		} else if len(e.TailBytes) != 0 {
			t.Errorf("%s: state-less/follower layer gathers tails", kind.ID)
		}
	}
}
