// Original to blis-vllm.
package lowering

import (
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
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

func TestV41PCPExpertsGatheredFollowsTheLayoutAlone(t *testing.T) {
	accepted := deployment.Parallelism{TP: 2, PCP: 4, EnableExpertParallel: true}
	for _, backend := range []string{"allgather_reducescatter", "deepep_high_throughput"} {
		if !v41PCPExpertsGathered(accepted, backend) {
			t.Errorf("tp2/pcp4 with EP on %s falls back to the generic plan, which under-prices "+
				"the routed experts by the PCP width", backend)
		}
	}
	for _, tc := range []struct {
		name   string
		layout deployment.Parallelism
	}{
		{"no expert parallelism", deployment.Parallelism{TP: 2, PCP: 4}},
		{"one context rank", deployment.Parallelism{TP: 8, PCP: 1, EnableExpertParallel: true}},
		{"no context rank stated", deployment.Parallelism{TP: 8, EnableExpertParallel: true}},
		{"pipeline parallel", deployment.Parallelism{TP: 2, PCP: 4, PP: 2, EnableExpertParallel: true}},
		{"data parallel", deployment.Parallelism{TP: 2, PCP: 4, DP: 2, EnableExpertParallel: true}},
		{"decode context parallel", deployment.Parallelism{TP: 2, PCP: 4, DCP: 2, EnableExpertParallel: true}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if v41PCPExpertsGathered(tc.layout, "allgather_reducescatter") {
				t.Errorf("%s is priced by the specialized plan, whose dispatch was not audited for it", tc.name)
			}
		})
	}
	if v41PCPExpertsGathered(accepted, "deepep_low_latency") {
		t.Error("a dispatch backend outside the audited two is priced by the specialized plan")
	}
}
