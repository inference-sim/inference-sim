// Original to blis-sglang.

package sglangengine

import (
	"strings"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"

	"github.com/inference-sim/inference-sim/engines/sglang/core/sglang"
)

// recKernel records every batch it prices.
type recKernel struct {
	fakeKernel
	seen *[]kernel.Batch
}

func (r recKernel) StepTime(b kernel.Batch) kernel.StepEstimate {
	*r.seen = append(*r.seen, b)
	return kernel.StepEstimate{NoOverlap: time.Duration(len(b.Reqs)+1) * time.Millisecond}
}

func decodes(n int) engine.Batch {
	b := engine.Batch{}
	for i := 0; i < n; i++ {
		b.Reqs = append(b.Reqs, engine.Scheduled{Tokens: 1})
	}
	return b
}

// A pool with attention groups builds the group engine, one rank per group, each with its own pool.
func TestAnAttentionDPPoolBuildsOneSchedulerPerGroup(t *testing.T) {
	e, err := FactoryFor(newHost()).New(specOf(t, "model_path: m\ntp_size: 8\nattn_dp_size: 4\nmax_running_requests: 32\n"))
	if err != nil {
		t.Fatalf("a pool of 4 attention groups: %v", err)
	}
	g, ok := e.(*sglang.DPGroup)
	if !ok || g.Ranks() != 4 {
		t.Fatalf("built %T, want a group of 4 ranks", e)
	}
	// The request limit is divided over the groups: each group's scheduler runs 8 of the 32.
	if per, _ := e.(engine.Planned); per == nil || per.Plan().Batch.Requests != 32 {
		t.Errorf("the group's step schedules %v requests, want 4 groups x 8 = 32", per.Plan().Batch.Requests)
	}
}

// When every group decodes (or idles) under CUDA graphs, each group replays the graph of the bucket
// holding the LARGEST group's batch, and the experts see the padded tokens of all groups. A step with a
// prefill runs every group at its real token count and the experts see their sum.
func TestAnAttentionDPStepPadsEveryGroupToTheLargestAndGathersTheTokens(t *testing.T) {
	var seen []kernel.Batch
	h := newHost()
	p := &pricer{k: recKernel{fakeKernel: h.k, seen: &seen}, buckets: []int{1, 2, 4, 8}, width: 1, gather: true}
	p.StepTimesAcrossDP([]engine.Batch{decodes(3), decodes(1), {}, decodes(2)})
	if len(seen) != 3 {
		t.Fatalf("priced %d batches, want the 3 groups that ran requests", len(seen))
	}
	for i, wantPad := range []int{1, 3, 2} {
		if seen[i].PadTokens != wantPad || seen[i].GroupTokens != 4*4 {
			t.Errorf("group batch %d: pad %d and group tokens %d, want pad %d and 16 (4 groups at bucket 4)", i, seen[i].PadTokens, seen[i].GroupTokens, wantPad)
		}
	}
	seen = nil
	mixed := engine.Batch{Reqs: []engine.Scheduled{{Tokens: 300}, {Tokens: 1}}}
	p.StepTimesAcrossDP([]engine.Batch{mixed, decodes(2), {}, {}})
	if len(seen) != 2 || seen[0].PadTokens != 0 || seen[1].PadTokens != 0 || seen[0].GroupTokens != 303 || seen[1].GroupTokens != 303 {
		t.Errorf("a step with a prefill chunk: %+v, want no padding and 303 group tokens on both", seen)
	}
	seen = nil
	p.gather = false
	p.StepTimesAcrossDP([]engine.Batch{decodes(2), decodes(2)})
	if seen[0].GroupTokens != 0 {
		t.Errorf("without the MLP gather the batch states no group tokens, got %d", seen[0].GroupTokens)
	}
}

// Each balancing method the DP controller runs for attention groups reaches the group, and the one
// that belongs to a prefill node is refused by name. They were all refused as an unmodelled field.
func TestTheDPControllersBalancingMethodsAreAccepted(t *testing.T) {
	for _, m := range []string{"auto", "round_robin", "total_requests", "total_tokens"} {
		e, err := FactoryFor(newHost()).New(specOf(t, "model_path: m\ntp_size: 8\nattn_dp_size: 4\nload_balance_method: "+m+"\n"))
		if err != nil {
			t.Errorf("load_balance_method %s: %v", m, err)
			continue
		}
		if g, ok := e.(*sglang.DPGroup); !ok || g.Ranks() != 4 {
			t.Errorf("load_balance_method %s built %T, want a group of 4 ranks", m, e)
		}
	}
	_, err := FactoryFor(newHost()).New(specOf(t, "model_path: m\ntp_size: 8\nattn_dp_size: 4\nload_balance_method: follow_bootstrap_room\n"))
	if err == nil || !strings.Contains(err.Error(), "follow_bootstrap_room") {
		t.Errorf("follow_bootstrap_room: got %v, want a refusal naming it", err)
	}
}

// classKernel states a time by class that grows with the batch's requests.
type classKernel struct{ fakeKernel }

func (classKernel) StepTime(b kernel.Batch) kernel.StepEstimate {
	n := time.Duration(len(b.Reqs))
	return kernel.StepEstimate{NoOverlap: n * time.Millisecond, PerClass: map[kernel.Class]time.Duration{"dense_gemm": n * time.Millisecond}}
}

// The group's class times are the slowest rank's, whose time is the step's price; an idle rank states none.
func TestAnAttentionDPStepStatesTheClassesOfTheRankThatSetsIt(t *testing.T) {
	p := &pricer{k: classKernel{newHost().k}, width: 1}
	times, classes := p.StepTimesClassesAcrossDP([]engine.Batch{decodes(1), {}, decodes(3)})
	if times[2] != 3000 || times[1] != 0 || classes[1] != nil || classes[2]["dense_gemm"] != 3_000_000 {
		t.Errorf("times %v classes %v", times, classes)
	}
	g, err := FactoryFor(newHost()).New(specOf(t, "model_path: m\ntp_size: 8\nattn_dp_size: 2\n"))
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := g.(engine.ClassPriced); !ok {
		t.Error("the attention-DP group does not state class times")
	}
}

// A node of a P/D pair may run DP attention: the factory builds an attention-DP group whose ranks are
// P/D nodes behind the node's one address (SGLang's bootstrap server of a prefill node, the server of a
// decode node). It was refused by name.
func TestAPDNodeWithDPAttentionIsAGroupBehindOneAddress(t *testing.T) {
	for mode, addr := range map[string]string{"prefill": "127.0.0.1:8998", "decode": "127.0.0.1:30000"} {
		e, err := FactoryFor(newHost()).New(specOf(t, "model_path: m\ntp_size: 8\nattn_dp_size: 4\nmax_running_requests: 32\n"+
			"disaggregation_mode: "+mode+"\ndisaggregation_transfer_backend: nixl\nnum_reserved_decode_tokens: 64\ndisaggregation_decode_polling_interval: 2\n"))
		if err != nil {
			t.Errorf("%s: %v", mode, err)
			continue
		}
		g, ok := e.(*sglang.DPGroup)
		if !ok || g.Ranks() != 4 {
			t.Errorf("%s built %T, want a group of 4 ranks", mode, e)
			continue
		}
		if p, ok := e.(engine.Peered); !ok || p.PeerAddr() != addr {
			t.Errorf("%s node: peer address %v, want %q", mode, e, addr)
		}
	}
}
