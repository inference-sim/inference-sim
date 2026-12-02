package latencykernel

import (
	"errors"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// SUB-6, X3: how an engine packs KV cache layers into groups is its rule. A kernel that has no
// answer says what it needs (GroupingNeeded) rather than apply a rule of its own; given the
// engine's answers it prices as one built through the engine's function; an answer that is not for
// the request now asked is asked again; and the engine's refusal to group is a reason the kernel
// records and sizes the caches at their own pages for.
func TestTheKernelAsksTheEngineToGroupKVLayersAndPricesFromTheAnswer(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	in := planCase(t, d, "deepseek-v4.1-flash", "h200", 1, "tp: 8, pp: 1, dp: 1", nil)

	_, err = newOnce(in)
	var need *GroupingNeeded
	if !errors.As(err, &need) || len(need.Inputs) == 0 || len(need.Inputs[0].Layers) == 0 {
		t.Fatalf("a kernel with no answers built without asking the engine to group its layers: %v", err)
	}

	// The engine that cannot group: its reason is recorded, the caches are sized at their own pages.
	cannot := func(enginefacts.KVCacheGroupsInput) (enginefacts.KVCacheGrouping, error) {
		return enginefacts.KVCacheGrouping{}, errors.New("this engine groups nothing")
	}
	k, err := NewGrouped(in, cannot)
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, a := range k.assumptions {
		found = found || (a.Name == "kv_cache_grouping" && strings.Contains(a.Scope, "this engine groups nothing"))
	}
	if !found {
		t.Error("the engine's reason for not grouping is not recorded beside the kv_cache_grouping assumption")
	}
	if want := mustKernel(t, in); k.SequenceFixedBytes() != want.SequenceFixedBytes() {
		t.Errorf("a kernel built through NewGrouped holds %d B, one built through New %d B",
			k.SequenceFixedBytes(), want.SequenceFixedBytes())
	}

	// An answer for another request is not taken for this one.
	in.KVGrouping = []KVGrouping{{Input: enginefacts.KVCacheGroupsInput{EngineBlockSize: -1}}}
	if _, err := newOnce(in); !errors.As(err, &need) {
		t.Errorf("an answer to another request satisfied this one: %v", err)
	}
}
