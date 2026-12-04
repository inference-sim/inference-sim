package latencykernel

import (
	"errors"
	"fmt"
	"reflect"

	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
)

// How an engine packs KV cache layers into groups is its KV manager's rule (X3), so the cost model
// does not apply it. The kernel states the layers it needs grouped as plain data, and the engine
// answers with the grouping as plain data (SUB-6):
//
//   - New with no answers returns a *GroupingNeeded naming every request, in the order the kernel
//     makes them;
//   - the caller answers each with the engine's grouping (KVGrouping) and builds again with
//     Inputs.KVGrouping set. NewGrouped does both steps for a caller that holds the engine's
//     function.
//
// A request whose answer is not the one the kernel is now asking for is asked again.

// KVGrouping is the engine's answer to one request: the grouping of the layers the request names,
// or the reason the engine cannot group them, where the kernel sizes the caches at their own pages.
type KVGrouping struct {
	Input    enginefacts.KVCacheGroupsInput
	Grouping enginefacts.KVCacheGrouping
	Err      string
}

// GroupingNeeded is the error New returns when the kernel needs the engine to group KV cache layers
// and Inputs.KVGrouping does not answer every request. Inputs are the requests, in order.
type GroupingNeeded struct {
	Inputs []enginefacts.KVCacheGroupsInput
}

func (g *GroupingNeeded) Error() string {
	return fmt.Sprintf("the kernel needs the engine to group the KV cache layers of %d request(s) "+
		"(Inputs.KVGrouping)", len(g.Inputs))
}

// errGroupingPending stands in for an answer the engine has not given yet. The kernel built with it
// is discarded.
var errGroupingPending = errors.New("the engine has not grouped these KV cache layers yet")

// groupingAnswer is the answer to the kernel's n-th request, or false where there is none for this
// input yet; the request is then recorded.
func (k *Kernel) groupingAnswer(in enginefacts.KVCacheGroupsInput) (enginefacts.KVCacheGrouping, error) {
	i := k.groupingCalls
	k.groupingCalls++
	if i < len(k.groupingAnswers) && reflect.DeepEqual(k.groupingAnswers[i].Input, in) {
		a := k.groupingAnswers[i]
		if a.Err != "" {
			return enginefacts.KVCacheGrouping{}, errors.New(a.Err)
		}
		return a.Grouping, nil
	}
	if k.groupingSink != nil {
		*k.groupingSink = append(*k.groupingSink, in)
	}
	return enginefacts.KVCacheGrouping{}, errGroupingPending
}

// NewGrouped builds a kernel, answering each request to group KV cache layers with group, the
// engine's rule for it. It builds again until no request is left unanswered.
func NewGrouped(in Inputs, group func(enginefacts.KVCacheGroupsInput) (enginefacts.KVCacheGrouping, error)) (k *Kernel, err error) {
	defer func() {
		if p := recover(); p != nil {
			rp, ok := p.(rulesPanic)
			if !ok {
				panic(p)
			}
			k, err = nil, fmt.Errorf("the engine rules for version %q cannot answer: %v",
				in.Scenario.EngineRelease(), rp.v)
		}
	}()
	for range 4 {
		k, err = newOnce(in)
		var need *GroupingNeeded
		if !errors.As(err, &need) {
			return k, err
		}
		answers := make([]KVGrouping, len(need.Inputs))
		for i, req := range need.Inputs {
			a := KVGrouping{Input: req}
			g, gerr := group(req)
			if gerr != nil {
				a.Err = gerr.Error()
			} else {
				a.Grouping = g
			}
			answers[i] = a
		}
		in.KVGrouping = answers
	}
	return nil, errors.New("the engine's KV cache grouping did not settle after four rounds")
}
