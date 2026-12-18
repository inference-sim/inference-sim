// Original to blis-vllm.

package build

import (
	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
)

// CacheReplay is what a host asks of the engine's prefix-cache replay (sched.CacheReplay for one
// engine, vllm.DPCacheReplay for a data-parallel group): the engine's own KV cache manager driven
// through one request's cache calls at a time, on block keys, with no step loop. A host reaches it
// through this facade, so it imports none of the engine's own packages.
type CacheReplay interface {
	CanAdmit() bool
	Admit(id string, keys []int64, promptTokens int) (int, error)
	Decode(id string, committed int) error
	Finish(id string, seqTokens int) error
	HashBlockTokens() int
	Lookahead() int
}

// ErrNoRoom is the error Admit returns when the cache has no room for the request now.
var ErrNoRoom = sched.ErrNoRoom

// PrefixReplay is eng's cache replay, built fresh from its settings: a single engine's, or a
// data-parallel group's ranks' behind the group's own load balancer. ok is false when eng has no
// replay of this engine's.
func PrefixReplay(eng any) (r CacheReplay, ok bool, err error) {
	switch e := eng.(type) {
	case interface {
		PrefixReplay() (*sched.CacheReplay, error)
	}:
		r, err = e.PrefixReplay()
	case interface {
		PrefixReplay() (*vllm.DPCacheReplay, error)
	}:
		r, err = e.PrefixReplay()
	default:
		return nil, false, nil
	}
	if err != nil {
		return nil, true, err
	}
	return r, true, nil
}
