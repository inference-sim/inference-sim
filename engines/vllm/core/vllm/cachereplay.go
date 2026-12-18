// Original to blis-vllm.

package vllm

import (
	"fmt"

	core "github.com/inference-sim/inference-sim/engines/vllm/core/engine"
	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
)

// PrefixReplay is the engine's own KV cache manager, built fresh from the engine's settings and
// driven through each request's cache calls with no step loop (sched.CacheReplay), for a caller
// that prices prefix-cache hits without running the engine (blis estimate).
func (e *Engine) PrefixReplay() (*sched.CacheReplay, error) {
	return sched.NewCacheReplay(e.settings.sched)
}

// DPCacheReplay is a data-parallel group's cache replay: each rank's own KV cache manager
// (sched.CacheReplay) and the group's internal load balancer, which routes each request to a rank
// on the counts the ranks last published (one publication per stats interval, as the group's
// coordinator does) and the requests it has routed and not seen finish. A request waits at the rank
// it was routed to until that rank has room.
type DPCacheReplay struct {
	ranks   []*sched.CacheReplay
	lb      *core.LoadBalancer
	rankOf  map[string]int
	pending []int // requests routed to a rank and not yet admitted there
	statsUs int64
	epoch   int64
	now     int64
}

// PrefixReplay is the group's cache replay. A group whose ranks a router outside the engine picks
// (hybrid or external balancing) has no replay: the engine does not route.
func (g *DPGroup) PrefixReplay() (*DPCacheReplay, error) {
	if g.balancing != "" {
		return nil, fmt.Errorf("vllm: under %s data-parallel load balancing a router outside the engine picks the rank", g.balancing)
	}
	n := len(g.ranks)
	r := &DPCacheReplay{lb: core.NewLoadBalancers(n, g.settings.dp.clients), rankOf: map[string]int{}, pending: make([]int, n),
		statsUs: g.statsIntervalUs, epoch: -1}
	for _, rk := range g.ranks {
		c, err := sched.NewCacheReplay(rk.e.settings.sched)
		if err != nil {
			return nil, err
		}
		r.ranks = append(r.ranks, c)
	}
	return r, nil
}

// At sets the time, in microseconds, of the calls that follow.
func (r *DPCacheReplay) At(now int64) { r.now = now }

func (r *DPCacheReplay) publish() {
	epoch := r.now / r.statsUs
	if epoch == r.epoch {
		return
	}
	r.epoch = epoch
	counts := make([][3]float64, len(r.ranks))
	for i, c := range r.ranks {
		counts[i] = [3]float64{float64(r.pending[i]), float64(c.Running()), c.KVUsage()}
	}
	r.lb.Publish(counts)
}

// HashBlockTokens and Lookahead are every rank's (the ranks share one configuration).
func (r *DPCacheReplay) HashBlockTokens() int { return r.ranks[0].HashBlockTokens() }
func (r *DPCacheReplay) Lookahead() int       { return r.ranks[0].Lookahead() }

// CanAdmit says some rank has room in its running set.
func (r *DPCacheReplay) CanAdmit() bool {
	for _, c := range r.ranks {
		if c.CanAdmit() {
			return true
		}
	}
	return false
}

// Admit routes the request (once: a request asked again keeps its rank) and admits it at its rank,
// or reports sched.ErrNoRoom when that rank has no room now.
func (r *DPCacheReplay) Admit(id string, keys []int64, promptTokens int) (int, error) {
	rank, routed := r.rankOf[id]
	if !routed {
		r.publish()
		rank = r.lb.Choose(id)
		r.rankOf[id] = rank
		r.pending[rank]++
	}
	c := r.ranks[rank]
	if !c.CanAdmit() {
		return 0, fmt.Errorf("vllm: rank %d: %w", rank, sched.ErrNoRoom)
	}
	hit, err := c.Admit(id, keys, promptTokens)
	if err == nil {
		r.pending[rank]--
	}
	return hit, err
}

// Decode advances a running request at its rank.
func (r *DPCacheReplay) Decode(id string, committed int) error {
	rank, ok := r.rankOf[id]
	if !ok {
		return fmt.Errorf("vllm: request %s is not routed", id)
	}
	return r.ranks[rank].Decode(id, committed)
}

// Finish ends a running request at its rank and tells the balancer.
func (r *DPCacheReplay) Finish(id string, seqTokens int) error {
	rank, ok := r.rankOf[id]
	if !ok {
		return fmt.Errorf("vllm: request %s is not routed", id)
	}
	if err := r.ranks[rank].Finish(id, seqTokens); err != nil {
		return err
	}
	r.lb.Finished(id)
	delete(r.rankOf, id)
	return nil
}
