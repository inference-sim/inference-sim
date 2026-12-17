// Original to blis-vllm. PairNode has no upstream counterpart: it is how an evaluator asks a node of a
// disaggregated pair for its own schedule and for the transfers its connector starts, without running the pair.

package vllm

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// unpaired is the settings of a node with its P/D connector dropped and nothing else changed: the KV
// pool, the budgets, the batch caps, the placement and the parallel layout stay. newEngine derives
// whether the block hashes cover the drafter's lookahead from the connector (kv_transfer_config,
// vllm/config/vllm.py:757-766@3b3ffc97), so a twin hashes as a colocated engine of the same settings does. A pool with a KV offload tier is refused: its schedule
// depends on the tier's transfers, which the twin cannot drop without changing the pool.
func unpaired(st settings) (settings, error) {
	if st.offload != nil {
		return settings{}, fmt.Errorf("vllm: a node with a KV offload tier has a schedule that depends on its transfers, " +
			"which an unpaired twin cannot drop: its offload tier (kv_offload) and the connector beside it stay")
	}
	st.connector = nil
	return st, nil
}

func (e *Engine) pairTwinPricer(priced bool) Pricer {
	if priced {
		return e.pricer
	}
	return FixedPricer(stubStepUs)
}

// UnpairedTwin implements engine.PairNode: a fresh engine of the node's settings with no P/D connector,
// priced by the node's pricer or at the stub step time. It is built by newEngine like the node, so it
// implements what a colocated engine of those settings does.
func (e *Engine) UnpairedTwin(priced bool) (engine.Engine, error) {
	if e.dp != 1 {
		return nil, fmt.Errorf("vllm: a data-parallel rank is scheduled with its group, not alone")
	}
	st, err := unpaired(e.settings)
	if err != nil {
		return nil, err
	}
	return newEngine(st, e.pairTwinPricer(priced))
}

// HandoffMoves implements engine.PairNode. NIXL pulls: the decode (kv_consumer) node starts one load of
// the prompt's KV from its peer, and the prefill (kv_producer) node starts none. The load is what the
// node's own connector reports for a request of promptTokens tokens, taken from a scratch engine of the
// node's settings, connector kept, that is given the request and scheduled once, so the tokens and the
// blocks are the connector's and not a restatement of its formulas. The scratch engine holds nothing, so
// the answer is for a request none of whose prompt this node holds already. A kv_both node is either side
// by request, so it cannot say which it is and is refused.
func (e *Engine) HandoffMoves(promptTokens int, self, peer plan.Endpoint) ([]engine.Transfer, error) {
	return handoffMoves(e.settings, promptTokens, self, peer)
}

func handoffMoves(st settings, promptTokens int, self, peer plan.Endpoint) ([]engine.Transfer, error) {
	if st.connector == nil {
		return nil, nil
	}
	switch st.connector.Role {
	case roleProducer:
		return nil, nil
	case roleBoth:
		return nil, fmt.Errorf("vllm: a kv_both node is a prefill or a decode by request, so it cannot say which transfers it starts for a pair")
	}
	if promptTokens < 1 {
		return nil, fmt.Errorf("vllm: a handoff of %d prompt tokens", promptTokens)
	}
	s, err := newEngine(st, FixedPricer(stubStepUs))
	if err != nil {
		return nil, err
	}
	if err := s.PlaceAt(self); err != nil {
		return nil, err
	}
	r := engine.Request{ID: "handoff", Prompt: make([]int32, promptTokens), Output: []int32{1}, RemotePrefill: true, Peer: &peer}
	for i := range r.Prompt {
		r.Prompt[i] = int32(i + 1)
	}
	if err := s.Add(r, 0); err != nil {
		return nil, fmt.Errorf("vllm: the scratch engine refused the handoff request: %w", err)
	}
	b, err := s.Schedule(0)
	if err != nil {
		return nil, err
	}
	for _, t := range b.TransfersStarted {
		if err := t.Validate(); err != nil {
			return nil, err
		}
	}
	if len(b.TransfersStarted) == 0 {
		return nil, fmt.Errorf("vllm: a request of %d prompt tokens starts no pull on this node's pool: it is not admitted", promptTokens)
	}
	return b.TransfersStarted, nil
}

var _ engine.PairNode = (*Engine)(nil)

// UnpairedTwin implements engine.PairNode for a data-parallel group: a fresh group of the same ranks,
// balancer and waves with no P/D connector. A group the router balances is refused, as its own twins are.
func (g *DPGroup) UnpairedTwin(priced bool) (engine.Engine, error) {
	if g.balancing != "" {
		return nil, fmt.Errorf("vllm: a group under %s data-parallel load balancing is balanced by the router outside the engine, not by the group alone", g.balancing)
	}
	st, err := unpaired(g.settings)
	if err != nil {
		return nil, err
	}
	p := g.pricer
	if !priced {
		p = FixedPricer(stubStepUs)
	}
	return newDPGroup(st, p)
}

// HandoffMoves implements engine.PairNode for a group: every rank has its own connector over one
// configuration, so a rank's transfers are the single engine's, at the rank's endpoint, which self states.
func (g *DPGroup) HandoffMoves(promptTokens int, self, peer plan.Endpoint) ([]engine.Transfer, error) {
	st := g.settings
	if st.placement != nil {
		pl := st.placement.ReplicaAt(0, rankWidth(*st.placement))
		st.placement = &pl
	}
	return handoffMoves(st, promptTokens, self, peer)
}

var _ engine.PairNode = (*DPGroup)(nil)
