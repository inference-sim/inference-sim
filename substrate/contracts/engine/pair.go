package engine

import "github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"

// PairNode is implemented by an engine that is one node of a disaggregated prefill/decode pair,
// for an evaluator that answers the pair as its two engines and the handoff between them without
// running the pair (design §8.12). It is optional, in the way StubTwin and Planned are.
//
// UnpairedTwin is a fresh engine of the node's own scheduler settings with no peer and no
// connector: its schedule is the node's own for the requests it serves, a prefill node's prompts
// or a decode node's requests whose prompt KV it already holds. priced says whether the twin
// prices its steps with the node's own pricer (true) or at one fixed step time (false). The twin
// carries no state of the node, produces no KV events and starts no transfer, and it implements
// every optional interface the node's scheduler does (StubTwin, PricedTwin, ShapePriced,
// PrefixCaching, ...), so an evaluator asks it what it would ask a colocated engine.
//
// HandoffMoves are the transfers this node starts to move the prompt KV of one request of
// promptTokens tokens between itself, at self, and its peer, at peer: the pulls of a node that
// loads its peer's KV, or the writes of a node that pushes its KV to its peer, each with the Move
// the node's connector would state. A node that starts none of a pair's transfers (its peer does)
// returns none and no error. The transfers are what the node's own connector code decides; a
// simulator prices them as it prices the ones a run's batches report.
type PairNode interface {
	UnpairedTwin(priced bool) (Engine, error)
	HandoffMoves(promptTokens int, self, peer plan.Endpoint) ([]Transfer, error)
}
