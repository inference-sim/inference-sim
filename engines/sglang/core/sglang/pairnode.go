// Original to blis-sglang. PairNode has no upstream counterpart: it is how an evaluator asks a node of a
// disaggregated pair for its own schedule and for the transfers it sends, without running the pair.

package sglang

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"

	"github.com/inference-sim/inference-sim/engines/sglang/core/disagg"
)

// UnpairedTwin implements engine.PairNode: a fresh engine of the node's scheduler configuration with
// no disaggregation mode, no P/D settings and no peer, and no KV events, priced by the node's pricer or
// at the stub step time. Nothing else of the configuration changes: the KV pool, the request pool, the
// budgets, the caps and the radix cache are the node's. It is built by New like the node, with the host
// facts the node was given, so it implements what a colocated engine of those settings does.
func (e *Engine) UnpairedTwin(priced bool) (engine.Engine, error) {
	p := Pricer(FixedPricer(stubStepUs))
	if priced {
		p = e.pricer
	}
	cfg := e.cfg
	if cfg.HiCache || (cfg.PD != nil && cfg.PD.DecodeOffload) {
		return nil, fmt.Errorf("sglang: a node with a KV offload tier has a schedule that depends on its transfers, which an unpaired twin cannot drop")
	}
	cfg.DisaggregationMode, cfg.PD = "null", nil
	cfg.EnableKVEvents = false
	twin, err := New(cfg, p, e.list)
	if err != nil {
		return nil, err
	}
	twin.host, twin.facts, twin.drafting = e.host, e.facts, e.drafting
	return twin, nil
}

// handoffIDBase starts the transfer IDs HandoffMoves states, above any a run's counter reaches, so a
// handoff move is told from a live write and PeerWriteBytes answers for it.
const handoffIDBase engine.TransferID = 1 << 62

// handoffAddrs are the addresses of the two scratch nodes of HandoffMoves.
const (
	handoffSelf = "handoff-prefill:1"
	handoffPeer = "handoff-decode:1"
)

// HandoffMoves implements engine.PairNode. SGLang pushes: the prefill node writes the KV of each
// send_kv_chunk to the decode node, and the decode node starts none. The writes are those a scratch
// prefill node of this node's configuration, kept as it is, starts for a request of promptTokens tokens: it
// is given the decode node's METADATA (every page of the prompt, no prefix held) and scheduled until the
// request ends, each write landing at once, so the chunking is the scheduler's own. The scratch node holds
// no prefix, so the answer is for a prompt none of which the node's radix cache holds, and for a decode
// node that holds none.
func (e *Engine) HandoffMoves(promptTokens int, self, peer plan.Endpoint) ([]engine.Transfer, error) {
	if e.pd == nil || e.pd.mode != "prefill" {
		return nil, nil
	}
	if promptTokens < 1 {
		return nil, fmt.Errorf("sglang: a handoff of %d prompt tokens", promptTokens)
	}
	cfg := e.cfg
	cfg.EnableKVEvents = false
	s, err := New(cfg, FixedPricer(stubStepUs), e.list)
	if err != nil {
		return nil, err
	}
	s.host, s.facts, s.drafting = e.host, e.facts, e.drafting
	if err := s.SetPeerAddr(handoffSelf); err != nil {
		return nil, err
	}
	if err := s.SetPoolPlacement(e.pd.nodes, e.pd.fabric); err != nil {
		return nil, err
	}
	s.SetKVBytesPerToken(e.pd.kvToken)
	if err := s.PlaceAt(self); err != nil {
		return nil, err
	}
	if err := s.PlacePeer(handoffPeer, peer); err != nil {
		return nil, err
	}
	const room = 1
	pages := (promptTokens + cfg.PageSize - 1) / cfg.PageSize
	if err := s.Deliver(engine.PeerMessage{From: handoffPeer, To: handoffSelf, Seq: 1, Bytes: 1,
		Payload: disagg.MetadataPayload(room, pages, 0, 0)}, 0); err != nil {
		return nil, err
	}
	r := engine.Request{ID: "handoff", Prompt: make([]int32, promptTokens), Output: []int32{1}, MaxOutputTokens: 1,
		RemoteDecode: true, Tags: map[string]string{TagBootstrapRoom: fmt.Sprint(room), "ignore_eos": "true"}}
	for i := range r.Prompt {
		r.Prompt[i] = int32(1 + i%max(cfg.VocabSize-1, 1))
	}
	if err := s.Add(r, 0); err != nil {
		return nil, fmt.Errorf("sglang: the scratch node refused the handoff request: %w", err)
	}
	var out []engine.Transfer
	now := engine.Time(0)
	for steps := 0; steps < 4*promptTokens+1000; steps++ {
		b, err := s.Schedule(now)
		if err != nil {
			return nil, err
		}
		for _, t := range b.TransfersStarted {
			if err := s.TransferDone(t.ID, true, now); err != nil {
				return nil, err
			}
			t.ID = handoffIDBase + engine.TransferID(len(out)+1)
			if err := t.Validate(); err != nil {
				return nil, err
			}
			out = append(out, t)
		}
		for _, f := range b.Finished {
			if f.Reason == engine.FinishError {
				return nil, fmt.Errorf("sglang: the scratch node could not serve a prefill of %d prompt tokens", promptTokens)
			}
			return out, nil
		}
		if b.Empty() {
			now++
			continue
		}
		now += s.StepTime(b)
		res, err := s.Complete(b.ID, engine.Outcome{}, now)
		if err != nil {
			return nil, err
		}
		for _, f := range res.Finished {
			if f.Reason == engine.FinishError {
				return nil, fmt.Errorf("sglang: the scratch node could not serve a prefill of %d prompt tokens", promptTokens)
			}
			return out, nil
		}
	}
	return nil, fmt.Errorf("sglang: the scratch node did not finish a prefill of %d prompt tokens", promptTokens)
}

var _ engine.PairNode = (*Engine)(nil)
