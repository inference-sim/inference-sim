// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/managers/data_parallel_controller.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).
// Derived from python/sglang/srt/disaggregation/decode.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package sglang

import (
	"fmt"
	"strconv"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"

	"github.com/inference-sim/inference-sim/engines/sglang/core/disagg"
)

// A P/D node with DP attention is an attention-DP group whose every rank is a P/D node of its own:
// its own scheduler, KV pool, metadata buffers and transfer backend (each DP rank's scheduler builds
// its own kv manager, disaggregation/prefill.py and decode.py@c4af57ff), behind one bootstrap address.
// The controller sends a prefill leg to rank bootstrap_room mod dp (follow_bootstrap_room, the prefill
// node's resolved load_balance_method, serving_hook.py:228-248 and data_parallel_controller.py:890-899),
// and the decode node's receiver reaches that same rank (_resolve_prefill_dp_rank, decode.py:1191-1210:
// bootstrap_room mod the prefill's dp_size under follow_bootstrap_room). A decode leg goes to the rank
// the decode node's own method picks (round_robin by default). The group routes each message it
// receives to the rank that holds the message's room, renumbers the messages its ranks send in one
// sequence of its address, and numbers its ranks' KV writes in one sequence of transfers.

// dpPD is the P/D state of a group.
type dpPD struct {
	mode string
	addr string
	seq  uint64
	// roomRank is the rank of each live room on a decode node; a prefill node's rank follows from the
	// room. roomOf is the room of each live request.
	roomRank map[int64]int
	roomOf   map[string]int64
	// transfer maps the group's transfer IDs to each rank's own.
	next     engine.TransferID
	transfer map[engine.TransferID]rankTransfer
}

type rankTransfer struct {
	rank int
	id   engine.TransferID
}

func newDPPD(mode string) *dpPD {
	return &dpPD{mode: mode, roomRank: map[int64]int{}, roomOf: map[string]int64{}, transfer: map[engine.TransferID]rankTransfer{}}
}

// roomOfRequest is the bootstrap room a leg carries (Tags[TagBootstrapRoom]).
func roomOfRequest(r engine.Request) (int64, error) {
	room, err := strconv.ParseInt(r.Tags[TagBootstrapRoom], 10, 64)
	if err != nil || room <= 0 {
		return 0, fmt.Errorf("sglang: request %s: a P/D leg carries Tags[%q], a positive integer; got %q", r.ID, TagBootstrapRoom, r.Tags[TagBootstrapRoom])
	}
	return room, nil
}

// rankOfRoom is the rank that holds a room's messages: room mod dp on a prefill node, the rank the
// decode leg was sent to on a decode node.
func (g *DPGroup) rankOfRoom(room int64) (int, bool) {
	if g.pd.mode == "prefill" {
		return int(room % int64(len(g.ranks))), true
	}
	k, ok := g.pd.roomRank[room]
	return k, ok
}

// renumber gives the transfers a rank started the group's IDs.
func (g *DPGroup) renumber(rank int, ts []engine.Transfer) []engine.Transfer {
	for i := range ts {
		g.pd.next++
		g.pd.transfer[g.pd.next] = rankTransfer{rank: rank, id: ts[i].ID}
		ts[i].ID = g.pd.next
	}
	return ts
}

// PeerAddr implements engine.Peered.
func (g *DPGroup) PeerAddr() string {
	if g.pd == nil {
		return ""
	}
	return g.pd.addr
}

// SetPeerAddr gives every rank the group's address.
func (g *DPGroup) SetPeerAddr(addr string) error {
	if g.pd == nil {
		return fmt.Errorf("sglang: a colocated DP group takes no peer address")
	}
	for _, r := range g.ranks {
		if err := r.SetPeerAddr(addr); err != nil {
			return err
		}
	}
	g.pd.addr = addr
	return nil
}

// Outbox implements engine.Peered: every rank's messages, in rank order, in one sequence.
func (g *DPGroup) Outbox() []engine.PeerMessage {
	if g.pd == nil {
		return nil
	}
	var out []engine.PeerMessage
	for _, r := range g.ranks {
		for _, m := range r.Outbox() {
			g.pd.seq++
			m.Seq = g.pd.seq
			out = append(out, m)
		}
	}
	return out
}

// Deliver implements engine.Peered: the message goes to the rank that holds its room. A message for a
// room no rank holds (its request is gone) goes to rank 0, whose backend drops it as SGLang's does.
func (g *DPGroup) Deliver(m engine.PeerMessage, now engine.Time) error {
	if g.pd == nil {
		return fmt.Errorf("sglang: peer message %d from %q: a colocated engine takes no peer message", m.Seq, m.From)
	}
	room, err := disagg.RoomOfPayload(m.Payload)
	if err != nil {
		return err
	}
	k, ok := g.rankOfRoom(room)
	if !ok {
		k = 0
	}
	return g.ranks[k].Deliver(m, now)
}

// PlacePeer implements engine.PeerPlaced for every rank.
func (g *DPGroup) PlacePeer(addr string, at plan.Endpoint) error {
	for _, r := range g.ranks {
		if err := r.PlacePeer(addr, at); err != nil {
			return err
		}
	}
	return nil
}

// PlaceAt implements engine.Placeable: the ranks of one instance run where it runs.
func (g *DPGroup) PlaceAt(at plan.Endpoint) error {
	for _, r := range g.ranks {
		if err := r.PlaceAt(at); err != nil {
			return err
		}
	}
	return nil
}

// SetPoolPlacement states the pool's nodes and fabric to every rank.
func (g *DPGroup) SetPoolPlacement(nodes int, fabric string) error {
	for _, r := range g.ranks {
		if err := r.SetPoolPlacement(nodes, fabric); err != nil {
			return err
		}
	}
	return nil
}

// SetKVBytesPerToken states the KV bytes of one token on a rank to every rank.
func (g *DPGroup) SetKVBytesPerToken(n int64) {
	for _, r := range g.ranks {
		r.SetKVBytesPerToken(n)
	}
}

// PeerWriteBytes is the bytes of a write of one of the ranks, by the group's transfer ID.
func (g *DPGroup) PeerWriteBytes(t engine.Transfer) (int64, bool) {
	if g.pd == nil {
		return 0, false
	}
	if t.ID >= handoffIDBase {
		return g.ranks[0].PeerWriteBytes(t)
	}
	rt, ok := g.pd.transfer[t.ID]
	if !ok {
		return 0, false
	}
	t.ID = rt.id
	return g.ranks[rt.rank].PeerWriteBytes(t)
}

// UnpairedTwin implements engine.PairNode: a colocated group of the same ranks and balancer (round_robin,
// a colocated server's resolved method, where the node followed the bootstrap room).
func (g *DPGroup) UnpairedTwin(priced bool) (engine.Engine, error) {
	p := Pricer(FixedPricer(stubStepUs))
	if priced {
		p = g.pricer
	}
	r0 := g.ranks[0]
	cfg := r0.cfg
	if cfg.HiCache || (cfg.PD != nil && cfg.PD.DecodeOffload) {
		return nil, fmt.Errorf("sglang: a node with a KV offload tier has a schedule that depends on its transfers, which an unpaired twin cannot drop")
	}
	cfg.DisaggregationMode, cfg.PD = "null", nil
	cfg.EnableKVEvents = false
	method := g.method
	if method == BalanceFollowBootstrapRoom {
		method = BalanceRoundRobin
	}
	t, err := NewDP(cfg, len(g.ranks), method, p, r0.list)
	if err != nil {
		return nil, err
	}
	for _, r := range t.ranks {
		r.host, r.facts, r.drafting = r0.host, r0.facts, r0.drafting
	}
	return t, nil
}

// HandoffMoves implements engine.PairNode: the writes of one request are its rank's, which are every
// rank's (the ranks are replicas).
func (g *DPGroup) HandoffMoves(promptTokens int, self, peer plan.Endpoint) ([]engine.Transfer, error) {
	return g.ranks[0].HandoffMoves(promptTokens, self, peer)
}

var (
	_ engine.Peered     = (*DPGroup)(nil)
	_ engine.PeerPlaced = (*DPGroup)(nil)
	_ engine.Placeable  = (*DPGroup)(nil)
	_ engine.PairNode   = (*DPGroup)(nil)
)
