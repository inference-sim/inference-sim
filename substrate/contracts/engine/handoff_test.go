package engine

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// A handoff states where its KV sits when the pool's ranks span nodes; the endpoint cannot be
// negative, and no endpoint means the pool's first node, as before.
func TestAHandoffMayStateWhereItsKVSits(t *testing.T) {
	if err := (Handoff{ID: "r"}).Validate(); err != nil {
		t.Errorf("a handoff with no endpoint: %v", err)
	}
	at := &plan.Endpoint{Node: 3, Rack: 1}
	if err := (Handoff{ID: "r", At: at}).Validate(); err != nil {
		t.Errorf("a handoff held on node 3: %v", err)
	}
	if err := (Handoff{ID: "r", At: &plan.Endpoint{Node: -1}}).Validate(); err == nil {
		t.Error("a handoff held on node -1 was accepted")
	}
}

// A handoff may state the prompt tokens it computed, which the peer's decode request carries as
// RemoteTokens: a count is never negative, and only a remote prefill carries one.
func TestTheTokensAHandoffComputedReachThePeerOnlyAsARemotePrefill(t *testing.T) {
	if err := (Handoff{ID: "r", Tokens: 99}).Validate(); err != nil {
		t.Errorf("a handoff of 99 tokens: %v", err)
	}
	if err := (Handoff{ID: "r", Tokens: -1}).Validate(); err == nil {
		t.Error("a handoff of -1 tokens was accepted")
	}
	peer := &plan.Endpoint{}
	for _, c := range []struct {
		name string
		r    Request
		ok   bool
	}{
		{"a remote prefill with the peer's count", Request{ID: "d", RemotePrefill: true, Peer: peer, RemoteTokens: 99}, true},
		{"a remote prefill stating none", Request{ID: "d", RemotePrefill: true, Peer: peer}, true},
		{"a negative count", Request{ID: "d", RemotePrefill: true, Peer: peer, RemoteTokens: -1}, false},
		{"a count on a request that pulls nothing", Request{ID: "d", RemoteTokens: 99}, false},
	} {
		if err := c.r.Validate(); (err == nil) != c.ok {
			t.Errorf("%s: Validate() = %v, want ok %v", c.name, err, c.ok)
		}
	}
}
