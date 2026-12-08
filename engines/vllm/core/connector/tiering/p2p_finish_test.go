// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Original to blis-vllm. The cases are vLLM's own,
// tests/v1/kv_offload/tiering/p2p/test_manager.py@3b3ffc97.

package tiering_test

import (
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/connector/tiering"
)

// sentConn records what an outbound connection sends.
type sentConn struct {
	tiering.P2PConn
	sent *[]tiering.P2PMsg
}

func (c sentConn) Send(m tiering.P2PMsg) error {
	*c.sent = append(*c.sent, m)
	return c.P2PConn.Send(m)
}

// sentControl records what its outbound connections send.
type sentControl struct {
	tiering.P2PControl
	sent []tiering.P2PMsg
}

func (c *sentControl) Connect(peer string) (tiering.P2PConn, error) {
	conn, err := c.P2PControl.Connect(peer)
	if err != nil {
		return conn, err
	}
	return sentConn{P2PConn: conn, sent: &c.sent}, nil
}

// terminalFetches counts the sent fetches for id that carry no block indexes.
func (c *sentControl) terminalFetches(id string) int {
	n := 0
	for _, m := range c.sent {
		if m.Type == "fetch" && m.KVRequestID == id && len(m.BlockIndexes) == 0 {
			n++
		}
	}
	return n
}

// handshake opens the consumer's request and completes the handshake.
func (d *drainPeers) handshake(ctx *tiering.ReqContext) {
	d.consumer.OnNewRequest(ctx)
	d.net.RunAll()
	for range 3 {
		d.finished(d.consumer)
		d.finished(d.producer)
	}
}

// poll is the case's poll(): four rounds of both tiers, the producer's results.
func (d *drainPeers) poll() []tiering.JobResult {
	var out []tiering.JobResult
	for range 4 {
		out = append(out, d.finished(d.producer)...)
		d.finished(d.consumer)
	}
	return out
}

// TestP2PTerminalFetchRejectsLateStores is test_pd_terminal_rejects_late_stores
// (test_manager.py:4209-4263@3b3ffc97): a P/D consumer that finishes without fetching sends a
// terminal fetch, which fails the producer's parked stores for the id and every later one,
// while another id still parks.
func TestP2PTerminalFetchRejectsLateStores(t *testing.T) {
	for _, park := range []bool{false, true} {
		t.Run(map[bool]string{false: "finish-first", true: "park-first"}[park], func(t *testing.T) {
			d := newDrainPeers()
			ctx := tiering.NewReqContext("test")
			ctx.Params = prefillerParams("local-hit")
			d.handshake(ctx)
			if park {
				d.producer.SubmitStore(jobMeta(0, "k", 0, decoderParams("local-hit")))
			}
			d.consumer.OnRequestFinished(ctx)
			d.net.RunAll()
			if park {
				wantResults(t, "parked store", d.poll(), tiering.JobResult{ID: 0})
			} else {
				wantResults(t, "no store", d.poll())
			}
			if n := d.csent.terminalFetches("local-hit"); n != 1 {
				t.Fatalf("the consumer sent %d terminal fetches, want 1", n)
			}
			for _, id := range []int{1, 2} {
				*d.now += 1
				d.producer.SubmitStore(jobMeta(id, "k", 0, decoderParams("local-hit")))
				wantResults(t, "late store", d.poll(), tiering.JobResult{ID: id})
			}
			d.producer.SubmitStore(jobMeta(3, "k", 0, decoderParams("other")))
			wantResults(t, "other id", d.poll())
			*d.now += 61
			wantResults(t, "other id parked", d.poll(), tiering.JobResult{ID: 3})
		})
	}
}

// TestP2PSubmittedFetchSendsNoTerminal is test_decoder_with_submitted_fetch_does_not_send_another_terminal
// and test_decoder_side_calls_session_finish_request (test_manager.py:1014-1038@3b3ffc97): a P/D
// consumer's finish sends the terminal fetch only when it submitted no fetch of its own.
func TestP2PSubmittedFetchSendsNoTerminal(t *testing.T) {
	for _, submitted := range []bool{false, true} {
		t.Run(map[bool]string{false: "no-fetch", true: "fetched"}[submitted], func(t *testing.T) {
			d := newDrainPeers()
			ctx := tiering.NewReqContext("test")
			ctx.Params = prefillerParams("req-1")
			d.handshake(ctx)
			if submitted {
				d.consumer.SubmitLoad(jobMeta(1, "k", 0, ctx.Params))
			}
			d.consumer.OnRequestFinished(ctx)
			want := map[bool]int{false: 1, true: 0}[submitted]
			if n := d.csent.terminalFetches("req-1"); n != want {
				t.Fatalf("the consumer sent %d terminal fetches, want %d", n, want)
			}
		})
	}
}

// TestP2PLookupFollowsTheOpenRequest is test_on_request_finished_drops_fetching_state
// (test_manager.py:954-965@3b3ffc97) and lookup's P/D round-0 rule (p2p/manager.py:476-479@3b3ffc97):
// a P/D decoder HITs only while its request is open and has submitted no fetch.
func TestP2PLookupFollowsTheOpenRequest(t *testing.T) {
	d := newDrainPeers()
	ctx := tiering.NewReqContext("test")
	ctx.Params = prefillerParams("req-1")
	unopened := tiering.NewReqContext("unopened")
	unopened.Params = ctx.Params
	if got := d.consumer.Lookup("k", unopened); got != tiering.Miss {
		t.Fatalf("a request never opened looks up %v, want MISS", got)
	}
	d.handshake(ctx)
	if got := d.consumer.Lookup("k", ctx); got != tiering.Hit {
		t.Fatalf("the open request looks up %v, want HIT", got)
	}
	d.consumer.SubmitLoad(jobMeta(1, "k", 0, ctx.Params))
	if got := d.consumer.Lookup("k", ctx); got != tiering.Miss {
		t.Fatalf("after its fetch the request looks up %v, want MISS", got)
	}
	d.consumer.OnRequestFinished(ctx)
	other := tiering.NewReqContext("other")
	other.Params = prefillerParams("req-2")
	d.consumer.OnNewRequest(other)
	if got := d.consumer.Lookup("k", other); got != tiering.Hit {
		t.Fatalf("a second open request looks up %v, want HIT", got)
	}
	d.consumer.OnRequestFinished(other)
	if got := d.consumer.Lookup("k", other); got != tiering.Miss {
		t.Fatalf("a finished request that never fetched looks up %v, want MISS", got)
	}
	reopened := tiering.NewReqContext("test")
	reopened.Params = ctx.Params
	if got := d.consumer.Lookup("k", reopened); got != tiering.Miss {
		t.Fatalf("a finished request looks up %v, want MISS", got)
	}
}

// TestP2PDualRoleFinishFinishesBothRoles is test_dual_role_finish_cleans_both_sessions
// (test_manager.py:1064-1096@3b3ffc97), shared session, distinct ids, with real sessions: a
// producer request that also pulls from a source finishes its decoder role too, so the
// decoder's fetch for it fails at once.
func TestP2PDualRoleFinishFinishesBothRoles(t *testing.T) {
	d := newDrainPeers()
	// The producer B:2's request pulls "src" from A:1 and serves "dst" to A:1.
	pctx := tiering.NewReqContext("dual")
	pctx.Params = map[string]any{
		"remote_kv_source": map[string]any{"kv_request_id": "src", "remote_host": "A", "remote_port": 1},
		"remote_decoder":   map[string]any{"kv_request_id": "dst"},
	}
	d.producer.OnNewRequest(pctx)
	d.net.RunAll()
	for range 3 {
		d.finished(d.producer)
		d.finished(d.consumer)
	}
	cctx := tiering.NewReqContext("decoder")
	cctx.Params = map[string]any{"remote_prefiller": map[string]any{"kv_request_id": "dst", "remote_host": "B", "remote_port": 2}}
	d.consumer.OnNewRequest(cctx)
	d.consumer.SubmitLoad(jobMeta(1, "k", 0, cctx.Params))
	d.net.RunAll()
	d.finished(d.producer)
	d.producer.OnRequestFinished(pctx)
	d.net.RunAll()
	wantResults(t, "decoder's load", d.finished(d.consumer), tiering.JobResult{ID: 1})
}

// TestP2PHasPendingWork is has_pending_work (p2p/manager.py:743-752@3b3ffc97): parked stores
// and accumulated results are pending work; an idle tier is not.
func TestP2PHasPendingWork(t *testing.T) {
	d := newDrainPeers()
	if d.producer.HasPendingWork() {
		t.Fatalf("an idle tier reports pending work")
	}
	d.producer.SubmitStore(jobMeta(1, "k", 0, decoderParams("req-1")))
	if !d.producer.HasPendingWork() {
		t.Fatalf("a parked store is not pending work")
	}
	d.producer.SubmitStore(jobMeta(2, "k", 0, nil))
	d.producer.DrainJobs()
	if !d.producer.HasPendingWork() {
		t.Fatalf("results not yet taken are not pending work")
	}
	d.finished(d.producer)
	if d.producer.HasPendingWork() {
		t.Fatalf("a drained tier reports pending work")
	}
}
