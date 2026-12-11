package workload

import (
	"fmt"
	"testing"

	"github.com/inference-sim/inference-sim/sim"
)

// streamingSessionSpec is a one-client spec whose sessions are either a closed-loop multi-turn
// reasoning client or a concurrency client, with ClientSpec.Streaming as given.
func streamingSessionSpec(streaming, concurrency bool) *WorkloadSpec {
	c := ClientSpec{
		ID: "c1", TenantID: "t1", SLOClass: "standard", RateFraction: 1.0, Streaming: streaming,
		Arrival:    ArrivalSpec{Process: "poisson"},
		InputDist:  DistSpec{Type: "constant", Params: map[string]float64{"value": 20}},
		OutputDist: DistSpec{Type: "constant", Params: map[string]float64{"value": 10}},
	}
	if concurrency {
		c.Concurrency, c.ThinkTimeUs, c.RateFraction = 3, 1000, 0
		c.Arrival = ArrivalSpec{Process: "constant"}
	} else {
		c.Reasoning = &ReasoningSpec{
			ReasonRatioDist: DistSpec{Type: "constant", Params: map[string]float64{"value": 0}},
			MultiTurn:       &MultiTurnSpec{MaxRounds: 3, ThinkTimeUs: 1000, ContextGrowth: "accumulate"},
		}
	}
	return &WorkloadSpec{Version: "2", Seed: 42, Category: "language", AggregateRate: 5.0, Clients: []ClientSpec{c}}
}

// A session's every round streams exactly when its client does: round 0 as generated, and each
// follow-up round the session manager builds on a completion. A follow-up that dropped the flag
// would reach the router as a non-streamed response, whose first chunk it never sees, so the
// in-flight load producer would hold the request's tokens until it ends.
func TestSessionRoundsCarryTheClientsStreaming(t *testing.T) {
	for name, concurrency := range map[string]bool{"multi-turn": false, "concurrency": true} {
		for _, streaming := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s/streaming=%v", name, streaming), func(t *testing.T) {
				wl, err := generateWorkload(streamingSessionSpec(streaming, concurrency), 10_000_000, 12)
				if err != nil {
					t.Fatal(err)
				}
				if len(wl.Sessions) == 0 {
					t.Fatal("expected session blueprints")
				}
				sm := NewSessionManager(wl.Sessions)
				followUps := 0
				for _, req := range wl.Requests {
					if req.Streaming != streaming {
						t.Fatalf("round %d request %s: Streaming %v, want the client's %v", req.RoundIndex, req.ID, req.Streaming, streaming)
					}
					if req.SessionID == "" || req.RoundIndex != 0 {
						continue
					}
					req.State = sim.StateCompleted
					req.ProgressIndex = int64(len(req.InputTokens) + len(req.OutputTokens) - 1)
					for _, f := range sm.OnComplete(req, req.ArrivalTime+5000) {
						followUps++
						if f.Streaming != streaming {
							t.Fatalf("follow-up round %d of %s: Streaming %v, want the client's %v", f.RoundIndex, f.SessionID, f.Streaming, streaming)
						}
					}
				}
				if followUps == 0 {
					t.Fatal("no follow-up round was built")
				}
			})
		}
	}
}

// A multi-turn client whose lifecycle windows carry per-window overrides builds each window's
// sessions in generateRequestsForWindow, as one session or several; every round it pre-bakes
// streams as the client does and carries the client's slo_target_us, as buildSession's rounds do.
func TestWindowedSessionRoundsCarryTheClientsStreaming(t *testing.T) {
	const target = int64(250_000)
	for _, single := range []bool{false, true} {
		for _, streaming := range []bool{true, false} {
			t.Run(fmt.Sprintf("single_session=%v/streaming=%v", single, streaming), func(t *testing.T) {
				rate, slo := 20.0, target
				c := streamingSessionSpec(streaming, false).Clients[0]
				c.SLOTargetUs = &slo
				c.Reasoning.MultiTurn.SingleSession = single
				c.Lifecycle = &LifecycleSpec{Windows: []ActiveWindow{{StartUs: 0, EndUs: 1_000_000, TraceRate: &rate}}}
				requests, err := generateRequestsForWindow(c, c.Lifecycle.Windows[0], []ClientSpec{c}, 0.0, testWindowStreams(1), "sess_", nil)
				if err != nil {
					t.Fatal(err)
				}
				later := 0
				for _, req := range requests {
					if req.Streaming != streaming {
						t.Fatalf("round %d request of session %s: Streaming %v, want the client's %v", req.RoundIndex, req.SessionID, req.Streaming, streaming)
					}
					if req.SLOTargetUs != target {
						t.Fatalf("round %d request of session %s: SLOTargetUs %d, want the client's %d", req.RoundIndex, req.SessionID, req.SLOTargetUs, target)
					}
					if req.RoundIndex > 0 {
						later++
					}
				}
				if later == 0 {
					t.Fatal("expected rounds after round 0")
				}
			})
		}
	}
}

// A replayed session's follow-up rounds stream as its recorded round 0 does.
func TestReplayedSessionFollowUpsCarryRoundZerosStreaming(t *testing.T) {
	for _, streaming := range []bool{true, false} {
		t.Run(fmt.Sprintf("streaming=%v", streaming), func(t *testing.T) {
			trace := &TraceV2{Records: []TraceRecord{
				{RequestID: 1, SessionID: "A", RoundIndex: 0, InputTokens: 100, OutputTokens: 50, ArrivalTimeUs: 0, Streaming: streaming},
				{RequestID: 2, SessionID: "A", RoundIndex: 1, InputTokens: 200, OutputTokens: 80, ArrivalTimeUs: 5000, Streaming: streaming},
			}}
			requests, blueprints, err := LoadTraceV2SessionBlueprints(trace, 42, nil, 0)
			if err != nil {
				t.Fatal(err)
			}
			if len(requests) != 1 || requests[0].Streaming != streaming {
				t.Fatalf("round 0: %d requests, want one with Streaming %v", len(requests), streaming)
			}
			sm := NewSessionManager(blueprints)
			r0 := requests[0]
			r0.State = sim.StateCompleted
			r0.ProgressIndex = int64(len(r0.InputTokens) + len(r0.OutputTokens) - 1)
			follow := sm.OnComplete(r0, 1000)
			if len(follow) != 1 || follow[0].Streaming != streaming {
				t.Fatalf("follow-ups %v: want one round 1 with Streaming %v", follow, streaming)
			}
		})
	}
}
