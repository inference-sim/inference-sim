package workload

import (
	"testing"

	"github.com/inference-sim/inference-sim/sim"
)

// A lengths-only driver sends the requests a rendering one sends, each with the rendered prompt's
// length, and its prompt shapes answer the prefix two prompts share exactly as their tokens do:
// for every pair of requests of the corpus slice's replay (a stream's turns, a tree's streams,
// other trees).
func TestAgentXPromptShapesAnswerWhatTheRenderedTokensAnswer(t *testing.T) {
	c, err := LoadAgentXCorpus(agxSlicePath, "", 0, true)
	if err != nil {
		t.Fatal(err)
	}
	cfg := agxCfg(3, 0.5, 900)
	rendered := runAgentX(t, c, cfg, fixedService(2*sec))
	cfg.LengthsOnly = true
	byReq := map[*sim.Request]AgentXPromptShape{}
	h := runAgentXShapes(t, c, cfg, fixedService(2*sec), byReq)
	shapes := make([]AgentXPromptShape, len(h.issued))
	for i, is := range h.issued {
		shapes[i] = byReq[is.req]
	}
	if len(h.issued) != len(rendered.issued) || len(h.issued) < 50 {
		t.Fatalf("lengths-only sent %d requests, rendering %d (want the same, and enough to test)", len(h.issued), len(rendered.issued))
	}
	common := func(a, b []sim.TokenID) int {
		n := 0
		for n < len(a) && n < len(b) && a[n] == b[n] {
			n++
		}
		return n
	}
	bad := 0
	for i := range h.issued {
		if got, want := shapes[i].Len(), len(rendered.issued[i].req.InputTokens); got != want || h.issued[i].in != want {
			t.Errorf("request %d: shape length %d, placeholder %d, rendered %d", i, got, h.issued[i].in, want)
		}
		for j := max(0, i-40); j < i; j++ {
			want := common(rendered.issued[i].req.InputTokens, rendered.issued[j].req.InputTokens)
			if got := shapes[i].CommonPrefix(shapes[j]); got != want {
				if bad++; bad <= 5 {
					t.Errorf("requests %d and %d (%s / %s): shapes share %d tokens, the tokens %d", i, j,
						h.issued[i].tag.Stream, h.issued[j].tag.Stream, got, want)
				}
			}
		}
	}
	if bad > 0 {
		t.Errorf("%d pairs disagree", bad)
	}
}

// runAgentXShapes is runAgentX that keeps each sent request's prompt shape.
func runAgentXShapes(t *testing.T, c *AgentXCorpus, cfg AgentXReplayConfig, service func(*sim.Request) int64, shapes map[*sim.Request]AgentXPromptShape) *agxHarness {
	t.Helper()
	var h *agxHarness
	wrap := func(r *sim.Request) int64 {
		s, ok := h.x.Shape(r)
		if !ok {
			t.Fatalf("a sent request %s has no shape", r.ID)
		}
		shapes[r] = s
		return service(r)
	}
	h, stop := driveAgentXHook(t, c, cfg, wrap, nil, func(hh *agxHarness) { h = hh })
	h.x.Finish(stop)
	return h
}
