package workload

import (
	"fmt"
	"testing"

	"github.com/inference-sim/inference-sim/sim"
)

// Two pages of the rendered prompts (and of a prompt followed by its generated output) have equal
// page keys exactly when their tokens are equal: over every page of every request of the corpus
// slice's replay, at a page of 64 tokens and at one of 16.
func TestAgentXPageKeysAreEqualExactlyWhenThePagesTokensAre(t *testing.T) {
	c, err := LoadAgentXCorpus(agxSlicePath, "", 0, true)
	if err != nil {
		t.Fatal(err)
	}
	cfg := agxCfg(3, 0.5, 900)
	rendered := runAgentX(t, c, cfg, fixedService(2*sec))
	cfg.LengthsOnly = true
	byReq := map[*sim.Request]AgentXPromptShape{}
	h := runAgentXShapes(t, c, cfg, fixedService(2*sec), byReq)
	if len(h.issued) != len(rendered.issued) || len(h.issued) < 50 {
		t.Fatalf("lengths-only sent %d requests, rendering %d", len(h.issued), len(rendered.issued))
	}
	for _, page := range []int{64, 16} {
		byTokens, byKey := map[string]int64{}, map[int64]string{}
		pages, shared := 0, 0
		for i, is := range h.issued {
			out := 37 * (i % 5)
			toks := append([]sim.TokenID(nil), rendered.issued[i].req.InputTokens...)
			for k := 0; k < out; k++ {
				toks = append(toks, sim.TokenID(k+1))
			}
			keys := byReq[is.req].PageKeys(page, out)
			if want := (len(toks) + page - 1) / page; len(keys) != want {
				t.Fatalf("request %d: %d page keys for %d tokens at page %d", i, len(keys), len(toks), page)
			}
			for p, k := range keys {
				txt := fmt.Sprint(toks[p*page : min(len(toks), (p+1)*page)])
				pages++
				if old, ok := byTokens[txt]; ok {
					shared++
					if old != k {
						t.Fatalf("page %d of request %d: equal tokens, keys %d and %d", p, i, old, k)
					}
				}
				if old, ok := byKey[k]; ok && old != txt {
					t.Fatalf("page %d of request %d: key %d names two different pages", p, i, k)
				}
				byTokens[txt], byKey[k] = k, txt
			}
		}
		if shared < pages/4 {
			t.Fatalf("page %d: only %d of %d pages repeat; the test does not exercise sharing", page, shared, pages)
		}
	}
}

// The renderer's tokens are the rendered prompt's, followed by the output's 1, 2, ...: for every
// request of the corpus slice's replay, each rendered from its tree's latest prompt before it.
func TestAgentXRendererTokensAreTheRenderedPrompts(t *testing.T) {
	c, err := LoadAgentXCorpus(agxSlicePath, "", 0, true)
	if err != nil {
		t.Fatal(err)
	}
	cfg := agxCfg(3, 0.5, 900)
	rendered := runAgentX(t, c, cfg, fixedService(2*sec))
	cfg.LengthsOnly = true
	byReq := map[*sim.Request]AgentXPromptShape{}
	h := runAgentXShapes(t, c, cfg, fixedService(2*sec), byReq)
	x := NewAgentXRenderer()
	last := map[string]*AgentXPrompt{}
	for i, is := range h.issued {
		want := rendered.issued[i].req.InputTokens
		// Each prompt after the first of its tree is rendered from the tree's latest one.
		tree := fmt.Sprint(is.tag.Tree)
		got := x.Tokens(byReq[is.req], 3, last[tree])
		last[tree] = &AgentXPrompt{Shape: byReq[is.req], Tokens: got}
		if len(got) != len(want)+3 {
			t.Fatalf("request %d: %d tokens, want %d", i, len(got), len(want)+3)
		}
		for j, tok := range want {
			if got[j] != int64(tok) {
				t.Fatalf("request %d: token %d is %d, the rendered prompt's %d", i, j, got[j], tok)
			}
		}
		if got[len(want)] != 1 || got[len(want)+2] != 3 {
			t.Fatalf("request %d: the output tokens are %v", i, got[len(want):])
		}
	}
}

// Two blocks' keys are equal exactly when their tokens and the lookahead tokens after them are: over
// every whole block of every request of the corpus slice's replay, with and without a lookahead.
func TestAgentXBlockKeysAreEqualExactlyWhenTheBlocksAndTheirLookaheadsAre(t *testing.T) {
	c, err := LoadAgentXCorpus(agxSlicePath, "", 0, true)
	if err != nil {
		t.Fatal(err)
	}
	cfg := agxCfg(3, 0.5, 900)
	rendered := runAgentX(t, c, cfg, fixedService(2*sec))
	cfg.LengthsOnly = true
	byReq := map[*sim.Request]AgentXPromptShape{}
	h := runAgentXShapes(t, c, cfg, fixedService(2*sec), byReq)
	for _, bl := range [][2]int{{256, 0}, {64, 3}, {16, 20}} {
		block, la := bl[0], bl[1]
		byTokens, byKey := map[string]int64{}, map[int64]string{}
		shared := 0
		for i, is := range h.issued {
			out := 41 * (i % 4)
			toks := append([]sim.TokenID(nil), rendered.issued[i].req.InputTokens...)
			for k := 0; k < out; k++ {
				toks = append(toks, sim.TokenID(k+1))
			}
			keys := byReq[is.req].BlockKeys(block, la, out)
			if want := max(len(toks)-la, 0) / block; len(keys) != want {
				t.Fatalf("block %d+%d, request %d: %d keys for %d tokens, want %d", block, la, i, len(keys), len(toks), want)
			}
			for p, k := range keys {
				txt := fmt.Sprint(toks[p*block : (p+1)*block+la])
				if old, ok := byTokens[txt]; ok {
					shared++
					if old != k {
						t.Fatalf("block %d+%d: block %d of request %d: equal tokens, different keys", block, la, p, i)
					}
				}
				if old, ok := byKey[k]; ok && old != txt {
					t.Fatalf("block %d+%d: block %d of request %d: one key names two windows", block, la, p, i)
				}
				byTokens[txt], byKey[k] = k, txt
			}
		}
		if shared == 0 {
			t.Fatalf("block %d+%d: no window repeats", block, la)
		}
	}
}
