package workload

// The prompt shape: a wire prompt as the driver renders it (agxRender), held as its message
// segments rather than its tokens, so that a caller that needs only the prompt's length and the
// prefix two prompts share (blis estimate's prefix-cache model) pays for the segments and the
// hash blocks they differ in, not for every token. Both answers equal those of the rendered tokens.

import "github.com/inference-sim/inference-sim/sim"

// AgentXPromptShape is one rendered prompt, by its segments.
type AgentXPromptShape struct {
	tr   *AgentXTrace
	salt uint64
	conv int32
	segs []agxSeg
	n    int
}

// Len is the rendered prompt's length in tokens.
func (s AgentXPromptShape) Len() int { return s.n }

// Valid says the shape was taken from a rendered prompt.
func (s AgentXPromptShape) Valid() bool { return s.tr != nil }

func newAgxShape(tr *AgentXTrace, salt uint64, conv int32, segs []agxSeg) AgentXPromptShape {
	cp := make([]agxSeg, len(segs))
	n := agxTemplateOverhead(segs)
	for i, sg := range segs {
		cp[i] = sg
		cp[i].runs = append([]agxRun(nil), sg.runs...)
		n += int(sg.tokens())
	}
	return AgentXPromptShape{tr: tr, salt: salt, conv: conv, segs: cp, n: n}
}

// CommonPrefix is the length of the longest common prefix of the two rendered prompts, in tokens.
func (s AgentXPromptShape) CommonPrefix(o AgentXPromptShape) int {
	if s.tr == nil || o.tr == nil || s.tr != o.tr || s.salt != o.salt {
		// Another trace or another tree instance: the cache-bust marker differs after the BOS
		// and the role header of the first message (or the first message differs before it).
		return min(s.agreeBeforeMarker(o), s.n, o.n)
	}
	pos := 1 // BOS
	marker := false
	for i := 0; i < len(s.segs) && i < len(o.segs); i++ {
		a, b := &s.segs[i], &o.segs[i]
		if a.role != b.role {
			return min(pos, s.n, o.n)
		}
		pos++ // the role header
		if a.role != 'a' && a.role != 's' && !marker {
			pos += agxMarkerTokens
			marker = true
		}
		for j := 0; j < len(a.runs) || j < len(b.runs); j++ {
			if j >= len(a.runs) || j >= len(b.runs) {
				// one message's content ends where the other's goes on: the next token is a
				// template token on one side and content on the other
				return min(pos, s.n, o.n)
			}
			ra, rb := a.runs[j], b.runs[j]
			// a run's tokens are its conversation's turn's: equal runs of one conversation agree
			same := s.conv == o.conv && ra.tail == rb.tail && ra.turn == rb.turn && ra.a == rb.a
			if same && ra.b == rb.b {
				pos += int(ra.b - ra.a)
				continue
			}
			return min(pos+s.runAgree(o, ra, rb), s.n, o.n)
		}
		if a.role == 'a' {
			pos++ // end of sentence
		}
	}
	// Past the shorter message list: its generation prompt (an assistant header) agrees with the
	// other's next message only when that is an assistant message, whose header it is; two lists of
	// equal length both end in the generation prompt.
	switch {
	case len(s.segs) == len(o.segs):
		pos++
	case len(s.segs) < len(o.segs) && o.segs[len(s.segs)].role == 'a', len(o.segs) < len(s.segs) && s.segs[len(o.segs)].role == 'a':
		pos++
	}
	return min(pos, s.n, o.n)
}

// agreeBeforeMarker is the common prefix of prompts of different trees: the BOS, and the first
// message's role header when it is the same and it is not a user message (whose marker differs).
func (s AgentXPromptShape) agreeBeforeMarker(o AgentXPromptShape) int {
	if len(s.segs) == 0 || len(o.segs) == 0 || s.segs[0].role != o.segs[0].role {
		return 1
	}
	return 2 // past the header: the marker (a user message) or the content (its trace's salt) differs
}

// runAgree is how many leading tokens two different runs share.
func (s AgentXPromptShape) runAgree(o AgentXPromptShape, ra, rb agxRun) int {
	n := int(min(ra.b-ra.a, rb.b-rb.a))
	switch {
	case ra.tail != rb.tail:
		return 0
	case ra.tail: // synth tail tokens: of one conversation's turn, by position
		if s.conv != o.conv || ra.turn != rb.turn || ra.a != rb.a {
			return 0
		}
		return n
	}
	// hash-block runs: token t of a run of turn k is token t mod 64 of the block hl_k[t / 64]
	if (ra.a-rb.a)%agxBlockSize != 0 {
		return 0
	}
	ha, hb := s.tr.turnHashes(s.conv, ra.turn), o.tr.turnHashes(o.conv, rb.turn)
	agree := 0
	for agree < n {
		ta, tb := ra.a+int32(agree), rb.a+int32(agree)
		ia, ib := int(ta/agxBlockSize), int(tb/agxBlockSize)
		if ia >= len(ha) || ib >= len(hb) || ha[ia] != hb[ib] {
			return agree
		}
		agree += int(agxBlockSize - ta%agxBlockSize) // the rest of the block agrees
	}
	return n
}

// turnHashes is the hash-id list of a turn of a conversation.
func (t *AgentXTrace) turnHashes(conv, turn int32) []int64 {
	tn := &t.convs[conv].turns[turn]
	return t.hashPrefix(tn.hashNode, tn.nHash, int(tn.nHash), nil)
}

// placeholder is a prompt of n tokens of one template id, from one backing array the driver keeps:
// a lengths-only driver states the rendered prompt's length and does not render its content.
func (x *AgentXReplay) placeholder(n int) []sim.TokenID {
	if len(x.zeros) < n {
		x.zeros = make([]sim.TokenID, max(n, 2*len(x.zeros)))
	}
	return x.zeros[:n:n]
}

// Shape is the prompt shape of a request the driver sent, by its ID; false for one it did not send.
func (x *AgentXReplay) Shape(req *sim.Request) (AgentXPromptShape, bool) {
	d, ok := x.byID[req.ID]
	if !ok || !d.shape.Valid() {
		return AgentXPromptShape{}, false
	}
	return d.shape, true
}
