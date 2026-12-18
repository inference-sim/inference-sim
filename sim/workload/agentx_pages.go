package workload

// Page keys: a rendered prompt (and the output generated after it) cut into pages of a fixed number
// of tokens, each page named by one 64-bit key that is equal for two pages exactly when their tokens
// are equal. A prefix cache keyed on whole pages (blis estimate drives the engines' own caches on
// these keys) then sees the same hits as on the tokens, at a cost per page and per run, not per token.
//
// A page's key is a hash of its tokens written as pieces: a piece is a stretch of tokens that are
// consecutive indices of one generator (agxToken(base, i) for i in [start, start+n): a tail run, the
// part of a hash block a run holds, the cache-bust marker) or consecutive literal ids (the template's
// reserved tokens, the generated output's 1, 2, ...). Within a page, adjacent pieces that continue
// one another are merged, so the pieces of a page are a function of its tokens alone.

// agxPiece is a stretch of tokens: generator base (or, for a literal, 0) and the index (or literal
// id) of its first token, n tokens long.
type agxPiece struct {
	lit   bool
	base  uint64
	start uint64
	n     int
}

// agxPager cuts a stream of pieces into pages and hashes each page.
type agxPager struct {
	page int
	keys []int64
	cur  []agxPiece
	fill int
}

func (p *agxPager) add(pc agxPiece) {
	for pc.n > 0 {
		take := min(pc.n, p.page-p.fill)
		part := agxPiece{lit: pc.lit, base: pc.base, start: pc.start, n: take}
		if k := len(p.cur) - 1; k >= 0 && p.cur[k].lit == part.lit && p.cur[k].base == part.base &&
			p.cur[k].start+uint64(p.cur[k].n) == part.start {
			p.cur[k].n += take
		} else {
			p.cur = append(p.cur, part)
		}
		p.fill += take
		pc.start += uint64(take)
		pc.n -= take
		if p.fill == p.page {
			p.flush()
		}
	}
}

func (p *agxPager) flush() {
	if p.fill == 0 {
		return
	}
	h := uint64(0x7061676573)
	for _, pc := range p.cur {
		tag := uint64(1)
		if pc.lit {
			tag = 2
		}
		h = agxMix(agxMix(agxMix(agxMix(h, tag), pc.base), pc.start), uint64(pc.n))
	}
	// A partial page is never equal to a whole one: its length is in its key.
	h = agxMix(h, uint64(p.fill))
	p.keys = append(p.keys, int64(h>>1))
	p.cur, p.fill = p.cur[:0], 0
}

// pieces is the rendered prompt followed by the first out output tokens, as pieces in order.
func (s AgentXPromptShape) pieces(out int) []agxPiece {
	ps := make([]agxPiece, 0, 16)
	lit := func(id int64) { ps = append(ps, agxPiece{lit: true, start: uint64(id), n: 1}) }
	lit(int64(agxTokBOS))
	cv := &s.tr.convs[s.conv]
	marker := false
	var hashes map[int32][]int64
	for i := range s.segs {
		sg := &s.segs[i]
		switch sg.role {
		case 'a':
			lit(int64(agxTokAssistant))
		case 's':
			lit(int64(agxTokSystem))
		default:
			lit(int64(agxTokUser))
			if !marker {
				ps = append(ps, agxPiece{base: agxMix(s.salt, 0x6d61726b6572), n: agxMarkerTokens})
				marker = true
			}
		}
		for _, r := range sg.runs {
			if r.tail {
				ps = append(ps, agxPiece{base: agxMix(agxMix(s.salt^0x7461696c, uint64(s.conv)), uint64(r.turn)), start: uint64(r.a), n: int(r.b - r.a)})
				continue
			}
			if hashes == nil {
				hashes = map[int32][]int64{}
			}
			hl, ok := hashes[r.turn]
			if !ok {
				tn := &cv.turns[r.turn]
				hl = s.tr.hashPrefix(tn.hashNode, tn.nHash, int(tn.nHash), nil)
				hashes[r.turn] = hl
			}
			for t := r.a; t < r.b; {
				end := min(r.b, (t/agxBlockSize+1)*agxBlockSize)
				ps = append(ps, agxPiece{base: agxMix(s.tr.blockSalt(), uint64(hl[t/agxBlockSize])), start: uint64(t % agxBlockSize), n: int(end - t)})
				t = end
			}
		}
		if sg.role == 'a' {
			lit(int64(agxTokEOS))
		}
	}
	lit(int64(agxTokAssistant))
	if out > 0 {
		ps = append(ps, agxPiece{lit: true, start: 1, n: out})
	}
	return ps
}

// PageKeys is the keys of the pages of page tokens of the rendered prompt followed by the first out
// tokens of the output a request generates (agxOutputTokens: 1, 2, ...). The last page is partial
// when the length is not a multiple of page; its key differs from every whole page's.
func (s AgentXPromptShape) PageKeys(page, out int) []int64 {
	if s.tr == nil || page <= 0 {
		return nil
	}
	p := &agxPager{page: page, keys: make([]int64, 0, (s.n+out+page-1)/page)}
	for _, pc := range s.pieces(out) {
		p.add(pc)
	}
	p.flush()
	return p.keys
}

// BlockKeys is the keys of the whole blocks of block tokens of the rendered prompt followed by the
// first out output tokens, each key also naming the lookahead tokens after its block (an engine's block
// hash that covers the drafter's lookahead); a block whose lookahead runs past the end has none.
// Two blocks' keys are equal exactly when their tokens and their lookahead tokens are.
func (s AgentXPromptShape) BlockKeys(block, lookahead, out int) []int64 {
	if s.tr == nil || block <= 0 {
		return nil
	}
	ps := s.pieces(out)
	total := s.n + out
	nb := 0
	if total >= block+lookahead {
		nb = (total - lookahead) / block
	}
	keys := make([]int64, 0, nb)
	// window hashes the tokens [a, b) of the pieces, from the cursor (k, off) at token pos.
	k, off, pos := 0, 0, 0
	window := func(a, b int) int64 {
		for pos < a { // advance to a
			step := min(ps[k].n-off, a-pos)
			off += step
			pos += step
			if off == ps[k].n {
				k, off = k+1, 0
			}
		}
		p := &agxPager{page: b - a}
		kk, oo, at := k, off, pos
		for at < b {
			pc := ps[kk]
			n := min(pc.n-oo, b-at)
			p.add(agxPiece{lit: pc.lit, base: pc.base, start: pc.start + uint64(oo), n: n})
			at += n
			oo += n
			if oo == pc.n {
				kk, oo = kk+1, 0
			}
		}
		p.flush()
		return p.keys[0]
	}
	for i := 0; i < nb; i++ {
		h := window(i*block, (i+1)*block)
		if lookahead > 0 {
			h = int64(agxMix(uint64(h), uint64(window((i+1)*block, (i+1)*block+lookahead))) >> 1)
		}
		keys = append(keys, h)
	}
	return keys
}

// AgentXRenderer renders prompt shapes to tokens, keeping each hash block's 64 tokens and each
// turn's hash list once made, and taking the prefix a prompt shares with an earlier one (Tokens'
// prev) from that prompt's tokens: a corpus's prompts repeat their blocks turn after turn, and a
// stream's prompt extends its last, so most tokens are copied, not hashed. It is not safe for
// concurrent use.
type AgentXRenderer struct {
	blocks map[agxBlockID]*[agxBlockSize]int64
	hashes map[agxTurnID][]int64
}

type agxBlockID struct {
	tr *AgentXTrace
	h  int64
}

type agxTurnID struct {
	tr         *AgentXTrace
	conv, turn int32
}

// NewAgentXRenderer is a renderer with nothing made yet.
func NewAgentXRenderer() *AgentXRenderer {
	return &AgentXRenderer{blocks: map[agxBlockID]*[agxBlockSize]int64{}, hashes: map[agxTurnID][]int64{}}
}

func (x *AgentXRenderer) block(tr *AgentXTrace, h int64) *[agxBlockSize]int64 {
	id := agxBlockID{tr, h}
	if b, ok := x.blocks[id]; ok {
		return b
	}
	b := new([agxBlockSize]int64)
	base := agxMix(tr.blockSalt(), uint64(h))
	for i := range b {
		b[i] = int64(agxToken(base, uint64(i)))
	}
	x.blocks[id] = b
	return b
}

func (x *AgentXRenderer) turnHashes(tr *AgentXTrace, conv, turn int32) []int64 {
	id := agxTurnID{tr, conv, turn}
	if hl, ok := x.hashes[id]; ok {
		return hl
	}
	tn := &tr.convs[conv].turns[turn]
	hl := tr.hashPrefix(tn.hashNode, tn.nHash, int(tn.nHash), nil)
	x.hashes[id] = hl
	return hl
}

// AgentXPrompt is a prompt shape with its rendered tokens, for Tokens' prev.
type AgentXPrompt struct {
	Shape  AgentXPromptShape
	Tokens []int64
}

// Tokens is the rendered prompt's tokens (agxRender with the template) followed by the first out
// tokens of the output a request generates (agxOutputTokens: 1, 2, ...), as the engine's keys. The
// prefix s shares with prev (when prev has tokens) is copied from prev's tokens.
func (x *AgentXRenderer) Tokens(s AgentXPromptShape, out int, prev *AgentXPrompt) []int64 {
	if s.tr == nil {
		return nil
	}
	k := make([]int64, 0, s.n+out)
	from := 0
	if prev != nil && prev.Shape.Valid() && len(prev.Tokens) >= prev.Shape.Len() {
		from = min(s.CommonPrefix(prev.Shape), s.n)
		k = append(k, prev.Tokens[:from]...)
	}
	pos := 0
	// emit writes the tokens of a stretch of n tokens at pos that lie at or past from.
	lit := func(id int64) {
		if pos >= from {
			k = append(k, id)
		}
		pos++
	}
	k = k[:from]
	lit(int64(agxTokBOS))
	marker := false
	for i := range s.segs {
		sg := &s.segs[i]
		switch sg.role {
		case 'a':
			lit(int64(agxTokAssistant))
		case 's':
			lit(int64(agxTokSystem))
		default:
			lit(int64(agxTokUser))
			if !marker {
				m := agxMix(s.salt, 0x6d61726b6572)
				for j := 0; j < agxMarkerTokens; j++ {
					lit(int64(agxToken(m, uint64(j))))
				}
				marker = true
			}
		}
		for _, r := range sg.runs {
			n := int(r.b - r.a)
			if pos+n <= from {
				pos += n
				continue
			}
			a := r.a + int32(max(from-pos, 0))
			pos += int(a - r.a)
			if r.tail {
				base := agxMix(agxMix(s.salt^0x7461696c, uint64(s.conv)), uint64(r.turn))
				for t := a; t < r.b; t++ {
					k = append(k, int64(agxToken(base, uint64(t))))
				}
				pos += int(r.b - a)
				continue
			}
			hl := x.turnHashes(s.tr, s.conv, r.turn)
			for t := a; t < r.b; {
				end := min(r.b, (t/agxBlockSize+1)*agxBlockSize)
				b := x.block(s.tr, hl[t/agxBlockSize])
				k = append(k, b[t%agxBlockSize:t%agxBlockSize+(end-t)]...)
				t = end
			}
			pos += int(r.b - a)
		}
		if sg.role == 'a' {
			lit(int64(agxTokEOS))
		}
	}
	lit(int64(agxTokAssistant))
	for i := 0; i < out; i++ {
		k = append(k, int64(i+1))
	}
	return k
}
