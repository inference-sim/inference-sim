// Original to blis-sglang.

package sglang

import (
	"fmt"

	"github.com/inference-sim/inference-sim/engines/sglang/core/sched"
)

// PrefixReplay is the engine's own tree cache, allocator and request pool, built as the engine
// builds them and driven through each request's cache calls with no step loop (sched.CacheReplay),
// for a caller that prices prefix-cache hits without running the engine (blis estimate). Its keys
// are pages of PageTokens tokens: the tree, the pools and every grid the scheduler reads are
// counted in pages, so a request costs its pages, not its tokens.
type PrefixReplay struct {
	*sched.CacheReplay
	unit int
}

// PageTokens is the tokens one key of the replay stands for.
func (p *PrefixReplay) PageTokens() int { return p.unit }

// PrefixReplay builds the replay over a fresh copy of the engine's cache. A page is the engine's
// page when it is 64 tokens or more, else 64 tokens; a hybrid model's state grids must be whole
// pages (the states then sit on page boundaries, as they do in the engine).
func (e *Engine) PrefixReplay() (*PrefixReplay, error) {
	cfg := e.cfg
	unit := 64
	if cfg.PageSize > unit || unit%max(cfg.PageSize, 1) != 0 {
		unit = cfg.PageSize
	}
	if cfg.Mamba != nil && cfg.PageSize == 1 {
		// A hybrid tree on single-token pages holds states at any position (a hit's end, then
		// whole grids past it), and whether a later extend publishes at its branching point turns on
		// that position: only token keys reproduce it.
		unit = 1
	}
	div := func(name string, v int) (int, error) {
		if v%unit != 0 {
			return 0, fmt.Errorf("sglang: the prefix replay counts in pages of %d tokens, and %s is %d", unit, name, v)
		}
		return v / unit, nil
	}
	sc := cfg
	sc.PageSize = max(cfg.PageSize/unit, 1)
	if sc.PageSize == 1 {
		sc.Allocator = "TokenToKVPoolAllocator"
	}
	sc.MaxTotalNumTokens = cfg.MaxTotalNumTokens / unit
	sc.MaxPrefillTokens = max(cfg.MaxPrefillTokens/unit, 1)
	if cfg.ChunkedPrefillSize != nil {
		v := max(*cfg.ChunkedPrefillSize/unit, 1)
		sc.ChunkedPrefillSize = &v
	}
	sc.MaxContextLen = cfg.MaxContextLen/unit + 2
	sc.MaxReqLen, sc.MaxReqInputLen, sc.ContextLen = cfg.MaxReqLen/unit+1, cfg.MaxReqInputLen/unit+1, cfg.ContextLen/unit+1
	// The engine keys an EAGLE tree on bigrams; on pages the replay keys it on the pages themselves
	// and takes the bigram's token off each hit.
	eagle := cfg.SpecNumDraftTokens > 0
	if unit > 1 {
		sc.SpecNumSteps, sc.SpecNumDraftTokens = 0, 0
	} else {
		eagle = false // the tree keys bigrams itself, and its hits are the engine's
	}
	sc.EnableMetrics, sc.EnableKVEvents = false, false
	trackGrid := 0
	if m := cfg.Mamba; m != nil {
		mc := *m
		var err error
		if mc.TreeSlotInterval, err = div("the state checkpoint interval", m.TreeSlotInterval); err != nil {
			return nil, err
		}
		if mc.StateChunkSize, err = div("the state chunk size", m.StateChunkSize); err != nil {
			return nil, err
		}
		if m.TrackInterval > 0 {
			if mc.TrackInterval, err = div("the state track interval", m.TrackInterval); err != nil {
				return nil, err
			}
		}
		sc.Mamba = &mc
		g := lcmInt(m.TreeSlotInterval, max(cfg.PageSize, 1))
		if m.TrackInterval > 0 {
			g = lcmInt(g, m.TrackInterval)
		}
		trackGrid = g
	}
	s, err := Build(sc, 0)
	if err != nil {
		return nil, err
	}
	r, err := sched.NewCacheReplay(s, unit, trackGrid, eagle)
	if err != nil {
		return nil, err
	}
	return &PrefixReplay{CacheReplay: r, unit: unit}, nil
}

func lcmInt(a, b int) int {
	if a <= 0 || b <= 0 {
		return max(a, b)
	}
	x, y := a, b
	for y != 0 {
		x, y = y, x%y
	}
	return a / x * b
}
