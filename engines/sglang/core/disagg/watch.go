// Original to blis-sglang.

package disagg

import (
	"container/heap"
	"slices"
)

// Watch is the set of queued requests whose backend state can have changed since the queue last
// looked at them. SGLang polls every request of a queue at every iteration; the answer for a
// request nothing has happened to is the answer it gave before, so a queue that reads the
// requests Take names, in the order of their sequence numbers (their order in the queue), reaches
// the decisions SGLang reaches while doing no work for the others (gate 7). A request is named
// when it was marked Dirty (an event happened, or its state is not known to be stable) or when a
// timer set with At has come due.
type Watch struct {
	dirty  map[int]struct{}
	timers timerHeap
}

type timer struct{ round, seq int }

type timerHeap []timer

func (h timerHeap) Len() int      { return len(h) }
func (h timerHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h timerHeap) Less(i, j int) bool {
	return h[i].round < h[j].round || (h[i].round == h[j].round && h[i].seq < h[j].seq)
}
func (h *timerHeap) Push(x any) { *h = append(*h, x.(timer)) }
func (h *timerHeap) Pop() any {
	old := *h
	t := old[len(old)-1]
	*h = old[:len(old)-1]
	return t
}

func NewWatch() *Watch { return &Watch{dirty: map[int]struct{}{}} }

// Dirty names the request at the next Take.
func (w *Watch) Dirty(seq int) { w.dirty[seq] = struct{}{} }

// At names the request at the first Take of round or later.
func (w *Watch) At(seq, round int) { heap.Push(&w.timers, timer{round, seq}) }

// Rearm schedules the next look at a request polled at round now, from the NextChange its sender
// or receiver reports: a round, Never (only an event changes it, and the event marks it Dirty) or
// Unknown (look at the next iteration).
func (w *Watch) Rearm(seq, now, next int) {
	switch {
	case next == Never:
	case next == Unknown || next <= now:
		w.Dirty(seq)
	default:
		w.At(seq, next)
	}
}

// Take returns, in ascending sequence order and without repeats, the requests marked Dirty and
// those whose timer is due at round now, and forgets them. It names a request that has since left
// its queue too; the caller skips those.
func (w *Watch) Take(now int) []int {
	var out []int
	for seq := range w.dirty {
		out = append(out, seq)
	}
	clear(w.dirty)
	for len(w.timers) > 0 && w.timers[0].round <= now {
		out = append(out, heap.Pop(&w.timers).(timer).seq)
	}
	if len(out) > 1 {
		slices.Sort(out)
		out = slices.Compact(out)
	}
	return out
}

// Pending is how many requests the next Take can name at most: the marked ones and the timers.
func (w *Watch) Pending() int { return len(w.dirty) + len(w.timers) }
