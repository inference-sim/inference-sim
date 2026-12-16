package plugintest

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
)

// DefaultMaxWakes bounds the wakes one run of a script takes (Script.MaxWakes).
const DefaultMaxWakes = 10_000

// Call is one call a script makes into the instance. I is the seam's instance interface.
type Call[I any] struct {
	// At is the simulated instant of the call, in microseconds. A script's calls are in
	// nondecreasing order of At.
	At int64
	// Name names the call, as a method of the seam's interface ("Observe", say).
	Name string
	// Unordered names a group of calls at one instant whose order the seam's contract leaves
	// open; empty for a call whose place is fixed. A group's calls are adjacent in the script,
	// at the same instant and on the same side of the wake, and there are at least two.
	Unordered string
	// AfterWake makes the call after the instance's wake at At, as a call from a sender later
	// in the instant does. At one instant, the calls before the wake come first in the script.
	AfterWake bool
	// Do makes the call on p at now and returns the answer in a canonical form: the same text
	// for the same answer in every process and on every platform (sorted, no pointers).
	Do func(p I, now int64) (string, error)
}

// Script is one call sequence a seam's suite runs against a plugin. I is the seam's instance
// interface and R the report its Finish returns.
type Script[I plugin.Finisher[R], R any] struct {
	// New builds a fresh instance, normally through the seam's registry (plugin.Seam.New) with
	// the same name, position, settings and streams every time.
	New func() (*plugin.Instance[I, R], error)
	// Calls are the calls the script makes, in order.
	Calls []Call[I]
	// Wake runs the instance's own wake at now and returns its answer canonically; nil for a
	// seam with no wake call. It is used only when the instance implements plugin.Hosted.
	Wake func(p I, now int64) (string, error)
	// WakeCall names the wake call in the transcript; "Wake" when empty.
	WakeCall string
	// Report renders Finish's report canonically; nil leaves it out of the transcript (Finish
	// is still called, and an error from it is recorded).
	Report func(r R) string
	// Horizon is the last instant at which a wake is taken; 0 runs until the calls are done and
	// the instance names no wake while it holds work.
	Horizon int64
	// MaxWakes bounds the wakes taken; 0 means DefaultMaxWakes. Exceeding it ends the run,
	// recorded in the transcript.
	MaxWakes int
}

// Entry is one answer in a transcript.
type Entry struct {
	At int64 `json:"at"`
	// Call is the call's name, the wake call's name, "start" (the Status read at the run's start) or "Finish".
	Call string `json:"call"`
	// Index is the call's index in the script; -1 for start, a wake and Finish.
	Index  int    `json:"index"`
	Output string `json:"output,omitempty"`
	Err    string `json:"err,omitempty"`
	// Status is the instance's Status after the call, read when Hosted is set.
	Status plugin.Status `json:"status"`
	Hosted bool          `json:"hosted,omitempty"`
}

// Transcript is everything a run of a script observed, in order.
type Transcript struct {
	Entries []Entry `json:"entries"`
	// Breach is the first breach of the timer law; the run stops at it.
	Breach string `json:"breach,omitempty"`
	// Ended says why the run stopped early: a call that failed, or MaxWakes.
	Ended string `json:"ended,omitempty"`
	// Report is Finish's report, rendered by Script.Report.
	Report string `json:"report,omitempty"`
}

// String is the transcript's canonical text: one line per entry, then the breach, the end and
// the report.
func (t Transcript) String() string {
	var b strings.Builder
	for _, e := range t.Entries {
		b.WriteString(e.line())
		b.WriteByte('\n')
	}
	fmt.Fprintf(&b, "breach %q\nended %q\nreport %q\n", t.Breach, t.Ended, t.Report)
	return b.String()
}

func (e Entry) line() string {
	s := fmt.Sprintf("%d %s[%d] out=%q err=%q", e.At, e.Call, e.Index, e.Output, e.Err)
	if e.Hosted {
		s += fmt.Sprintf(" wake=%t@%d held=%q progress=%d", e.Status.HasWake, e.Status.NextWake, e.Status.Held, e.Status.Progress)
	}
	return s
}

// Digest is the sha256 of String, in hex: what a suite commits to check LawPlatforms.
func (t Transcript) Digest() string {
	h := sha256.Sum256([]byte(t.String()))
	return hex.EncodeToString(h[:])
}

// Subject is a script with its types erased, as the laws and a suite registry hold it.
// *Script implements it.
type Subject interface {
	// Run drives one fresh instance through the script and returns what it observed. order
	// gives, for each group Unordered returns, the order to make its calls in (a permutation of
	// that group's indices); nil, or a nil element, keeps the script's order. An error is a
	// script that cannot run (a malformed script, or a factory that fails), not a broken law.
	Run(order [][]int) (Transcript, error)
	// Unordered returns the script's unordered groups, each as the indices of its calls in
	// script order.
	Unordered() [][]int
	// Wakes reports whether the script has a wake call (Script.Wake).
	Wakes() bool
}

// Wakes reports whether the script has a wake call.
func (s *Script[I, R]) Wakes() bool { return s.Wake != nil }

// Unordered returns the script's unordered groups.
func (s *Script[I, R]) Unordered() [][]int {
	var out [][]int
	for i := 0; i < len(s.Calls); {
		g := s.Calls[i].Unordered
		j := i + 1
		for g != "" && j < len(s.Calls) && s.Calls[j].Unordered == g {
			j++
		}
		if g != "" {
			idx := make([]int, 0, j-i)
			for k := i; k < j; k++ {
				idx = append(idx, k)
			}
			out = append(out, idx)
		}
		i = j
	}
	return out
}

// validate checks the script's shape.
func (s *Script[I, R]) validate() error {
	if s.New == nil {
		return errors.New("plugintest: the script has no New")
	}
	seen := map[string]bool{}
	for i, c := range s.Calls {
		if c.Name == "" || c.Do == nil {
			return fmt.Errorf("plugintest: call %d has no name or no Do", i)
		}
		if c.At < 0 {
			return fmt.Errorf("plugintest: call %d (%s) at %d is before the run's start at 0", i, c.Name, c.At)
		}
		if i > 0 {
			p := s.Calls[i-1]
			if c.At < p.At {
				return fmt.Errorf("plugintest: call %d (%s) at %d is before call %d at %d; calls are in order of At", i, c.Name, c.At, i-1, p.At)
			}
			if c.At == p.At && p.AfterWake && !c.AfterWake {
				return fmt.Errorf("plugintest: call %d (%s) at %d comes after a call made after the wake; at one instant the calls before the wake come first", i, c.Name, c.At)
			}
		}
		if c.Unordered == "" {
			continue
		}
		if i > 0 && s.Calls[i-1].Unordered == c.Unordered {
			if p := s.Calls[i-1]; p.At != c.At || p.AfterWake != c.AfterWake {
				return fmt.Errorf("plugintest: unordered group %q spans instants or the wake; a group is at one instant, on one side of the wake", c.Unordered)
			}
			continue
		}
		if seen[c.Unordered] {
			return fmt.Errorf("plugintest: unordered group %q is not adjacent in the script", c.Unordered)
		}
		seen[c.Unordered] = true
	}
	for _, g := range s.Unordered() {
		if len(g) < 2 {
			return fmt.Errorf("plugintest: unordered group %q has one call; a group has at least two", s.Calls[g[0]].Unordered)
		}
	}
	return nil
}

// sequence is the order calls are made in: the script's, with each group reordered by order.
func (s *Script[I, R]) sequence(order [][]int) ([]int, error) {
	seq := make([]int, len(s.Calls))
	for i := range seq {
		seq[i] = i
	}
	groups := s.Unordered()
	if len(order) > len(groups) {
		return nil, fmt.Errorf("plugintest: an order for %d groups, the script has %d", len(order), len(groups))
	}
	for gi, perm := range order {
		if perm == nil {
			continue
		}
		g := groups[gi]
		if len(perm) != len(g) {
			return nil, fmt.Errorf("plugintest: order %d has %d calls, its group %d", gi, len(perm), len(g))
		}
		used := map[int]bool{}
		for k, idx := range perm {
			if idx < g[0] || idx > g[len(g)-1] || used[idx] {
				return nil, fmt.Errorf("plugintest: order %d is not a permutation of its group %v", gi, g)
			}
			used[idx] = true
			seq[g[0]+k] = idx
		}
	}
	return seq, nil
}

// run is one run's state.
type run[I plugin.Finisher[R], R any] struct {
	s       *Script[I, R]
	in      *plugin.Instance[I, R]
	hosted  bool
	st      plugin.Status
	woken   bool
	wokenAt int64
	tr      Transcript
	stopped bool
}

// Run drives one fresh instance through the script (Subject).
func (s *Script[I, R]) Run(order [][]int) (Transcript, error) {
	if err := s.validate(); err != nil {
		return Transcript{}, err
	}
	seq, err := s.sequence(order)
	if err != nil {
		return Transcript{}, err
	}
	in, err := s.New()
	if err != nil {
		return Transcript{}, fmt.Errorf("plugintest: building the instance: %w", err)
	}
	if in == nil {
		return Transcript{}, errors.New("plugintest: New returned no instance")
	}
	r := &run[I, R]{s: s, in: in}
	_ = in.Call("Status", func(p I) error {
		_, r.hosted = any(p).(plugin.Hosted)
		return nil
	})
	if r.hosted { // the host asks for a first Status at the run's start (#2888 H4)
		r.record(Entry{At: 0, Call: "start", Index: -1}, nil, 0)
	}
	maxWakes := s.MaxWakes
	if maxWakes <= 0 {
		maxWakes = DefaultMaxWakes
	}
	wakes := 0
	i := 0
	for !r.stopped {
		next := int64(math.MaxInt64)
		if i < len(seq) {
			next = s.Calls[seq[i]].At
		}
		if w, ok := r.wakeDue(i < len(seq)); ok && w < next {
			next = w
		}
		if next == math.MaxInt64 {
			break
		}
		now := next
		before := len(r.tr.Entries)
		for ; !r.stopped && i < len(seq) && s.Calls[seq[i]].At == now && !s.Calls[seq[i]].AfterWake; i++ {
			r.call(seq[i], now)
		}
		if r.wakeNow(now) {
			if wakes++; wakes > maxWakes {
				r.tr.Ended = fmt.Sprintf("more than %d wakes", maxWakes)
				break
			}
			r.wake(now)
		}
		for ; !r.stopped && i < len(seq) && s.Calls[seq[i]].At == now; i++ {
			r.call(seq[i], now)
			if g := s.Calls[seq[i]].Unordered; g != "" && i+1 < len(seq) && s.Calls[seq[i+1]].Unordered == g {
				continue // a wake one call of an unordered group makes due runs after the whole group
			}
			if r.wakeNow(now) { // a call after the wake slot that makes a wake due now, before any wake at now
				if wakes++; wakes > maxWakes {
					r.tr.Ended = fmt.Sprintf("more than %d wakes", maxWakes)
					r.stopped = true
					break
				}
				r.wake(now)
			}
		}
		if len(r.tr.Entries) == before && !r.stopped { // nothing could run at now: never spin
			r.tr.Ended = fmt.Sprintf("the instance names a wake at %d that the host cannot take", now)
			break
		}
	}
	rep, err := in.Finish()
	e := Entry{At: -1, Call: "Finish", Index: -1}
	if err != nil {
		e.Err = err.Error()
	} else if s.Report != nil {
		r.tr.Report = s.Report(rep)
	}
	r.tr.Entries = append(r.tr.Entries, e)
	return r.tr, nil
}

// wakeDue returns the instant of the instance's next wake, if one is to be taken: a hosted
// instance names one within the horizon, and, with no horizon, either calls remain or it holds
// work (a wake named with no work held never keeps a run open, #2888 H4).
func (r *run[I, R]) wakeDue(callsLeft bool) (int64, bool) {
	if !r.hosted || r.s.Wake == nil || !r.st.HasWake {
		return 0, false
	}
	if r.s.Horizon > 0 {
		return r.st.NextWake, r.st.NextWake <= r.s.Horizon
	}
	return r.st.NextWake, callsLeft || r.st.Held != ""
}

func (r *run[I, R]) wakeNow(now int64) bool {
	if r.stopped || !r.hosted || r.s.Wake == nil || !r.st.HasWake || r.st.NextWake != now {
		return false
	}
	if r.woken && r.wokenAt == now {
		return false // refused already, in after
	}
	return r.s.Horizon == 0 || now <= r.s.Horizon
}

func (r *run[I, R]) call(idx int, now int64) {
	c := r.s.Calls[idx]
	var out string
	err := r.in.Call(c.Name, func(p I) error {
		var err error
		out, err = c.Do(p, now)
		return err
	})
	r.record(Entry{At: now, Call: c.Name, Index: idx, Output: out}, err, now)
}

func (r *run[I, R]) wake(now int64) {
	name := r.s.WakeCall
	if name == "" {
		name = "Wake"
	}
	r.woken, r.wokenAt = true, now
	var out string
	err := r.in.Call(name, func(p I) error {
		var err error
		out, err = r.s.Wake(p, now)
		return err
	})
	r.record(Entry{At: now, Call: name, Index: -1, Output: out}, err, now)
}

// record appends e, reads the Status after it and holds it to the timer law.
func (r *run[I, R]) record(e Entry, err error, now int64) {
	if err != nil {
		e.Err = err.Error()
		r.tr.Entries = append(r.tr.Entries, e)
		r.tr.Ended = fmt.Sprintf("%s at %d failed", e.Call, now)
		r.stopped = true
		return
	}
	if !r.hosted {
		r.tr.Entries = append(r.tr.Entries, e)
		return
	}
	var st plugin.Status
	if err := r.in.Call("Status", func(p I) error {
		st = any(p).(plugin.Hosted).Status(now)
		return nil
	}); err != nil {
		e.Err = err.Error()
		r.tr.Entries = append(r.tr.Entries, e)
		r.tr.Ended = fmt.Sprintf("Status after %s at %d failed", e.Call, now)
		r.stopped = true
		return
	}
	e.Status, e.Hosted = st, true
	r.tr.Entries = append(r.tr.Entries, e)
	breach := ""
	switch {
	case st.Progress < r.st.Progress:
		breach = fmt.Sprintf("after %s at %d: the progress counter went backwards, from %d to %d", e.Call, now, r.st.Progress, st.Progress)
	case st.HasWake && st.NextWake < now:
		breach = fmt.Sprintf("after %s at %d: asked to be woken at %d, before now", e.Call, now, st.NextWake)
	case st.HasWake && st.NextWake == now && r.woken && r.wokenAt == now:
		breach = fmt.Sprintf("after %s at %d: asked to be woken at %d, the instant of its own wake; an instance is woken at most once per instant", e.Call, now, now)
	}
	if breach != "" {
		r.tr.Breach = breach
		r.stopped = true
		return
	}
	r.st = st
}
