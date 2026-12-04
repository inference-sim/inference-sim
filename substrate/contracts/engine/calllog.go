package engine

import (
	"sort"
	"sync"
)

// Attribution of the calls a simulator makes into engine code (design X30, rule 4). An engine's
// rules (its defaults, its lowering, its refusals) run when the registry's handle for its kind
// builds an engine, and nowhere else the simulator can reach. The handle is the one crossing, so
// the simulator records there which kind served which pool, and the engine's own code needs no
// test seam: a test reads the log and finds each call attributed to the engine of the pool it
// served, and none to another.

// Call is one crossing of the registry handle: the engine kind that was asked, the pool of the
// deployment it was asked for, and the scenario file the pool belongs to.
type Call struct {
	Kind     string
	Pool     int
	Scenario string
}

// CallLog is the record of the crossings of a run. The zero value is ready to use.
type CallLog struct {
	mu    sync.Mutex
	calls []Call
}

// Record adds a crossing.
func (l *CallLog) Record(c Call) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.calls = append(l.calls, c)
}

// Calls returns the crossings in the order they were made.
func (l *CallLog) Calls() []Call {
	l.mu.Lock()
	defer l.mu.Unlock()
	return append([]Call(nil), l.calls...)
}

// Reset forgets the crossings of an earlier run in this process.
func (l *CallLog) Reset() {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.calls = nil
}

// Kinds returns the distinct engine kinds the log holds, sorted.
func (l *CallLog) Kinds() []string {
	seen := map[string]bool{}
	for _, c := range l.Calls() {
		seen[c.Kind] = true
	}
	out := make([]string, 0, len(seen))
	for k := range seen {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// Recording wraps a factory so that every engine it is asked to build is attributed to the
// factory's own kind in log, whatever the spec says, and a spec of another kind is refused: the
// handle is bound to its kind.
func Recording(f Factory, log *CallLog) Factory { return recording{f: f, log: log} }

type recording struct {
	f   Factory
	log *CallLog
}

func (r recording) Kind() string { return r.f.Kind() }

func (r recording) New(s Spec) (Engine, error) {
	if s.Kind != r.f.Kind() {
		return nil, &KindError{Handle: r.f.Kind(), Spec: s.Kind}
	}
	r.log.Record(Call{Kind: r.f.Kind(), Pool: s.Pool, Scenario: s.Roots["scenario"]})
	return r.f.New(s)
}

// KindError is the refusal of a spec handed to the handle of another kind.
type KindError struct{ Handle, Spec string }

func (e *KindError) Error() string {
	return "engine: the handle for kind " + e.Handle + " was given a spec of kind " + e.Spec
}
