package controllooptest

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math/rand"
	"reflect"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/plugintest"
	"github.com/inference-sim/inference-sim/substrate/contracts/controlloop"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
)

// Step is the scripted cluster from one instant on: a wake at or after At, and before the next
// step's At, is handed View.
type Step struct {
	At   int64
	View controlloop.View
}

// Case is one run of a loop against a scripted cluster.
type Case struct {
	// Name names the case; unique in a suite.
	Name string
	// Plugin is the name the loop is registered under in controlloop.Seam.
	Plugin string
	// Settings are the loop's settings block, as a deployment would give it; nil for none.
	Settings []byte
	// Steps are the scripted views: the first at 0, then in increasing order of At. Together
	// they are a sequence controlloop.Tracker accepts.
	Steps []Step
	// Horizon is the last instant at which the loop is woken; at or after the last step's At.
	Horizon int64
}

// validate checks the case's shape and that its views are a sequence the contract allows.
func (c Case) validate() error {
	if c.Plugin == "" {
		return fmt.Errorf("controllooptest: case %q names no plugin", c.Name)
	}
	if len(c.Steps) == 0 || c.Steps[0].At != 0 {
		return fmt.Errorf("controllooptest: case %q: the first step is at 0, the run's start", c.Name)
	}
	var tr controlloop.Tracker
	for i, s := range c.Steps {
		if i > 0 && s.At <= c.Steps[i-1].At {
			return fmt.Errorf("controllooptest: case %q: step %d at %d is not after step %d at %d", c.Name, i, s.At, i-1, c.Steps[i-1].At)
		}
		if err := tr.Observe(s.At, s.View); err != nil {
			return fmt.Errorf("controllooptest: case %q: step %d at %d: %w", c.Name, i, s.At, err)
		}
	}
	if last := c.Steps[len(c.Steps)-1].At; c.Horizon < last || c.Horizon <= 0 {
		return fmt.Errorf("controllooptest: case %q: horizon %d is not after 0 and at or after the last step at %d", c.Name, c.Horizon, last)
	}
	return nil
}

// at is the view of the last step at or before now.
func (c Case) at(now int64) controlloop.View {
	v := c.Steps[0].View
	for _, s := range c.Steps {
		if s.At > now {
			break
		}
		v = s.View
	}
	return v
}

// wakeRecord is what one wake of a run observed.
type wakeRecord struct {
	now      int64
	view     controlloop.View // the view as handed
	decision controlloop.Decision
	// changed describes how the loop had changed a view it was handed, this wake's or an earlier
	// one's, when the wake returned; empty when every view was as handed.
	changed string
}

// handedView is a view a run handed the loop, beside an untouched copy of it.
type handedView struct {
	at        int64
	v, intact controlloop.View
}

// subject is a case as plugintest runs it.
type subject struct {
	c      Case
	script *plugintest.Script[controlloop.Loop, controlloop.Report]
	// enforce makes a broken control-loop law end the run, for a check that reads only the base
	// laws (`blis plugins check`).
	enforce bool
	// wakes are the current run's wakes, in order.
	wakes []wakeRecord
	// handed are the views the current run handed the loop, in order. A loop may keep a view
	// (controlloop.Loop), so each is compared with its copy after every wake, and a later edit to
	// a kept view is caught too.
	handed []handedView
	// recorded is LawRecord's outcome, once read (record).
	recorded *plugintest.Outcome
}

// Subject returns c as plugintest runs it, for a check that reads only the base laws
// (plugintest.Check): a run of it that breaks a control-loop law ends with the law and the
// breach in the transcript's Ended, so the check refuses the case naming them. Check and
// TestLaws report the control-loop laws themselves. It refuses a malformed case.
func Subject(c Case) (plugintest.Subject, error) { return newSubject(c, true) }

func newSubject(c Case, enforce bool) (*subject, error) {
	if err := c.validate(); err != nil {
		return nil, err
	}
	s := &subject{c: c, enforce: enforce}
	s.script = &plugintest.Script[controlloop.Loop, controlloop.Report]{
		New: func() (*plugin.Instance[controlloop.Loop, controlloop.Report], error) {
			return controlloop.Seam.New(c.Plugin, 0, c.Settings, streams(), controlloop.Host{})
		},
		Wake:     s.wake,
		WakeCall: "Wake",
		Horizon:  c.Horizon,
	}
	return s, nil
}

// streams are the instance's random streams: the same for a purpose in every run, so fresh
// instances can be compared.
func streams() plugin.Streams {
	return plugin.StreamsFunc(func(purpose string) *rand.Rand {
		h := sha256.Sum256([]byte("controllooptest\x00" + purpose))
		return rand.New(rand.NewSource(int64(binary.BigEndian.Uint64(h[:8])))) //nolint:gosec // a scripted run's stream, not cryptographic
	})
}

func (s *subject) wake(p controlloop.Loop, now int64) (string, error) {
	v := s.c.at(now).Clone()
	intact := v.Clone()
	s.handed = append(s.handed, handedView{at: now, v: v, intact: intact})
	d, err := p.Wake(now, v)
	if err != nil {
		return "", err
	}
	// The decision is checked against the view as handed, never as the loop left it.
	r := wakeRecord{now: now, view: intact, decision: d}
	for _, h := range s.handed {
		if !reflect.DeepEqual(h.v, h.intact) {
			r.changed = fmt.Sprintf("the view handed at %d: %s", h.at, viewDiff(h.intact, h.v))
			break
		}
	}
	s.wakes = append(s.wakes, r)
	return render(d), nil
}

// render is a decision's canonical text: its actions in the order returned, then its wake.
func render(d controlloop.Decision) string {
	var b strings.Builder
	b.WriteString("actions=[")
	for i, a := range d.Actions {
		if i > 0 {
			b.WriteByte(' ')
		}
		fmt.Fprintf(&b, "%s/%s=%d", a.Pool, a.Role, a.Replicas)
	}
	b.WriteString("] wake=")
	if d.HasWake {
		fmt.Fprintf(&b, "%d", d.NextWake)
	} else {
		b.WriteString("none")
	}
	return b.String()
}

// Run drives one fresh instance through the case (plugintest.Subject).
func (s *subject) Run(order [][]int) (plugintest.Transcript, error) {
	s.wakes, s.handed = nil, nil
	tr, err := s.script.Run(order)
	if err != nil || !s.enforce || tr.Ended != "" {
		return tr, err
	}
	for _, o := range s.laws(tr) {
		if o.Verdict == plugintest.Fail {
			tr.Ended = fmt.Sprintf("control-loop law %s broken: %s", o.Law, o.Detail)
			break
		}
	}
	return tr, nil
}

// Unordered returns no group: a loop's only call is its wake (plugintest.Subject).
func (s *subject) Unordered() [][]int { return nil }

// Wakes reports that the case wakes the loop (plugintest.Subject).
func (s *subject) Wakes() bool { return true }

// viewDiff names the first list or value of the view a wake changed.
func viewDiff(handed, after controlloop.View) string {
	if len(handed.Pools) != len(after.Pools) {
		return fmt.Sprintf("it has %d pools, was handed %d", len(after.Pools), len(handed.Pools))
	}
	for i, p := range handed.Pools {
		q := after.Pools[i]
		if reflect.DeepEqual(p, q) {
			continue
		}
		if p.Name != q.Name {
			return fmt.Sprintf("pool %d is %q, was handed %q", i, q.Name, p.Name)
		}
		for j, g := range p.Roles {
			if j >= len(q.Roles) || !reflect.DeepEqual(g, q.Roles[j]) {
				return fmt.Sprintf("pool %q role %q is not as handed", p.Name, g.Role)
			}
		}
		return fmt.Sprintf("pool %q is not as handed", p.Name)
	}
	return "it is not as handed"
}
