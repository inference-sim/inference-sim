package cluster

// The plugin host (#2888 H4): hosts plugin instances, built through the registration contract
// of substrate/contracts/plugin (H1), on the cluster's simulated clock. It is the same for every
// seam: a seam states its wake class and where its senders sit (PluginSeam), hands the host each
// instance it built (HostPlugin) with the function that runs the instance's wake, and makes its
// other calls into the instance through HostedPlugin.Call. The host never looks inside an
// instance: after every call into one it asks that instance, and only that instance, for its
// Status (its one next wake, the work it holds, its progress counter) and schedules the wake.
//
// The rules it holds:
//
//   - Senders. Each instance sends as a sender of its own (DEV-2). A seam places its senders
//     after one built-in sender; the instances placed after the same sender are ordered by seam
//     name, then by position in the deployment's list, never by the order they were hosted in.
//   - Next wake. After an instance's own wake at t, every answer for the rest of t is strictly
//     after t: an instance is woken at most once per instant, and a second wake at t is refused,
//     naming the instance. After any other call at now, an answer is no earlier than now; a wake
//     the instance already holds for now is kept, so it is woken once at now.
//   - Held work. A wake named while the instance holds no work the run waits on is a daemon wake:
//     it never keeps the run open, as the router's background loops do not.
//   - Horizon. A wake past the horizon is not scheduled. Work an instance still holds when the run
//     ends is reported (ClusterSimulator.PluginsHeldAtEnd), not failed, as long as it names a
//     wake; a run that goes quiescent before its horizon while an instance holds work and names
//     no wake fails with sim.ErrNoProgress, naming the instance and the work (as SIM-7 does for
//     an engine).
//   - Wake guard. Past a bound (SetPluginWakeGuard, DefaultPluginWakeGuard) of consecutive wakes
//     at which an instance holds work, returns no action and does not advance its progress
//     counter, the run fails with sim.ErrNoProgress, naming the instance and its last wake.
//   - Progress counter. A counter that goes backwards is refused.
//   - Seam rules. A seam may add a rule of its own on every Status (HostedPlugin.CheckStatus),
//     and may stop an instance for the rest of the run (HostedPlugin.Retire), after which it is
//     never woken and its Status is not read.
//   - Failures. Every call goes through plugin.Instance.Call, so an error or a panic in the
//     plugin ends the run with an error naming the instance and the call, never the process.
//
// With no instance hosted the cluster has no host: no sender, no event and no check is added.

import (
	"errors"
	"fmt"
	"sort"

	"github.com/sirupsen/logrus"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
)

// SenderPlacement is where a seam's senders sit in the cluster event order: right after one
// built-in sender, and before the next.
type SenderPlacement int

const (
	// SendersAfterLifecycle places the senders after the placement and lifecycle controller's.
	SendersAfterLifecycle SenderPlacement = iota
	// SendersAfterWorkload places them after the workload generator's.
	SendersAfterWorkload
	// SendersAfterRouter places them after the embedded router's.
	SendersAfterRouter
	// SendersAfterKVConnector places them after the P/D KV connector's.
	SendersAfterKVConnector
	// SendersAfterAutoscaler places them after the built-in autoscaler's, as the control-loop
	// (#2826) and KV-store (#2898) seams do.
	SendersAfterAutoscaler
)

// anchor is the built-in sender the placement follows.
func (p SenderPlacement) anchor() (senderID, bool) {
	switch p {
	case SendersAfterLifecycle:
		return senderLifecycle, true
	case SendersAfterWorkload:
		return senderWorkload, true
	case SendersAfterRouter:
		return senderRouter, true
	case SendersAfterKVConnector:
		return senderKVConnector, true
	case SendersAfterAutoscaler:
		return senderAutoscaler, true
	}
	return 0, false
}

// PluginSeam is what a seam's contract states for the host: its name, the event class of its
// instances' wakes (a class of "Classes of cluster events", cluster_event.go, or one the seam's
// contract adds with its reason), the name of the call a wake makes, and where its senders sit.
// Every instance of one seam is hosted with the same PluginSeam.
type PluginSeam struct {
	// Name is the seam's name, as its plugin.Seam has it; every instance hosted under it has
	// this seam in its ID.
	Name string
	// WakeClass is the cluster event class of the seam's wakes: 8 for a control loop's, which
	// runs in the scaling-tick class (#2826), for example.
	WakeClass int
	// WakeCall names the call a wake makes into the instance (a method of the seam's interface,
	// such as "Wake"), in a failure's message.
	WakeCall string
	// Senders is where the seam's senders sit.
	Senders SenderPlacement
}

// DefaultPluginWakeGuard is the wake guard's bound when SetPluginWakeGuard has not set one: the
// consecutive wakes at which an instance holds work, returns no action and does not advance its
// progress counter, past which the run fails. As sim.DefaultStallSteps is for an engine, it is
// far above any legitimate pattern: a million polls of a 1 ms timer is about 17 minutes of
// simulated time with nothing completed or advanced.
const DefaultPluginWakeGuard = 1_000_000

// Hostable is the instance interface the host needs: a seam's instance interface includes
// plugin.Finisher (H1) and plugin.Hosted (H4).
type Hostable[R any] interface {
	plugin.Finisher[R]
	plugin.Hosted
}

// WakeFunc runs one wake of a hosted instance at now: the seam's own wake (build what the plugin
// is handed, call it through hp.Call, carry out what it returned through hp.Send). It reports
// whether the plugin returned any action, which the wake guard reads. The host reads the
// instance's Status once, when the wake returns; a call through hp.Call inside the wake does not
// read it.
type WakeFunc[I Hostable[R], R any] func(hp *HostedPlugin[I, R], now int64) (acted bool, err error)

// HostedPlugin is one instance as the host holds it. A seam makes every call into the instance
// through Call and sends the instance's events through Send.
type HostedPlugin[I Hostable[R], R any] struct {
	slot *pluginSlot
	in   *plugin.Instance[I, R]
}

// PluginHeldWork is work a hosted instance still held when its run ended, at its horizon or with
// its next wake past it: reported, not failed.
type PluginHeldWork struct {
	// ID names the instance.
	ID plugin.InstanceID
	// Held is the instance's own description of the work.
	Held string
	// NextWake is the wake the instance named, past the horizon; read only when HasWake is set.
	NextWake int64
	// HasWake says the instance named a next wake.
	HasWake bool
}

// pluginHost is the cluster's plugin host; nil when no instance is hosted.
type pluginHost struct {
	cs    *ClusterSimulator
	seams map[string]PluginSeam
	ids   map[plugin.InstanceID]bool
	// positions are the hosted instances by seam and position: one each, so the sender order
	// (seam name, then position) never depends on the order they were hosted in.
	positions map[seamPosition]plugin.InstanceID
	// slots are the hosted instances, in the order they were hosted until start, then in sender
	// order.
	slots   []*pluginSlot
	started bool
	guard   int
	// err is the first failure of the run; the event loop ends the run on it.
	err error
}

// seamPosition is an instance's place in its seam's list.
type seamPosition struct {
	seam     string
	position int
}

// pluginSlot is the host's record of one instance.
type pluginSlot struct {
	h      *pluginHost
	id     plugin.InstanceID
	seam   PluginSeam
	sender eventSender
	// status reads the instance's Status through plugin.Instance.Call.
	status func(now int64) (plugin.Status, error)
	// wake runs one wake (the seam's WakeFunc).
	wake func(now int64) (bool, error)

	st          plugin.Status    // the last Status read
	pending     *pluginWakeEvent // the queued wake; nil when none is queued
	pastHorizon bool             // st names a wake past the horizon, which is not queued
	woken       bool             // the instance has been woken, at wokenAt
	wokenAt     int64
	inWake      bool // a wake is running: Call does not read Status
	// retired says the seam stopped the instance (HostedPlugin.Retire): it is never woken again
	// and its Status is read no more.
	retired bool
	// check is the seam's own rule on every Status the host reads (HostedPlugin.CheckStatus); nil
	// for none.
	check func(call string, now int64, st plugin.Status) error
	// frozen counts consecutive wakes with held work, no action and no progress since the
	// wake before (progressAtWake).
	frozen         int
	progressAtWake uint64
}

// HostPlugin hosts in, an instance of seam built through the seam's plugin.Seam, on cs's clock,
// with wake running its wakes. It must be called before Run. It refuses a nil instance or wake
// function, an instance whose seam is not seam.Name, a seam with no wake call or an unknown
// placement, a seam hosted before with a different PluginSeam, and an instance ID hosted twice.
// The instance's sender is assigned when the run starts, from every instance hosted by then.
func HostPlugin[I Hostable[R], R any](cs *ClusterSimulator, seam PluginSeam, in *plugin.Instance[I, R], wake WakeFunc[I, R]) (*HostedPlugin[I, R], error) {
	if cs.hasRun {
		return nil, errors.New("HostPlugin: the run has already started; plugins are hosted before Run")
	}
	if in == nil || wake == nil {
		return nil, fmt.Errorf("HostPlugin: seam %q: a hosted plugin needs an instance and a wake function", seam.Name)
	}
	id := in.ID()
	if id.Seam != seam.Name {
		return nil, fmt.Errorf("HostPlugin: plugin %s is an instance of seam %q, not of seam %q", id, id.Seam, seam.Name)
	}
	if seam.WakeCall == "" {
		return nil, fmt.Errorf("HostPlugin: seam %q names no wake call", seam.Name)
	}
	if _, ok := seam.Senders.anchor(); !ok {
		return nil, fmt.Errorf("HostPlugin: seam %q: unknown sender placement %d", seam.Name, seam.Senders)
	}
	h := cs.plugins
	if h == nil {
		h = &pluginHost{cs: cs, seams: map[string]PluginSeam{}, ids: map[plugin.InstanceID]bool{}, positions: map[seamPosition]plugin.InstanceID{}}
	}
	if prev, ok := h.seams[seam.Name]; ok && prev != seam {
		return nil, fmt.Errorf("HostPlugin: seam %q is hosted as %+v and as %+v; a seam states one wake class, wake call and sender placement", seam.Name, prev, seam)
	}
	if h.ids[id] {
		return nil, fmt.Errorf("HostPlugin: plugin %s is hosted twice", id)
	}
	at := seamPosition{seam.Name, id.Position}
	if prev, ok := h.positions[at]; ok {
		return nil, fmt.Errorf("HostPlugin: plugins %s and %s both sit at position %d of seam %q; a position is the plugin's index in the deployment's list, so one instance holds it",
			prev, id, id.Position, seam.Name)
	}
	hp := &HostedPlugin[I, R]{in: in}
	s := &pluginSlot{h: h, id: id, seam: seam}
	s.status = func(now int64) (plugin.Status, error) {
		var st plugin.Status
		err := in.Call("Status", func(p I) error {
			st = p.Status(now)
			return nil
		})
		return st, err
	}
	s.wake = func(now int64) (bool, error) { return wake(hp, now) }
	hp.slot = s
	h.seams[seam.Name] = seam
	h.ids[id] = true
	h.positions[at] = id
	h.slots = append(h.slots, s)
	cs.plugins = h
	return hp, nil
}

// PluginStreams is the random streams of a plugin instance under the run's seed (H1's
// plugin.Streams): the stream for a purpose is sim.NewStream's stream named by the component
// "plugin/" + the instance's ID and that purpose (DEV-6), so a plugin never sees the seed, and
// two instances, or two purposes, never share a stream. A purpose that is empty or holds a NUL
// byte panics, as sim.NewStream does; inside a plugin call that is the call's failure.
func PluginStreams(seed int64, id plugin.InstanceID) plugin.Streams {
	return sim.Streams{Seed: seed, Component: "plugin/" + id.String()}
}

// SetPluginWakeGuard sets the wake guard's bound (DefaultPluginWakeGuard when n <= 0). It must
// be called before Run.
func (cs *ClusterSimulator) SetPluginWakeGuard(n int) {
	if cs.hasRun {
		panic("ClusterSimulator: SetPluginWakeGuard must be called before Run()")
	}
	cs.pluginWakeGuard = n
}

// PluginsHeldAtEnd is the work hosted instances still held when the run ended, in sender order;
// nil when none held any. It is set by Run.
func (cs *ClusterSimulator) PluginsHeldAtEnd() []PluginHeldWork {
	return append([]PluginHeldWork(nil), cs.pluginsHeld...)
}

// ID is the instance's ID.
func (hp *HostedPlugin[I, R]) ID() plugin.InstanceID { return hp.slot.id }

// Instance is the instance, for the seam to finish once its run has ended (plugin.Instance.Finish).
func (hp *HostedPlugin[I, R]) Instance() *plugin.Instance[I, R] { return hp.in }

// Call makes one call into the instance during the run, at the cluster's clock: f runs on the
// plugin through plugin.Instance.Call, then, outside a wake, the host reads the instance's Status
// and schedules its next wake. A failure, the plugin's or a breach of the host's rules, ends the
// run, and Call returns it; so does a call before the run started, which Run then returns; once the run has failed, Call returns that failure without calling
// the plugin.
func (hp *HostedPlugin[I, R]) Call(call string, f func(p I) error) error {
	h := hp.slot.h
	if h.err != nil {
		return h.err
	}
	if !h.started {
		return h.fail(&plugin.CallError{ID: hp.slot.id, Call: call, Err: errors.New("called before the run started")})
	}
	if err := hp.in.Call(call, f); err != nil {
		return h.fail(err)
	}
	if hp.slot.inWake {
		return nil
	}
	return h.after(hp.slot, call, h.cs.clock)
}

// Send queues ev, an event of the seam's for this instance (an action, say), with the instance
// as its sender. It panics before the run starts and on an event before the clock (INV-3).
func (hp *HostedPlugin[I, R]) Send(ev ClusterEvent) {
	h := hp.slot.h
	if !h.started {
		panic(fmt.Sprintf("HostedPlugin.Send: plugin %s sends before the run started", hp.slot.id))
	}
	if ev.Timestamp() < h.cs.clock {
		panic(fmt.Sprintf("HostedPlugin.Send: plugin %s: event at %d µs is before the clock %d µs (INV-3)", hp.slot.id, ev.Timestamp(), h.cs.clock))
	}
	h.cs.schedule(ev, &hp.slot.sender)
}

// Retire stops the instance for the rest of the run, as its seam's rule asks (a control loop
// once its run has no request work left, #2826 H2): its queued wake is cancelled, it is never
// woken again, and the host reads its Status no more. A wake that retires its instance ends
// without the Status read that follows a wake. Retiring is final.
func (hp *HostedPlugin[I, R]) Retire() {
	s := hp.slot
	if s.retired {
		return
	}
	s.retired = true
	if s.pending != nil {
		s.pending.cancel(s.h.cs)
		s.pending = nil
	}
	s.pastHorizon = false
	s.st.HasWake = false
}

// CheckStatus adds the seam's own rule to the host's rules on every Status the instance gives:
// f is called with the call the Status follows ("the run's start", the wake call, or another
// call's name), the instant and the Status, after the host's own checks; an error is a breach,
// which ends the run with an error naming the instance, as the host's own are. It must be set
// before Run, so the Status at the run's start is checked too.
func (hp *HostedPlugin[I, R]) CheckStatus(f func(call string, now int64, st plugin.Status) error) {
	if hp.slot.h.started {
		panic(fmt.Sprintf("HostedPlugin.CheckStatus: plugin %s: a seam's rule is set before Run", hp.slot.id))
	}
	hp.slot.check = f
}

// start assigns the senders and asks every instance, in sender order, for its first Status at
// the run's start.
func (h *pluginHost) start() error {
	if h.err != nil { // a call before the run started
		return h.err
	}
	h.guard = h.cs.pluginWakeGuard
	if h.guard <= 0 {
		h.guard = DefaultPluginWakeGuard
	}
	sort.SliceStable(h.slots, func(i, j int) bool {
		a, b := h.slots[i], h.slots[j]
		if a.seam.Senders != b.seam.Senders {
			return a.seam.Senders < b.seam.Senders
		}
		if a.seam.Name != b.seam.Name {
			return a.seam.Name < b.seam.Name
		}
		return a.id.Position < b.id.Position
	})
	next := map[SenderPlacement]senderID{}
	for _, s := range h.slots {
		anchor, _ := s.seam.Senders.anchor()
		k := next[s.seam.Senders] + 1
		if k >= senderSlot {
			return fmt.Errorf("plugin %s: more than %d plugin instances placed after one sender", s.id, senderSlot-1)
		}
		next[s.seam.Senders] = k
		s.sender = eventSender{id: anchor + k}
	}
	h.started = true
	for _, s := range h.slots {
		if err := h.after(s, "the run's start", h.cs.clock); err != nil {
			return err
		}
		s.progressAtWake = s.st.Progress
	}
	return nil
}

// fail records the run's first failure and returns it.
func (h *pluginHost) fail(err error) error {
	if h.err == nil {
		h.err = err
	}
	return h.err
}

// after reads s's Status after the call named call at now, holds it to the rules and schedules
// the next wake.
func (h *pluginHost) after(s *pluginSlot, call string, now int64) error {
	if s.retired {
		return nil
	}
	st, err := s.status(now)
	if err != nil {
		return h.fail(err)
	}
	breach := func(format string, a ...any) error {
		return h.fail(&plugin.CallError{ID: s.id, Call: "Status",
			Err: fmt.Errorf("after %s at %d µs: "+format, append([]any{call, now}, a...)...)})
	}
	if st.Progress < s.st.Progress {
		return breach("the progress counter went backwards, from %d to %d; it only increases", s.st.Progress, st.Progress)
	}
	if st.HasWake {
		if st.NextWake < now {
			return breach("asked to be woken at %d µs, before now (INV-3)", st.NextWake)
		}
		if st.NextWake == now && s.woken && s.wokenAt == now {
			return breach("asked to be woken again at %d µs, the instant of its own wake; an instance is woken at most once per instant, "+
				"so work its parts hand each other at zero delay runs inside the call or wake that made it (#2888 H4)", now)
		}
	}
	if s.check != nil {
		if err := s.check(call, now, st); err != nil {
			return breach("%v", err)
		}
	}
	s.st = st
	h.reschedule(s)
	return nil
}

// reschedule queues the wake s.st names: it keeps a queued wake at the same instant (marking it
// daemon or not by the held work), replaces one at another instant, and queues none past the
// horizon.
func (h *pluginHost) reschedule(s *pluginSlot) {
	daemon := s.st.Held == ""
	want := s.st.HasWake && s.st.NextWake <= h.cs.config.Horizon
	s.pastHorizon = s.st.HasWake && !want
	if p := s.pending; p != nil {
		if want && p.at == s.st.NextWake {
			p.setDaemon(h.cs, daemon)
			return
		}
		p.cancel(h.cs)
		s.pending = nil
	}
	if !want {
		return
	}
	ev := &pluginWakeEvent{at: s.st.NextWake, slot: s}
	ev.setDaemon(h.cs, daemon)
	h.cs.schedule(ev, &s.sender)
	s.pending = ev
}

// wake runs s's wake at at, then reads its Status and applies the wake guard.
func (h *pluginHost) wake(s *pluginSlot, at int64) {
	if h.err != nil {
		return
	}
	s.woken, s.wokenAt = true, at
	s.inWake = true
	acted, err := s.wake(at)
	s.inWake = false
	if err != nil {
		var ce *plugin.CallError
		if !errors.As(err, &ce) {
			err = &plugin.CallError{ID: s.id, Call: s.seam.WakeCall, Err: err}
		}
		_ = h.fail(err) // the event loop ends the run on h.err
		return
	}
	if h.err != nil { // a call inside the wake failed and the seam's WakeFunc dropped the error
		return
	}
	if err := h.after(s, s.seam.WakeCall, at); err != nil {
		return
	}
	if s.st.Held != "" && !acted && s.st.Progress == s.progressAtWake {
		s.frozen++
	} else {
		s.frozen = 0
	}
	s.progressAtWake = s.st.Progress
	if s.frozen > h.guard {
		_ = h.fail(fmt.Errorf("plugin %s: %w: wake guard: %d wakes in a row, the last at %d µs, held work (%s), returned no action and left the progress counter at %d",
			s.id, sim.ErrNoProgress, s.frozen, at, s.st.Held, s.st.Progress))
	}
}

// quiescent is the check of a run that ended before its horizon: an instance that holds work and
// names no wake has nothing that will move it, so the run has no result (SIM-7).
func (h *pluginHost) quiescent(now int64) error {
	for _, s := range h.slots {
		if s.st.Held != "" && !s.st.HasWake {
			return fmt.Errorf("plugin %s: %w: the run went quiescent at %d µs, before its horizon, while the plugin holds work the run is waiting on (%s) and names no wake",
				s.id, sim.ErrNoProgress, now, s.st.Held)
		}
	}
	return nil
}

// holdsWork reports, for ClusterSimulator.waitsPastHorizon, whether an instance holds work. It
// is asked only after the run drained before its horizon and quiescent passed, so every instance
// that holds work names a wake, and a queued wake would have kept the run open: the wake is past
// the horizon, and the work waits past it.
func (h *pluginHost) holdsWork() bool {
	for _, s := range h.slots {
		if s.st.Held != "" {
			return true
		}
	}
	return false
}

// heldAtEnd is the work the instances hold at the run's end, in sender order.
func (h *pluginHost) heldAtEnd() []PluginHeldWork {
	var out []PluginHeldWork
	for _, s := range h.slots {
		if s.st.Held == "" {
			continue
		}
		out = append(out, PluginHeldWork{ID: s.id, Held: s.st.Held, NextWake: s.st.NextWake, HasWake: s.st.HasWake})
		logrus.Infof("[cluster] plugin %s holds work at the end of the run: %s", s.id, s.st.Held)
	}
	return out
}

// pluginWakeEvent is one queued wake of a hosted instance, in its seam's wake class, sent by the
// instance. A wake the instance has since replaced is cancelled and does nothing; a daemon wake
// (and a cancelled one) never keeps the run open (daemonQueued).
type pluginWakeEvent struct {
	at        int64
	slot      *pluginSlot
	daemon    bool
	cancelled bool
}

func (e *pluginWakeEvent) Timestamp() int64 { return e.at }
func (e *pluginWakeEvent) Priority() int    { return e.slot.seam.WakeClass }

// Execute wakes the instance, unless the wake was replaced.
func (e *pluginWakeEvent) Execute(cs *ClusterSimulator) {
	if e.daemon {
		cs.daemonQueued--
	}
	if e.cancelled {
		return
	}
	e.slot.pending = nil
	cs.plugins.wake(e.slot, e.at)
}

// setDaemon marks the queued wake as a daemon wake or not, keeping cs.daemonQueued in step.
func (e *pluginWakeEvent) setDaemon(cs *ClusterSimulator, daemon bool) {
	if e.daemon == daemon {
		return
	}
	e.daemon = daemon
	if daemon {
		cs.daemonQueued++
	} else {
		cs.daemonQueued--
	}
}

// cancel makes the queued wake do nothing; it stays in the queue until its time as a daemon
// event, so it keeps nothing open.
func (e *pluginWakeEvent) cancel(cs *ClusterSimulator) {
	e.cancelled = true
	e.setDaemon(cs, true)
}

// isDaemon reports an event that does not keep the run open: a daemon gateway callback or a
// daemon (or cancelled) plugin wake.
func isDaemon(ev ClusterEvent) bool {
	switch e := ev.(type) {
	case *CallbackEvent:
		return e.daemon
	case *pluginWakeEvent:
		return e.daemon
	}
	return false
}
