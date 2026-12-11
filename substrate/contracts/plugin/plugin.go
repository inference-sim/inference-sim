package plugin

import (
	"bytes"
	"errors"
	"fmt"
	"math/rand"
	"reflect"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
)

// namePattern is the form of a seam name and of a plugin name: a letter or digit, then
// letters, digits, '.', '_' or '-'. It excludes the separators of InstanceID.String, so two
// different IDs never print the same, and the simulator can name a stream after one.
var namePattern = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]*$`)

// InstanceID names one plugin instance of a run: its seam, the plugin's registered name and
// its zero-based position in the deployment's list of plugins for that seam. It depends only
// on the deployment, so it is the same in every run and replication of the same deployment.
type InstanceID struct {
	Seam     string
	Name     string
	Position int
}

// String is the ID's stable form, seam/name#position, such as "control_loops/hpa#0".
func (id InstanceID) String() string {
	return id.Seam + "/" + id.Name + "#" + strconv.Itoa(id.Position)
}

// Streams hands a plugin instance its random streams. A plugin never sees the run's seed: the
// simulator derives each stream from the seed, the instance ID and the purpose (DEV-6), and
// implements this interface over its own named streams.
//
// Stream returns the stream for a non-empty purpose, such as "jitter", positioned at its
// start. The same purpose gives the same sequence in every run of the same input, so an
// instance asks once per purpose and keeps the stream; two purposes give independent streams.
type Streams interface {
	Stream(purpose string) *rand.Rand
}

// StreamsFunc adapts a function to Streams.
type StreamsFunc func(purpose string) *rand.Rand

// Stream calls f.
func (f StreamsFunc) Stream(purpose string) *rand.Rand { return f(purpose) }

// Build is what a factory receives to build one instance. C is the seam's host context: what
// the seam's host hands every factory of the run at build time, such as the sites a store's
// nodes run on and a resolver for its peers, so an instance is complete when its factory
// returns and needs no second initialization step. A seam that hands nothing uses struct{}.
type Build[C any] struct {
	// ID names the instance being built.
	ID InstanceID
	// Settings are the bytes of the instance's settings block as the deployment gave it
	// (YAML, of which JSON is a subset), or nil when it gave none. The plugin decodes them
	// itself, strictly, and refuses an unknown key (R10); they are the factory's own copy.
	Settings []byte
	// Streams are the instance's random streams.
	Streams Streams
	// Host is the seam's host context for this run.
	Host C
}

// Factory builds one fresh instance of a plugin for a run. It returns a new value on every
// call and keeps no state between calls, so no two runs share an instance. An error refuses
// the run at start-up.
type Factory[I, C any] func(b Build[C]) (I, error)

// Finisher is what every seam's instance interface includes: Finish is called once, after
// the run's last event, and what it returns is the instance's report to the run.
type Finisher[R any] interface {
	Finish() (R, error)
}

// Registration is a plugin's name and the seam's own registration data for it. The data is
// read-only once registered: the seam keeps it as given, and neither a Validator nor a
// caller of Seam.Data may change it, or what one reads would depend on what another did.
type Registration[D any] struct {
	Name string
	Data D
}

// Validator is a seam's own check of a registration, run by Seam.Register beside the
// duplicate-name rule. It receives the new registration and the ones already made, sorted by
// name, so it can refuse a conflict between plugins (two stores bound to one engine, say). A
// non-nil error refuses the registration, which panics. It runs while the seam is locked, so
// it must not call back into the Seam.
type Validator[D any] func(r Registration[D], registered []Registration[D]) error

type entry[I, D, C any] struct {
	factory Factory[I, C]
	data    D
}

// Seam is the registry of one seam: the factories registered under its name. I is the
// seam's instance interface, R the report an instance returns from Finish, D the
// registration data a plugin attaches and C the host context its factories receive (each
// struct{} when the seam needs none). A seam declares one Seam with NewSeam and keeps it for
// the life of the program.
type Seam[I Finisher[R], R, D, C any] struct {
	name     string
	validate Validator[D]

	mu      sync.RWMutex
	entries map[string]entry[I, D, C]
	built   bool
}

// NewSeam declares a seam's registry. validate may be nil when the seam checks nothing of
// its own. It panics on a name that is empty or not of the form letters, digits, '.', '_'
// and '-' starting with a letter or digit.
func NewSeam[I Finisher[R], R, D, C any](name string, validate Validator[D]) *Seam[I, R, D, C] {
	if !namePattern.MatchString(name) {
		panic(fmt.Sprintf("plugin: seam name %q is empty or malformed; a name is letters, digits, '.', '_' and '-', starting with a letter or digit", name))
	}
	return &Seam[I, R, D, C]{name: name, validate: validate, entries: map[string]entry[I, D, C]{}}
}

// Name is the seam's name.
func (s *Seam[I, R, D, C]) Name() string { return s.name }

// Register makes a plugin's factory available under name in this seam, with the seam's
// registration data for it. A plugin's package calls it from its initializer. It panics on an
// empty or malformed name, a nil factory, a name already registered in this seam, a refusal
// by the seam's Validator, and a call after the seam's first New, whether or not that New
// built an instance: registration happens at program start, before any run, and which plugin
// wins never depends on import order.
func (s *Seam[I, R, D, C]) Register(name string, f Factory[I, C], data D) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !namePattern.MatchString(name) {
		panic(fmt.Sprintf("plugin: seam %q: plugin name %q is empty or malformed; a name is letters, digits, '.', '_' and '-', starting with a letter or digit", s.name, name))
	}
	if f == nil {
		panic(fmt.Sprintf("plugin: seam %q: plugin %q registers a nil factory", s.name, name))
	}
	if _, dup := s.entries[name]; dup {
		panic(fmt.Sprintf("plugin: seam %q: duplicate plugin %q", s.name, name))
	}
	if s.built {
		panic(fmt.Sprintf("plugin: seam %q: plugin %q registered after the seam's first New; plugins register at program start, before any run", s.name, name))
	}
	if s.validate != nil {
		if err := s.validate(Registration[D]{Name: name, Data: data}, s.registrationsLocked()); err != nil {
			panic(fmt.Sprintf("plugin: seam %q: plugin %q refused: %v", s.name, name, err))
		}
	}
	s.entries[name] = entry[I, D, C]{factory: f, data: data}
}

// Names returns the names registered in this seam, sorted.
func (s *Seam[I, R, D, C]) Names() []string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.namesLocked()
}

func (s *Seam[I, R, D, C]) namesLocked() []string {
	out := make([]string, 0, len(s.entries))
	for n := range s.entries {
		out = append(out, n)
	}
	sort.Strings(out)
	return out
}

func (s *Seam[I, R, D, C]) registrationsLocked() []Registration[D] {
	names := s.namesLocked()
	out := make([]Registration[D], len(names))
	for i, n := range names {
		out[i] = Registration[D]{Name: n, Data: s.entries[n].data}
	}
	return out
}

// Data returns the registration data of the plugin registered under name, and whether one
// is. The data is read-only (Registration).
func (s *Seam[I, R, D, C]) Data(name string) (D, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	e, ok := s.entries[name]
	return e.data, ok
}

// New builds a fresh instance of the plugin registered under name, as the plugin at position
// in the deployment's list for this seam, with its settings, its random streams and the
// seam's host context for the run. It
// refuses, with an error, a name the seam does not have (listing the names it has), a
// negative position and nil streams. An error or a panic from the factory, and a factory
// that returns no instance (a nil interface, or a nil pointer, map, slice, func or channel
// inside one), are returned as a *CallError naming the instance and the call
// "build".
func (s *Seam[I, R, D, C]) New(name string, position int, settings []byte, streams Streams, host C) (*Instance[I, R], error) {
	s.mu.Lock()
	e, ok := s.entries[name]
	s.built = true
	names := s.namesLocked()
	s.mu.Unlock()
	if !ok {
		return nil, fmt.Errorf("plugin: seam %q has no plugin %q; registered plugins are [%s]", s.name, name, strings.Join(names, ", "))
	}
	id := InstanceID{Seam: s.name, Name: name, Position: position}
	if position < 0 {
		return nil, fmt.Errorf("plugin %s: position %d is negative; it is the plugin's index in the deployment's list", id, position)
	}
	if streams == nil {
		return nil, fmt.Errorf("plugin %s: no random streams", id)
	}
	var p I
	err := Guard(id, "build", func() error {
		var err error
		p, err = e.factory(Build[C]{ID: id, Settings: bytes.Clone(settings), Streams: streams, Host: host})
		if err == nil && isNil(p) {
			err = errors.New("the factory returned no instance")
		}
		return err
	})
	if err != nil {
		return nil, err
	}
	return &Instance[I, R]{id: id, plugin: p, pkg: factoryPackage(e.factory)}, nil
}

// Instance is one plugin instance of one run, as a seam's host holds it. The host makes every
// call into the plugin through Call and ends it with Finish, so a failure inside the plugin
// reaches the run as an error naming the instance and the call.
type Instance[I Finisher[R], R any] struct {
	id       InstanceID
	plugin   I
	pkg      string
	finished bool
}

// ID is the instance's ID.
func (in *Instance[I, R]) ID() InstanceID { return in.id }

// Call runs f on the plugin through Guard, naming the call by call (a method of the seam's
// interface, such as "Decide"). A host passes results out of f through its closure. A call
// after Finish is refused.
func (in *Instance[I, R]) Call(call string, f func(p I) error) error {
	if in.finished {
		return &CallError{ID: in.id, Call: call, Err: errors.New("the instance is already finished")}
	}
	return Guard(in.id, call, func() error { return f(in.plugin) })
}

// Finish finishes the instance, after its run's last event, and returns its report. It calls
// the plugin's Finish once, even when that call fails: a second call is refused, and so is
// every later Call. An error
// or a panic from the plugin is returned as a *CallError naming the call "Finish".
func (in *Instance[I, R]) Finish() (R, error) {
	var r R
	if in.finished {
		return r, &CallError{ID: in.id, Call: "Finish", Err: errors.New("the instance is already finished")}
	}
	in.finished = true
	err := Guard(in.id, "Finish", func() error {
		var err error
		r, err = in.plugin.Finish()
		return err
	})
	return r, err
}

// isNil reports whether v is a nil interface or holds a nil pointer, map, slice, func,
// channel or interface: a factory that returns one has built nothing a host can call.
func isNil(v any) bool {
	if v == nil {
		return true
	}
	switch r := reflect.ValueOf(v); r.Kind() {
	case reflect.Pointer, reflect.Map, reflect.Slice, reflect.Func, reflect.Chan, reflect.Interface:
		return r.IsNil()
	}
	return false
}
