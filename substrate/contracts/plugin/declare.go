package plugin

import (
	"fmt"
	"sort"
	"sync"
)

// Carried is a seam as the binary's list of seams reads it: its name and the names of the
// plugins registered under it. *Seam implements it.
type Carried interface {
	Name() string
	Names() []string
}

// declared is the binary's list of seams, by name (#2888 H5). It is the one registry this
// package keeps: the seams a binary carries, so `blis plugins` can list them. A Seam is still a
// value; one that is never declared is not listed, and a test may declare none.
var declared = struct {
	mu    sync.Mutex
	seams map[string]Carried
}{seams: map[string]Carried{}}

// Declare adds a seam to the binary's list of seams, which `blis plugins` reads to list the
// plugins a binary carries and to run each seam's suite. A seam's contract package calls it
// once, from its initializer, for the Seam it declares; a plugin never calls it. It panics on
// a nil seam, a seam whose name is empty or malformed, and a second seam of a name already
// declared, so the list never depends on import order.
func Declare(s Carried) {
	if s == nil || isNil(s) {
		panic("plugin: Declare of a nil seam")
	}
	name := s.Name()
	if !namePattern.MatchString(name) {
		panic(fmt.Sprintf("plugin: Declare: seam name %q is empty or malformed", name))
	}
	declared.mu.Lock()
	defer declared.mu.Unlock()
	if _, dup := declared.seams[name]; dup {
		panic(fmt.Sprintf("plugin: Declare: seam %q is already declared", name))
	}
	declared.seams[name] = s
}

// Declared returns the declared seams, sorted by name.
func Declared() []Carried {
	declared.mu.Lock()
	defer declared.mu.Unlock()
	names := make([]string, 0, len(declared.seams))
	for n := range declared.seams {
		names = append(names, n)
	}
	sort.Strings(names)
	out := make([]Carried, len(names))
	for i, n := range names {
		out[i] = declared.seams[n]
	}
	return out
}
