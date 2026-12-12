package plugintest

import (
	"fmt"
	"sync"
)

// Case is one script of a seam's suite, with the options it is checked under.
type Case struct {
	// Name names the case within the suite; unique in it.
	Name    string
	Subject Subject
	Options Options
}

// Suite is a seam's conformance suite as a plugin binary runs it (`blis plugins check`): the
// cases it checks for the plugin registered under the seam as name. An error is a plugin the
// suite cannot build cases for.
type Suite func(name string) ([]Case, error)

var suites = struct {
	mu sync.Mutex
	m  map[string]Suite
}{m: map[string]Suite{}}

// RegisterSuite makes s the suite of the seam named seam, for `blis plugins check`. A seam's
// suite package calls it once, from its initializer; it ships with the seam's contract (#2888
// H5). It panics on an empty seam name, a nil suite and a second suite for one seam.
func RegisterSuite(seam string, s Suite) {
	if seam == "" || s == nil {
		panic("plugintest: RegisterSuite needs a seam name and a suite")
	}
	suites.mu.Lock()
	defer suites.mu.Unlock()
	if _, dup := suites.m[seam]; dup {
		panic(fmt.Sprintf("plugintest: seam %q already has a suite", seam))
	}
	suites.m[seam] = s
}

// SuiteOf returns the suite registered for seam, and whether one is.
func SuiteOf(seam string) (Suite, bool) {
	suites.mu.Lock()
	defer suites.mu.Unlock()
	s, ok := suites.m[seam]
	return s, ok
}
