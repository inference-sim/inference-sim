// Package inithelper registers nothing; its initializers do work and change the host's // want package:"checked; its initializers reach .*inithelper.go:10:.*os.Setenv"
// environment: a package that imports it is refused at the import.
package inithelper

import "os"

var Table = build() // want `init: a package-level variable of a plugin package is initialized with work`

func build() map[string]int { // want build:"reaches .*os.Setenv"
	_ = os.Setenv("K", "v") // want `host environment: os.Setenv`
	return map[string]int{}
}

func init() {
	_ = os.Setenv("K", "w") // want `init: an init function of a plugin package` `host environment: os.Setenv`
}
