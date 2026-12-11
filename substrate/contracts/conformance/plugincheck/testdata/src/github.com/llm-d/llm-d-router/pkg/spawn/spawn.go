// Package spawn stands in for the router fork: the check stops here.
package spawn

func Spawn(f func()) { go f() }
