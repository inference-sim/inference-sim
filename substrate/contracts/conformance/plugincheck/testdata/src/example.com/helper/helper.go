// Package helper is a dependency of plugins, judged function by function.
package helper

import (
	"time"

	"example.com/deeper"
)

func Since(int64) int { deeper.Later(); return time.Now().Second() }

// Pure reaches nothing refused, so a plugin may call it although Since is in its package.
func Pure(n int) int { return n + 1 }

// Clock's String reads the wall clock: a Clock converted to an interface can be asked for it.
type Clock struct{}

func (Clock) String() string { return time.Now().String() }
