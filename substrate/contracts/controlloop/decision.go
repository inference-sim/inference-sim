package controlloop

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
)

// Action sets the replica count of one role of one pool: the number of the pool's pods for
// that role that are Pending, Loading or Ready. Draining pods do not count.
type Action struct {
	Pool     string
	Role     Role
	Replicas int
}

// Decision is what a loop returns from a wake: its actions, and the time it next wants to wake.
type Decision struct {
	// Actions are the replica counts the loop sets at this wake: each names a pool and role of
	// the view, at most once, with a count that is not negative. Empty when it changes nothing.
	// A count equal to the current one changes nothing.
	Actions []Action
	// NextWake is the instant of the loop's next wake, strictly after the wake's current time;
	// read only when HasWake is set.
	NextWake int64
	// HasWake says the loop names a next wake. A loop that names none is not woken again.
	HasWake bool
}

// CheckDecision checks d, a loop's answer to its wake at now with view v: every action names a
// pool of v and one of that pool's roles, at most one action names a pool and role, every count
// is not negative, and a next wake is strictly after now. A count above what the pool can hold
// is not an error: the extra pods wait Pending, as Kubernetes leaves them.
func CheckDecision(now int64, v View, d Decision) error {
	type key struct {
		pool string
		role Role
	}
	seen := map[key]int{}
	for i, a := range d.Actions {
		p, ok := v.Pool(a.Pool)
		if !ok {
			return fmt.Errorf("controlloop: action %d names pool %q, which the view does not have", i, a.Pool)
		}
		if _, ok := p.Group(a.Role); !ok {
			return fmt.Errorf("controlloop: action %d names role %q of pool %q, which the pool does not have", i, a.Role, a.Pool)
		}
		if a.Replicas < 0 {
			return fmt.Errorf("controlloop: action %d sets pool %q role %q to %d replicas; a count is not negative", i, a.Pool, a.Role, a.Replicas)
		}
		k := key{a.Pool, a.Role}
		if j, dup := seen[k]; dup {
			return fmt.Errorf("controlloop: actions %d and %d both set pool %q role %q; a wake sets each at most once", j, i, a.Pool, a.Role)
		}
		seen[k] = i
	}
	if d.HasWake && d.NextWake <= now {
		return fmt.Errorf("controlloop: the next wake at %d is not after the wake at %d", d.NextWake, now)
	}
	return nil
}

// StatusOf is the Status a loop reports after a wake that returned d (plugin.Hosted): d's next
// wake, no held work, and progress 0, since a loop holds no work the run waits on. A loop
// implements Status by returning StatusOf of its last decision, and before its first wake the
// Status that names its first wake.
func StatusOf(d Decision) plugin.Status {
	return plugin.Status{NextWake: d.NextWake, HasWake: d.HasWake}
}
