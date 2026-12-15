package plugin

// Hosted is what a seam's instance interface includes when the simulator hosts the seam's
// instances on its simulated clock (#2888, hole H4). After every call into an instance, at the
// instant now of that call, the host calls Status and reads three things it needs without
// knowing the seam: the instance's one next wake, whether it holds work the run is waiting on,
// and its progress counter. Status is a read: it changes nothing in the instance, and the host
// never calls it twice for one call. Times are simulated microseconds.
//
// The host's rules for the answer, which every seam's instances meet:
//
//   - After the instance's own wake at t, a next wake is strictly after t, and so is every
//     answer for the rest of t, to its wake or to a later call at t: an instance is woken at
//     most once per instant. Before its wake at t, a call at t may answer t (a wake the
//     instance already holds for t, say), and work the call itself makes due at t runs inside
//     that call. So work one part of an instance hands another must take a positive delay; a
//     plugin whose parts hand each other work at zero delay runs it inside the call or wake
//     that made it. The host cannot tell an answer of now that is a wake already held for now
//     from one for new work a call made due at now: it keeps the one wake. So a plugin runs work
//     a call makes due at now inside that call, not at a wake it asks for at now.
//   - A next wake is never before now.
//   - The progress counter only increases, and increases whenever the instance completes or
//     advances any work; it never goes backwards.
//
// A breach ends the run with an error naming the instance.
type Hosted interface {
	Status(now int64) Status
}

// Status is a hosted instance's answer after a call (Hosted).
type Status struct {
	// NextWake is the instant at which the instance next wants to be woken; it is read only
	// when HasWake is set.
	NextWake int64
	// HasWake says the instance names a next wake. An instance that names none is not woken
	// again until a call makes it name one.
	HasWake bool
	// Held describes the work the instance holds that the run is waiting on, such as
	// "2 fetches outstanding"; empty when it holds none. A wake the instance names while it
	// holds none never keeps the run open. The host reports what it names.
	Held string
	// Progress is the instance's progress counter (Hosted).
	Progress uint64
}
