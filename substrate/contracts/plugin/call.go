package plugin

import (
	"fmt"
	"runtime/debug"
)

// CallError is a failure inside a plugin instance: an error it returned or a panic it raised
// in one call. It names the instance and the call, so a run that ends on it says which plugin
// failed and where.
type CallError struct {
	// ID names the instance.
	ID InstanceID
	// Call names the call: "build" for the factory, "Finish", or a method of the seam's
	// interface.
	Call string
	// Err is the error the call returned or, for a panic, the panic's value as an error.
	Err error
	// Panicked says the call panicked rather than returned Err.
	Panicked bool
	// Stack is the goroutine's stack at the panic, for diagnostics; nil when the call did not
	// panic. It is not part of Error, which stays the same from run to run.
	Stack []byte
}

// Error names the instance and the call, then the failure.
func (e *CallError) Error() string {
	if e.Panicked {
		return fmt.Sprintf("plugin %s: %s panicked: %v", e.ID, e.Call, e.Err)
	}
	return fmt.Sprintf("plugin %s: %s: %v", e.ID, e.Call, e.Err)
}

// Unwrap returns Err.
func (e *CallError) Unwrap() error { return e.Err }

// Guard runs f, one call into the plugin instance id, and returns a non-nil error from it, or
// a panic raised in it, as a *CallError naming id and call. A panic never propagates: the
// simulator is a library, and a plugin's failure ends its run, not the process. A nil result
// from f is returned as nil.
func Guard(id InstanceID, call string, f func() error) (err error) {
	defer func() {
		if v := recover(); v != nil {
			perr, ok := v.(error)
			if !ok {
				perr = fmt.Errorf("%v", v)
			}
			err = &CallError{ID: id, Call: call, Err: perr, Panicked: true, Stack: debug.Stack()}
		}
	}()
	if e := f(); e != nil {
		return &CallError{ID: id, Call: call, Err: e}
	}
	return nil
}
