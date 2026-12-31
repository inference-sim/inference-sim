// Package reflectdep is a dependency of plugins whose types have methods that fmt and
// encoding/json call through reflection on a value's fields, elements, keys and pointees.
package reflectdep

import "time"

// Stamp's String reads the wall clock.
type Stamp struct{}

func (Stamp) String() string { return time.Now().String() }

// Spawn's MarshalJSON starts a goroutine.
type Spawn struct{}

func (Spawn) MarshalJSON() ([]byte, error) { go func() {}(); return []byte("{}"), nil }

// Key's MarshalText, which fmt and encoding/json call on a map key, reads the wall clock.
type Key struct{}

func (Key) MarshalText() ([]byte, error) { return []byte(time.Now().String()), nil }

// Into's UnmarshalJSON has a pointer receiver: encoding/json calls it on the value it makes for a
// nil pointer field.
type Into struct{}

func (*Into) UnmarshalJSON([]byte) error { time.Sleep(0); return nil }

// Clean's methods reach nothing refused.
type Clean struct{ N int }

func (Clean) String() string { return "clean" }

func (Clean) MarshalText() ([]byte, error) { return []byte("clean"), nil }

func (*Clean) UnmarshalJSON([]byte) error { return nil }

// Fill reads the wall clock, but no reflection of the standard library calls a method of that
// name: only a caller naming it would.
type Fill struct{}

func (*Fill) Fill() int64 { return time.Now().Unix() }

// Late's String, with a pointer receiver, reads the wall clock.
type Late struct{}

func (*Late) String() string { return time.Now().String() }

// Layout's Format is not fmt.Formatter's: no reflection calls it.
type Layout struct{}

func (Layout) Format(layout string) string { return time.Now().Format(layout) }

// Zero's IsZero, which encoding/json calls for an omitzero field, reads the wall clock.
type Zero struct{ N int }

func (Zero) IsZero() bool { return time.Now().IsZero() }

// inner is unexported, with an exported field whose String reads the wall clock.
type inner struct{ S Stamp }

// Outer embeds inner: inner's exported fields are reachable as Outer's.
type Outer struct{ inner }

// Box is generic: Box[Stamp]'s field X is a Stamp.
type Box[T any] struct{ X T }
