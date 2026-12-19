package reflectgen // want package:"[)] checked[}]"

// reflectgen's types are its own, so their methods' effects are found during the package's
// fixpoint, after F's conversion is first scanned: F reaches C's String only if what the walk
// found then (nothing) is not kept once C.String gains its effect.

import (
	"fmt"
	"time"
)

type A struct {
	X B
	Y struct{ Z C }
}

func F() string { return fmt.Sprint(A{}) } // want F:"reaches .*time.Now"

type B struct{}

func (B) String() string { return h() } // want String:"reaches .*time.Now"

type C struct{}

func (C) String() string { return time.Now().String() } // want String:"reaches .*time.Now" `clock: time.Now`

func h() string { return time.Now().String() } // want h:"reaches .*time.Now" `clock: time.Now`
