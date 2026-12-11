package initwork // want package:"[)] checked[}]"

import (
	"strings"

	"github.com/inference-sim/inference-sim/sim/loops"
)

type loop struct{}

func (loop) Decide(int64) int { return len(table) }

var table = strings.Repeat("x", 3) // want `init: a package-level variable of a plugin package is initialized with work`

var built = func() int { return 1 }() // want `init: a package-level variable`

func factory() (loops.Loop, error) { return loop{}, nil }

func init() {
	table += "y" // want `init: an init function of a plugin package does nothing but call Seam.Register`
	loops.Seam.Register("initwork", factory, struct{}{})
	loops.Seam.Register(strings.ToLower("X"), factory, struct{}{}) // want `init: an init function`
}

var later = func() { loops.Seam.Register("lit", factory, struct{}{}) } // want `init: Seam.Register is called only as a statement of an init function`

var register = loops.Seam.Register // want `init: Seam.Register is taken as a value`

func Late() {
	loops.Seam.Register("late", factory, struct{}{}) // want `init: Seam.Register is called only as a statement of an init function`
}
