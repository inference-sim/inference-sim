package convert // want package:"[)] checked[}]"

import (
	"fmt"
	"os"

	"example.com/helper"
	"github.com/inference-sim/inference-sim/sim/loops"
)

type loop struct{}

func show[T fmt.Stringer](t T) string { return t.String() }

func (loop) Decide(int64) int { // want Decide:"reaches .*time.Now"
	fmt.Fprintln(os.Stderr, helper.Clock{})        // want `dependency: converting example.com/helper.Clock to an interface .*time.Now`
	return len(show[helper.Clock](helper.Clock{})) // want `dependency: the type argument example.com/helper.Clock .*time.Now`
}

func init() {
	loops.Seam.Register("convert", func() (loops.Loop, error) { return loop{}, nil }, struct{}{})
}
