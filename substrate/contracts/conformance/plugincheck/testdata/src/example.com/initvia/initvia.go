package initvia // want package:"checked; its initializers reach .*inithelper.go:10:.*os.Setenv"

import (
	"example.com/inithelper" // want `init: importing example.com/inithelper runs initializers at program start that reach .*os.Setenv` `init: example.com/inithelper, a package of this module, has an initializer that does work`

	"github.com/inference-sim/inference-sim/sim/loops"
)

type loop struct{}

func (loop) Decide(int64) int { return len(inithelper.Table) }

func init() {
	loops.Seam.Register("initvia", func() (loops.Loop, error) { return loop{}, nil }, struct{}{})
}
