package iface // want package:"checked; its initializers reach .*iface.go:19:33: goroutine"

// iface registers through an interface, not through Seam.Register itself.

import (
	"time"

	"github.com/inference-sim/inference-sim/sim/loops"
)

type registrar interface {
	Register(string, func() (loops.Loop, error), struct{})
}

var r registrar = loops.Seam // want `init: a contracts/plugin Seam is converted to an interface`

type loop struct{}

func (loop) Decide(int64) int { go func() {}(); return time.Now().Second() } // want Decide:"reaches" `goroutine: a go statement` `clock: time.Now`

func init() {
	r.Register("iface", func() (loops.Loop, error) { return loop{}, nil }, struct{}{}) // want `init: an init function of a plugin package does nothing but call Seam.Register`
}
