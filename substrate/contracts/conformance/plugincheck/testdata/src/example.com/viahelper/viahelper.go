package viahelper // want package:"[)] checked[}]"

import (
	"example.com/helper"

	"github.com/inference-sim/inference-sim/sim/loops"
)

type loop struct{}

func (loop) Decide(now int64) int { return helper.Since(now) } // want Decide:"reaches example.com/deeper/deeper.go:4:16: goroutine" `dependency: example.com/helper.Since reaches example.com/deeper/deeper.go:4:16: goroutine: a go statement.*through example.com/deeper.Later`

func init() {
	loops.Seam.Register("viahelper", func() (loops.Loop, error) { return loop{}, nil }, struct{}{})
}
