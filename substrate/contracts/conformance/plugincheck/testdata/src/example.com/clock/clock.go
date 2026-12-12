package clock // want package:"[)] checked[}]"

import (
	"context"
	"time"

	"github.com/inference-sim/inference-sim/sim/loops"
)

type loop struct{}

func (loop) Decide(int64) int { // want Decide:"reaches .*time.Now"
	_ = time.Now()                                                           // want `clock: time.Now reads or waits on the wall clock`
	f := time.Since                                                          // want `clock: time.Since`
	ctx, cancel := context.WithTimeout(context.Background(), f(time.Time{})) // want `clock: context.WithTimeout`
	defer cancel()
	<-time.After(time.Millisecond) // want `clock: time.After`
	return len(ctx.Err().Error())
}

func init() {
	loops.Seam.Register("clock", func() (loops.Loop, error) { return loop{}, nil }, struct{}{})
}
