package goroutine // want package:"[)] checked[}]"

import (
	"context"
	"runtime"
	"sync"

	"github.com/inference-sim/inference-sim/sim/loops"
)

type loop struct{}

func (loop) Decide(int64) int { // want Decide:"reaches .*goroutine"
	var wg sync.WaitGroup
	go func() {}()                                       // want `goroutine: a go statement`
	wg.Go(func() {})                                     // want `goroutine: \(\*sync.WaitGroup\).Go starts a goroutine`
	_ = context.AfterFunc(context.Background(), wg.Wait) // want `goroutine: context.AfterFunc`
	p := new(int)
	runtime.SetFinalizer(p, func(*int) {}) // want `goroutine: runtime.SetFinalizer`
	runtime.AddCleanup(p, func(int) {}, 0) // want `goroutine: runtime.AddCleanup`
	wg.Wait()
	return 0
}

func init() {
	loops.Seam.Register("goroutine", func() (loops.Loop, error) { return loop{}, nil }, struct{}{})
}
