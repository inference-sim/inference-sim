package unchecked // want package:"[)] checked[}]" `unchecked code: unchecked.s is not Go source`

import (
	"reflect"
	_ "unsafe" // for go:linkname

	"github.com/inference-sim/inference-sim/sim/loops"
)

//go:linkname nanotime runtime.nanotime // want `unchecked code: a //go:linkname directive`
func nanotime() int64 // want nanotime:"reaches .*bound by //go:linkname" `unchecked code: nanotime is declared without a body`

func add(a, b int64) int64 // want `unchecked code: add is declared without a body`

type loop struct{}

func (loop) Decide(int64) int { // want Decide:"reaches"
	m := reflect.ValueOf(loop{}).MethodByName("Decide") // want `unchecked call: \(reflect.Value\).MethodByName`
	_ = m.Call(nil)                                     // want `unchecked call: \(reflect.Value\).Call`
	return int(nanotime() + add(1, 2))
}

func init() {
	loops.Seam.Register("unchecked", func() (loops.Loop, error) { return loop{}, nil }, struct{}{})
}
