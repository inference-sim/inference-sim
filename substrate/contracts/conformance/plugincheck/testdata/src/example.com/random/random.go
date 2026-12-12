package random // want package:"[)] checked[}]"

import (
	crand "crypto/rand"
	"hash/maphash"
	"math/rand"
	r2 "math/rand/v2"

	"github.com/inference-sim/inference-sim/sim/loops"
)

type loop struct{ r *rand.Rand }

func (l loop) Decide(int64) int { // want Decide:"reaches .*math/rand.Intn"
	n := rand.Intn(3)                                   // want `randomness: math/rand.Intn`
	g := rand.New(rand.NewSource(1))                    // want `randomness: math/rand.New` `randomness: math/rand.NewSource`
	_ = r2.NewPCG(1, 2)                                 // want `randomness: math/rand/v2.NewPCG`
	_, _ = crand.Read(make([]byte, 4))                  // want `randomness: crypto/rand.Read`
	_ = maphash.String(maphash.MakeSeed(), "")          // want `randomness: hash/maphash.String` `randomness: hash/maphash.MakeSeed`
	var h maphash.Hash                                  // a zero Hash seeds itself at random
	_, _ = h.WriteString("x")                           // want `randomness: \(\*hash/maphash.Hash\).WriteString`
	return n + g.Intn(2) + l.r.Intn(2) + int(h.Sum64()) // want `randomness: \(\*hash/maphash.Hash\).Sum64`
}

func init() {
	loops.Seam.Register("random", func() (loops.Loop, error) { return loop{}, nil }, struct{}{})
}
