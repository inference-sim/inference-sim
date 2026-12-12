// Package loops stands in for a seam's contract in this repository: the check stops here, so
// its clock read and its third-party import are not scanned.
package loops

import (
	"time"

	"example.com/thirdparty"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
)

type Loop interface{ Decide(now int64) int }

var Seam = &plugin.Seam[Loop, int, struct{}, struct{}]{}

func Elapsed() time.Duration { return time.Since(time.Now()) + thirdparty.Late() }
