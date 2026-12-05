// Original to blis-vllm. StubTwin has no upstream counterpart: it is how a simulator asks the engine for a copy
// of itself at a fixed step price.

package vllm

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// stubStepUs is the step time of a stub twin. Any positive time gives the same schedule under a
// closed loop with no client delay; this one keeps the twin's microsecond clock exact.
const stubStepUs = 1000

// StubTwin implements engine.StubTwin: a fresh engine of the same resolved settings that prices
// every step at one fixed duration. It refuses a pool whose schedule depends on more than its own
// scheduler: a KV connector or offload tier (transfers and their pricing), and a data-parallel rank.
func (e *Engine) StubTwin() (engine.Engine, error) {
	switch {
	case e.settings.connector != nil:
		return nil, fmt.Errorf("vllm: a pool with a KV connector has a schedule that depends on its transfers, not on its scheduler alone")
	case e.settings.offload != nil:
		return nil, fmt.Errorf("vllm: a pool with a KV offload tier has a schedule that depends on its transfers, not on its scheduler alone")
	case e.dp != 1:
		return nil, fmt.Errorf("vllm: a data-parallel rank is scheduled with its group, not alone")
	}
	return newEngine(e.settings, FixedPricer(stubStepUs))
}

var _ engine.StubTwin = (*Engine)(nil)
