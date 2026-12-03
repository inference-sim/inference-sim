// Original to blis-vllm.

package kernelmodel

import (
	"sync/atomic"

	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	latencykernel "github.com/inference-sim/inference-sim/substrate/kernel"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	sim "github.com/inference-sim/inference-sim/engines/vllm/core/runconfig"
)

// Test hooks for inference-sim's simulator-level tests of this adapter, which price a whole
// simulation and inspect what the kernel was handed. Nothing outside tests calls them.

// BatchShapesForTest is the request shapes the kernel is handed for batch (batchOf).
func (m *Model) BatchShapesForTest(batch []*sim.Request) []kernel.ReqShape {
	return m.batchOf(batch).Reqs
}

// FromInputsForTest builds a Model from inputs a test assembled (fromInputs), the path Open and
// OpenPool end in.
func FromInputsForTest(in latencykernel.Inputs) (*Model, error) { return fromInputs(in) }

// DraftForTest makes in's priced pool draft k tokens a step with method, written into its engine
// block as blis-vllm reads it (DecodeEngine, SetEngine), so a simulator-level test sets a drafter
// without naming vLLM's engine configuration.
func DraftForTest(in *latencykernel.Inputs, method string, k int) error {
	pool := &in.Deployment.Pools[in.PoolIndex]
	e, err := DecodeEngine(*pool)
	if err != nil {
		return err
	}
	e.Speculative = &engineconfig.Speculative{Method: method, NumSpecTokens: k}
	return SetEngine(pool, e)
}

// opens counts the pools opened through vLLM's lowering and rules (OpenPool).
var opens atomic.Int64

// OpensForTest is how many pools this process has opened through vLLM's lowering and rules. A
// simulator-level test reads it before and after a run of another engine to show that none of
// vLLM's rules ran on that engine's scenario (SIM-21).
func OpensForTest() int64 { return opens.Load() }
