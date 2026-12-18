// Moved from inference-sim/blis-schemas/rules/dplb.go at 70246460a379f8b1898fbf6c36a3091364118950.

package pack

import "github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"

// ResolveDPLoadBalancing returns the load-balancing mode a pool runs, as
// EngineArgs.create_engine_config resolves it (vllm/engine/arg_utils.py:2519-2558@3b3ffc97):
// hybrid with one rank per node runs external, and
// hybrid with every rank on one node runs internal. The other modes run as stated, and
// one rank runs internal whatever is stated.
func (p *Pack) ResolveDPLoadBalancing(pl deployment.Parallelism) deployment.DPLoadBalancing {
	m := pl.DataParallelLoadBalancing.Mode()
	if pl.DP <= 1 {
		return deployment.DPLBInternal
	}
	if m == deployment.DPLBHybrid {
		switch pl.DPLocal {
		case 1:
			return deployment.DPLBExternal
		case pl.DP:
			return deployment.DPLBInternal
		}
	}
	return m
}
