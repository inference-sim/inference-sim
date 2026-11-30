package kernelmodel

import (
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/scenario"
)

func clusterWithHost(gib float64) scenario.Cluster { return scenario.Cluster{HostMemoryGiB: gib} }

func par(tp, pp, dp int) deployment.Parallelism {
	return deployment.Parallelism{TP: tp, PP: pp, DP: dp}
}

func tierOf(gib int64) []deployment.Tier {
	return []deployment.Tier{{Device: cpuTierDevice, Bytes: gib << 30}}
}
