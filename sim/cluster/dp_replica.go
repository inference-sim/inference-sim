package cluster

import (
	"fmt"

	"github.com/inference-sim/inference-sim/sim"
)

// The DP load-balancing modes (DeploymentConfig.DPLoadBalancing) are vLLM's serve flags
// (sim.DPLoadBalancing*, sim.ValidDPLoadBalancing, sim.DPEachRankIsAnEndpoint). The cluster
// builds the endpoints they name and routes; the rank pick behind one endpoint is the engine's.
const (
	DPLoadBalancingInternal = sim.DPLoadBalancingInternal
	DPLoadBalancingHybrid   = sim.DPLoadBalancingHybrid
	DPLoadBalancingExternal = sim.DPLoadBalancingExternal
)

// IsValidDPLoadBalancing reports whether mode names a DP load-balancing mode ("" is internal):
// the engine's rule (sim.ValidDPLoadBalancing).
func IsValidDPLoadBalancing(mode string) bool { return sim.ValidDPLoadBalancing(mode) }

// dpReplica is one data-parallel MoE replica (#1909): dp engine ranks that step in
// lockstep and sit behind one API endpoint, the pod the router sees.
//
// vLLM runs an MoE model at dp > 1 as DPEngineCoreProc ranks
// (vllm/v1/engine/core.py:1789-1798@3b3ffc97), whatever the expert-parallel setting: the MoE layer
// dispatches across the data-parallel ranks either way (use_all2all is true at dp > 1,
// vllm/config/parallel.py:1012-1017@3b3ffc97). A dense model runs independent engines instead, which
// BLIS refuses at dp > 1.
type dpReplica struct {
	// id is the endpoint the router sees: rank 0's instance ID.
	id    string
	ranks []*InstanceSimulator
}

// DPReplicas returns each data-parallel lockstep replica's ranks, in rank order: one slice per
// replica, and nil when every instance is an independent engine (internal or hybrid balancing
// collapses a group to one instance, so each is independent in this sense). Unlike
// EndpointRanks this is the lockstep grouping itself, not the routing view: the Result reads
// it to report each replica at its slowest rank, rather than summing the same lockstep step
// once per rank (design section 9.5, VAL-16).
func (cs *ClusterSimulator) DPReplicas() [][]*InstanceSimulator {
	if len(cs.dpReplicas) == 0 {
		return nil
	}
	out := make([][]*InstanceSimulator, len(cs.dpReplicas))
	for i, rep := range cs.dpReplicas {
		out[i] = rep.ranks
	}
	return out
}

// buildDPReplicas groups each run of config.DPLockstepRanks consecutive instances into a
// lockstep replica. A no-op when DPLockstepRanks <= 1. A deployment it cannot group -- an
// instance count that is not a whole number of replicas, the autoscaler, or a rank startup
// placement deferred -- is reported as an error, which Run returns before simulating
// anything, so the CLI refuses it naming the cause.
func (cs *ClusterSimulator) buildDPReplicas(config DeploymentConfig, instanceMap map[InstanceID]*InstanceSimulator) error {
	if !IsValidDPLoadBalancing(config.DPLoadBalancing) {
		return fmt.Errorf("unknown DP load-balancing mode %q; want %s, %s or %s", config.DPLoadBalancing,
			DPLoadBalancingInternal, DPLoadBalancingHybrid, DPLoadBalancingExternal)
	}
	dp := config.DPLockstepRanks
	if dp <= 1 {
		return nil
	}
	for _, c := range []struct {
		what string
		n    int
	}{{"instance", config.NumInstances}, {"prefill", config.PrefillInstances},
		{"decode", config.DecodeInstances}, {"shared", config.SharedInstances}, {"encode", config.EncodeInstances}} {
		if c.n%dp != 0 {
			return fmt.Errorf("%d %s instance(s) is not a whole number of data-parallel replicas of %d ranks", c.n, c.what, dp)
		}
	}
	if config.ModelAutoscalerIntervalUs > 0 {
		return fmt.Errorf("data-parallel replicas of %d ranks cannot be autoscaled", dp)
	}
	replicaOf := make(map[string]*dpReplica, config.NumInstances)
	var replicas []*dpReplica
	for r := 0; r < config.NumInstances/dp; r++ {
		rep := &dpReplica{}
		for k := 0; k < dp; k++ {
			id := InstanceID(fmt.Sprintf("instance_%d", r*dp+k))
			inst, ok := instanceMap[id]
			if !ok {
				return fmt.Errorf("data-parallel rank %s of replica %d could not be placed at startup, and a "+
					"replica steps only with every rank; give the node pools room for %d instance(s) of TP %d",
					id, r, config.NumInstances, max(config.TP, 1))
			}
			rep.ranks = append(rep.ranks, inst)
		}
		rep.id = string(rep.ranks[0].ID())
		// The replica's lockstep group is its engine, behind the contract (a DP group's ranks).
		replicas = append(replicas, rep)
		for _, inst := range rep.ranks {
			replicaOf[string(inst.ID())] = rep
		}
	}
	cs.dpReplicas, cs.replicaOf = replicas, replicaOf
	external := sim.DPEachRankIsAnEndpoint(config.DPLoadBalancing)
	// A replica endpoint admits requests on one queue before the balancer picks a rank (INV-R1):
	// its ranks share the stage their engine states. An internal- or hybrid-balancer replica
	// shares rank 0's stage (endpointReplica non-nil). An external shared-group replica also
	// shares one stage, so the N router-visible views admit together exactly as the one collapsed
	// instance would (the proof's byte-identity), and rank 0 leads the group's lockstep step while
	// the rest join as members (the sim leader/member path). A replica whose ranks are
	// separately-built engines (not a shared group) is coordinated at the cluster level alone
	// (eventMembers), so it is left as built.
	for _, rep := range replicas {
		shared := external && rep.ranks[0].drv.LeadsGroupEngine()
		if cs.endpointReplica(rep.ranks[0]) == nil && !shared {
			continue
		}
		drivers := make([]*sim.EngineDriver, len(rep.ranks))
		for k, inst := range rep.ranks {
			drivers[k] = inst.drv
		}
		if err := sim.ShareAdmissionStage(drivers); err != nil {
			return fmt.Errorf("replica %s: %w", rep.id, err)
		}
		if shared {
			// Rank 0's driver leads; the rest join as members in rank order, before the run starts.
			for k, inst := range rep.ranks {
				inst.drv.JoinGroup(rep.ranks[0].drv, k)
			}
		}
	}
	return nil
}

// eventMembers is the instances an event on inst can advance: the whole replica for a
// lockstep rank, else inst alone.
func (cs *ClusterSimulator) eventMembers(inst *InstanceSimulator) []*InstanceSimulator {
	if rep := cs.replicaOf[string(inst.ID())]; rep != nil {
		return rep.ranks
	}
	cs.memberScratch[0] = inst
	return cs.memberScratch[:]
}

// endpointReplica is the replica whose endpoint stands for inst in routing, or nil when inst
// is its own endpoint: under external DP load balancing every rank is, and a P/D pool's
// ranks stay individually routable -- each then keeps its own KV-event visibility too, the
// limitation documented below pickRank.
func (cs *ClusterSimulator) endpointReplica(inst *InstanceSimulator) *dpReplica {
	if cs.replicaOf == nil || cs.poolsConfigured() || sim.DPEachRankIsAnEndpoint(cs.config.DPLoadBalancing) {
		return nil
	}
	return cs.replicaOf[string(inst.ID())]
}

// EndpointRanks implements GatewayHost: the engines behind the router endpoint id. An instance
// that is its own endpoint is one engine. A data-parallel replica behind vLLM's internal (or
// hybrid) balancer is one endpoint, rank 0's pod, serving every rank's engine: vLLM labels each
// engine's gauges with its index (vllm/v1/metrics/loggers.py:513-519, 541-641@3b3ffc97),
// and llm-d-router reads a pod's waiting and running requests as the sum over those series and
// its KV cache usage as the max (pkg/epp/framework/plugins/datalayer/extractor/metrics/
// extractor.go:146-164, spec.go:147). Ranks 1..dp-1 of such a replica are no endpoint: nil.
func (cs *ClusterSimulator) EndpointRanks(id InstanceID) []*InstanceSimulator {
	inst := cs.instanceByID(id)
	if inst == nil {
		return nil
	}
	rep := cs.endpointReplica(inst)
	if rep == nil {
		return []*InstanceSimulator{inst}
	}
	if inst != rep.ranks[0] {
		return nil
	}
	return rep.ranks
}

// rankFor is the engine that serves a request the router sent to endpoint inst: inst itself, or,
// for a replica endpoint, the rank vLLM's internal DP balancer picks (pickRank).
func (cs *ClusterSimulator) rankFor(inst *InstanceSimulator) *InstanceSimulator {
	if rep := cs.endpointReplica(inst); rep != nil && inst == rep.ranks[0] {
		return cs.pickRank(rep, cs.clock)
	}
	return inst
}

// A replica endpoint's prefix-cache view is rank 0's cache alone, under rank 0's
// instance ID, which is the endpoint's: only rank 0 publishes KV events to the router.
//
// vLLM publishes each rank's KV events on its own port, base + rank
// (vllm/distributed/kv_events.py:367-368, 574-607@3b3ffc97). llm-d-router subscribes an
// endpoint at the pool's port + its rank index (pkg/kvevents/pool.go:134;
// preciseprefixcache/extractor.go:74-80), and a pod behind vLLM's internal balancer is one
// endpoint of rank index 0, so only rank 0's events reach the index. Ranks 1..dp-1 cache
// prefixes the router never sees.
//
// This file routes a replica's ranks, each its own InstanceSimulator and engine; it enables or
// disables no rank's events itself. For a live, engine-contract-built DP group the enforcement
// is the engine's: DPGroup.EnableKVEvents (engines/vllm/core/vllm/dpgroup.go) turns on rank 0's
// engine alone, so Complete carries only its events (#2677) -- which is what makes the view
// above hold. A replica built the rank-per-instance way (buildDPReplicas, tests only) has no
// such gate: each rank's engine is enabled like any other instance's, so that path does not by
// itself reproduce the rank-1..dp-1 blind spot this comment describes.

// pickRank assigns a request that reached the replica's endpoint at now to a rank. The replica's
// engine, its data-parallel group, picks it (the engine's PickRank), from the ranks' own counts
// and the front end's in-flight count on each, the cluster's.
func (cs *ClusterSimulator) pickRank(rep *dpReplica, now int64) *InstanceSimulator {
	inFlight := make([]int, len(rep.ranks))
	for k, inst := range rep.ranks {
		inFlight[k] = cs.inFlightRequests[string(inst.ID())]
	}
	k, ok, err := rep.ranks[0].drv.PickRank(now, inFlight)
	if err != nil || !ok {
		panic(fmt.Sprintf("replica %s: its engine picks no rank: %v", rep.id, err))
	}
	return rep.ranks[k]
}
