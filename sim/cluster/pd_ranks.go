// pd_ranks.go places a pod an autoscaler adds to a prefill/decode (P/D) deployment on a free
// rank of its role's pool (#2826 H3b).
//
// A P/D scenario places every pod on a rank of its role's pool: the node and rack each KV
// handoff is priced from. Startup instance_k holds prefill rank k (k < PrefillInstances) or
// decode rank k - PrefillInstances, as the deployment numbers them (build.RankInPool). A pool
// has as many ranks as the scenario gives it room for (DeploymentConfig.PDPoolCapacity). A pod
// the autoscaler adds takes the lowest free rank of its pool and is labelled with its role, so
// the router sees it as a prefill or decode endpoint and the handoff code serves it as one. A pod
// that finds no free rank, or no free GPU, waits in the placement manager's pending queue (#741)
// and is placed, in arrival order, when a rank and GPUs free.
//
// The build site learns a run-time pod's role and rank from its ID (PDRankID) and from the
// engine-factory index it is built at (PDRankIndex), the two things it is handed.
package cluster

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/inference-sim/inference-sim/sim"
)

// PDPoolCapacity is how many pods each P/D pool can hold: its ranks in the scenario's layout. A
// pool never places more pods than this; the rest wait Pending. Zero (the default) is the pool's
// startup pod count: such a pool has no room for another pod.
type PDPoolCapacity struct {
	Prefill int
	Decode  int
}

// pdRoleName is the name a run-time pod's ID gives its role.
func pdRoleName(role PoolRole) string {
	switch role {
	case PoolRolePrefill:
		return "prefill"
	case PoolRoleDecode:
		return "decode"
	}
	return ""
}

// PDRankID is the ID of a pod placed at run time on rank of role's pool: "<name>-<role>-r<rank>",
// where name is the controller's name for the pod (autoscale-<model>-NNNNNN). It panics for a
// role other than prefill or decode, or a negative rank (R4).
func PDRankID(name string, role PoolRole, rank int) InstanceID {
	r := pdRoleName(role)
	if r == "" || rank < 0 {
		panic(fmt.Sprintf("PDRankID: role %v rank %d: only a prefill or decode pool has ranks", role, rank))
	}
	return InstanceID(fmt.Sprintf("%s-%s-r%d", name, r, rank))
}

// ParsePDRankID reads the role and rank back from a PDRankID; ok is false for any other ID.
func ParsePDRankID(id InstanceID) (role PoolRole, rank int, ok bool) {
	s := string(id)
	for _, role := range []PoolRole{PoolRolePrefill, PoolRoleDecode} {
		marker := "-" + pdRoleName(role) + "-r"
		at := strings.LastIndex(s, marker)
		if at <= 0 {
			continue
		}
		digits := s[at+len(marker):]
		n, err := strconv.Atoi(digits)
		if err != nil || n < 0 || strconv.Itoa(n) != digits {
			continue
		}
		return role, n, true
	}
	return 0, 0, false
}

// pdRankIndexBase marks an engine-factory index as a run-time P/D pod's: base | role<<16 | rank.
// Startup and other run-time instances are built at indices far below it.
const pdRankIndexBase = 1 << 24

// pdRankIndexMaxRank is the largest rank an index can carry.
const pdRankIndexMaxRank = 1<<16 - 1

// PDRankIndex is the engine-factory index (DeploymentConfig.NewEngine) a pod placed at run time on
// rank of role's pool is built at. It panics for a role other than prefill or decode, or a rank
// outside [0, 65535] (R4).
func PDRankIndex(role PoolRole, rank int) int {
	if pdRoleName(role) == "" || rank < 0 || rank > pdRankIndexMaxRank {
		panic(fmt.Sprintf("PDRankIndex: role %v rank %d: only a prefill or decode pool rank in [0, %d] has an index", role, rank, pdRankIndexMaxRank))
	}
	return pdRankIndexBase | int(role)<<16 | rank
}

// ParsePDRankIndex reads the role and rank back from a PDRankIndex; ok is false for any other index.
func ParsePDRankIndex(index int) (role PoolRole, rank int, ok bool) {
	if index < pdRankIndexBase || index&^(pdRankIndexBase|0xff<<16|pdRankIndexMaxRank) != 0 {
		return 0, 0, false
	}
	role = PoolRole((index &^ pdRankIndexBase) >> 16)
	if pdRoleName(role) == "" {
		return 0, 0, false
	}
	return role, index & pdRankIndexMaxRank, true
}

// pdRanks is which rank of each P/D pool a pod holds. It is built at the first P/D scale-up, so a
// run that never scales a P/D pool up never builds it and is unchanged.
type pdRanks struct {
	capacity map[PoolRole]int
	owner    map[PoolRole]map[int]InstanceID // rank -> pod
	rankOf   map[InstanceID]int
}

// pdRankTable returns the run's rank table, building it on first use: the startup pods hold the
// ranks the scenario gives them, including a startup pod still waiting for GPUs, except one that
// has terminated already (a scale-down before the first scale-up), whose rank is free.
func (cs *ClusterSimulator) pdRankTable() *pdRanks {
	if cs.pdRanks != nil {
		return cs.pdRanks
	}
	p, d := cs.config.PrefillInstances, cs.config.DecodeInstances
	t := &pdRanks{
		capacity: map[PoolRole]int{
			PoolRolePrefill: max(cs.config.PDPoolCapacity.Prefill, p),
			PoolRoleDecode:  max(cs.config.PDPoolCapacity.Decode, d),
		},
		owner:  map[PoolRole]map[int]InstanceID{PoolRolePrefill: {}, PoolRoleDecode: {}},
		rankOf: map[InstanceID]int{},
	}
	for k := 0; k < p+d; k++ {
		id := InstanceID(fmt.Sprintf("instance_%d", k))
		role, rank := PoolRolePrefill, k
		if k >= p {
			role, rank = PoolRoleDecode, k-p
		}
		if inst := cs.instanceByID(id); inst != nil && inst.State == sim.InstanceStateTerminated {
			continue
		}
		t.take(role, rank, id)
	}
	cs.pdRanks = t
	return t
}

func (t *pdRanks) take(role PoolRole, rank int, id InstanceID) {
	t.owner[role][rank] = id
	t.rankOf[id] = rank
}

// freeRank returns the lowest free rank of role's pool, or false when the pool is full.
func (t *pdRanks) freeRank(role PoolRole) (int, bool) {
	for r := 0; r < t.capacity[role]; r++ {
		if _, taken := t.owner[role][r]; !taken {
			return r, true
		}
	}
	return 0, false
}

// freeRanks counts the free ranks of role's pool.
func (t *pdRanks) freeRanks(role PoolRole) int { return t.capacity[role] - len(t.owner[role]) }

// release frees the rank id holds, reporting whether it held one.
func (t *pdRanks) release(role PoolRole, id InstanceID) bool {
	rank, ok := t.rankOf[id]
	if !ok {
		return false
	}
	delete(t.rankOf, id)
	if t.owner[role][rank] == id {
		delete(t.owner[role], rank)
	}
	return true
}

// releasePDRank frees a terminated pod's rank, if it held one, reporting whether it did; the
// caller (releaseInstanceGPUs) places the pods waiting for room. A no-op until the run's first
// P/D scale-up.
func (cs *ClusterSimulator) releasePDRank(inst *InstanceSimulator) bool {
	if cs.pdRanks == nil {
		return false
	}
	return cs.pdRanks.release(cs.poolMembership[string(inst.ID())], inst.ID())
}

// placePending places every pending pod that now fits, in arrival order, and starts it (#741).
// A pod of a P/D pool also needs a free rank of its pool: it takes the lowest, its ID names the
// rank, and its engine is built there. The pods that still do not fit keep their place in the
// queue.
func (cs *ClusterSimulator) placePending() {
	if cs.placement == nil {
		return
	}
	var claim func(pendingInstance) (InstanceID, bool)
	var took func(pendingInstance, InstanceID)
	if t := cs.pdRanks; t != nil {
		claim = func(p pendingInstance) (InstanceID, bool) {
			if p.role == 0 {
				return p.id, true
			}
			rank, ok := t.freeRank(p.role)
			if !ok {
				return "", false
			}
			return PDRankID(string(p.id), p.role, rank), true
		}
		took = func(p pendingInstance, id InstanceID) {
			if p.role == 0 {
				return
			}
			_, rank, _ := ParsePDRankID(id)
			t.take(p.role, rank, id)
		}
	}
	placed := cs.placement.retryPending(claim, took)
	for idx := range placed {
		p := &placed[idx]
		// Deferred construction: set pool's GPU type (authoritative per SC-003).
		p.simCfg.GPU = p.gpuType
		// Record the instance's node span (mirrors the startup path).
		cs.recordNodeSpan(p.gpuIDs)
		// #1529: cost = distinct-nodes-spanned × the cost_per_hour of the pool the GPUs sit in (mirrors startup path).
		instCost := cs.placement.PlacedInstanceCostPerHour(p.gpuIDs)
		model := p.model
		if model == "" {
			model = cs.config.Model
		}
		if p.role != 0 {
			cs.addLivePDInstance(p.id, p.role, model, p.simCfg, p.nodeID, p.gpuIDs, p.tpDegree, instCost)
			continue
		}
		cs.addLiveInstance(p.id, model, p.simCfg, p.nodeID, p.gpuIDs, p.tpDegree, instCost)
	}
}

// addLivePDInstance is addLiveInstance for a pod of a P/D pool, whose ID names its rank
// (PDRankID): it is labelled with its role before the router sees it, and its engine is built
// at its rank (PDRankIndex).
func (cs *ClusterSimulator) addLivePDInstance(id InstanceID, role PoolRole, model string, simCfg sim.InstanceConfig,
	nodeID string, gpuIDs []string, tpDegree int, costPerHour float64) {
	r, rank, ok := ParsePDRankID(id)
	if !ok || r != role {
		panic(fmt.Sprintf("ClusterSimulator: P/D pod %s does not name a %s rank", id, pdRoleName(role)))
	}
	// The role is the pod's label, which the router reads when the pod appears (INV-PD-5: a pod
	// joins its pool once and never changes it).
	cs.poolMembership[string(id)] = role
	cs.addLiveInstanceAt(PDRankIndex(role, rank), id, model, simCfg, nodeID, gpuIDs, tpDegree, costPerHour)
}
