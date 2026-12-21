// infra_placement.go implements PlacementManager: node/GPU inventory management
// and two-pass instance placement (single-node first-fit; whole-node cross-node
// fallback for multi-node TP). Phase 1A.
package cluster

import (
	"errors"
	"fmt"
	"math/rand"
	"slices"
	"sort"

	"github.com/sirupsen/logrus"

	"github.com/inference-sim/inference-sim/sim"
)

// PlacementManager manages node/GPU inventory and instance placement decisions.
// Two-pass placement within matching pools (pool declaration order, then node index
// order): Pass 1 is single-node first-fit; Pass 2 is whole-node cross-node placement
// for multi-node TP when no single node fits (see PlaceInstance).
//
// Thread-safety: NOT goroutine-safe. All calls must come from the simulation event loop.
type PlacementManager struct {
	pools        []*nodePoolState
	nodesByID    map[string]*Node   // all nodes by ID
	nodesByPool  map[string][]*Node // pool name → nodes in index order
	gpusByID     map[string]*GPU    // all GPUs by ID (authoritative GPU-ID → node resolver, #1529)
	pendingInsts []pendingInstance  // instances awaiting a Ready node
	// placedTP is the GPU count each placed instance asked for (its whole layout, not only tp), kept from the
	// request so VerifyConservation compares it with what the nodes show. Entries leave with
	// ReleaseInstance.
	placedTP     map[InstanceID]int
	provisionRng *rand.Rand     // RNG for provisioning delays (subsystemNodeProvisioning)
	loadingRng   *rand.Rand     // RNG for loading delays (subsystemInstanceLoading)
	nextNodeIdx  map[string]int // pool name → next sequential node index counter
	// spanWarned latches true the first time an instance is placed across more than one
	// node (#1529). Gates a one-time notice that the fleet contains a multi-node
	// instance. Never reset.
	spanWarned bool
}

// nodePoolState bundles a NodePoolConfig for internal use.
type nodePoolState struct {
	config NodePoolConfig
}

// pendingInstance records an instance that could not be placed immediately.
type pendingInstance struct {
	id          InstanceID
	model       string
	gpuType     string
	tpDegree    int
	gpus        int                // GPUs the instance reserves: its whole parallel layout
	simCfg      sim.InstanceConfig // per-instance simulator configuration
	requestedAt int64              // simulation time the placement was first requested
	// role is the P/D pool a pod an autoscaler added waits to join (0: none). Such a pod also
	// needs a free rank of its pool, and id is then its name, its ID given at placement (PDRankID).
	role PoolRole
}

// ErrNoCapacity is wrapped by the error PlaceInstance returns when no Ready node has room for the
// instance now. It says the request is satisfiable in principle and waits for capacity, unlike a
// request no pool shape can ever hold.
var ErrNoCapacity = errors.New("no capacity")

// PendingPlacement is an instance placement that could not be satisfied because no Ready node had
// room: it waits in the placement manager's queue and is retried, in arrival order, when a node
// becomes Ready (#741) or a terminated pod's release frees room (#3100). The cluster autoscaler
// reads the queue to decide how many nodes to add.
type PendingPlacement struct {
	ModelID string
	// A startup pod still waiting for a pool has an empty GPU type and retains its requested TP.
	Variant VariantSpec
	// GPUs is the pod's full GPU footprint, which can exceed its TP degree.
	GPUs int
	// RequestedAt is the simulation time (microseconds) the placement was first requested.
	RequestedAt int64
	// Role is the P/D pool a runtime pod waits to join. It is zero outside P/D
	// and for startup pods, whose ranks are already assigned.
	Role PoolRole
}

// Pending returns the queued placements in arrival order, as a copy.
func (pm *PlacementManager) Pending() []PendingPlacement {
	out := make([]PendingPlacement, len(pm.pendingInsts))
	for i, p := range pm.pendingInsts {
		out[i] = PendingPlacement{
			ModelID: p.model, Variant: placementVariant(p.gpuType, p.tpDegree),
			GPUs: p.gpus, RequestedAt: p.requestedAt, Role: p.role,
		}
	}
	return out
}

// placedInstance records a successfully placed instance with its node and GPU assignments.
type placedInstance struct {
	id       InstanceID
	nodeID   string
	gpuIDs   []string
	model    string             // the model the instance serves (empty: the cluster's)
	gpuType  string             // gpu_type from the matched pool config
	tpDegree int                // tensor-parallel degree from the pending instance request
	simCfg   sim.InstanceConfig // per-instance simulator configuration
	role     PoolRole           // the P/D pool the pod joins (0: none); id then names its rank
}

// NewPlacementManager creates a PlacementManager from the given node pool configs.
// Materializes initial nodes and GPUs for each pool's InitialNodes count.
// Panics if any pool config is invalid or pool names are duplicated (R3, constructor invariant).
func NewPlacementManager(pools []NodePoolConfig, provisionRng, loadingRng *rand.Rand, clock int64) *PlacementManager {
	pm := &PlacementManager{
		nodesByID:    make(map[string]*Node),
		nodesByPool:  make(map[string][]*Node),
		gpusByID:     make(map[string]*GPU),
		placedTP:     make(map[InstanceID]int),
		nextNodeIdx:  make(map[string]int),
		provisionRng: provisionRng,
		loadingRng:   loadingRng,
	}

	// Validate and store pools; check for duplicate names. Two pools may share a gpu_type:
	// an instance's cost is resolved from the pool its GPUs sit in (PlacedInstanceCostPerHour,
	// #1549), never from a lookup by gpu_type.
	seen := make(map[string]struct{})
	for i := range pools {
		if err := pools[i].IsValid(); err != nil {
			panic(fmt.Sprintf("NewPlacementManager: pool[%d]: %v", i, err))
		}
		if _, dup := seen[pools[i].Name]; dup {
			panic(fmt.Sprintf("NewPlacementManager: duplicate pool name %q", pools[i].Name))
		}
		seen[pools[i].Name] = struct{}{}
		pm.pools = append(pm.pools, &nodePoolState{config: pools[i]})
		pm.nodesByPool[pools[i].Name] = nil
		pm.nextNodeIdx[pools[i].Name] = 0
	}

	// Create initial nodes — no provisioning delay applies to initial nodes;
	// they start in Ready state immediately (available at simulation start).
	for _, p := range pm.pools {
		for i := 0; i < p.config.InitialNodes; i++ {
			node := pm.newNode(&p.config, NodeStateReady, clock)
			pm.nodesByID[node.ID] = node
			pm.nodesByPool[p.config.Name] = append(pm.nodesByPool[p.config.Name], node)
		}
	}

	return pm
}

// newNode allocates a new Node for the given pool with the given initial state.
// Assigns deterministic IDs based on sequential pool index counters (INV-6).
func (pm *PlacementManager) newNode(cfg *NodePoolConfig, state NodeState, clock int64) *Node {
	idx := pm.nextNodeIdx[cfg.Name]
	pm.nextNodeIdx[cfg.Name]++
	nodeID := fmt.Sprintf("%s-%d", cfg.Name, idx)

	gpus := make([]*GPU, cfg.GPUsPerNode)
	for g := 0; g < cfg.GPUsPerNode; g++ {
		gpus[g] = &GPU{
			ID:        fmt.Sprintf("%s-gpu-%d", nodeID, g),
			NodeID:    nodeID,
			PoolName:  cfg.Name,
			Type:      cfg.GPUType,
			MemoryGiB: cfg.GPUMemoryGiB,
		}
		// Register in the authoritative GPU-ID index (#1529). newNode is the single GPU
		// construction site (R4), so the index cannot drift from the inventory.
		pm.gpusByID[gpus[g].ID] = gpus[g]
	}

	return &Node{
		ID:            nodeID,
		PoolName:      cfg.Name,
		GPUType:       cfg.GPUType,
		TotalGPUs:     cfg.GPUsPerNode,
		GPUs:          gpus,
		State:         state,
		CostStartTime: clock,
	}
}

// NodeCount returns the total number of non-Terminated nodes across all pools.
func (pm *PlacementManager) NodeCount() int {
	count := 0
	for _, node := range pm.nodesByID {
		if node.State != NodeStateTerminated {
			count++
		}
	}
	return count
}

// GPUCount returns the total GPU capacity (free + allocated) for non-Terminated nodes
// in the named pool. Returns 0 for unknown pool names.
func (pm *PlacementManager) GPUCount(poolName string) int {
	nodes := pm.nodesByPool[poolName]
	total := 0
	for _, n := range nodes {
		if n.State != NodeStateTerminated {
			total += n.TotalGPUs
		}
	}
	return total
}

// FreeGPUCount returns the number of free GPUs on the named node.
// Returns 0 for unknown node IDs.
func (pm *PlacementManager) FreeGPUCount(nodeID string) int {
	node, ok := pm.nodesByID[nodeID]
	if !ok {
		return 0
	}
	return node.freeCount()
}

// VerifyConservation checks INV-A, the per-instance law: for every placed instance, the number
// of GPUs whose AllocatedTo names it equals the GPUs it asked for (its TPDegree), however the
// placement spread them over nodes; and no GPU is allocated to an instance that is not placed.
// The count is read from the nodes' GPUs and the expectation from the placement request, so a GPU
// lost, duplicated or left behind by a release breaks the law. (allocated + free == total on a
// node holds by construction, since both counts read the same slice, and checked nothing.)
// Returns nil if the law holds; a descriptive error naming the first violation. Instances are
// visited in sorted ID order for determinism (R2).
func (pm *PlacementManager) VerifyConservation() error {
	held := make(map[InstanceID]int, len(pm.placedTP))
	for _, node := range pm.nodesByID {
		for _, gpu := range node.GPUs {
			if gpu.AllocatedTo != "" {
				held[gpu.AllocatedTo]++
			}
		}
	}
	ids := make([]string, 0, len(pm.placedTP)+len(held))
	for id := range pm.placedTP {
		ids = append(ids, string(id))
	}
	for id := range held {
		if _, placed := pm.placedTP[id]; !placed {
			ids = append(ids, string(id))
		}
	}
	sort.Strings(ids) // R2: deterministic iteration
	for _, s := range ids {
		id := InstanceID(s)
		want, placed := pm.placedTP[id]
		if !placed {
			return fmt.Errorf("INV-A violation: %d GPU(s) are allocated to instance %s, which was never placed or was released", held[id], id)
		}
		if held[id] != want {
			return fmt.Errorf("INV-A violation: instance %s asked for %d GPU(s) (TPDegree) and holds %d", id, want, held[id])
		}
	}
	return nil
}

// PlaceInstance attempts to place an instance using two global passes over the
// matching pools (#1529). Considers only Ready nodes in pools matching gpuType, in
// pool declaration order.
//
// Pass 1 (single-node first-fit): the original behavior — bin-pack tpDegree GPUs
// onto a single Ready node. Tried across ALL matching pools first; on success the
// instance occupies exactly one node.
//
// Pass 2 (whole-node cross-node placement): reached ONLY when no single node in any
// matching pool can satisfy tpDegree. Places the instance across exactly
// tpDegree/GPUsPerNode fully-free Ready nodes of a single pool, each node contributing
// all its GPUs — a uniform per-node rank count. This is the shape vLLM's multiprocessing
// (mp) executor enforces (it asserts world_size % nnodes == 0 and derives an equal
// local_world_size per node). vLLM's Ray backend permits an asymmetric spread (it only
// warns and uses best-effort PACK), so this is deliberately stricter than the most
// permissive backend — a safe modeling choice. (Note: vLLM's own docs actually recommend
// TP-within-node + PP-across-nodes rather than multi-node TP at all; see #1530.)
// A pool is eligible only when tpDegree > GPUsPerNode
// (spanning is physically necessary) AND tpDegree % GPUsPerNode == 0 (ranks divide
// evenly across whole nodes). The fragmentation case (tpDegree ≤ GPUsPerNode but no
// single node momentarily has room) is deliberately NOT spanned — it would produce an
// asymmetric TP group (e.g. 2+1 for TP=3) that, while Ray tolerates it, is discouraged
// and not modeled here; such an instance stays pending exactly as before this feature.
// Because Pass 1 runs to completion across all pools before Pass 2 begins, single-node
// placement is strictly preferred to spanning anywhere (BC-1, BC-2). Cross-pool spanning
// is not attempted; a spanning instance stays within one pool (homogeneous interconnect domain).
//
// When gpuType is empty (""), all pools are considered (match-any semantics) — used
// by the NodePools construction path (SC-004) where the pool's gpu_type is
// authoritative, not the CLI --gpu flag. When gpuType is non-empty, only pools whose
// GPUType equals gpuType are tried.
//
// Select-then-commit atomicity (R5): GPUs are only mutated after full selection
// succeeds — a Pass-2 pool that falls short of tpDegree mutates nothing.
// Returns (nodeID, gpuIDs, matchedGPUType, nil) on success; ("", nil, "", error) when
// no capacity found. nodeID is the primary (lowest-index) node the instance occupies;
// for a spanning instance the full node set is derivable from gpuIDs via
// distinctNodesForGPUs. matchedGPUType is the gpu_type value from the matched pool config.
func (pm *PlacementManager) PlaceInstance(id InstanceID, model, gpuType string, tpDegree int) (nodeID string, gpuIDs []string, matchedGPUType string, err error) {
	if tpDegree < 1 {
		return "", nil, "", fmt.Errorf("PlaceInstance %s: tpDegree must be ≥1, got %d", id, tpDegree)
	}

	// ── Pass 1: single-node first-fit across all matching pools (unchanged) ──
	for _, poolState := range pm.pools {
		// Empty gpuType means "match any pool" — used when NodePools are configured
		// and the CLI --gpu flag is not used as a pool filter (SC-004).
		if gpuType != "" && poolState.config.GPUType != gpuType {
			continue // type mismatch — skip pool
		}

		nodes := pm.nodesByPool[poolState.config.Name]
		for _, node := range nodes {
			if node.State != NodeStateReady {
				continue
			}
			if node.freeCount() < tpDegree {
				continue
			}

			// Select tpDegree free GPUs (no mutation yet)
			selected := make([]*GPU, 0, tpDegree)
			for _, gpu := range node.GPUs {
				if gpu.AllocatedTo == "" {
					selected = append(selected, gpu)
					if len(selected) == tpDegree {
						break
					}
				}
			}
			if len(selected) < tpDegree {
				// Shouldn't happen given freeCount check, but defensive
				continue
			}

			// Commit — mark GPUs as allocated
			resultIDs := make([]string, tpDegree)
			for i, gpu := range selected {
				gpu.AllocatedTo = id
				resultIDs[i] = gpu.ID
			}
			pm.placedTP[id] = tpDegree
			return node.ID, resultIDs, poolState.config.GPUType, nil
		}
	}

	// ── Pass 2: whole-node cross-node placement within a single pool (multi-node TP) ──
	// Reached only when Pass 1 found no single-node fit in any matching pool. See the
	// method docblock for the whole-node rationale; in short, a pool is eligible only
	// when tpDegree > GPUsPerNode and tpDegree % GPUsPerNode == 0, and the instance
	// takes whole fully-free nodes (uniform per-node rank count).
	for _, poolState := range pm.pools {
		if gpuType != "" && poolState.config.GPUType != gpuType {
			continue // type mismatch — skip pool
		}

		gpn := poolState.config.GPUsPerNode
		// Only physically-necessary, evenly-divisible spans are eligible. A pool that
		// fails either test is skipped (the instance may still place in another pool or
		// remain pending) — never a fragmentation span. The gpn <= 0 check is defensive
		// and unreachable: NodePoolConfig.IsValid rejects gpus_per_node < 1 and
		// NewPlacementManager panics on an invalid pool.
		if gpn <= 0 || tpDegree <= gpn || tpDegree%gpn != 0 {
			continue
		}
		nodesNeeded := tpDegree / gpn

		// Select-then-commit (R5): gather nodesNeeded FULLY-FREE Ready nodes of this
		// pool in index order. Only fully-free Ready nodes qualify (a partially-used or
		// Draining/Provisioning node cannot contribute a whole node's worth of ranks).
		// Nothing is mutated until nodesNeeded whole nodes are secured.
		nodes := pm.nodesByPool[poolState.config.Name]
		selectedNodes := make([]*Node, 0, nodesNeeded)
		for _, node := range nodes {
			if node.State != NodeStateReady {
				continue
			}
			if node.freeCount() != node.TotalGPUs {
				continue // not fully free — cannot contribute a whole node
			}
			selectedNodes = append(selectedNodes, node)
			if len(selectedNodes) == nodesNeeded {
				break
			}
		}
		if len(selectedNodes) < nodesNeeded {
			continue // this pool cannot supply enough whole nodes — no mutation
		}

		// Commit: allocate every GPU on each selected node (whole-node occupancy).
		resultIDs := make([]string, 0, tpDegree)
		for _, node := range selectedNodes {
			for _, gpu := range node.GPUs {
				gpu.AllocatedTo = id
				resultIDs = append(resultIDs, gpu.ID)
			}
		}
		// selectedNodes[0] is the lowest-index touched node (nodes walked in order) —
		// report it as the primary node for bookkeeping/logging.
		primaryNode := selectedNodes[0].ID
		pm.placedTP[id] = tpDegree

		// One-time notice that this fleet contains a multi-node instance. The latency model
		// prices steps from the deployment it was built for, not from this placement, so a
		// span here does not change step time; the notice says so rather than leave it
		// implied (#1530).
		if !pm.spanWarned {
			pm.spanWarned = true
			logrus.Warnf("[cluster] instance %s spans %d nodes for TP=%d: its collective traffic "+
				"crosses a node boundary, but step time is priced from the latency model's own "+
				"deployment, not from this node-pool placement (#1530)",
				id, nodesNeeded, tpDegree)
		}
		return primaryNode, resultIDs, poolState.config.GPUType, nil
	}

	gpuTypeDisplay := gpuType
	if gpuTypeDisplay == "" {
		gpuTypeDisplay = "any"
	}
	// Distinguish a permanently-unsatisfiable request from a transient
	// capacity shortfall (#1529, IMP-1): if no matching pool can EVER host this
	// tpDegree — every matching pool has tpDegree > GPUsPerNode (needs spanning)
	// yet tpDegree is not a whole multiple of that pool's GPUsPerNode — then no
	// amount of added capacity will help. Surface that explicitly so the caller's
	// deferral warning is actionable. Note tpDegreeSatisfiableByShape returns true
	// when NO matching pool exists (a "no such GPU type" problem, not a shape one),
	// so that case falls through to the generic capacity error below.
	if !pm.tpDegreeSatisfiableByShape(gpuType, tpDegree) {
		return "", nil, "", fmt.Errorf("PlaceInstance %s: tpDegree %d cannot be placed on any matching %s pool — "+
			"it exceeds every pool's gpus_per_node but is not a whole multiple of it (multi-node TP requires "+
			"tpDegree %% gpus_per_node == 0); this is unsatisfiable regardless of capacity", id, tpDegree, gpuTypeDisplay)
	}
	return "", nil, "", fmt.Errorf("PlaceInstance %s: %w: no Ready node has %d free %s GPUs (single-node or whole-node spanning within a pool)", id, ErrNoCapacity, tpDegree, gpuTypeDisplay)
}

// tpDegreeSatisfiableByShape reports whether SOME matching pool could, at full
// capacity, host an instance of the given tpDegree — ignoring current free space.
// A pool can host tpDegree when it fits on one node (tpDegree <= GPUsPerNode) or
// spans whole nodes evenly (tpDegree % GPUsPerNode == 0). Used only to produce a
// clearer error when a request is structurally impossible vs merely out of capacity.
// Returns true when there is NO matching pool at all — the "no such pool" case is
// better described by the generic capacity error, not the shape error.
func (pm *PlacementManager) tpDegreeSatisfiableByShape(gpuType string, tpDegree int) bool {
	matched := false
	for _, poolState := range pm.pools {
		if gpuType != "" && poolState.config.GPUType != gpuType {
			continue
		}
		matched = true
		gpn := poolState.config.GPUsPerNode
		if gpn <= 0 {
			continue
		}
		if tpDegree <= gpn || tpDegree%gpn == 0 {
			return true
		}
	}
	// No matching pool → not a shape problem; let the generic error describe it.
	return !matched
}

// distinctNodesForGPUs resolves each GPU ID to its owning node and returns the
// distinct node IDs in sorted order (#1529). Used to derive how many nodes an
// instance spans — for cost accounting and the cross-node latency warning —
// without parsing GPU-ID strings (a node ID itself contains "-", so the
// "{nodeID}-gpu-{i}" format is not safely splittable). Resolution goes through
// the authoritative gpusByID index. A GPU ID missing from the index (which cannot
// happen for a GPU that was actually placed — the index is populated at the single
// construction site, R4) is logged as an invariant violation and skipped (R1: never
// a silent drop). Sorted output is required for deterministic cost/logging (R2).
func (pm *PlacementManager) distinctNodesForGPUs(gpuIDs []string) []string {
	seen := make(map[string]struct{}, len(gpuIDs))
	for _, id := range gpuIDs {
		gpu, ok := pm.gpusByID[id]
		if !ok {
			// A placed GPU must always be in the index (populated at the single
			// construction site, R4). A miss means the placement invariant is broken
			// and span/cost accounting will be wrong — never silently drop it (R1).
			logrus.Errorf("[cluster] distinctNodesForGPUs: GPU ID %q not found in index — "+
				"span/cost accounting will be undercounted; placement invariant violated (R4)", id)
			continue
		}
		seen[gpu.NodeID] = struct{}{}
	}
	nodes := make([]string, 0, len(seen))
	for nodeID := range seen {
		nodes = append(nodes, nodeID)
	}
	sort.Strings(nodes)
	return nodes
}

// InstanceCostPerHour returns the per-instance hourly cost for an instance holding
// the given GPUs at the given per-node pool cost (#1529): distinct-nodes-spanned ×
// poolCostPerHour. A single-node instance is 1 × poolCostPerHour (unchanged from the
// pre-#1529 behavior, INV-6); a spanning instance is billed for every node it
// occupies. Used identically at all three placement sites (startup, deferred
// NodeReadyEvent, autoscaler scale-up) so the cost rule lives in one place.
func (pm *PlacementManager) InstanceCostPerHour(gpuIDs []string, poolCostPerHour float64) float64 {
	nodes := pm.distinctNodesForGPUs(gpuIDs)
	span := len(nodes)
	if span < 1 {
		// An empty/unresolvable GPU set means the caller passed a non-placed instance
		// — a placement-path bug. Return an obviously-wrong 0 (which fails fast) rather
		// than a plausible 1×cost that would hide the bug (R1: no silent wrong result).
		logrus.Errorf("[cluster] InstanceCostPerHour: no nodes resolved from %d GPU ID(s) — "+
			"returning 0; this is a placement-path bug", len(gpuIDs))
		return 0
	}
	return poolCostPerHour * float64(span)
}

// PlacedInstanceCostPerHour is the hourly cost of an instance holding gpuIDs: distinct nodes
// spanned × the cost_per_hour of the pool those GPUs belong to (#1549). The pool is read from
// the GPUs themselves, so two pools that share a gpu_type but differ in price bill each of
// their instances at their own price. An instance never spans pools (PlaceInstance), so the
// first GPU names the pool; an unresolvable GPU set returns 0, as InstanceCostPerHour does.
func (pm *PlacementManager) PlacedInstanceCostPerHour(gpuIDs []string) float64 {
	if len(gpuIDs) == 0 {
		return pm.InstanceCostPerHour(gpuIDs, 0)
	}
	gpu, ok := pm.gpusByID[gpuIDs[0]]
	if !ok {
		return pm.InstanceCostPerHour(gpuIDs, 0)
	}
	for _, p := range pm.pools {
		if p.config.Name == gpu.PoolName {
			return pm.InstanceCostPerHour(gpuIDs, p.config.CostPerHour)
		}
	}
	logrus.Errorf("[cluster] PlacedInstanceCostPerHour: GPU %q names unknown pool %q — returning 0; "+
		"this is a placement-path bug", gpu.ID, gpu.PoolName)
	return 0
}

// ReleaseInstance returns GPUs allocated to id back to the free pool.
// Returns error if no GPUs are found for id (R1: no silent data loss).
// Checks for drain completion on EVERY node the instance's GPUs were freed from
// (R5: transactional semantics). A spanning instance (#1529) holds GPUs on more
// than one node, so the drain-completion check must run per touched node — the
// pre-#1529 code checked only the last node visited during release, which for a
// spanning instance would leave a fully-freed draining node's callback unfired.
func (pm *PlacementManager) ReleaseInstance(id InstanceID) error {
	released := false
	touched := make(map[string]*Node)

	for _, node := range pm.nodesByID {
		for _, gpu := range node.GPUs {
			if gpu.AllocatedTo == id {
				gpu.AllocatedTo = ""
				released = true
				touched[node.ID] = node
			}
		}
	}

	if !released {
		return fmt.Errorf("ReleaseInstance %s: no GPUs found for this instance", id)
	}
	delete(pm.placedTP, id)

	// Drain completion check per touched node, in sorted ID order for determinism
	// (R2): each fired callback schedules a NodeDrainedEvent (and advances its sender's count),
	// so the firing order must be deterministic. For a node that is Draining and now
	// fully free, fire and clear its callback (each node owns a distinct callback, so
	// this cannot double-fire any single node).
	ids := make([]string, 0, len(touched))
	for nodeID := range touched {
		ids = append(ids, nodeID)
	}
	sort.Strings(ids)
	for _, nodeID := range ids {
		node := touched[nodeID]
		if node.State == NodeStateDraining &&
			node.allocatedCount() == 0 &&
			node.drainCallback != nil {
			cb := node.drainCallback
			node.drainCallback = nil
			cb()
		}
	}

	return nil
}

// ProvisionNode creates a new Provisioning-state node for the named pool.
// Samples the provisioning delay and returns (node, readyTime).
// The caller must schedule NodeReadyEvent at readyTime (clock + sampled delay).
func (pm *PlacementManager) ProvisionNode(poolName string, clock int64) (*Node, int64) {
	var poolState *nodePoolState
	for _, p := range pm.pools {
		if p.config.Name == poolName {
			poolState = p
			break
		}
	}
	if poolState == nil {
		panic(fmt.Sprintf("ProvisionNode: unknown pool %q", poolName))
	}

	node := pm.newNode(&poolState.config, NodeStateProvisioning, clock)
	pm.nodesByID[node.ID] = node
	pm.nodesByPool[poolName] = append(pm.nodesByPool[poolName], node)

	delay := poolState.config.ProvisioningDelay.Sample(pm.provisionRng)
	return node, clock + delay
}

// DrainNode initiates draining of the named node.
// Transitions the node Ready → Draining.
// If no instances are allocated, calls callback immediately.
// Otherwise, stores callback for invocation when the last instance is released.
// Returns error if node is unknown or not in Ready state.
func (pm *PlacementManager) DrainNode(nodeID string, callback func()) error {
	node, ok := pm.nodesByID[nodeID]
	if !ok {
		return fmt.Errorf("DrainNode: unknown node %q", nodeID)
	}
	if node.State != NodeStateReady {
		return fmt.Errorf("DrainNode %s: node is in state %q, expected Ready", nodeID, node.State)
	}

	transitionNode(node, NodeStateDraining)

	if node.allocatedCount() == 0 {
		callback() // no instances to wait for — fire immediately
	} else {
		node.drainCallback = callback
	}
	return nil
}

// MarkNodeTerminated transitions a node from Draining → Terminated
// and defensively frees any remaining GPU allocations.
// Also invokes and clears any pending drain callback to prevent memory leaks.
func (pm *PlacementManager) MarkNodeTerminated(nodeID string) error {
	node, ok := pm.nodesByID[nodeID]
	if !ok {
		return fmt.Errorf("MarkNodeTerminated: unknown node %q", nodeID)
	}
	transitionNode(node, NodeStateTerminated)
	for _, gpu := range node.GPUs {
		if id := gpu.AllocatedTo; id != "" {
			// The instance no longer holds this GPU, so the law expects one fewer.
			if pm.placedTP[id]--; pm.placedTP[id] <= 0 {
				delete(pm.placedTP, id)
			}
		}
		gpu.AllocatedTo = ""
	}
	// Clear drain callback if present to prevent memory leak when node is
	// terminated through a different path than normal drain completion.
	if node.drainCallback != nil {
		cb := node.drainCallback
		node.drainCallback = nil
		cb()
	}
	return nil
}

// MarkNodeReady transitions a Provisioning node → Ready.
func (pm *PlacementManager) MarkNodeReady(nodeID string) error {
	node, ok := pm.nodesByID[nodeID]
	if !ok {
		return fmt.Errorf("MarkNodeReady: unknown node %q", nodeID)
	}
	transitionNode(node, NodeStateReady)
	return nil
}

// RetryPendingInstances attempts placement for all pending instances now that room may exist: a
// new node is Ready, or a terminated pod released its GPUs (#3100). Uses index-based iteration (R21: slice can shrink when instances placed).
// Bounded by initial pending count (R19: circuit breaker preventing livelock). Each instance
// is tried at most once per call; unplaced instances remain in pendingInsts for the next
// retry. This ensures O(pending) per call with no unbounded retry.
// Returns the list of instances that were successfully placed, with their node and GPU assignments.
func (pm *PlacementManager) RetryPendingInstances() []placedInstance {
	return pm.retryPending(nil, nil)
}

// retryPending is RetryPendingInstances for pending pods whose ID is given at placement. Before a
// queued pod is tried, claim (when set) returns the ID it is placed under, or false to leave it
// queued in its place; once it is placed, took (when set) is told, before the next pod is
// claimed. Nil claim places every pod under its queued ID.
func (pm *PlacementManager) retryPending(claim func(pendingInstance) (InstanceID, bool), took func(pendingInstance, InstanceID)) []placedInstance {
	if len(pm.pendingInsts) == 0 {
		return nil
	}

	var nowPlaced []placedInstance
	maxIter := len(pm.pendingInsts) // R19: at most one pass through pending list per call
	i := 0
	for i < len(pm.pendingInsts) && i < maxIter {
		p := pm.pendingInsts[i]
		id := p.id
		if claim != nil {
			var ok bool
			if id, ok = claim(p); !ok {
				i++
				continue
			}
		}
		nodeID, gpuIDs, matchedGPUType, err := pm.PlaceInstance(id, p.model, p.gpuType, p.gpus)
		if err == nil {
			if took != nil {
				took(p, id)
			}
			nowPlaced = append(nowPlaced, placedInstance{id: id, nodeID: nodeID, gpuIDs: gpuIDs, model: p.model, gpuType: matchedGPUType, tpDegree: p.tpDegree, simCfg: p.simCfg, role: p.role})
			// Remove from pending, keeping the rest in arrival order: placements are retried in
			// the order they were requested (#741), so the queue is never reordered by a removal.
			pm.pendingInsts = slices.Delete(pm.pendingInsts, i, i+1)
			maxIter-- // the pass covers the placements that were queued when it began
			// Do NOT increment i — the next placement has moved into position i.
		} else {
			i++
		}
	}
	return nowPlaced
}

// AddPending registers an instance of tpDegree GPUs as pending (placement deferred until a node is ready).
func (pm *PlacementManager) AddPending(id InstanceID, model, gpuType string, tpDegree int, simCfg sim.InstanceConfig) {
	pm.AddPendingAt(id, model, gpuType, tpDegree, tpDegree, simCfg, 0)
}

// AddPendingAt is AddPending for an instance of tensor-parallel degree tpDegree that reserves gpus
// GPUs (its whole tp x pp x pcp x dp layout), requested at simulation time at (microseconds).
func (pm *PlacementManager) AddPendingAt(id InstanceID, model, gpuType string, tpDegree, gpus int, simCfg sim.InstanceConfig, at int64) {
	pm.pendingInsts = append(pm.pendingInsts, pendingInstance{
		id:          id,
		model:       model,
		gpuType:     gpuType,
		tpDegree:    tpDegree,
		gpus:        gpus,
		simCfg:      simCfg,
		requestedAt: at,
	})
}

// addPendingPD queues a pod of a P/D pool under its name: it is placed once a rank of role's pool
// and GPUs are free, under the ID its rank gives it (PDRankID).
func (pm *PlacementManager) addPendingPD(name InstanceID, role PoolRole, model, gpuType string, tpDegree, gpus int, simCfg sim.InstanceConfig, at int64) {
	pm.AddPendingAt(name, model, gpuType, tpDegree, gpus, simCfg, at)
	pm.pendingInsts[len(pm.pendingInsts)-1].role = role
}

// cancelNewestPendingPD removes the newest Pending pod of model's role pool, reporting whether
// there was one.
func (pm *PlacementManager) cancelNewestPendingPD(model string, role PoolRole) bool {
	return pm.cancelNewestPending(func(p pendingInstance) bool { return p.role == role && p.model == model })
}

// cancelNewestPending removes the newest Pending pod that match accepts, reporting whether there
// was one.
func (pm *PlacementManager) cancelNewestPending(match func(pendingInstance) bool) bool {
	for i := len(pm.pendingInsts) - 1; i >= 0; i-- {
		if match(pm.pendingInsts[i]) {
			pm.pendingInsts = slices.Delete(pm.pendingInsts, i, i+1)
			return true
		}
	}
	return false
}

// SampleLoadingDelay samples and returns a loading delay in microsecond ticks.
func (pm *PlacementManager) SampleLoadingDelay(cfg *InstanceLifecycleConfig) int64 {
	return cfg.LoadingDelay.Sample(pm.loadingRng)
}
