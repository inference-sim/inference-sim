package cmd

import (
	"fmt"
	"math"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/inference-sim/inference-sim/sim/cluster"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"

	latencykernel "github.com/inference-sim/inference-sim/substrate/kernel"
)

// A disaggregated SGLang run (inference-sim#2351). The pairing is the scenario's: its prefill and decode
// pools, in the nodes the deployment gives each. The handoff is the engine's: each engine states its KV
// pushes (engine.Transfer) and its control messages (engine.Peered), and the cluster runs them as the push
// model (cluster.DeploymentConfig.PDPush). What the host adds is where each instance sits, because the
// link a push crosses depends on it: the node of an instance's workers, in the numbering of its own pool,
// and the global node a pool's first node is.
//
// Named limits: a handoff is priced over the NIC between nodes (and over NVLink within one node); the
// multi-node NVLink rack path that vLLM's host prices with VLLM_USE_MNNVL is not stated for SGLang, so a
// rack of NVL72 trays prices its handoffs over the NIC.

// sglangPDPool is one pool of a disaggregated SGLang run, placed.
type sglangPDPool struct {
	role        deployment.Role
	index       int
	nodes       int // the pool's nodes
	firstNode   int // the cluster node the pool starts at
	gpusPerNode int
	groupGPUs   int // the GPUs of one instance: tp x pp x dp
	k           *latencykernel.Kernel
}

// groupNode is the node, counted from the pool's first, that holds the first GPU of the pool's g-th
// instance: instances that fit a node fill it before the next, and a wider one starts at a whole node.
func (p sglangPDPool) groupNode(g int) int {
	n := p.gpusPerNode
	switch {
	case n <= 0:
		return 0
	case p.groupGPUs <= n:
		return g / max(n/max(p.groupGPUs, 1), 1)
	}
	return g * (p.groupGPUs / n)
}

// capacity is how many instances the pool's nodes hold; 0 for a layout that shares a node boundary.
func (p sglangPDPool) capacity() int {
	n := p.gpusPerNode
	switch {
	case n <= 0:
		return p.nodes
	case p.groupGPUs <= n:
		return p.nodes * (n / max(p.groupGPUs, 1))
	case p.groupGPUs%n != 0:
		return 0
	}
	return p.nodes / (p.groupGPUs / n)
}

// local is the endpoint of the pool's g-th instance in the pool's own numbering. Every node is its own rack.
func (p sglangPDPool) local(g int) plan.Endpoint {
	n := p.groupNode(g)
	return plan.Endpoint{Node: n, Rack: n}
}

// global is the placement of an endpoint of this pool in the cluster's numbering: the pool's origin added to each
// coordinate.
func (p sglangPDPool) global(at plan.Endpoint) kernel.Placement {
	return kernel.Placement{Node: p.firstNode + at.Node, Rack: p.firstNode + at.Rack, Pool: p.role}
}

// sglangPDRun is the placement of a disaggregated SGLang run's two pools.
type sglangPDRun struct {
	prefill, decode sglangPDPool
}

// sglangPD is the run's placement; nil for a colocated run and for every vLLM run.
var sglangPD *sglangPDRun

func (r *sglangPDRun) poolOf(index int) sglangPDPool {
	if index >= runTopology().Prefill {
		return r.decode
	}
	return r.prefill
}

func instanceIndex(id cluster.InstanceID) int {
	n, err := strconv.Atoi(strings.TrimPrefix(string(id), "instance_"))
	if err != nil || n < 0 {
		panic(fmt.Sprintf("instance endpoint: unexpected instance id %q", id))
	}
	return n
}

// instanceEndpoint is where each instance sits, in the numbering of its own pool. Instances are numbered prefill
// first, then decode.
func (r *sglangPDRun) instanceEndpoint() func(cluster.InstanceID) plan.Endpoint {
	if r == nil {
		return nil
	}
	first := runTopology().Prefill
	return func(id cluster.InstanceID) plan.Endpoint {
		n := instanceIndex(id)
		if n >= first {
			return r.decode.local(n - first)
		}
		return r.prefill.local(n)
	}
}

// requireCapacity refuses a run whose instances do not fit their pool's nodes.
func (r *sglangPDRun) requireCapacity() {
	if r == nil {
		return
	}
	top := runTopology()
	for _, c := range []struct {
		p sglangPDPool
		n int
	}{{r.prefill, top.Prefill}, {r.decode, top.Decode}} {
		if got := c.p.capacity(); c.n > got {
			logrus.Fatalf("scenario %q: %d %s instances of %d GPUs do not fit the pool's %d node(s) of %d GPUs (room for %d)",
				kernelScenario, c.n, c.p.role, c.p.groupGPUs, c.p.nodes, c.p.gpusPerNode, got)
		}
	}
}

// openSGLangPDPools places a disaggregated run's pools and adopts the engine of each (engine.Adopt),
// which also refuses a role the engine does not serve. The first pool is already adopted (openSGLangPool).
func openSGLangPDPools(name, dir string, ref engineRef, first openedSGLangPool) (*sglangPDRun, error) {
	dep := first.dep
	var run sglangPDRun
	var havePrefill, haveDecode bool
	data := mustRunData()
	firstNode := 0
	for i, pool := range dep.Pools {
		if len(pool.GPUPlacements) > 0 {
			return nil, fmt.Errorf("SGLang P/D does not support gpu_placements; the %s pool must use whole-node placement", pool.Role)
		}
		if i > 0 {
			spec := engine.Spec{Kind: ref.Kind, UpstreamVersion: ref.Version, Roots: contractRoots(filepath.Join(dir, name)), Pool: i, Seed: seed}
			eng, err := newContractEngine(spec, data)
			if err != nil {
				return nil, fmt.Errorf("engine %s: pool %d: %w", ref, i, err)
			}
			a, err := engine.Adopt(eng)
			if err != nil {
				return nil, fmt.Errorf("engine %s: pool %d: %w", ref, i, err)
			}
			served := false
			for _, r := range a.Facts.Roles {
				served = served || r == engine.Role(pool.Role)
			}
			if !served {
				return nil, fmt.Errorf("engine %s: pool %d: %s", ref, i, roleRefusal(pool.Role, a.Facts.Roles))
			}
			adoptedEngines[keyOf(spec)] = eng
		}
		in, err := latencykernel.OpenInputs(name, sglangRepos(dir, data), i)
		if err != nil {
			return nil, err
		}
		pk, err := in.Scenario.Cluster.Packaging(in.Chip)
		if err != nil {
			return nil, err
		}
		p := sglangPDPool{role: pool.Role, index: i, nodes: pool.Nodes, firstNode: firstNode, gpusPerNode: pk.GPUsPerNode,
			groupGPUs: max(1, pool.Parallel.TP) * max(1, pool.Parallel.PP) * max(1, pool.Parallel.DP), k: sglangKernels.get(i)}
		firstNode += pool.Nodes
		switch pool.Role {
		case deployment.RolePrefill:
			run.prefill, havePrefill = p, true
		case deployment.RoleDecode:
			run.decode, haveDecode = p, true
		default:
			return nil, fmt.Errorf("pool %d has the role %q; a disaggregated SGLang run takes a prefill and a decode pool", i, pool.Role)
		}
	}
	if !havePrefill || !haveDecode {
		return nil, fmt.Errorf("a disaggregated SGLang run takes one prefill and one decode pool")
	}
	if run.prefill.k == nil || run.decode.k == nil {
		return nil, fmt.Errorf("the engine of a pool opened no kernel")
	}
	return &run, nil
}

// placeSGLangInstance states where an instance of a disaggregated run sits, which its engine's pushes leave from
// (engine.Placeable): an engine built from one pool's engine block would state the pool's first node for every instance.
func placeSGLangInstance(eng engine.Engine, index int) error {
	if sglangPD == nil {
		return nil
	}
	p := sglangPD.poolOf(index)
	at := sglangPD.instanceEndpoint()(cluster.InstanceID(fmt.Sprintf("instance_%d", index)))
	if err := engine.Place(eng, at, p.nodes); err != nil {
		return fmt.Errorf("instance_%d: %w", index, err)
	}
	return nil
}

// peerWriteDemand prices a push of the engine's KV to a peer (sim.PeerWritePricer): the bytes the engine states over the
// links between the two nodes, from the pool that sends to the other pool of the run. A move within one node is an
// NVLink copy. The kernel of the sending pool states the links and the floor.
func (r *sglangPDRun) peerWriteDemand(pool int, p plan.PoolPlan, t engine.Transfer, bytes int64) (kernel.TransferDemand, error) {
	if bytes <= 0 {
		return kernel.TransferDemand{}, fmt.Errorf("a peer WRITE of %d bytes", bytes)
	}
	own, other := r.prefill, r.decode
	switch pool {
	case r.decode.index:
		own, other = r.decode, r.prefill
	case r.prefill.index:
	default:
		return kernel.TransferDemand{}, fmt.Errorf("pool %d is neither the run's prefill nor its decode pool", pool)
	}
	if err := ownEndpoint(p, t.Move.From); err != nil {
		return kernel.TransferDemand{}, fmt.Errorf("peer WRITE source: %w", err)
	}
	if t.Move.To.Node < 0 || t.Move.To.Rack < 0 || t.Move.From.Node < 0 || t.Move.From.Rack < 0 {
		return kernel.TransferDemand{}, fmt.Errorf("peer WRITE ends %+v -> %+v do not resolve", t.Move.From, t.Move.To)
	}
	from, to := own.global(t.Move.From), other.global(t.Move.To)
	d := own.k.PDTransferDemand(max(int(t.Move.Tokens), 1), from, to)
	d.Bytes = bytes
	if err := d.Check(); err != nil {
		return kernel.TransferDemand{}, fmt.Errorf("the kernel's demand for a peer WRITE from %+v to %+v is malformed: %w", from, to, err)
	}
	if at := d.AloneTime(); at < 0 || at >= time.Duration(math.MaxInt64/2) {
		return kernel.TransferDemand{}, fmt.Errorf("the kernel cannot price a peer WRITE of %d bytes from %+v to %+v (it reports %v): "+
			"the link between them states no bandwidth", bytes, from, to, at)
	}
	return d, nil
}

// takeSGLangPDTopology gives a disaggregated run that states no topology (no instance counts, no --num-instances) the
// one its pools hold: every instance each pool's nodes have room for, as a vLLM pair takes it (takePDTopologyFromPools).
func takeSGLangPDTopology(cmd *cobra.Command) {
	if cmd.Flags().Changed("num-instances") || prefillInstances != 0 || decodeInstances != 0 || prefillDecodeInstances != 0 || encodeInstances != 0 {
		return
	}
	p, d := sglangPD.prefill.capacity(), sglangPD.decode.capacity()
	if p < 1 || d < 1 {
		logrus.Fatalf("scenario %q: the pools hold %d prefill and %d decode instance(s) at their layout; give each the nodes its layout needs",
			kernelScenario, p, d)
	}
	prefillInstances, decodeInstances, numInstances = p, d, p+d
	logrus.Warnf("P/D topology taken from the scenario's pools: %d prefill and %d decode instance(s)", p, d)
}
