package cmd

import (
	"fmt"
	sim "github.com/inference-sim/inference-sim/sim"
	"math"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/scenario"

	blisschemas "github.com/inference-sim/inference-sim/substrate/contracts"
	latencykernel "github.com/inference-sim/inference-sim/substrate/kernel"
)

// How the host adopts an SGLang run (inference-sim#2587, design SIM-21). The host reads what the
// scenario states of the deployment (the model, the hardware, the parallel widths, the nodes)
// from the substrate's documents, builds the engine the scenario names, and adopts what the engine
// resolved: its plan and its host facts (engine.Adopt). No rule of another engine runs on the
// scenario and no value is rewritten into another engine's form.

// adoptedSGLangRun is what the host holds of the run's SGLang pool after the Adopt step. It is nil
// when the run is not an SGLang run.
type adoptedSGLangRun struct {
	// inputs are the kernel's inputs of the pool, opened with SGLang's rules and lowering: the
	// neutral facts of the deployment (the chip, the model graph, the cluster).
	inputs latencykernel.Inputs
	// k is the pool's SGLang kernel, which prices its host work and its weight loads.
	k          *latencykernel.Kernel
	packaging  scenario.Packaging
	adopted    engine.Adopted
	drafting   engine.DraftSpec
	speculates bool
}

var adoptedSGLang *adoptedSGLangRun

// openedSGLangPool is the first pool of an SGLang scenario opened and adopted.
type openedSGLangPool struct {
	run   *adoptedSGLangRun
	sc    *scenario.Scenario
	dep   *deployment.Deployment
	shape scenarioShapeT
	eng   engine.Engine
}

// openSGLangPool reads the scenario file name in dir, builds the engine it names for its first
// pool, and adopts what the engine states. It sets no global of the run, so a variant of the
// scenario for another chip (SIM-17) is opened the same way, once.
func openSGLangPool(name, dir string, ref engineRef) (openedSGLangPool, error) {
	data := mustRunData()
	path := filepath.Join(dir, name)
	sc, dep, err := blisschemas.LoadBundle(path)
	if err != nil {
		return openedSGLangPool{}, err
	}
	shape := neutralShape(sc.Model, sc, dep, ref.Version)
	if !slices.Contains(shape.Roles, deployment.RolePrefill) && len(shape.Roles) > 1 {
		return openedSGLangPool{}, fmt.Errorf("states %d colocated pools; a run simulates one colocated "+
			"engine, so state one pool and scale it with --num-instances", len(shape.Roles))
	}
	// A pool in a role the engine declares it does not serve is refused before anything is built for
	// it. The engine's roles are checked again from its host facts once it is built.
	served := sglangServedRoles()
	for _, r := range shape.Roles {
		if !slices.Contains(served, engine.Role(r)) {
			return openedSGLangPool{}, fmt.Errorf("engine %s: %s", ref, roleRefusal(r, served))
		}
	}
	in, err := latencykernel.OpenInputs(name, sglangRepos(dir, data), 0)
	if err != nil {
		return openedSGLangPool{}, err
	}
	pk, err := in.Scenario.Cluster.Packaging(in.Chip)
	if err != nil {
		return openedSGLangPool{}, err
	}
	registerContractEngines()
	spec := engine.Spec{Kind: ref.Kind, UpstreamVersion: ref.Version, Roots: contractRoots(path), Pool: 0, Seed: seed}
	eng, err := newContractEngine(spec, data)
	if err != nil {
		return openedSGLangPool{}, fmt.Errorf("engine %s: %w", ref, err)
	}
	k := sglangKernels.get(0)
	a, err := engine.Adopt(eng)
	if err != nil {
		return openedSGLangPool{}, fmt.Errorf("engine %s: %w", ref, err)
	}
	// The roles the engine serves decide which pools the host may start: a pool in a role the
	// engine does not serve is refused before any request is made, not run and dropped.
	for _, r := range shape.Roles {
		if !slices.Contains(a.Facts.Roles, engine.Role(r)) {
			return openedSGLangPool{}, fmt.Errorf("engine %s: %s", ref, roleRefusal(r, a.Facts.Roles))
		}
	}
	s := &adoptedSGLangRun{inputs: in, packaging: pk, adopted: a, k: k}
	if d, ok := eng.(engine.Drafting); ok && a.Plan.Drafts.Chain > 0 {
		s.drafting, s.speculates = d.Drafting(), true
		if err := s.drafting.Validate(); err != nil {
			return openedSGLangPool{}, fmt.Errorf("engine %s: %w", ref, err)
		}
	}
	adoptedEngines[keyOf(spec)] = eng
	return openedSGLangPool{run: s, sc: sc, dep: dep, shape: shape, eng: eng}, nil
}

// adoptedEngines are the engines built to adopt a pool and not yet handed to the cluster, by the
// spec that would build them. The first engine the host asks for with that spec is the one built
// to adopt it: an adopted engine is only read (its plan and facts are pure), so nothing it holds
// differs from a fresh build's, and the pool's kernel is held once.
var adoptedEngines = map[adoptedKey]engine.Engine{}

type adoptedKey struct {
	kind, version, scenario string
	pool                    int
	seed                    int64
}

func keyOf(s engine.Spec) adoptedKey {
	return adoptedKey{s.Kind, s.UpstreamVersion, s.Roots["scenario"], s.Pool, s.Seed}
}

func takeAdoptedEngine(s engine.Spec) (engine.Engine, bool) {
	k := keyOf(s)
	e, ok := adoptedEngines[k]
	delete(adoptedEngines, k)
	return e, ok
}

// adoptSGLangRun adopts the scenario's first pool for an SGLang run and sets the run's host-side
// state from it.
func adoptSGLangRun(cmd *cobra.Command, ref engineRef) {
	sglangKernels.reset()
	adoptedSGLang = nil
	adoptedEngines = map[adoptedKey]engine.Engine{}
	kernelOpened, kernelPDOpened = nil, nil
	o, err := openSGLangPool(kernelScenario, kernelScenarioDir, ref)
	if err != nil {
		logrus.Fatalf("scenario %q: %v", kernelScenario, err)
	}
	s, sc, dep, shape, eng := o.run, o.sc, o.dep, o.shape, o.eng
	a, in := s.adopted, s.inputs
	adoptedSGLang = s

	// The facts the scenario states of the deployment, engine-neutrally.
	scenarioShape = shape
	scenarioOffload, scenarioDecodeOffload = runOffloads(shape)
	adoptScenarioRouter(shape)
	acceptanceRecord, poolSpeculation = nil, nil
	prefixCacheRecords = nil
	pool := dep.Pools[0]
	model = strings.ToLower(sc.Model)
	gpu = sc.Cluster.Hardware
	tensorParallelism, dataParallelism = pool.Parallel.TP, max(pool.Parallel.DP, 1)
	enableExpertParallel = pool.Parallel.EnableExpertParallel
	kernelDeploymentExperts, kernelDeploymentTopK = expertCountsOf(in)
	// What the engine resolved, as the plan states it.
	p := a.Plan
	// The simulator's cluster configuration still wants a KV block count; the engine's own pool is
	// the only source, and the cluster reads the engine's snapshot for every later decision.
	totalKVBlocks = eng.Snapshot().KVBlocksTotal
	blockSizeTokens = int64(p.PageTokens)
	maxNumSeqs = int64(p.Batch.Requests)
	maxNumBatchedTokens = int64(p.Batch.Tokens)
	maxModelLen = int64(p.MaxContext)
	numSpeculativeTokens = p.Drafts.Chain
	speculativeMethod = s.drafting.Method
	// The queue order, preemption, prefix caching and the long-prefill mechanism are the engine's
	// own and are recorded, not read (design §6.3): the instance scheduler the host holds is its
	// default, and the engine orders its queue itself.
	// The instance configuration still carries a scheduler, a preemption policy, a long-prefill
	// threshold and a balancing mode, and the engine driver reads none of them: SGLang orders its
	// queue, retracts, chunks and balances itself (its values are recorded in the host facts,
	// queue_order, preemption, long_prefill_chunk). None is vLLM's default; the names below are
	// the configuration's neutral "unspecified" and are not adopted from any engine.
	scheduler, preemptionPolicy = unusedInstancePolicy, unusedInstancePolicy
	longPrefillTokenThreshold = 0
	dpLoadBalancing = unusedBalancing
	if m := shape.DPLoadBalancings[0]; m != "" {
		dpLoadBalancing = string(m)
	}
	logrus.Infof("deployment from scenario %s -- model %s, hardware %s, tp %d, dp %d, expert-parallel %t; "+
		"engine %s adopted -- page %d tokens, max running requests %d, tokens a step %d, max context %d, speculative tokens %d",
		kernelScenario, model, gpu, tensorParallelism, dataParallelism, enableExpertParallel,
		ref, blockSizeTokens, maxNumSeqs, maxNumBatchedTokens, maxModelLen, numSpeculativeTokens)
}

// roleRefusal is the refusal of a pool in a role the engine does not serve. A disaggregated pair
// names the open issue the engine cites, so the matrix classifies it as it always has.
func roleRefusal(r deployment.Role, served []engine.Role) string {
	names := make([]string, len(served))
	for i, s := range served {
		names[i] = string(s)
	}
	msg := fmt.Sprintf("the scenario states a %s pool and the engine serves only %s", r, strings.Join(names, ", "))
	if r == deployment.RolePrefill || r == deployment.RoleDecode {
		msg = "prefill/decode disaggregation is not modelled yet (inference-sim/inference-sim#2351): " + msg
	}
	return msg
}

// neutralShape is the deployment's shape as the scenario states it, with no engine block read.
func neutralShape(modelName string, sc *scenario.Scenario, dep *deployment.Deployment, release string) scenarioShapeT {
	sh := scenarioShapeT{Roles: make([]deployment.Role, len(dep.Pools)), StatesOffload: dep.StatesOffload(),
		Model: modelName, Acceptance: sc.Acceptance, WorkloadBinding: scenarioWorkloadBinding(sc), EngineVersion: release,
		Router: dep.Router, Labels: make([]map[string]string, len(dep.Pools)), Dir: kernelScenarioDir}
	if dep.PDTransfer != nil {
		sh.PDConnector = dep.PDTransfer.Connector
	}
	if dep.Offload != nil {
		o := *dep.Offload
		o.Tiers = append([]deployment.Tier(nil), dep.Offload.Tiers...)
		sh.Offload = &o
	}
	for i, p := range dep.Pools {
		var po *deployment.Offload
		if o := dep.PoolOffload(i); o != nil {
			c := *o
			c.Tiers = append([]deployment.Tier(nil), o.Tiers...)
			po = &c
		}
		pc := ""
		if t := dep.PoolPDTransfer(i); t != nil {
			pc = t.Connector
		}
		sh.PoolOffloads = append(sh.PoolOffloads, po)
		sh.PoolPDConnectors = append(sh.PoolPDConnectors, pc)
		sh.Roles[i] = p.Role
		sh.Labels[i] = p.Labels
		sh.LongPrefillTokenThresholds = append(sh.LongPrefillTokenThresholds, 0)
		sh.DPLoadBalancings = append(sh.DPLoadBalancings, p.Parallel.DataParallelLoadBalancing)
		sh.Unmodelled = append(sh.Unmodelled, nil)
	}
	return sh
}

// expertCountsOf is the routed experts and experts per token of the pool's model graph, 0 for a
// dense model.
func expertCountsOf(in latencykernel.Inputs) (experts, topK int) {
	for _, kind := range in.Model.LayerKinds {
		for _, n := range kind.Nodes {
			if n.Op == "GroupedGEMM" {
				return n.Experts, n.TopK
			}
		}
	}
	return 0, 0
}

// hostCosts is the latency model the host holds for an SGLang pool: the host work around a request,
// priced by the pool's kernel from the registry's coefficients of SGLang's own code. Its step time
// is the engine's, never the host's, so it answers none.
type hostCosts struct {
	post, perToken time.Duration
	stream         int
}

func (h hostCosts) StepTime(batch []*latencyRequest) int64 { return 1 }
func (h hostCosts) QueueingTime(req *latencyRequest) int64 { return 0 }
func (h hostCosts) OutputTokenProcessingTime() int64       { return h.perToken.Microseconds() }
func (h hostCosts) PostDecodeFixedOverhead() int64         { return h.post.Microseconds() }

// latency is the host's latency model of the pool, from the pool's SGLang kernel.
func (s *adoptedSGLangRun) latency() latencyModel {
	hc := hostCosts{}
	if k := s.k; k != nil {
		hc.post, hc.perToken = k.CompletionOverhead(), k.OutputTokenOverhead()
	}
	if st, ok := s.adopted.Facts.Stream.Get(); ok {
		hc.stream = st.Interval
	}
	return hc
}

// weightLoader prices the load of an instance's weights from a tier on the kernel of the chip the
// instance is placed on: the scenario's own, or the variant opened for another chip (SIM-17).
func (s *adoptedSGLangRun) weightLoader(variants map[string]*poolChip) func(gpu, tier string, tpDegree int) (time.Duration, error) {
	return func(g, tier string, tpDegree int) (time.Duration, error) {
		run := s
		if v, ok := variants[strings.ToLower(g)]; ok && v.sg != nil {
			run = v.sg
		}
		return weightLoadTime(run.k, run.packaging.GPUsPerNode, tier, tpDegree)
	}
}

// requireWeightSource refuses a weight source that the kernel of any chip the run places instances
// on cannot price.
func (s *adoptedSGLangRun) requireWeightSource(tier string, variants map[string]*poolChip) {
	chips := map[string]*adoptedSGLangRun{gpu: s}
	for _, v := range variants {
		if v.sg != nil {
			chips[v.chip] = v.sg
		}
	}
	names := make([]string, 0, len(chips))
	for c := range chips {
		names = append(names, c)
	}
	slices.Sort(names)
	for _, c := range names {
		if d := chips[c].k.TierTime(tier, kernel.DirectionFromTier, 1, 1); d < 0 || d >= time.Duration(math.MaxInt64/4) {
			logrus.Fatalf("policy bundle instance_lifecycle.weight_source %q cannot be priced on chip %q: the coefficient sets "+
				"of the scenario carry no %s, %s and %s for it (the registry set cost-model-offload-tiers; the catalog's "+
				"storage tiers are in catalog/devices/storage.yaml)", tier, c, coefficient.OffloadTierReadRate(tier),
				coefficient.OffloadTierWriteRate(tier), coefficient.OffloadTierBaseLatency(tier))
		}
	}
}

// The instance configuration's placeholders for settings an SGLang pool decides itself. The
// engine driver does not read them.
const (
	unusedInstancePolicy = "fcfs"
	unusedBalancing      = sim.DPLoadBalancingInternal
)
