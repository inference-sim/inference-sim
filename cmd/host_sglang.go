package cmd

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/inference-sim/inference-sim/engines/vllm/core/build"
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
	inputs     latencykernel.Inputs
	packaging  scenario.Packaging
	adopted    engine.Adopted
	drafting   engine.DraftSpec
	speculates bool
}

var adoptedSGLang *adoptedSGLangRun

// adoptSGLangRun adopts the scenario's first pool for an SGLang run and sets the run's host-side
// state from it.
func adoptSGLangRun(cmd *cobra.Command, ref engineRef) {
	sglangKernels.reset()
	adoptedSGLang = nil
	kernelOpened, kernelPDOpened = nil, nil
	data := mustRunData()
	sc, dep, err := blisschemas.LoadBundle(engineScenarioPath())
	if err != nil {
		logrus.Fatalf("scenario %q: %v", kernelScenario, err)
	}
	shape := neutralShape(sc.Model, sc, dep, ref.Version)
	if !slices.Contains(shape.Roles, deployment.RolePrefill) && len(shape.Roles) > 1 {
		logrus.Fatalf("scenario %q states %d colocated pools; a run simulates one colocated "+
			"engine, so state one pool and scale it with --num-instances", kernelScenario, len(shape.Roles))
	}
	in, err := latencykernel.OpenInputs(kernelScenario, sglangRepos(kernelScenarioDir, data), 0)
	if err != nil {
		logrus.Fatalf("scenario %q: %v", kernelScenario, err)
	}
	pk, err := in.Scenario.Cluster.Packaging(in.Chip)
	if err != nil {
		logrus.Fatalf("scenario %q: %v", kernelScenario, err)
	}
	registerContractEngines()
	eng, err := newContractEngine(engine.Spec{Kind: ref.Kind, UpstreamVersion: ref.Version,
		Roots: contractRoots(engineScenarioPath()), Pool: 0, Seed: seed}, data)
	if err != nil {
		logrus.Fatalf("scenario %q: engine %s: %v", kernelScenario, ref, err)
	}
	a, err := engine.Adopt(eng)
	if err != nil {
		logrus.Fatalf("scenario %q: engine %s: %v", kernelScenario, ref, err)
	}
	// The roles the engine serves decide which pools the host may start: a pool in a role the
	// engine does not serve is refused before any request is made, not run and dropped.
	for _, r := range shape.Roles {
		if !slices.Contains(a.Facts.Roles, r) {
			logrus.Fatalf("scenario %q: engine %s: %s", kernelScenario, ref, roleRefusal(r, a.Facts.Roles))
		}
	}
	s := &adoptedSGLangRun{inputs: in, packaging: pk, adopted: a}
	if d, ok := eng.(engine.Drafting); ok && a.Plan.Drafts.Chain > 0 {
		s.drafting, s.speculates = d.Drafting(), true
		if err := s.drafting.Validate(); err != nil {
			logrus.Fatalf("scenario %q: engine %s: %v", kernelScenario, ref, err)
		}
	}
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
	scheduler, preemptionPolicy = "fcfs", "fcfs"
	longPrefillTokenThreshold = 0
	dpLoadBalancing = defaultDPLoadBalancing
	if m := shape.DPLoadBalancings[0]; m != "" {
		dpLoadBalancing = string(m.Mode())
	}
	logrus.Infof("deployment from scenario %s -- model %s, hardware %s, tp %d, dp %d, expert-parallel %t; "+
		"engine %s adopted -- page %d tokens, max running requests %d, tokens a step %d, max context %d, speculative tokens %d",
		kernelScenario, model, gpu, tensorParallelism, dataParallelism, enableExpertParallel,
		ref, blockSizeTokens, maxNumSeqs, maxNumBatchedTokens, maxModelLen, numSpeculativeTokens)
}

// roleRefusal is the refusal of a pool in a role the engine does not serve. A disaggregated pair
// names the open issue the engine cites, so the matrix classifies it as it always has.
func roleRefusal(r deployment.Role, served []deployment.Role) string {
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
		Model: modelName, Acceptance: sc.Acceptance, WorkloadBinding: sc.Workload, EngineVersion: release,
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

// sglangAcceptanceInputs states the engine's part of an acceptance lookup from what the engine
// declared (engine.Drafting), under the engine's own key.
func (s *adoptedSGLangRun) acceptanceInputs(in build.AcceptanceInputs) build.AcceptanceInputs {
	d := s.drafting
	in.Engine, in.Drafter = d.Engine, d.Drafter
	in.DraftSampler, in.Verifier = d.DraftSampler, d.Verifier
	in.DefaultDraftSampler, in.DefaultVerifier = d.DefaultDraftSampler, d.DefaultVerifier
	return in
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
	k := sglangKernels.get(0)
	hc := hostCosts{}
	if k != nil {
		hc.post, hc.perToken = k.CompletionOverhead(), k.OutputTokenOverhead()
	}
	if st, ok := s.adopted.Facts.Stream.Get(); ok {
		hc.stream = st.Interval
	}
	return hc
}

// weightLoader prices the load of an instance's weights from a tier on the pool's kernel.
func (s *adoptedSGLangRun) weightLoader() func(gpu, tier string, tpDegree int) (time.Duration, error) {
	return func(_, tier string, tpDegree int) (time.Duration, error) {
		return weightLoadTime(sglangKernels.get(0), s.packaging.GPUsPerNode, tier, tpDegree)
	}
}

// requireWeightSource refuses a weight source the pool's kernel cannot price.
func (s *adoptedSGLangRun) requireWeightSource(tier string) {
	if d := sglangKernels.get(0).TierTime(tier, kernel.DirectionFromTier, 1, 1); d < 0 || d >= time.Duration(math.MaxInt64/4) {
		logrus.Fatalf("policy bundle instance_lifecycle.weight_source %q cannot be priced on chip %q: the coefficient sets "+
			"of the scenario carry no %s, %s and %s for it (the registry set cost-model-offload-tiers; the catalog's "+
			"storage tiers are in catalog/devices/storage.yaml)", tier, gpu, coefficient.OffloadTierReadRate(tier),
			coefficient.OffloadTierWriteRate(tier), coefficient.OffloadTierBaseLatency(tier))
	}
}
