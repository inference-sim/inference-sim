package cmd

import (
	"errors"
	"fmt"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/acceptance"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	specmodel "github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"path/filepath"
	"sort"
	"sync"

	"github.com/sirupsen/logrus"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/env"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"
	latencykernel "github.com/inference-sim/inference-sim/substrate/kernel"
	"github.com/inference-sim/inference-sim/substrate/load"

	sim "github.com/inference-sim/inference-sim/sim"
	simworkload "github.com/inference-sim/inference-sim/sim/workload"

	blissglang "github.com/inference-sim/inference-sim/engines/sglang"
	sglangsched "github.com/inference-sim/inference-sim/engines/sglang/core/sched"
	coresglang "github.com/inference-sim/inference-sim/engines/sglang/core/sglang"
	sglanglower "github.com/inference-sim/inference-sim/engines/sglang/lower"
	sglangrules "github.com/inference-sim/inference-sim/engines/sglang/rules"
	"github.com/inference-sim/inference-sim/engines/sglang/sglangengine"
)

// The SGLang engine kind. the SGLang engine builds the engine from a host's pool (sglangengine.Host); this
// file is the host. It opens the scenario's pool through the latency kernel, with SGLang's rules
// (engines/sglang/rules) and its lowering of the pool (engines/sglang/lower), and hands the engine the
// kernel and the facts SGLang's resolution reads of the chip and the model.

// engineKindSGLang is the SGLang engine kind.
const engineKindSGLang = "sglang"

// sglangContextOverheadGiB is the device memory CUDA and the driver hold before a model loads, on
// each chip: the total the driver reports less the free figure vLLM's start-up logs on that chip
// (the substrate catalog/hardware/<chip>.yaml, _comment_memory, each with its InferenceX run). On
// the H200 vLLM reads 137.64 GiB free of the 139.8 GiB, 2.16 GiB. SGLang reads the same free figure
// before it loads the weights (get_available_gpu_memory, tp_worker.py@297e54fd), but no SGLang log
// states it, so it is vLLM's measurement carried over. A chip with no entry is refused until its
// figure is measured.
//
// The b200 figure is SGLang's own: its start-up line `Load weight begin. avail mem=176.17 GB` (TP1) and
// 176.23 (TP0) against the catalog's 178.35 GiB gives 2.12 to 2.18 GiB, taken as the midpoint 2.15
// (vLLM's line gives 2.42). The b300 figure is the b200 SGLang figure plus vLLM's b300 minus b200
// difference (2.45 - 2.42): no SGLang log states it.
var sglangContextOverheadGiB = map[string]float64{
	"h100":        79.19 - 76.0,
	"h200":        2.16,
	"b200":        2.15,
	"b300":        2.18,
	"gb200-nvl72": 184.0 - 180.15,
	"gb300":       276.62 - 273.04,
	// SM120, SM80 and SM89. No SGLang or vLLM log states the free memory on these parts. SGLang's own
	// start-up line states it on two others, against nvidia-smi's memory.total in the same job log
	// (SGLang nightly run 43035132369): the RTX 5090 (SM120, GB202) `Load weight begin. avail mem=30.68 GB`
	// of 32607 MiB = 31.84 GiB, 1.16 GiB held; the H100 `avail mem=78.51 GB` of 81559 MiB = 79.65 GiB,
	// 1.14 GiB held. rtx6000pro-server is the same GB202 die and SM120 as the 5090, and its catalog memory
	// is nvidia-smi's total, so the 5090's 1.16 is transferred to it as is. The A100 and the L40S have no
	// figure of their own: the 1.15 GiB they take is ASSUMED, the mean of the two measured parts, which
	// agree within 0.02 GiB across SM90 and SM120. The a100 catalog memory is nvidia-smi's 81920 MiB, so
	// 1.15 is what it holds; the l40s catalog states 48.0 GiB where nvidia-smi reports 46068 MiB = 44.99
	// GiB (ECC on, https://thundergolfer.com/blog/nvidia-gpu-memory-capacity), so its entry also holds
	// the 3.01 GiB the device does not expose.
	"rtx6000pro-server": 31.84 - 30.68,
	"a100-80":           1.15,
	"a100-sxm":          1.15,
	"l40s":              48.0 - 46068.0/1024 + 1.15,
}

type sglangHost struct{ data *load.Data }

// sglangRepos is the roots and engine hooks a SGLang scenario opens with.
func sglangRepos(dir string, data *load.Data) latencykernel.Repos {
	return latencykernel.Repos{
		Scenarios:     dir,
		Data:          data,
		Rules:         latencykernel.RulesFrom(sglangrules.Lookup),
		RulesKind:     sglangrules.Kind,
		RulesVersions: sglangrules.Versions,
		// A separate EAGLE3 draft checkpoint is a catalog model of its own, which the kernel grafts onto the
		// target as its speculator; the engine names it from the pool's stated engine block.
		DraftModel: func(dep *deployment.Deployment, pool int) (string, error) {
			return sglanglower.DrafterOfBlock(sglanglower.PoolInput{Deployment: dep, PoolIndex: pool})
		},
		Lower: func(in latencykernel.Inputs) (*plan.Lowered, error) {
			return sglanglower.Pool(sglanglower.PoolInput{Deployment: in.Deployment, PoolIndex: in.PoolIndex, Model: in.Model, Draft: in.Draft, Chip: in.Chip})
		},
	}
}

// Open implements sglangengine.Host: the pool the spec selects, opened from the scenario file the
// spec's roots name.
func (h sglangHost) Open(s engine.Spec) (sglangengine.Pool, error) {
	path := s.Roots[sglangengine.RootScenario]
	if path == "" {
		return sglangengine.Pool{}, fmt.Errorf("sglang engine: Roots[%q] must name the scenario file", sglangengine.RootScenario)
	}
	in, err := latencykernel.OpenInputs(filepath.Base(path), sglangRepos(filepath.Dir(path), h.data), s.Pool)
	if err != nil {
		return sglangengine.Pool{}, err
	}
	pin := sglanglower.PoolInput{Deployment: in.Deployment, PoolIndex: in.PoolIndex, Model: in.Model, Draft: in.Draft, Chip: in.Chip}
	// How a drafter's passes run is the engine's statement, not the catalog's: the pool's lowering
	// states it in its plan (Drafts.FirstPassRows, PassRequests) and the kernel is told it here, as
	// the vLLM host does from its settings. A pool that does not speculate states none.
	low, err := sglanglower.Pool(pin)
	if err != nil {
		return sglangengine.Pool{}, err
	}
	in.DraftFirstPassRows, in.DraftPassRequests = low.Plan.Drafts.FirstPassRows, low.Plan.Drafts.PassRequests
	k, err := latencykernel.NewGrouped(in, latencykernel.GroupWith(in.Rules))
	if err != nil {
		return sglangengine.Pool{}, err
	}
	// The kernel registers the coefficients it priced with the run's Data, so the Result's
	// selected-entry report covers this pool as it covers every engine's (VAL-6).
	k.RecordSelected(h.data)
	args, err := sglanglower.Args(pin)
	if err != nil {
		return sglangengine.Pool{}, err
	}
	chip, err := sglanglower.ChipOf(in.Chip)
	if err != nil {
		return sglangengine.Pool{}, err
	}
	overhead, ok := sglangContextOverheadGiB[in.Chip.Name]
	if !ok {
		return sglangengine.Pool{}, fmt.Errorf("sglang engine: the memory CUDA holds before a model loads is not measured on the chip %q (inference-sim/inference-sim#2344)", in.Chip.Name)
	}
	facts, err := sglanglower.ModelFactsOf(in.Model)
	if err != nil {
		return sglangengine.Pool{}, err
	}
	// The context length SGLang settles: the stated context_length within the one it derives from
	// the checkpoint's position facts, else that derived one (engines/sglang lower.ContextLength).
	stated := 0
	if v, ok := args["context_length"]; ok {
		if n, isInt := v.(int); isInt && n > 0 {
			stated = n
		}
	}
	ctx, known, err := sglanglower.ContextLength(in.Model, stated)
	if err != nil {
		return sglangengine.Pool{}, err
	}
	if !known || ctx <= 0 {
		return sglangengine.Pool{}, fmt.Errorf("sglang engine: the model graph states no context window and the engine block no context_length (inference-sim/inference-sim#2344)")
	}
	pool := sglangengine.Pool{
		Kernel: k, Chip: chip, Model: facts, Args: args,
		PreModelLoadGiB: in.Chip.MemoryGiB - overhead,
		ContextLen:      ctx, VocabSize: in.Model.Global.VocabSize, Graph: in.Model,
		HostKVTier: hostKVTier(in.Deployment.PoolOffload(in.PoolIndex)),
		// The catalog carries no tokenizer. The simulator assigns each request its output and ends
		// it at the script's end (engine.Request.Output), so the end-of-sequence id is one no script
		// holds: the first id past the vocabulary.
		EOSTokenIDs: []int64{int64(in.Model.Global.VocabSize)},
		Nodes:       in.Deployment.Pools[in.PoolIndex].Nodes, Fabric: fabricName(in.Fabric),
	}
	sglangKernels.put(s.Pool, k, pool)
	return pool, nil
}

// sglangFactory is the SGLang engine's factory over the run's opened data.
func sglangFactory(data *load.Data) engine.Factory {
	return sglangengine.FactoryFor(sglangHost{data: data})
}

// sglangEngineRelease is the SGLang release this binary runs, as the SGLang engine records it.
func sglangEngineRelease() (kind, version, commit string) {
	return engineKindSGLang, blissglang.Upstream.Version, blissglang.Upstream.Commit
}

// sglangEngineModel is the SGLang engine as this build runs it, for `blis version`. SGLang's
// rules encode its own release, so the engine's own pin and the kernel-behaviour pin are the same
// pair (blissglang.Upstream): the release it prices and the tree its rules were ported from.
//
// An SGLang pool runs colocated or as a prefill/decode pair (inference-sim#2351, v0.22.0); the
// options of a P/D node that the engine refuses name inference-sim/inference-sim#2805, and Roles
// is the engine's own declaration of the roles it serves.
func sglangEngineModel() engineReport {
	upstream := builtEngines()[engineKindSGLang]
	return engineReport{
		Kind:                   upstream.Kind,
		Version:                upstream.Version,
		Commit:                 upstream.Commit,
		KernelBehaviourVersion: upstream.Version,
		KernelBehaviourCommit:  upstream.Commit,
		Roles:                  sglangengine.Roles(),
	}
}

// sglangKernels are the kernels the SGLang engines of the run opened, by pool index. The Result's
// resolutions and kernel provenance are read from them, so they state what SGLang's rules resolved
// and what its kernel priced, not what the host's vLLM-form twin resolved.
var sglangKernels = &sglangKernelSet{byPool: map[int]*latencykernel.Kernel{}, opened: map[int]sglangengine.Pool{}}

type sglangKernelSet struct {
	mu     sync.Mutex
	byPool map[int]*latencykernel.Kernel
	// opened are the host's pools by index: what sized each kernel, kept so a report of the
	// pool's memory reads the pool the engine was built from instead of opening it again.
	opened map[int]sglangengine.Pool
}

func (s *sglangKernelSet) put(pool int, k *latencykernel.Kernel, opened sglangengine.Pool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.byPool[pool] = k
	s.opened[pool] = opened
}

// reset forgets the kernels and pools of an earlier run in this process.
func (s *sglangKernelSet) reset() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.byPool = map[int]*latencykernel.Kernel{}
	s.opened = map[int]sglangengine.Pool{}
}

// pools are the opened pool indices, ascending.
func (s *sglangKernelSet) pools() []int {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]int, 0, len(s.byPool))
	for i := range s.byPool {
		out = append(out, i)
	}
	sort.Ints(out)
	return out
}

func (s *sglangKernelSet) get(pool int) *latencykernel.Kernel {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.byPool[pool]
}

// pool is the host's opened pool at index, the one whose kernel sized it.
func (s *sglangKernelSet) pool(pool int) (sglangengine.Pool, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	p, ok := s.opened[pool]
	return p, ok
}

// sglangMemorySpec is the engine.Spec that selects one of the scenario's SGLang pools: the engine
// this build runs at the scenario's version, opening the pool from the scenario file the run
// reads. A memory report uses it to open or re-resolve the pool exactly as a run's factory does.
func sglangMemorySpec(pool int) engine.Spec {
	return engine.Spec{Kind: engineKindSGLang, UpstreamVersion: scenarioEngine.Version,
		Roots: contractRoots(engineScenarioPath()), Pool: pool, Seed: seed}
}

// poolMemoryOfSGLang is a SGLang pool's memory in the record a Result carries, on the same terms
// as a vLLM pool's: the device, the memory the pool may use, the kernel's occupancy decomposed,
// and the KV pool it was cut into. SGLang budgets from the device's free memory before the weights
// load and subtracts the weights plus a flat memory-fraction slack, so the part of the budget it
// leaves unclaimed is stated as slack rather than charged to a term. The engine refuses data and
// pipeline parallelism above one, so the pool is one rank's and its aggregate is its per-rank
// figure.
func poolMemoryOfSGLang(m sglangengine.PoolMemory) poolMemory {
	fixed := m.Fixed
	out := poolMemory{
		Engine: engineKindSGLang,
		PerGPU: memoryBytes{
			DeviceTotal:      m.DeviceBytes,
			Budget:           m.BudgetBytes,
			Weights:          fixed.Weights,
			ActivationPeak:   fixed.ActivationPeak,
			CUDAGraph:        fixed.CUDAGraph,
			EPLBRedundant:    fixed.EPLBRedundant,
			CommBuffers:      fixed.CommBuffers,
			NonTorchInBudget: fixed.NonTorchInBudget,
			EngineBuffers:    fixed.EngineBuffers,
			KVPool:           m.AllocatableBytes,
			SlackBytes:       m.BudgetBytes - fixed.Total() - m.AllocatableBytes,
		},
		// SGLang's budget is taken after the weights and a flat memory-fraction slack, so every
		// occupancy term the kernel states is inside it.
		CUDAGraphInBudget: true,
		GPUsPerReplica:    m.GPUsPerReplica,
		DataParallel:      m.DataParallel,
		BlockSizeTokens:   int64(m.BlockTokens),
		KVBytesPerBlock:   m.BlockBytes,
		// SGLang states one block count: the pool it cut from the budget is what it admits
		// against, so the sized and usable counts are the same figure.
		NumGPUBlocks:    m.BlocksPerRank,
		KVBlocks:        m.BlocksPerRank,
		AggregateBlocks: m.AggregateBlocks,
	}
	if m.GPUsPerReplica > 1 {
		r := out.PerGPU.scaled(int64(m.GPUsPerReplica))
		out.PerReplica = &r
	}
	return out
}

// sglangRoleOf is the role the Result states the scenario's pool at index i under: the pool's own
// role, so a prefill pool and a decode pool report apart, and "colocated" for an aggregated pool.
func sglangRoleOf(i int) string {
	if i >= 0 && i < len(scenarioShape.Roles) {
		return string(scenarioShape.Roles[i])
	}
	return string(deployment.RoleColocated)
}

// sglangMemorySection is the memory of each SGLang pool the run opened, keyed by the pool's role
// as the vLLM path keys its pools (prefill and decode for a disaggregated deployment, colocated for
// an aggregated one). A pool whose memory cannot be split is left out with a warning: the run
// already sized its engines from the same figures, so this does not happen for a run that started.
func sglangMemorySection() map[string]poolMemory {
	out := map[string]poolMemory{}
	for _, i := range sglangKernels.pools() {
		role := sglangRoleOf(i)
		opened, ok := sglangKernels.pool(i)
		if !ok {
			logrus.Warnf("reports.kernel.%s.memory omitted: sglang pool %d has a kernel but no opened pool", role, i)
			continue
		}
		m, err := sglangengine.MemoryOfPool(opened, sglangMemorySpec(i))
		if err != nil {
			logrus.Warnf("reports.kernel.%s.memory omitted: %v", role, err)
			continue
		}
		out[role] = poolMemoryOfSGLang(m)
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

// planSubstitutions are the overrides the engine's lowering stated, as machine-readable substitutions on the
// point: a setting the engine resolved that the cost model prices as something else (the SGLang engine's
// Lowered.Overrides, which the kernel reports in its resolution). A grade reads this list, not the
// assumptions' text, as it does for the vLLM engine's pool substitutions.
func planSubstitutions(overrides []kernel.Override) []sim.Substitution {
	out := make([]sim.Substitution, 0, len(overrides))
	for _, o := range overrides {
		out = append(out, sim.Substitution{Setting: o.Field, Stated: o.Requested, Priced: o.Resolved, Reason: o.Reason})
	}
	return out
}

// sglangProvenance is a pool's kernel evidence as the Result records it, from the pool's SGLang
// kernel (the same reading the vLLM engine's adapter makes of its own).
func sglangProvenance(k *latencykernel.Kernel) sim.KernelPoolProvenance {
	p := sim.KernelPoolProvenance{
		MethodCounts:        map[vocab.Method]int{},
		NotEvidenced:        []kernel.CoefficientOrigin{},
		Assumptions:         []kernel.CoefficientOrigin{},
		SkippedRules:        []string{},
		SkippedRuleFindings: []sim.RuleFinding{},
		Substitutions:       planSubstitutions(k.Resolved().Overrides),
	}
	origins := k.Provenance()
	for _, o := range origins {
		method := vocab.Method(o.Method)
		p.MethodCounts[method]++
		switch {
		case o.Set == latencykernel.KernelAssumptionSet:
			p.Assumptions = append(p.Assumptions, o)
		case !method.Evidenced() && method != vocab.MethodNotCharged:
			p.NotEvidenced = append(p.NotEvidenced, o)
		}
	}
	p.Evidenced, p.Total, _ = k.Evidence()
	p.EvidenceSource = sim.EvidenceFromKernel
	return p
}

// sglangProvenanceByRole is the Result's kernel section for an SGLang run: each opened pool's own
// SGLang kernel, under the role of the pool it priced.
func sglangProvenanceByRole() map[string]sim.KernelPoolProvenance {
	out := map[string]sim.KernelPoolProvenance{}
	for _, i := range sglangKernels.pools() {
		p := sglangProvenance(sglangKernels.get(i))
		p.EngineAssumptions = assumptionsOfPool(i)
		out[sglangRoleOf(i)] = p
	}
	return out
}

// sglangResolutions is the Result's resolutions for an SGLang run: SGLang's own resolution of each
// setting the cost model resolves, per pool.
func sglangResolutions(dep deployment.Deployment) []result.Resolution {
	labels := result.PoolLabels(dep)
	var out []result.Resolution
	for _, i := range sglangKernels.pools() {
		out = append(out, result.ResolutionsOfPool(sglangKernels.get(i).Resolved(), labels[i])...)
	}
	result.SortResolutions(out)
	return out
}

// hostKVTier reports whether a pool's offload block names a tier below HBM: HiCache's host tier, which
// the SGLang engine does not model at this release and refuses by name.
func hostKVTier(o *deployment.Offload) bool { return o != nil && len(o.Tiers) > 0 }

// sglangHostDemand is the Environment of an SGLang engine in the host: it answers what a request
// asks of the admission queue from the pool's SGLang kernel, whose host coefficients are keyed by
// SGLang's host code (engines/sglang/code_paths.json), and nothing else. The engine opens its
// own pool's kernel (sglangHost) and starts no transfer at this release, so no other question is
// asked of the host; one that is says so.
type sglangHostDemand struct {
	k    *latencykernel.Kernel
	pool int
}

var _ env.Environment = sglangHostDemand{}

// HostDemand implements env.Environment.
func (e sglangHostDemand) HostDemand(_ plan.PoolPlan, promptTokens int) (kernel.HostDemand, error) {
	return e.k.AdmissionDemand(promptTokens), nil
}

// Graph implements env.Environment; it is not answered here.
func (sglangHostDemand) Graph(string) (*specmodel.Graph, error) {
	return nil, errHostEnvironment("the model graph")
}

// Chip implements env.Environment; it is not answered here.
func (sglangHostDemand) Chip(string) (*hardware.Chip, error) {
	return nil, errHostEnvironment("the chip")
}

// Memory implements env.Environment; it is not answered here.
func (sglangHostDemand) Memory(plan.PoolPlan) (kernel.MemoryBreakdown, error) {
	return kernel.MemoryBreakdown{}, errHostEnvironment("memory")
}

// Price implements env.Environment; it is not answered here.
func (sglangHostDemand) Price(plan.PoolPlan, plan.StepShape) (kernel.StepEstimate, error) {
	return kernel.StepEstimate{}, errHostEnvironment("a step's price")
}

// TransferDemand implements env.Environment; it is not answered here.
func (sglangHostDemand) TransferDemand(plan.PoolPlan, plan.Transfer) (kernel.TransferDemand, error) {
	return kernel.TransferDemand{}, errHostEnvironment("a transfer")
}

// Acceptance implements env.Environment; it is not answered here.
func (sglangHostDemand) Acceptance(string, string, string) (acceptance.Profile, error) {
	return acceptance.Profile{}, errHostEnvironment("an acceptance profile")
}

// sglangHostEnvironment is the Environment the host builds for an SGLang pool: its admission
// demand is priced by the pool's kernel. A pool whose kernel the run did not open has none.
func sglangHostEnvironment(_ env.Environment, pool int) env.Environment {
	k := sglangKernels.get(pool)
	if k == nil {
		return nil
	}
	return sglangHostDemand{k: k, pool: pool}
}

// engineScenarioPath is the scenario file the engine factory reads: the run's own scenario.
func engineScenarioPath() string {
	return filepath.Join(kernelScenarioDir, kernelScenario)
}

// sglangDeclaresPDRoles reports whether the SGLang engine declares both the prefill and the decode role
// (its own Roles): the condition for running its P/D pairs as the push model (pdPushProtocol).
func sglangDeclaresPDRoles() bool {
	var prefill, decode bool
	for _, r := range sglangengine.Roles() {
		prefill = prefill || r == deployment.RolePrefill
		decode = decode || r == deployment.RoleDecode
	}
	return prefill && decode
}

// fabricName is the catalog name of the network between a pool's nodes, "" when the scenario names none.
func fabricName(f *hardware.Fabric) string {
	if f == nil {
		return ""
	}
	return f.Name
}

// PeerWriteDemand prices a push of a P/D node's KV to its peer (sim.PeerWritePricer), from the placement of the run's
// two pools (sglangPD).
func (e sglangHostDemand) PeerWriteDemand(p plan.PoolPlan, t engine.Transfer, bytes int64) (kernel.TransferDemand, error) {
	if sglangPD == nil {
		return kernel.TransferDemand{}, errHostEnvironment("a peer WRITE outside a disaggregated run")
	}
	return sglangPD.peerWriteDemand(e.pool, p, t, bytes)
}

// sglangPrefixReplay is the SGLang engine's own prefix cache as blis estimate drives it (one request's
// cache calls at a time, on page keys or, where states sit at any token, on tokens), or false for
// another engine.
func sglangPrefixReplay(eng engine.Engine, rend *simworkload.AgentXRenderer) (agxPrefixReplay, bool, error) {
	e, ok := eng.(interface {
		PrefixReplay() (*coresglang.PrefixReplay, error)
	})
	if !ok {
		return nil, false, nil
	}
	r, err := e.PrefixReplay()
	if err != nil {
		return nil, true, err
	}
	return &sglangReplay{r: r, rend: rend}, true, nil
}

type sglangReplay struct {
	r    *coresglang.PrefixReplay
	rend *simworkload.AgentXRenderer
}

func (s *sglangReplay) At(int64)                              {}
func (s *sglangReplay) CanAdmit() bool                        { return s.r.CanAdmit() }
func (s *sglangReplay) Decode(id string, committed int) error { return s.r.Decode(id, committed) }

func (s *sglangReplay) Admit(id string, shape simworkload.AgentXPromptShape, out int, prev *simworkload.AgentXPrompt) (int, []int64, error) {
	var keys []int64
	if u := s.r.PageTokens(); u > 1 {
		keys = shape.PageKeys(u, 0)
	} else {
		keys = s.rend.Tokens(shape, 0, prev)
	}
	c, err := s.r.Admit(id, keys, shape.Len(), out)
	if errors.Is(err, sglangsched.ErrNoRoom) {
		return 0, nil, errAgxNoRoom
	}
	if s.r.PageTokens() > 1 {
		keys = nil
	}
	return c, keys, err
}

func (s *sglangReplay) Finish(id string, shape simworkload.AgentXPromptShape, out int, keys []int64) error {
	n := shape.Len()
	if u := s.r.PageTokens(); u > 1 {
		return s.r.Finish(id, shape.PageKeys(u, out), n+out)
	}
	// The prompt's tokens followed by the output's 1, 2, ...: the prompt is not rendered twice.
	seq := make([]int64, 0, n+out)
	seq = append(seq, keys[:n]...)
	for k := 0; k < out; k++ {
		seq = append(seq, int64(k+1))
	}
	return s.r.Finish(id, seq, n+out)
}
