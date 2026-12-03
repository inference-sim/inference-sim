package cmd

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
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
	"gopkg.in/yaml.v3"

	sim "github.com/inference-sim/inference-sim/sim"

	blissglang "github.com/inference-sim/inference-sim/engines/sglang"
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
		DraftModel:    func(*deployment.Deployment, int) (string, error) { return "", nil },
		Lower: func(in latencykernel.Inputs) (*plan.Lowered, error) {
			return sglanglower.Pool(sglanglower.PoolInput{Deployment: in.Deployment, PoolIndex: in.PoolIndex, Model: in.Model, Chip: in.Chip})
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
	pin := sglanglower.PoolInput{Deployment: in.Deployment, PoolIndex: in.PoolIndex, Model: in.Model, Chip: in.Chip}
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
	ctx := in.Model.Global.ContextWindow
	if v, ok := args["context_length"]; ok {
		if n, isInt := v.(int); isInt && n > 0 {
			ctx = n
		}
	}
	if ctx <= 0 {
		return sglangengine.Pool{}, fmt.Errorf("sglang engine: the model graph states no context window and the engine block no context_length")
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
	}
	sglangKernels.put(s.Pool, k, pool)
	return pool, nil
}

// newSGLangEngine builds one SGLang engine from spec over the run's opened data.
func newSGLangEngine(spec engine.Spec, data *load.Data) (engine.Engine, error) {
	return sglangengine.FactoryFor(sglangHost{data: data}).New(spec)
}

// sglangEngineRelease is the SGLang release this binary runs, as the SGLang engine records it.
func sglangEngineRelease() (kind, version, commit string) {
	return engineKindSGLang, blissglang.Upstream.Version, blissglang.Upstream.Commit
}

// sglangEngineModel is the SGLang engine as this build runs it, for `blis version`. SGLang's
// rules encode its own release, so the engine's own pin and the kernel-behaviour pin are the same
// pair (blissglang.Upstream): the release it prices and the tree its rules were ported from.
//
// An SGLang pool is colocated only: the engine refuses prefill/decode disaggregation
// (engines/sglang/core/sglang, Engine.Add, names inference-sim/inference-sim#2351), and Roles is
// the engine's own declaration of that.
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

// sglangRealScenario is the SGLang scenario file a run reads its engine from, set once the run's
// host-side state has been adopted from the scenario's vLLM-form twin (adoptSGLangTwin).
var sglangRealScenario string

// sglangSpeculation is what the first pool of the run's SGLang scenario states of speculative
// decoding, read by adoptSGLangTwin: the algorithm, and the draft width (speculative_num_draft_tokens
// less the verified token, else speculative_num_steps; zero when the block states neither).
var sglangSpeculation struct {
	Algorithm string
	Drafts    int
}

// engineScenarioPath is the scenario file the engine factory reads: the SGLang scenario when the
// run adopted one, else the run's scenario.
func engineScenarioPath() string {
	if sglangRealScenario != "" {
		return sglangRealScenario
	}
	return filepath.Join(kernelScenarioDir, kernelScenario)
}

// adoptSGLangTwin points the run's host-side adoption at a twin of the SGLang scenario. The host
// still takes a deployment's model, hardware, parallelism, the simulated KV store and the host
// overheads from the vLLM engine's adapter, which decodes only a vLLM engine block. The twin is the same
// scenario with engine {kind: vllm, version: 0.33.0} and an engine block holding what the adapter
// requires, max_model_len (the SGLang block's context_length). The engine itself is built from the
// SGLang scenario (engineScenarioPath), so SGLang's scheduler, KV pool and step pricing decide every
// step; the twin supplies only the host-side facts and the host overheads' coefficients, which are
// the registry's and engine-independent. This is a named substitution: any host-side setting the
// twin resolves by vLLM's rules is vLLM's, not SGLang's.
func adoptSGLangTwin() error {
	if sglangRealScenario != "" {
		return nil
	}
	real := filepath.Join(kernelScenarioDir, kernelScenario)
	sglangSpeculation.Algorithm, sglangSpeculation.Drafts = "", 0
	raw, err := os.ReadFile(real)
	if err != nil {
		return err
	}
	var modelName string
	dec := yaml.NewDecoder(bytes.NewReader(raw))
	var out bytes.Buffer
	enc := yaml.NewEncoder(&out)
	enc.SetIndent(2)
	for {
		var doc map[string]any
		if err := dec.Decode(&doc); err != nil {
			if err.Error() == "EOF" {
				break
			}
			return fmt.Errorf("scenario %s: %w", real, err)
		}
		switch doc["kind"] {
		case "Scenario":
			doc["engine"] = map[string]any{"kind": "vllm"}
			modelName, _ = doc["model"].(string)
		case "Deployment":
			pools, _ := doc["pools"].([]any)
			for i, p := range pools {
				pm, _ := p.(map[string]any)
				blk, _ := pm["engine"].(map[string]any)
				if i == 0 {
					recordSGLangSpeculation(blk)
				}
				ctx, ok := blk["context_length"]
				if !ok {
					return fmt.Errorf("scenario %s: the SGLang engine block must state context_length: the catalog graph carries no context window (inference-sim/inference-sim#2344)", real)
				}
				// The adapter needs a block size for a sparse-MLA model; the twin states SGLang's
				// page_size when the block does, else 64, the page SGLang resolves for DSA models.
				page := blk["page_size"]
				if page == nil {
					page = 64
				}
				twin := map[string]any{"max_model_len": ctx, "block_size": page}
				// stream_interval is the one engine setting the host itself reads (how many tokens
				// the API server holds before streaming them); vLLM's and SGLang's field mean the
				// same, so the twin carries the pool's value.
				if v, ok := blk["stream_interval"]; ok {
					twin["stream_interval"] = v
				}
				// The vLLM-form twin carries the pool's speculation so the host resolves the run's
				// acceptance as it does for a deployment that drafts: K is the drafted tokens a step,
				// speculative_num_steps at top-k 1 (the verify width, speculative_num_draft_tokens, is K+1).
				// Without it the host sees a pool that drafts nothing and cannot resolve an acceptance.
				if k := sglangDraftedTokens(blk); k > 0 {
					sc := sglangTwinSpeculation(blk, k)
					if sc["method"] == "mtp" {
						// No drafter checkpoint named by the block: the method is the one the model's
						// graph states for its own speculator.
						method, err := sglangTwinSpeculativeMethod(modelName)
						if err != nil {
							return fmt.Errorf("scenario %s: %w", real, err)
						}
						sc["method"] = method
					}
					twin["speculative_config"] = sc
				}
				pm["engine"] = twin
			}
		}
		if err := enc.Encode(doc); err != nil {
			return err
		}
	}
	if err := enc.Close(); err != nil {
		return err
	}
	dir, err := os.MkdirTemp("", "blis-sglang-twin-")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dir, kernelScenario), out.Bytes(), 0o644); err != nil {
		return err
	}
	// The scenario's companion files (the router's endpoint-picker configuration, the offload
	// tiers' files) are named relative to its directory, so the twin's directory holds each
	// of them too, as a link to the file beside the scenario.
	siblings, err := os.ReadDir(kernelScenarioDir)
	if err != nil {
		return err
	}
	for _, e := range siblings {
		if e.Name() == kernelScenario {
			continue
		}
		src, err := filepath.Abs(filepath.Join(kernelScenarioDir, e.Name()))
		if err != nil {
			return err
		}
		if err := os.Symlink(src, filepath.Join(dir, e.Name())); err != nil {
			return err
		}
	}
	sglangRealScenario, kernelScenarioDir = real, dir
	return nil
}

// recordSGLangSpeculation records the speculative settings of the first pool's SGLang engine block.
func recordSGLangSpeculation(blk map[string]any) {
	alg, _ := blk["speculative_algorithm"].(string)
	if alg == "" {
		return
	}
	sglangSpeculation.Algorithm = alg
	if n, ok := blk["speculative_num_draft_tokens"].(int); ok && n > 1 {
		sglangSpeculation.Drafts = n - 1
	} else if n, ok := blk["speculative_num_steps"].(int); ok {
		sglangSpeculation.Drafts = n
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

// sglangMemorySection is the open SGLang pool's memory, keyed by the role the Result states it
// under. The engine refuses P/D disaggregation, so the only pool is the colocated one, and a run
// reports the first pool it opened. A pool whose memory cannot be split is left out with a
// warning: the run already sized its engines from the same figures, so this does not happen for a
// run that started.
func sglangMemorySection() map[string]poolMemory {
	indices := sglangKernels.pools()
	if len(indices) == 0 {
		return nil
	}
	i := indices[0]
	opened, ok := sglangKernels.pool(i)
	if !ok {
		logrus.Warnf("reports.kernel.colocated.memory omitted: sglang pool %d has a kernel but no opened pool", i)
		return nil
	}
	m, err := sglangengine.MemoryOfPool(opened, sglangMemorySpec(i))
	if err != nil {
		logrus.Warnf("reports.kernel.colocated.memory omitted: %v", err)
		return nil
	}
	return map[string]poolMemory{string(deployment.RoleColocated): poolMemoryOfSGLang(m)}
}

// sglangTwinSubstitutions are the named gaps between an SGLang run and its scenario that remain
// while the host adopts its side of the deployment through the vLLM engine's adapter (adoptSGLangTwin).
// They are stated in the Result beside the pool's kernel evidence, so a point that carries them is
// not read as priced end to end by SGLang's host.
func sglangTwinSubstitutions() []sim.Substitution {
	return []sim.Substitution{
		{Setting: "host_side_facts", Stated: "the SGLang engine block", Priced: "a vLLM-form twin of the scenario",
			Reason: "the host takes the model, hardware, parallelism and request-bounding facts through the vLLM engine's adapter, which decodes only a vLLM engine block; the engine itself, its KV pool and its step pricing are SGLang's (inference-sim/inference-sim#2344)"},
		{Setting: "host_overheads", Stated: "SGLang's API-server and detokenizer path", Priced: "the registry's engine-independent host-overhead coefficients",
			Reason: "post_decode_fixed_overhead and output_token_processing_time are read from the registry's cost-model-host-overheads set, measured under vLLM's server; no SGLang-specific measurement exists (inference-sim/inference-sim#2344)"},
	}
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
		Substitutions:       append(sglangTwinSubstitutions(), planSubstitutions(k.Resolved().Overrides)...),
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

// sglangProvenanceByRole is the Result's kernel section for an SGLang run: the colocated pool's
// SGLang kernel. An SGLang run has one colocated pool (a disaggregated deployment is refused).
func sglangProvenanceByRole() map[string]sim.KernelPoolProvenance {
	out := map[string]sim.KernelPoolProvenance{}
	for _, i := range sglangKernels.pools() {
		out[string(deployment.RoleColocated)] = sglangProvenance(sglangKernels.get(i))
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

// sglangDraftedTokens is the tokens an SGLang pool drafts a step: speculative_num_draft_tokens - 1
// (the verify width holds the sampled token and the drafts), else speculative_num_steps, and 0 when
// the block states no speculation.
func sglangDraftedTokens(blk map[string]any) int {
	if _, ok := blk["speculative_algorithm"]; !ok {
		return 0
	}
	asInt := func(v any) int {
		switch n := v.(type) {
		case int:
			return n
		case int64:
			return int(n)
		case float64:
			return int(n)
		}
		return 0
	}
	if n := asInt(blk["speculative_num_draft_tokens"]); n > 1 {
		return n - 1
	}
	return asInt(blk["speculative_num_steps"])
}

// hostKVTier reports whether a pool's offload block names a tier below HBM: HiCache's host tier, which
// the SGLang engine does not model at this release and refuses by name.
func hostKVTier(o *deployment.Offload) bool { return o != nil && len(o.Tiers) > 0 }

// sglangTwinSpeculativeMethod is the method the vLLM-form twin names for an SGLang pool that drafts. The
// twin exists to give the host an acceptance to resolve and the host facts of a drafting deployment, so
// the method is the one the model's graph states for its drafter ("mtp" when the graph states none).
// Naming "mtp" for a model whose drafter is DSpark made the vLLM lowering of the twin refuse a V4.1
// pool by vLLM v0.31.0's rule that V4.1 refuses MTP: a rule of another engine judging an SGLang
// scenario, which SGLang's own lowering and the kernel are the ones to decide.
func sglangTwinSpeculativeMethod(modelName string) (string, error) {
	g, err := mustRunData().Model(modelName)
	if err != nil {
		return "", err
	}
	if g.Speculator != nil && g.Speculator.Method != "" {
		return g.Speculator.Method, nil
	}
	return "mtp", nil
}

// sglangTwinSpeculation is the vLLM-form speculative_config the twin states for an SGLang block
// that drafts k tokens a step. EAGLE and the other algorithms the model's own speculator serves are
// "mtp", as before. A DSpark or DFlash block names a drafter that is a separate checkpoint, and
// the drafter's KV layers beside the target's come from that drafter's graph, so the twin states
// the method and the drafter the block's speculative_draft_model_path names: without it the twin
// asks the target's graph for a speculator it does not state, and the host refuses the scenario
// with "a mtp drafter's KV layers ... are not mapped" (#2489).
func sglangTwinSpeculation(blk map[string]any, k int) map[string]any {
	sc := map[string]any{"method": "mtp", "num_speculative_tokens": k}
	alg, _ := blk["speculative_algorithm"].(string)
	switch strings.ToUpper(alg) {
	case "DSPARK":
		sc["method"] = "dspark"
	case "DFLASH", "DFLASH2":
		sc["method"] = "dflash"
	default:
		return sc
	}
	// The drafter is the catalog model whose repository's basename, lower-cased, is the path's
	// (a catalog drafter is named after its repository; drafter_links.py).
	if path, _ := blk["speculative_draft_model_path"].(string); path != "" {
		sc["model"] = strings.ToLower(filepath.Base(path))
	}
	return sc
}

// sglangHostDemand is an Environment that answers what a request asks of the admission queue from the
// SGLang kernel of the pool, and every other question as the Environment it wraps does. The host
// still adopts the other host overheads (the per-token output cost and the completion cost) through the
// vLLM twin (adoptSGLangTwin); the registry states the same value for both engines' code, so they agree.
type sglangHostDemand struct {
	env.Environment
	k *latencykernel.Kernel
}

// HostDemand implements env.Environment.
func (e sglangHostDemand) HostDemand(_ plan.PoolPlan, promptTokens int) (kernel.HostDemand, error) {
	return e.k.AdmissionDemand(promptTokens), nil
}

// sglangHostEnvironment wraps the Environment the host built for an SGLang pool so that the admission
// demand is priced by the pool's SGLang kernel, whose host coefficients are keyed by SGLang's host
// code (engines/sglang/code_paths.json), not by the twin's vLLM code. A pool whose kernel the run did
// not open keeps the Environment it has.
func sglangHostEnvironment(e env.Environment, pool int) env.Environment {
	k := sglangKernels.get(pool)
	if k == nil {
		return e
	}
	return sglangHostDemand{Environment: e, k: k}
}
