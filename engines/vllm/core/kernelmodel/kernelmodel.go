// Moved from inference-sim/sim/kernelmodel/kernelmodel.go at ca532abca209af41425c007974a5f3ef336f5981.

// Package kernelmodel adapts blis-latency-kernel to BLIS's sim.LatencyModel interface.
//
// # What this package is, and what it deliberately is not
//
// It is a translation layer. Every latency number it returns comes from the kernel; this
// package computes no cost of its own. The point of the exercise is to measure the kernel
// as committed in blis-latency-kernel, so any arithmetic added here would contaminate the
// result it is meant to measure.
//
// Three things do need care, and they are the whole of this file's substance:
//
//   - UNITS. BLIS's sim.LatencyModel is int64 MICROSECONDS ("ticks", see
//     sim/latency_model.go). The kernel returns time.Duration, which is nanoseconds.
//     Every boundary crossing converts, and nothing else in this file may see a Duration.
//
//   - THE >= 1 POSTCONDITION. BLIS requires StepTime >= 1 for every input including an
//     empty batch, because 0 stalls the simulation clock and violates INV-3. The kernel
//     charges an empty batch its host per-step cost, which is non-zero today, but relying
//     on a coefficient staying non-zero would make a clock invariant depend on a registry
//     value. So the floor is explicit here.
//
//   - BATCH TRANSLATION. BLIS's Request and the kernel's ReqShape carry the same facts
//     under different names. Getting this mapping wrong is silent: pricing a decode as a
//     chunked-prefill tail changes the kernel's choice of attention law, and the
//     simulation still runs.
//
// # What this package does NOT do
//
// It does not load artifacts. blis-latency-kernel's OpenInputs loads a scenario's
// documents and its New builds the kernel from them, so this package holds only what is
// genuinely its own: adapting a kernel to sim.LatencyModel, translating a BLIS batch into
// the kernel's ReqShape, and turning the kernel's byte answers into a KV block count.
//
// It holds the kernel as the blis-schemas kernel.Kernel INTERFACE, not the concrete type.
// Everything the adapter reads about configuration comes through that interface: engine
// settings from Deployment(), widths from Resolved(). The one thing it does not -- the
// deployment's identity (model name, chip, expert geometry) -- is retained from the
// Inputs the kernel was built from, see identity.
//
// That was not always true. The kernel kept its loading in internal/harness, which Go
// forbids importing across modules, so this package carried a copy of the sequence and its
// own loadBundle, and retained the Scenario, the Deployment and a pool index to index back
// into Pools[i] for engine settings and widths. Every line of that is gone. The copy was
// bounded -- loading, not modelling -- but the retained documents were worse than
// duplication: they were a second answer to "which pool is this", and when the two
// disagreed a decode pool was priced at a prefill pool's parallelism and the simulation
// still ran.
//
// Delegating also gained the kernel's validation. The copy did not validate, so a
// deployment whose pools do not fill its cluster built a model and simulated.
package kernelmodel

import (
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/lower"
	"github.com/inference-sim/inference-sim/engines/vllm/core/lowering"
	"github.com/inference-sim/inference-sim/engines/vllm/core/placement"
	vllmrules "github.com/inference-sim/inference-sim/engines/vllm/core/rulepack"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	blisschemas "github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/acceptance"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"

	"github.com/inference-sim/inference-sim/engines/vllm/core/rulepack/pack"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/scenario"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/workload"
	latencykernel "github.com/inference-sim/inference-sim/substrate/kernel"
	"github.com/inference-sim/inference-sim/substrate/load"

	sim "github.com/inference-sim/inference-sim/engines/vllm/core/runconfig"
)

// Repos is blis-latency-kernel's Repos.
//
// An alias rather than a second type: the kernel's Open takes one, so a distinct type here
// would mean converting at every call and would let the two drift if the kernel ever adds a
// root. A kernelmodel.Repos{...} literal still compiles unchanged; every entry point below
// supplies the engine rules a literal leaves unset (withEngineRules).
type Repos = latencykernel.Repos

// DraftModelOf is the drafter a pool's engine block names, "" for none: what a caller of the
// kernel's own Open passes as Repos.DraftModel.
func DraftModelOf(dep *deployment.Deployment, pool int) (string, error) {
	e, err := vllmsettings.Decode(dep.Pools[pool])
	if err != nil || e.Speculative == nil {
		return "", err
	}
	return e.Speculative.DraftModel, nil
}

// PlanImplementations are the kernel implementations the kernel is told run, by primitive: the ones
// the caller reports, and for each primitive the caller reports none for, those the plan's lowered
// layers state (plan.PoolPlan.ImplementationsByPrimitive, which the kernel documents as what a caller
// that holds the plan passes). A plan that states no layer adds nothing, so a pool whose lowering names
// no kernel is built as before. The map given is not changed.
func PlanImplementations(given map[plan.Primitive][]plan.KernelImpl, p plan.PoolPlan) map[plan.Primitive][]plan.KernelImpl {
	stated := p.ImplementationsByPrimitive()
	if len(stated) == 0 {
		return given
	}
	out := make(map[plan.Primitive][]plan.KernelImpl, len(given)+len(stated))
	for prim, impls := range given {
		out[prim] = impls
	}
	for prim, impls := range stated {
		if _, ok := out[prim]; !ok {
			out[prim] = impls
		}
	}
	return out
}

// LowerPool is the lowering of a pool's engine block as the block states it, without the
// resolution of block size, memory budget, batch and cache settings that a Model applies first
// (resolveEngine): what a caller of the kernel's own Open passes as Repos.Lower.
func LowerPool(in latencykernel.Inputs) (*plan.Lowered, error) {
	s, err := vllmsettings.OfPool(in.Deployment, in.PoolIndex)
	if err != nil {
		return nil, err
	}
	return lowering.Lower(lowering.Input{Scenario: in.Scenario, Deployment: in.Deployment,
		PoolIndex: in.PoolIndex, Model: in.Model, Draft: in.Draft, Chip: in.Chip, Rules: in.Rules,
		Settings: s})
}

// withEngineRules returns r with the vLLM engine rules filled in where r states none: the
// packs of github.com/inference-sim/inference-sim/engines/vllm/core/rulepack, which the kernel takes from its caller
// rather than looking up itself (inference-sim#2021 B4). It is the one place this repository
// chooses the rules the build's engine release selects, so a run, a replay and every scoring
// tool price a release against the same pack.
func withEngineRules(r Repos) Repos {
	if r.Rules == nil {
		r.Rules = latencykernel.RulesFrom(vllmrules.Lookup)
		r.RulesVersions = vllmrules.Versions
		r.RulesKind = "vllm"
	}
	if r.DraftModel == nil {
		// The kernel opens no engine block: the drafter the block names is read here, so the
		// kernel's loader opens its graph, and the pool's settings reach the kernel only as the
		// plan the lowering resolves them to (fromDecoded).
		r.DraftModel = DraftModelOf
	}
	return r
}

// Model adapts a kernel to sim.LatencyModel.
//
// decodeThreshold and smBudget are fixed at construction because they are engine and
// hardware configuration rather than per-step state, and re-deriving them inside the hot
// StepTime path would cost more than storing them.
type Model struct {
	k  kernel.Kernel
	id identity
	// engine is the pool's engine block as this package decodes it, once at open: the kernel
	// prices the settings converted from it (Inputs.Engine), and the simulator's settings and
	// sizing read the rest (Engine).
	engine    engineconfig.Engine
	xpuMemory *kernel.MemoryBreakdown
	// lowered is the plan the kernel prices: the pool's settings as the lowering resolved them
	// (package lowering).
	lowered plan.Lowered
	// assumed are the pricing assumptions this package discloses beside the kernel's own
	// (EngineAssumptions), each "name = value: reason".
	assumed []string
	// substitutions are the execution modes priced in place of the ones the deployment states
	// (Provenance().Substitutions).
	substitutions []sim.Substitution
	// indexerRules resolves the DeepSeek indexer's cache dtype, from the release's rules; nil when
	// they carry no such rule (indexerKVDTypeRules).
	indexerRules indexerKVDTypeRules
	// pagingRules is the release's rule for how its backends page the caches they own; nil when they
	// carry none.
	pagingRules pagingRules
	// resolveDPLB is the release's rule for the load-balancing mode a pool runs
	// (enginefacts.EngineRules.ResolveDPLoadBalancing); nil when the build has no rules.
	resolveDPLB func(deployment.Parallelism) deployment.DPLoadBalancing
	// windowPages is the release's KV manager rule for the pages a request holds in a window ring
	// (enginefacts.EngineRules.WindowPagesPerRequest).
	windowPages func(c model.Cache, engineBlock, inFlight, extraRetained, maxModelLen int) int

	decodeThreshold int
	smBudget        int
	// specTokens is the pool's draft length (engine.speculative_config.num_speculative_tokens), 0 when it
	// does not speculate. See batchOf.
	specTokens int
	// blockQueries is a parallel-block drafter's query rows a request (vllmsettings.BlockQueries),
	// 0 for any other drafter and for none.
	blockQueries int
	// pad is how a lockstep data-parallel step pads this pool's ranks (#1909).
	pad dpPadding

	// Host costs are invariant per kernel, so they are converted to ticks once. StepTime
	// is called once per simulated step; a Duration-to-ticks division per call is wasted.
	outputTokenTicks int64
	completionTicks  int64

	// graph is the model graph the kernel was built from, for V032Pieces.
	graph *model.Graph
	// rules is the release-rule report taken from the Inputs at open: the rules no one
	// enforces on this pool and what they find (#1942). See Provenance.
	rules ruleReport
	// routing is the pool's routing-imbalance resolution for the results file.
	routing *sim.RoutingRecord
	// cacheDType is the cache dtype that runs, as the release's rules resolve the pool's
	// requested one for the model's architecture, the chip's family and the TP width
	// (rules.EngineRules.ResolveCacheDType), the key a cache record is read by (KVLayers).
	cacheDType string
	// resolved is the pool's engine settings as its release resolves them (resolveEngine): for
	// the pinned vLLM the batch settings a deployment leaves unstated, with each one's source.
	resolved resolvedEngine
	// replay is the pool's decoder-side bounded replay as it resolved, nil where the model runs
	// none (decoder_replay.go); the batches StepTimeOfShapes prices state its rows.
	replay *decoderReplay

	// No Scenario, Deployment or pool index is retained. Engine settings and widths are
	// read from the kernel, which resolved this pool: holding the documents to index back
	// into Pools[poolIndex] would be a second answer to "which pool is this", and a
	// disagreement prices a decode pool at a prefill pool's parallelism with nothing
	// reporting it. Do not reintroduce that while extending identity below.
}

// identity is the deployment identity the simulator is configured from beside the kernel:
// the model's name, the chip, and the routed expert geometry.
//
// It is NOT configuration the kernel resolved, so it is not read from the kernel: the
// kernel deliberately does not re-export identity (https://github.com/inference-sim/blis-schemas/issues/36 draws that line --
// identity for comparison is the harness's concern, not the cost model's). It is taken
// from the same Inputs the kernel was built from, so it describes the chip and graph the
// kernel priced rather than a second load of files that could resolve differently.
type identity struct {
	model         string
	hardware      string
	fabric        string
	memoryGiB     float64
	smCount       int
	experts       int
	expertsPerTok int
	// defaultWindow is the graph's derived context window (GlobalShape.DefaultWindow), what an
	// unstated or auto max_model_len starts from; 0 when the graph states none.
	defaultWindow int

	// The pool's extent in the cluster, which places its instances. Without explicit GPU
	// allocations, pools fill the cluster's nodes exactly and pool i occupies the nodes after
	// pools 0..i-1. Explicit placements use their physical node indices instead.
	role          deployment.Role
	firstNode     int
	poolNodes     int
	gpusPerNode   int
	gpusPerRack   int
	gpuPlacements []deployment.GPUPlacement
	explicitNodes []int
	// rackHandoff is whether a KV handoff between two nodes of one NVLink rack runs over NVLink.
	// NIXL moves KV over multi-node NVLink only when UCX_CUDA_IPC_ENABLE_MNNVL=y and the KV cache is
	// registered as VMM; otherwise it can only use RDMA or TCP across nodes
	// (docs/features/nixl_connector_usage.md:466@3b3ffc97). The engine block states the flag
	// (UCX_CUDA_IPC_ENABLE_MNNVL) and cannot yet state the VMM registration, so a stated "y" is read
	// as the run's NVLink path and is disclosed (rackHandoffAssumption); anything else is the NIC.
	rackHandoff bool
	// packaging is the cluster's packaging as blis-substrate resolved it, with each value's
	// source; gpusPerNode and gpusPerRack are its two counts.
	packaging scenario.Packaging
	// rankGPUs is the GPUs one data-parallel rank occupies: pp x tp x pcp.
	rankGPUs int
	// tpRanks is the pool's TP width; latentKV is whether vLLM uses MLA and every attention layer
	// stores one latent vector per token, whose cache every TP rank holds alike.
	tpRanks  int
	latentKV bool
	// prefillBackoff is NIXL's _prefill_backoff for this pool: the trailing prompt tokens a
	// disaggregated prefill does not compute and the decode side recomputes.
	prefillBackoff int
	// prefix is the KV cache group layout a prefix hit is cut by (PrefixHit).
	prefix prefixLayout
	// capabilityMajor is the chip's compute-capability major version, the family the kernel
	// resolves the model graph for (ForCapability); 0 when the chip states none.
	capabilityMajor int
}

// identityOf reads the pool's placement from pk, the cluster's packaging as the scenario and
// the chip's catalog entry resolve it (scenario.Cluster.Packaging), never from the scenario's
// own gpus_per_node and gpus_per_rack, which are zero where it leaves them to the catalog.
func identityOf(in latencykernel.Inputs, engine engineconfig.Engine, pk scenario.Packaging) identity {
	experts, topK := expertCounts(in.Model)
	pool := in.Deployment.Pools[in.PoolIndex]
	first := 0
	for _, p := range in.Deployment.Pools[:in.PoolIndex] {
		first += p.Nodes
	}
	pl := pool.Parallel
	return identity{
		model:           in.Scenario.Model,
		hardware:        in.Chip.Name,
		fabric:          in.Scenario.Cluster.Fabric,
		memoryGiB:       in.Chip.MemoryGiB,
		smCount:         in.Chip.SMCount,
		experts:         experts,
		expertsPerTok:   topK,
		defaultWindow:   defaultWindowOf(in.Model),
		role:            pool.Role,
		firstNode:       first,
		poolNodes:       pool.Nodes,
		gpusPerNode:     pk.GPUsPerNode,
		gpusPerRack:     pk.GPUsPerRack,
		gpuPlacements:   append([]deployment.GPUPlacement(nil), pool.GPUPlacements...),
		explicitNodes:   explicitNodes(pool.GPUPlacements),
		rackHandoff:     engine.Env[envMNNVL] == "y",
		packaging:       pk,
		rankGPUs:        max(1, pl.PP) * max(1, pl.TP) * max(1, pl.PCP),
		tpRanks:         max(1, pl.TP),
		latentKV:        latentKVOf(in.Model),
		prefillBackoff:  prefillBackoffOf(in.Model, engine.Speculative, boundedReplayOf(in.Model, pool, engine)),
		prefix:          prefixLayoutOf(in.Model, in.Deployment, in.PoolIndex, pool, engine, func() int { f, _ := in.Chip.CapabilityMajor(); return f }(), pagingOf(in.Rules)),
		capabilityMajor: func() int { f, _ := in.Chip.CapabilityMajor(); return f }(),
	}
}

// prefillBackoffOf is the pinned vLLM's NixlConnector _prefill_backoff
// (nixl/base_scheduler.py:459-474@3b3ffc97): max(1 if the model has Mamba-style recurrent layers
// or the pool runs SWA bounded replay (boundedReplayOf), num_reprefillable_tokens), where
// num_reprefillable_tokens is num_prefill_lookahead_tokens - 1 (vllm/config/vllm.py:733-755@3b3ffc97).
// The lookahead is the speculator config's: 0 without a drafter that reads the target's hidden
// states, 1 for every one that does -- DSpark included (speculator_config.py:151-155@3b3ffc97) --
// so DSpark backs off nothing, and num_speculative_tokens for multi-module MTP
// (multi_module_mtp/config.py:15-20@3b3ffc97; method mtp with min(n_predict, K) > 1,
// use_multi_module_mtp, vllm/config/speculative.py:2132-2146@3b3ffc97). The bounded-replay term is
// ef63c23d35 (vLLM PR 59197).
func prefillBackoffOf(g *model.Graph, sp *engineconfig.Speculative, boundedReplay bool) int {
	backoff := 0
	if boundedReplay {
		backoff = 1
	}
	g.EachNode(func(_ string, n model.Node) {
		if n.Op == model.OpRecurrentUpdate {
			backoff = 1
		}
	})
	if sp != nil && sp.Method == "mtp" && g.Speculator != nil &&
		min(g.Speculator.Stack.Layers(), sp.NumSpecTokens) > 1 {
		backoff = max(backoff, sp.NumSpecTokens-1)
	}
	return backoff
}

// boundedReplayOf is whether the pool runs DeepSeek-V4.1's SWA bounded replay, the
// _bounded_replay NIXL reads off its KV cache groups (any prefix_replay_tokens > 0,
// nixl/base_scheduler.py:109-111@3b3ffc97), by the rule KVLayers marks the sliding-window groups
// with: on by default (vllm/config/cache.py:376@3b3ffc97), off when the engine block states
// swa_bounded_replay false, and off under prefill context parallelism without prefix caching
// (deepseek_v41/attention.py:632-639@3b3ffc97).
func boundedReplayOf(g *model.Graph, pool deployment.Pool, e engineconfig.Engine) bool {
	if g == nil || g.Global.Architecture != enginefacts.ArchDeepseekV41 {
		return false
	}
	if e.SWABoundedReplay != nil && !*e.SWABoundedReplay {
		return false
	}
	return max(pool.Parallel.PCP, 1) <= 1 || e.EnablePrefixCaching == nil || *e.EnablePrefixCaching
}

// PrefillBackoffTokens is the pool's NIXL prefill backoff (prefillBackoffOf): under P/D the
// decode side recomputes this many trailing prompt tokens instead of pulling them.
func (m *Model) PrefillBackoffTokens() int { return m.id.prefillBackoff }

// expertCounts returns the routed expert count and top-k of the first routed layer kind,
// or zeros for a dense model. A layer kind carrying a GroupedGEMM node is what makes a
// model routed; the graph is the only model document this backend parses.
func expertCounts(g *model.Graph) (experts, topK int) {
	for _, kind := range g.LayerKinds {
		for _, n := range kind.Nodes {
			if n.Op == model.OpGroupedGEMM {
				return n.Experts, n.TopK
			}
		}
	}
	return 0, 0
}

var _ sim.LatencyModel = (*Model)(nil)

// DecodeThreshold is the scheduled-token count at or below which the engine's classifier
// treats a request as a decode. It mirrors blis-latency-kernel's own constant; the kernel
// takes it per batch rather than holding it, because it is engine configuration.
const DecodeThreshold = 8

// Open builds a kernel from a scenario file and adapts it.
func Open(scenario string, r Repos) (*Model, error) {
	return OpenPool(scenario, r, 0)
}

// OpenPool builds a kernel for ONE pool of a scenario and adapts it.
//
// A disaggregated scenario states a prefill pool and a decode pool, and the two differ in
// the quantities that set step time -- tensor-parallel width, expert parallelism, the
// engine's token budget. Pricing both from pool 0 would charge the decode pool the prefill
// pool's parallelism, so a caller serving roles separately opens one model per pool. Open is
// this function at pool 0, which is what a colocated scenario has.
//
// The loading is blis-latency-kernel's own: OpenInputs is the loading half of its OpenPool,
// and New is the same constructor OpenPool ends in, so this builds exactly the kernel
// OpenPool would -- validation included -- while keeping the Inputs the identity is read
// from. One answer to "which files does this scenario imply", in the repository that owns
// the question.
func OpenPool(scenario string, r Repos, poolIndex int) (*Model, error) {
	r = withEngineRules(r)
	in, err := latencykernel.OpenInputs(scenario, r, poolIndex)
	if err != nil {
		return nil, err
	}
	in = withInkling2ExpertParallel(in)
	// One decoding of the pool's engine block, which the routing resolution, the model and the
	// kernel all read: this package keeps it (Model.engine), and the kernel prices the settings
	// converted from that same copy, never from a second read.
	engine, err := decodeEngine(in.Deployment.Pools[in.PoolIndex])
	if err != nil {
		return nil, fmt.Errorf("%s: %w", scenario, err)
	}
	if in.Routing, err = resolveRouting(in, engine, r.Data, routingOverrides); err != nil {
		return nil, fmt.Errorf("%s: %w", scenario, err)
	}
	// Read by the kernel only under adaptive verification, which sizes its verify budget from it
	// (blis-substrate kernel/adaptive.go); nil otherwise, as the kernel then prices without it.
	if in.Acceptance, err = resolveAcceptance(in, engine, r.Data, acceptanceOverrides); err != nil {
		return nil, fmt.Errorf("%s: %w", scenario, err)
	}
	return fromDecoded(in, engine, r.Data)
}

// fromInputs builds and adapts the kernel for loaded Inputs, decoding the priced pool's engine
// block first; see fromDecoded.
func fromInputs(in latencykernel.Inputs) (*Model, error) {
	in = withInkling2ExpertParallel(in)
	engine, err := decodeEngine(in.Deployment.Pools[in.PoolIndex])
	if err != nil {
		return nil, err
	}
	return fromDecoded(in, engine, nil)
}

// fromDecoded builds and adapts the kernel for loaded Inputs and the priced pool's decoded engine
// block, refusing a speculative method the scenario's engine release does not accept first.
//
// data is where in's documents came from: the kernel is built with New, so its coefficient
// lookups are recorded into data's selected-entry report here (design §3.3, VAL-6). A test
// that assembled in by hand passes nil.
func fromDecoded(in latencykernel.Inputs, engine engineconfig.Engine, data *load.Data) (*Model, error) {
	if err := checkSpeculativeMethod(in, engine); err != nil {
		return nil, err
	}
	if err := checkParallelAgainstModel(in); err != nil {
		return nil, err
	}
	pool := in.Deployment.Pools[in.PoolIndex]
	pk, err := in.Scenario.Cluster.Packaging(in.Chip)
	if err != nil {
		return nil, fmt.Errorf("the scenario's cluster: %w", err)
	}
	if err := checkDPLocal(pool.Parallel, pk.GPUsPerNode); err != nil {
		return nil, fmt.Errorf("%s pool: %w", pool.Role, err)
	}
	if err := checkMuseSparkParallel(architectureOf(in.Model), in.Chip, pool.Parallel); err != nil {
		return nil, fmt.Errorf("%s pool: %w", pool.Role, err)
	}
	// A KV connector is the deployment's P/D transfer or its offload tiers.
	if err := checkQwen4Exp(qsaSettings{Arch: architectureOf(in.Model), TP: pool.Parallel.TP, PP: pool.Parallel.PP,
		DCP: pool.Parallel.DCP, PCP: pool.Parallel.PCP, BlockSize: engine.BlockSize, CacheDType: engine.CacheDType,
		IndexerKVDType: engine.IndexerKVDType, Capability: in.Chip.ComputeCapability,
		KVConnector: in.Deployment.PoolPDTransfer(in.PoolIndex) != nil || in.Deployment.PoolOffload(in.PoolIndex) != nil}); err != nil {
		return nil, fmt.Errorf("%s pool: %w", pool.Role, err)
	}
	settings := vllmsettings.Of(engine)
	// The quantization vLLM serves is the checkpoint's recipe's, not what --quantization names
	// (lowerQuantization).
	quant, err := lowerQuantization(in.Model, engine.Quantization, &settings)
	if err != nil {
		return nil, fmt.Errorf("%s pool: %w", pool.Role, err)
	}
	// An unstated block_size, gpu_memory_utilization, max_num_seqs or max_num_batched_tokens the release resolves is priced at the
	// resolved value, so the kernel and Engine describe one engine (resolveEngine).
	r := resolveEngine(in, engine)
	if r.engine.BlockSize > 0 {
		settings.BlockSize = r.engine.BlockSize
	}
	if r.engine.GPUMemoryUtilization > 0 {
		settings.GPUMemoryUtilization = r.engine.GPUMemoryUtilization
	}
	// The cache dtype the architecture's hook resolves an unstated one to, priced as it runs.
	settings.CacheDType = r.engine.CacheDType
	// The batch settings Engine reports and the scheduler runs: left at zero the lowering would
	// fall back to its per-chip defaults (core/lowering defaultMaxNumSeqs and
	// defaultMaxNumBatchedTokens, with batched-DP 256), which skip two caps the pinned vLLM applies:
	// max_num_seqs x max_model_len and min(max_num_seqs, max_num_batched_tokens)
	// (vllm/engine/arg_utils.py:3305-3318@3b3ffc97).
	if r.engine.MaxNumSeqs > 0 {
		settings.MaxNumSeqs = r.engine.MaxNumSeqs
	}
	if r.engine.MaxNumBatchedTokens > 0 {
		settings.MaxNumBatchedTokens = r.engine.MaxNumBatchedTokens
	}
	// The lowering resolves every setting into the plan the kernel prices (SUB-6): the kernel
	// reads no engine setting and applies no default.
	low, err := lowering.Lower(lowering.Input{Scenario: in.Scenario, Deployment: in.Deployment,
		PoolIndex: in.PoolIndex, Model: in.Model, Draft: in.Draft, Chip: in.Chip, Rules: in.Rules,
		Settings: settings})
	if err != nil {
		return nil, err
	}
	in.Lowered = low
	// The kernels the plan states for the layers it names are the implementations the cost model binds
	// the coefficients of those primitives to (VAL-8).
	in.Implementations = PlanImplementations(in.Implementations, low.Plan)
	// How a drafter's passes run is the engine's to state (SUB-6): vLLM's speculator for eagle,
	// eagle3 and mtp, and DFlash and DSpark; any other method is left unstated and the kernel refuses it.
	in.DraftFirstPassRows, in.DraftPassRequests = vllmsettings.DraftPasses(engine)
	// The indexer cache's record under the indexer_kv_dtype stated (lowerIndexerKV).
	in.Model = lowerIndexerKV(in.Model, engine.IndexerKVDType)
	k, err := latencykernel.NewGrouped(in, latencykernel.GroupWith(in.Rules))
	if err != nil {
		return nil, err
	}
	if err := checkHostBudget(in, k, pk.GPUsPerNode); err != nil {
		return nil, err
	}
	if data != nil {
		k.RecordSelected(data)
	}
	m, err := newModel(k, identityOf(in, engine, pk))
	if err != nil {
		return nil, err
	}
	m.lowered = *low
	// Every reader below sees the engine as its release resolves it (resolveEngine): the block
	// size, the memory budget and the batch settings the deployment left unstated.
	m.resolved = resolveEngine(in, engine)
	m.engine = m.resolved.engine
	m.assumed = append(languageModelOnlyAssumptions(in.Model, engine, pool.Parallel.PP), cudagraphAssumptions(engine)...)
	if m.resolved.mamba != nil {
		m.assumed = append(m.assumed, m.resolved.mamba.assumptions...)
	}
	if m.resolved.skipRaised {
		// The deployment's block_size is not the one the engine runs: say so, as the other raises do.
		m.assumed = append(m.assumed, "block_size = "+strconv.Itoa(m.engine.BlockSize)+" (the deployment states "+
			strconv.Itoa(engine.BlockSize)+"): "+m.resolved.sources["block_size"])
	}
	m.assumed = append(m.assumed, rackHandoffAssumptions(m.id)...)
	if s := languageModelOnlySubstitution(in.Model, engine, pool.Parallel.PP); s != nil {
		m.substitutions = append(m.substitutions, *s)
	}
	if s := sparseMLAPrefillSubstitution(in.Model, low.Plan); s != nil {
		m.substitutions = append(m.substitutions, *s)
	}
	if s := cudagraphSubstitution(engine, k.Resolved().Overrides); s != nil {
		m.substitutions = append(m.substitutions, *s)
	}
	if quant != nil {
		m.substitutions = append(m.substitutions, *quant)
	}
	// A stated attention backend priced from the automatic selection's pairs (core/lowering).
	stated := engine.AttentionBackend
	if engine.Speculative != nil && engine.Speculative.AttentionBackend != "" {
		stated += " (speculative_config.attention_backend " + engine.Speculative.AttentionBackend + ")"
	}
	if s := attentionBackendSubstitution(low, stated); s != nil {
		m.substitutions = append(m.substitutions, *s)
	}
	m.assumed = append(m.assumed, attentionBackendAssumptions(low)...)
	m.indexerRules, _ = in.Rules.(indexerKVDTypeRules)
	m.pagingRules, _ = in.Rules.(pagingRules)
	if in.Rules != nil {
		m.resolveDPLB = in.Rules.ResolveDPLoadBalancing
		m.windowPages = in.Rules.WindowPagesPerRequest
	}
	m.rules = reportRules(in)
	m.routing = routingRecordOf(in.Routing)
	// The graph the kernel priced: the scenario's, with a drafter named by
	// speculative.draft_model grafted on, so the KV groups sized from it are the priced layers.
	g := k.Graph()
	m.graph = &g
	if in.Chip.Name == "b60" && in.Chip.EffectivePlatform() == "xpu" {
		if m.engine.KVCacheMemoryBytes == nil {
			fixed, note := estimateB60Memory(&g, k.FixedBytes(), m.id.tpRanks,
				int(low.Plan.Batch.Requests), int(low.Plan.Batch.Tokens))
			m.xpuMemory = &fixed
			m.assumed = append(m.assumed, "kv_cache_memory_bytes = estimated: "+note+
				"; B60 startup profiling is approximated, not a guarantee of native fit; specify a measured kv_cache_memory_bytes to override")
		} else {
			m.assumed = append(m.assumed, "kv_cache_memory_bytes = stated: uses the supplied per-device budget; B60 runtime memory is not profiled")
		}
	}
	m.pad.unrouted = lowering.MoESkipsPadding(m.graph, engine, m.id.capabilityMajor)
	if in.Rules != nil {
		m.cacheDType = in.Rules.ResolveCacheDType(architectureOf(in.Model), m.id.capabilityMajor,
			max(pool.Parallel.TP, 1), engine.CacheDType)
	}
	if err := m.resolveDecoderReplay(in, pool); err != nil {
		return nil, err
	}
	return m, nil
}

func newModel(k kernel.Kernel, id identity) (*Model, error) {
	spec := specTokensOf(k)
	pad, err := dpPaddingOf(k, spec)
	if err != nil {
		return nil, err
	}
	return &Model{
		k:  k,
		id: id,
		// vLLM classifies a request of up to max_decode_query_len tokens as a decode
		// (reorder_batch_threshold is raised to it; vllm/v1/attention/backend.py:597-615@3b3ffc97:
		// 1 + K plus the speculator's drafting slots, one for the standalone draft model), so a
		// speculating pool widens the threshold to cover its verify width (#1932).
		decodeThreshold:  decodeThresholdOf(k),
		smBudget:         id.smCount,
		specTokens:       spec,
		blockQueries:     blockQueriesOf(k),
		pad:              pad,
		outputTokenTicks: ticks(k.OutputTokenOverhead()),
		completionTicks:  ticks(k.CompletionOverhead()),
	}, nil
}

// RolePools are the indexes, in the deployment's pools, of the pool serving each role, refusing
// a scenario that states one role in more than one pool. An engine.Spec selects its pool by this
// index (Spec.Pool).
func RolePools(scenario string, r Repos) (map[deployment.Role]int, error) {
	_, dep, err := blisschemas.LoadBundle(filepath.Join(r.Scenarios, scenario))
	if err != nil {
		return nil, err
	}
	out := map[deployment.Role]int{}
	for i, p := range dep.Pools {
		if _, dup := out[p.Role]; dup {
			return nil, fmt.Errorf("%s states more than one %s pool; one engine layout per role is "+
				"what a simulated pool runs", scenario, p.Role)
		}
		out[p.Role] = i
	}
	return out, nil
}

// OpenRole opens the pool of a scenario that serves role -- the prefill or the decode pool of
// a disaggregated deployment -- refusing a scenario that states no such pool or more than one.
func OpenRole(scenario string, r Repos, role deployment.Role) (*Model, error) {
	_, dep, err := blisschemas.LoadBundle(filepath.Join(r.Scenarios, scenario))
	if err != nil {
		return nil, err
	}
	index := -1
	for i, p := range dep.Pools {
		if p.Role == role {
			if index >= 0 {
				return nil, fmt.Errorf("%s states more than one %s pool; one engine layout per role is "+
					"what a simulated pool runs", scenario, role)
			}
			index = i
		}
	}
	if index < 0 {
		return nil, fmt.Errorf("%s states no %s pool", scenario, role)
	}
	return OpenPool(scenario, r, index)
}

// EngineAssumptions are the assumptions this package makes in pricing the pool's engine block,
// each as "name = value: reason", beside the kernel's own (Provenance). They are empty when the
// block states everything the price depends on.
func (m *Model) EngineAssumptions() []string { return append([]string(nil), m.assumed...) }

// Role is the role of the pool this model prices.
func (m *Model) Role() deployment.Role { return m.id.role }

// OffloadCopies is how many copies of a block vLLM's CPU offload tier holds across this pool's
// engine. Under the replicated layout -- vLLM uses MLA (UsesMLA), every KV-holding attention layer
// is latent, the world is the TP group, and a host runs more than one of its workers
// (local_world_size > 1, offloading/config.py:187-198@3b3ffc97) -- the workers of a host share one
// copy, so the tier holds one a host: world_size // local_world_size (region_copies,
// vllm/v1/kv_offload/cpu/spec.py:184-190@3b3ffc97; d619466567, vLLM PR 69677, which let the layout
// span nodes). Otherwise every worker keeps its own, the engine's world size, PP x TP x PCP
// (_num_kv_copies, spec.py:272-273@3b3ffc97). The hosts are the nodes the engine's workers fill,
// gpus_per_node each.
func (m *Model) OffloadCopies() int64 {
	return offloadCopies(m.id.latentKV, m.id.rankGPUs, m.id.tpRanks, m.id.gpusPerNode)
}

// offloadCopies is OffloadCopies for a layout: world workers, a TP group of tp, perNode GPUs a node.
func offloadCopies(latent bool, world, tp, perNode int) int64 {
	if latent && world == tp {
		hosts := (world + max(perNode, 1) - 1) / max(perNode, 1)
		if world/hosts > 1 {
			return int64(hosts)
		}
	}
	return int64(world)
}

// WorldSize is one engine's parallel world size, pp x tp x pcp (ParallelConfig.world_size): the
// workers a KV connector runs on, which the OffloadingConnector pends every job on
// (num_workers, vllm/distributed/kv_transfer/kv_connector/v1/offloading/state.py:234@3b3ffc97).
func (m *Model) WorldSize() int { return m.id.rankGPUs }

// UsesMLA is model_config.use_mla (vllmUsesMLA).
func (m *Model) UsesMLA() bool { return vllmUsesMLA(m.graph) }

// vocabSize is the graph's vocab_size, zero for a model opened without a graph.
func (m *Model) vocabSize() int {
	if m.graph == nil {
		return 0
	}
	return m.graph.Global.VocabSize
}

// vllmUsesMLA is model_config.use_mla for graph g: some attention layer stores a latent KV
// (multi-head latent attention, dense or sparse), and vLLM counts the model as MLA. For its own
// model implementations vLLM reads use_mla from a model type list, not from the layers, and every
// latent graph in the catalog that vLLM implements itself is on it; on the Transformers backend it
// reads the latent shape: a kv_lora_rank whose kv_lora_rank + qk_rope_head_dim an MLA kernel
// supports (ModelConfig.use_mla, vllm/config/model.py:2351-2360@3b3ffc97; is_deepseek_mla,
// vllm/transformers_utils/model_arch_config_convertor.py:301-368@3b3ffc97; the shape rule is
// 65ada0c40e, vLLM PR 69689).
func vllmUsesMLA(g *model.Graph) bool {
	_, onTransformers := transformersBackendLatent[g.Global.Architecture]
	for _, k := range g.LayerKinds {
		for _, n := range k.Nodes {
			if n.Op != model.OpAttention || !n.AttentionKind.LatentKV() {
				continue
			}
			if !onTransformers {
				return true
			}
			if n.KVLoRARank > 0 && slices.Contains(mlaLatentSizes, n.KVLoRARank+n.QKRopeHeadDim) {
				return true
			}
		}
	}
	return false
}

// latentKVOf is identity.latentKV for graph g: vLLM uses MLA and every attention layer stores
// one latent vector per token.
func latentKVOf(g *model.Graph) bool { return allLatent(g) && vllmUsesMLA(g) }

// transformersBackendLatent names each architecture with latent attention that vLLM runs on the
// Transformers backend, so use_mla follows the latent shape rather than the model type list;
// the value is the backend class (vllm/model_executor/models/registry.py:833@3b3ffc97; Sarvam
// moved there in fb159244e6, vLLM PR 68728).
var transformersBackendLatent = map[string]string{
	"SarvamMLAForCausalLM": "TransformersMoEForCausalLM",
}

// mlaLatentSizes are the latent widths an MLA kernel supports
// (MLACommonBackend.get_supported_head_sizes, vllm/model_executor/layers/attention/mla_attention.py:2022-2024@3b3ffc97).
var mlaLatentSizes = []int{320, 512, 576}

// RankCapacity is how many data-parallel ranks the pool's nodes hold at its layout: the pool's
// GPUs divided by the GPUs one rank occupies. A simulator running one replica per rank may run
// at most this many in the pool.
func (m *Model) RankCapacity() int {
	if len(m.id.gpuPlacements) > 0 {
		return len(m.id.gpuPlacements) / m.id.rankGPUs
	}
	return m.id.poolNodes * m.id.gpusPerNode / m.id.rankGPUs
}

// Packaging is the cluster's packaging this pool is placed and priced with, as
// blis-substrate resolves it from the scenario and the chip's catalog entry
// (scenario.Cluster.Packaging): the GPUs per node and per rack, and whether each was stated
// or taken from the catalog. A simulator reads it here rather than from the scenario, whose
// fields are zero where it leaves them to the catalog, and records it in the Result's inputs.
func (m *Model) Packaging() scenario.Packaging { return m.id.packaging }

// PlacementOf places the pool's rank-th replica, its ranks packed onto the pool's nodes in
// order: rank r occupies GPUs [r*rankGPUs, (r+1)*rankGPUs) of the pool and sits on the node
// holding its first GPU. The rack is the node's position in GPUsPerRack-sized domains; a
// cluster stating none gives every node its own, so no two nodes are taken to share an NVLink
// domain the scenario never described.
func (m *Model) PlacementOf(rank int) kernel.Placement { return m.placementAt(rank, m.id.rankGPUs) }

// placementAt places the pool's n-th unit of width GPUs, the units packed onto the nodes in order.
func (m *Model) placementAt(n, width int) kernel.Placement {
	node := m.id.firstNode
	if len(m.id.gpuPlacements) > 0 {
		node = m.id.gpuPlacements[n*width].Node
	} else if m.id.gpusPerNode > 0 {
		node += n * width / m.id.gpusPerNode
	}
	return kernel.Placement{Node: node, Rack: m.handoffRack(node), Pool: m.id.role}
}

// handoffRack is the rack a handoff reads for a pool's node. It decides which link a handoff between two nodes
// crosses (kernel.PDTransferDemand): one rack means the NVLink domain, two means the NICs. Without the NVLink path
// every node is its own rack, so the handoff is priced over the NIC. Only handoffs read this rack; the pool's
// collectives use EnginePlacementOf, whose racks are the hardware's. PlacementOf and GroupPlacementOf both place
// through it, so a host that runs a rank per instance and one that runs a group agree.
func (m *Model) handoffRack(node int) int {
	if m.id.rackHandoff && m.id.gpusPerRack > 0 && m.id.gpusPerNode > 0 {
		return node * m.id.gpusPerNode / m.id.gpusPerRack
	}
	return node
}

// GroupGPUs is the GPUs of one data-parallel group, dp x pp x tp x pcp: the pod a vLLM server runs on,
// whose ranks sit behind one endpoint and whose engine is one instance of a host that builds the
// whole group as one engine (core/vllm's DPGroup). It equals the GPUs of one rank at dp 1.
func (m *Model) GroupGPUs() int { return m.id.rankGPUs * max(1, m.k.Resolved().DataParallel()) }

// groupLayout is how the pool's nodes hold groups of GroupGPUs: perNode groups on each node when a group fits
// in one, else nodesPer whole nodes for each group. A group is never split across a node boundary it does not
// fill: a group of 6 GPUs on 8-GPU nodes takes 6 of a node's 8 and leaves 2 idle, rather than starting
// at GPU 6 of the node and running into the next, which would overlap the next group's GPUs. A group wider than a
// node must be a whole number of nodes (nodesPer), and one that is not is refused.
func (m *Model) groupLayout() (perNode, nodesPer int, err error) {
	return groupLayoutOf(m.GroupGPUs(), m.id.gpusPerNode)
}

// groupLayoutOf is groupLayout for groups of g GPUs on nodes of n.
func groupLayoutOf(g, n int) (perNode, nodesPer int, err error) {
	switch {
	case n <= 0:
		return 1, 1, nil
	case g <= n:
		return n / g, 1, nil
	case g%n != 0:
		return 0, 0, fmt.Errorf("a data-parallel group of %d GPUs does not fill whole %d-GPU nodes: it would share a node "+
			"with a neighbouring group; state a dp, tp or pp whose product is a divisor or a multiple of the node's GPUs", g, n)
	}
	return 0, g / n, nil
}

// groupCapacityOf is how many groups of g GPUs nodes pool nodes of n GPUs hold; 0 for a refused layout.
func groupCapacityOf(nodes, g, n int) int {
	perNode, nodesPer, err := groupLayoutOf(g, n)
	switch {
	case err != nil:
		return 0
	case n <= 0:
		return nodes
	case nodesPer > 1:
		return nodes / nodesPer
	}
	return nodes * perNode
}

// groupNodeOf is the node (counted from the pool's first) holding the first GPU of the pool's i-th group.
func groupNodeOf(i, g, n int) int {
	perNode, nodesPer, _ := groupLayoutOf(g, n)
	switch {
	case n <= 0:
		return 0
	case nodesPer > 1:
		return i * nodesPer
	}
	return i / max(perNode, 1)
}

// GroupLayoutError is the refusal for a group size the pool's nodes cannot hold without overlap, nil when they can.
func (m *Model) GroupLayoutError() error { _, _, err := m.groupLayout(); return err }

// RankTilingError is the refusal, for a host that runs each rank as its own instance (external DP load
// balancing), of ranks whose groups would cross a node boundary they do not start at. Such a host places
// rank r at its own GPUs (PlacementOf), packed across the pool, while the engine places a group's ranks from
// the node its first rank sits on (core/vllm's DPGroup), so a group that starts inside a node and runs past
// its end would put its later ranks where their instances do not sit. A group inside one node, or one that
// starts at a node, sits alike in both: so do all groups whose GPUs divide, or are a whole number of, the
// node's. Nil for such ranks, and for a pool placed GPU by GPU (gpu_placements), whose layout is stated.
// Modelling the layout is inference-sim/inference-sim#2937.
func (m *Model) RankTilingError(ranks int) error {
	g, n := m.GroupGPUs(), m.id.gpusPerNode
	if len(m.id.gpuPlacements) > 0 || n <= 0 || n%g == 0 || g%n == 0 {
		return nil
	}
	dp := max(1, m.k.Resolved().DataParallel())
	for k := 1; k*dp < ranks; k++ {
		if start := k * g % n; start != 0 && start+g > n {
			return fmt.Errorf("data-parallel group %d of %d GPUs would start at GPU %d of %d-GPU node %d and run past "+
				"its end: under external load balancing each rank is placed at its own GPUs and the engine places a "+
				"group from its first rank's node, so such a group is not modelled; state a dp, tp or pp whose "+
				"product divides or is a multiple of the node's GPUs, or run one group (inference-sim/inference-sim#2937)",
				k, g, start, n, k*g/n)
		}
	}
	return nil
}

// GroupCapacity is how many groups the pool's nodes hold (groupLayout): 0 for a layout that is refused. A host that
// runs a group as one instance may run at most this many in the pool (RankCapacity counts ranks, for a host that
// runs one instance for each).
func (m *Model) GroupCapacity() int {
	if len(m.id.gpuPlacements) > 0 {
		return len(m.id.gpuPlacements) / m.GroupGPUs()
	}
	return groupCapacityOf(m.id.poolNodes, m.GroupGPUs(), m.id.gpusPerNode)
}

// GroupPlacementOf places the pool's g-th group on the node holding its first GPU (groupLayout): the groups that
// fit in a node fill it before the next, and a wider group starts at a whole node.
func (m *Model) GroupPlacementOf(g int) kernel.Placement {
	if len(m.id.gpuPlacements) > 0 {
		return m.placementAt(g, m.GroupGPUs())
	}
	node := m.id.firstNode + groupNodeOf(g, m.GroupGPUs(), m.id.gpusPerNode)
	return kernel.Placement{Node: node, Rack: m.handoffRack(node), Pool: m.id.role}
}

// EndpointGroupPlacement is EndpointPlacement for a host that runs a group as one instance: the first node and
// rack of the pool's g-th group, how many nodes the group spans, and whether the rack was declared.
func (m *Model) EndpointGroupPlacement(g int) (kernel.Placement, int, bool) {
	p := m.GroupPlacementOf(g)
	if len(m.id.gpuPlacements) > 0 {
		return p, 1, m.id.gpusPerRack > 0
	}
	if m.id.gpusPerNode <= 0 {
		return p, 0, m.id.gpusPerRack > 0
	}
	_, nodesPer, _ := m.groupLayout()
	return p, max(nodesPer, 1), m.id.gpusPerRack > 0
}

// EnginePlacement is where the pool sits, in the engine's terms (core/placement): the chip and fabric the
// scenario names, the parallel widths the kernel resolved, the pool's nodes and the rack of each, and
// the pool-local node of its first replica. Nodes are numbered from the pool's first node for
// whole-node placement, or in order of first appearance in the explicit GPU allocation. A Placement
// is what the engine states its transfers against, and the plan they are priced against.
func (m *Model) EnginePlacement() placement.Placement { return m.EnginePlacementOf(0) }

// EnginePlacementOf is the placement of the pool's rank-th replica: EnginePlacement with the node its ranks fill
// (PlacementOf), in the pool's node numbering. A host that builds one engine for each instance states it
// with the engine's SetPlacement (placement.Placeable).
func (m *Model) EnginePlacementOf(rank int) placement.Placement {
	return m.enginePlacement(m.PlacementOf(rank))
}

// EngineGroupPlacementOf is the placement of the pool's g-th group: EnginePlacement with the node the
// group's first rank fills (GroupPlacementOf), in the pool's node numbering. The group's own
// engine states where each of its ranks sits from it (core/vllm's DPGroup.SetPlacement).
func (m *Model) EngineGroupPlacementOf(g int) placement.Placement {
	return m.enginePlacement(m.GroupPlacementOf(g))
}

func explicitNodes(devices []deployment.GPUPlacement) []int {
	var nodes []int
	seen := make(map[int]bool)
	for _, device := range devices {
		if !seen[device.Node] {
			seen[device.Node] = true
			nodes = append(nodes, device.Node)
		}
	}
	return nodes
}

// PoolNode maps a physical node to the pool's endpoint numbering.
func (m *Model) PoolNode(physical int) (int, bool) {
	if len(m.id.explicitNodes) > 0 {
		index := slices.Index(m.id.explicitNodes, physical)
		return index, index >= 0
	}
	return physical - m.id.firstNode, physical >= m.id.firstNode
}

// PhysicalNode maps a pool endpoint node back to the cluster.
func (m *Model) PhysicalNode(local int) (int, bool) {
	if nodes := m.id.explicitNodes; len(nodes) > 0 {
		if local < 0 || local >= len(nodes) {
			return 0, false
		}
		return nodes[local], true
	}
	return m.id.firstNode + local, local >= 0
}

func (m *Model) enginePlacement(at kernel.Placement) placement.Placement {
	r := m.k.Resolved()
	p := placement.Placement{Hardware: m.id.hardware, Fabric: m.id.fabric, Tensor: m.id.tpRanks,
		Pipeline: m.PipelineStages(), Data: r.DataParallel(), Expert: r.ExpertParallel(),
		RanksPerNode: m.id.gpusPerNode, Nodes: m.id.poolNodes}
	p.Node, _ = m.PoolNode(at.Node)
	if nodes := m.id.explicitNodes; len(nodes) > 0 {
		for _, node := range nodes {
			rack := node
			if m.id.gpusPerRack > 0 && m.id.gpusPerNode > 0 {
				rack = node * m.id.gpusPerNode / m.id.gpusPerRack
			}
			p.NodeRacks = append(p.NodeRacks, rack)
		}
		p.Nodes = len(nodes)
		return p
	}
	for n := 0; n < m.id.poolNodes; n++ {
		rack := m.id.firstNode + n
		if m.id.gpusPerRack > 0 && m.id.gpusPerNode > 0 {
			rack = (m.id.firstNode + n) * m.id.gpusPerNode / m.id.gpusPerRack
		}
		p.NodeRacks = append(p.NodeRacks, rack)
	}
	return p
}

// EndpointPlacement reports whether one simulated engine rank fits on one
// node, and whether its rack was declared rather than inferred solely for
// conservative transfer pricing. A rank can cross a node boundary even when
// rankGPUs <= gpusPerNode, so check both ends of its GPU allocation.
func (m *Model) EndpointPlacement(rank int) (kernel.Placement, int, bool) {
	p := m.PlacementOf(rank)
	if len(m.id.gpuPlacements) > 0 {
		return p, 1, m.id.gpusPerRack > 0
	}
	firstGPU := rank * m.id.rankGPUs
	lastGPU := firstGPU + m.id.rankGPUs - 1
	if m.id.gpusPerNode <= 0 {
		return p, 0, m.id.gpusPerRack > 0
	}
	nodeCount := lastGPU/m.id.gpusPerNode - firstGPU/m.id.gpusPerNode + 1
	return p, nodeCount, m.id.gpusPerRack > 0
}

// PDTransferTicks prices moving tokens tokens of one request's KV between two placements, as
// the kernel prices it, rounded UP to a whole tick: a transfer is not complete until its last
// byte lands, and a zero-tick transfer would let decode start in the same instant.
//
// It panics when the kernel cannot price the handoff -- it reports an unbounded duration when
// the link it would cross has no bandwidth (a fabric or chip stating none) -- since charging
// any finite time for it would invent a number the kernel refused to give.
func (m *Model) PDTransferTicks(tokens int64, from, to kernel.Placement) int64 {
	d := m.k.PDTransferTime(int(tokens), from, to)
	if d < 0 || d >= time.Duration(math.MaxInt64/2) {
		panic(fmt.Sprintf("kernelmodel: the kernel cannot price a %d-token KV handoff from %+v to %+v "+
			"(it reports %v): the link between them states no bandwidth -- check the scenario's "+
			"cluster.fabric and the chip's IntraNodeBwGBps", tokens, from, to, d))
	}
	return max(1, (d.Nanoseconds()+999)/1000)
}

// Lowered is the plan the kernel prices: the pool's settings as the lowering resolved them.
func (m *Model) Lowered() plan.Lowered { return m.lowered }

// Kernel exposes the adapted kernel. A caller that needs a memory or provenance answer
// asks the kernel directly rather than having this adapter grow a passthrough per method.
func (m *Model) Kernel() kernel.Kernel { return m.k }

// ResolveDPLoadBalancing is the load-balancing mode the engine release runs pl as (hybrid with
// one rank per node is external, with every rank on one node internal); the stated mode where
// the build carries no rules.
func (m *Model) ResolveDPLoadBalancing(pl deployment.Parallelism) deployment.DPLoadBalancing {
	if m.resolveDPLB == nil {
		return pl.DataParallelLoadBalancing.Mode()
	}
	return m.resolveDPLB(pl)
}

// RecordSelected registers the model's kernel with d, as the kernel's own RecordSelected does:
// d lists the kernel's selected coefficients, and (with a substrate that observes kernels) reads
// at report time which a priced step used outside its fit range. A host whose kernel is
// opened inside an engine calls it once per kernel; a nil d, or a kernel without the method,
// does nothing.
func (m *Model) RecordSelected(d *load.Data) {
	if d == nil {
		return
	}
	if r, ok := m.k.(interface{ RecordSelected(*load.Data) }); ok {
		r.RecordSelected(d)
	}
}

// StepTime prices one forward pass over the scheduled batch.
//
// The kernel reports a band -- Overlap sums the max over resources within each stage,
// NoOverlap sums every resource -- and this returns the NoOverlap edge. That is a measured
// choice: over 219 points of NVIDIA's FPM dataset (one synchronized whole-forward
// iteration at a known batch and KV-token count, two models, two parts, five parallelism
// topologies), Overlap carries a one-sided deficit and NoOverlap is nearly unbiased and
// closer on most points. blis-registry's docs/band-selection.md records the figures. The
// physical reason is PIECEWISE cudagraph mode: attention runs eagerly between captured
// segments, so per-layer overlap is structurally limited. The kernel's own StepTime comment
// states the conclusion: a caller that wants one figure should read NoOverlap.
//
// FPM is used only to choose between the kernel's own two edges. It is not fitted
// against, and the InferenceX corpus BLIS is scored on is never used for either.
func (m *Model) StepTime(batch []*sim.Request) int64 {
	b := m.batchOf(batch)
	// max(1) upholds BLIS's postcondition without depending on a registry value staying
	// non-zero. See the package comment.
	return max(1, ticks(m.k.StepTime(b).NoOverlap))
}

// V032Pieces names the parts of the pool's deployment that blis-vllm's engine for the pinned vLLM
// (core/vllm) does not build yet, from the kernel's model graph and resolved layout: "hybrid KV
// groups", an attention layer whose KV cache spec KVLayers does not map, such as a window or
// state cache or recurrent state, which vLLM manages as its own group
// (HybridKVCacheCoordinator, vllm/v1/core/kv_cache_coordinator.py:580@3b3ffc97). The name is the
// release the method was added for; it reports for the pin.
//
// It returns none for a pool that engine builds as it stands.
func (m *Model) V032Pieces() []string {
	var out []string
	if _, err := m.KVLayers(); err != nil {
		out = append(out, "hybrid KV groups ("+err.Error()+")")
	}
	return out
}

// HasRecurrentLayers reports whether the pool's model graph has a recurrent (Mamba-style) layer,
// which is when vLLM runs MambaModelConfig.verify_and_update_config for it
// (vllm/model_executor/models/config.py:1196-1210, 1341-1368@3b3ffc97; ModelConfig.is_hybrid,
// vllm/config/model.py:2313-2322@3b3ffc97). A Mamba-only architecture also has recurrent layers.
func (m *Model) HasRecurrentLayers() bool {
	has := false
	if m.graph != nil {
		m.graph.EachNode(func(_ string, n model.Node) {
			if n.Op == model.OpRecurrentUpdate {
				has = true
			}
		})
	}
	return has
}

// MTPDraftLayers is the pool's MTP drafter's layer count, the checkpoint's
// num_nextn_predict_layers, as the model graph's speculator stack holds it; 0 when the pool does
// not draft with method mtp or the graph describes no speculator. vLLM's MTP config conversions
// take n_predict from it, and min(n_predict, K) > 1 sets the prefill lookahead vLLM reserves
// (num_mtp_modules and use_multi_module_mtp, vllm/config/speculative.py:2127-2146@3b3ffc97), as
// prefillBackoffOf reads it.
func (m *Model) MTPDraftLayers() int {
	return mtpDraftLayersOf(m.graph, m.engine.Speculative)
}

func mtpDraftLayersOf(g *model.Graph, sp *engineconfig.Speculative) int {
	if sp == nil || sp.Method != "mtp" || g == nil || g.Speculator == nil {
		return 0
	}
	return g.Speculator.Stack.Layers()
}

// TierTransferTicks prices moving blocks of this pool's KV to (toTier) or from an offload tier
// device class, one transfer at a time, at the pool's per-block bytes: the kernel's TierTime,
// rounded up to whole ticks. An unknown tier prices at the kernel's sentinel, which a caller
// refuses at startup (core/build priceOffload checks the tier first).
func (m *Model) TierTransferTicks(tier string, toTier bool, blocks int64) int64 {
	dir := kernel.DirectionFromTier
	if toTier {
		dir = kernel.DirectionToTier
	}
	bytes := blocks * m.k.SequenceVariableBytes(m.engine.BlockSize)
	return max(1, ticks(m.k.TierTime(tier, dir, bytes, 1)))
}

// TierTransferTicksOf is TierTransferTicks for a transfer of bytes, the caller's own per-block
// figure times the blocks (a hybrid pool's page bytes), or of blocks at the kernel's per-block
// bytes when bytes is 0.
func (m *Model) TierTransferTicksOf(tier string, toTier bool, bytes, blocks int64) int64 {
	if bytes <= 0 {
		return m.TierTransferTicks(tier, toTier, blocks)
	}
	dir := kernel.DirectionFromTier
	if toTier {
		dir = kernel.DirectionToTier
	}
	return max(1, ticks(m.k.TierTime(tier, dir, bytes, 1)))
}

// TierTransferTicksOfBuffered is TierTransferTicksOf for a tier whose file system rejected
// O_DIRECT and fell back to buffered (page-cache) I/O (direct_io: false): priced through the
// kernel's TierTimeBuffered, the device transfer in series with a host page-cache copy
// (inference-sim#2462). A tier whose scenario carries no host_page_cache_copy_rate cannot be
// priced buffered; the kernel returns its unknown-tier sentinel, which a caller refuses at
// start-up (vllmengine deviceTierOf prices one block each way up front).
func (m *Model) TierTransferTicksOfBuffered(tier string, toTier bool, bytes, blocks int64) int64 {
	if bytes <= 0 {
		bytes = blocks * m.k.SequenceVariableBytes(m.engine.BlockSize)
	}
	dir := kernel.DirectionFromTier
	if toTier {
		dir = kernel.DirectionToTier
	}
	return max(1, ticks(m.k.TierTimeBuffered(tier, dir, bytes, 1)))
}

// ReqShape is one request's share of a batch in the kernel's terms (blis-schemas
// kernel.ReqShape), for a caller pricing batches it formed itself, such as blis-vllm's engine for
// the pinned vLLM through vllmengine.
type ReqShape = kernel.ReqShape

// StepTimeOfShapes prices a batch already in the kernel's shapes, exactly as StepTime prices a
// BLIS batch once batchOf has translated it: the kernel's NoOverlap step time in ticks, at
// least one. The shapes are the caller's: under speculation a decode's Scheduled is already
// its verify width.
func (m *Model) StepTimeOfShapes(reqs []ReqShape) int64 { return m.StepTimeOfStep(reqs, false) }

// StepTimeOfStep is StepTimeOfShapes for a step that states whether its drafter proposes drafts:
// skipDrafts is the pinned vLLM's skip_drafts (vllm/v1/core/sched/scheduler.py:789,1892@3b3ffc97),
// already agreed across the data-parallel group (vllm/v1/worker/gpu/dp_utils.py:62-106@3b3ffc97), and
// the kernel then prices the drafter's work that keeps its KV in step but not the passes that
// propose (kernel.Batch.SkipDrafts).
func (m *Model) StepTimeOfStep(reqs []ReqShape, skipDrafts bool) int64 {
	b := m.replay.tail(kernel.Batch{Reqs: reqs, DecodeThreshold: m.decodeThreshold, SMBudget: m.smBudget,
		SkipDrafts: skipDrafts})
	return max(1, ticks(m.k.StepTime(b).NoOverlap))
}

// verifiedDrafter is the latency kernel's adaptive-verification answer (blis-substrate kernel/adaptive.go):
// for each request of a batch, how many drafts the verifier runs under the adaptive budget, or
// nil when the pool does not verify adaptively.
type verifiedDrafter interface {
	VerifiedDrafts(b kernel.Batch) []int
}

// VerifiedDraftsOfShapes is, for each request of a batch already in the kernel's shapes, how many
// of its scheduled drafts the verifier runs, or nil when every scheduled draft is verified: the
// pool does not turn adaptive verification on, or its kernel does not trim. Under adaptive
// verification vLLM's scheduler still budgets 1 + K tokens a decode, and the runner trims the
// verified drafts on the GPU to a confidence-chosen budget (get_num_tokens and reallocate_drafts,
// vllm/v1/worker/gpu/spec_decode/adaptive_verification.py:407-478,519-596@3b3ffc97); the batch is
// the one StepTimeOfShapes prices, so the widths are the ones its step time was priced at.
func (m *Model) VerifiedDraftsOfShapes(reqs []ReqShape) []int {
	v, ok := m.k.(verifiedDrafter)
	if !ok {
		return nil
	}
	return v.VerifiedDrafts(kernel.Batch{Reqs: reqs, DecodeThreshold: m.decodeThreshold, SMBudget: m.smBudget})
}

// StageTimesOfShapes splits StepTimeOfShapes by pipeline stage, in pipeline order, where the
// pool runs more than one (the kernel's StepEstimate.Stages): each stage's NoOverlap figure in
// ticks, at least one, the last carrying the rounding so the stages sum exactly to
// StepTimeOfShapes. A single-stage pool returns that one figure.
func (m *Model) StageTimesOfShapes(reqs []ReqShape) []int64 { return m.StageTimesOfStep(reqs, false) }

// StageTimesOfStep is StageTimesOfShapes for a step that states whether its drafter proposes
// drafts (StepTimeOfStep).
func (m *Model) StageTimesOfStep(reqs []ReqShape, skipDrafts bool) []int64 {
	b := m.replay.tail(kernel.Batch{Reqs: reqs, DecodeThreshold: m.decodeThreshold, SMBudget: m.smBudget,
		SkipDrafts: skipDrafts})
	e := m.k.StepTime(b)
	total := max(1, ticks(e.NoOverlap))
	if len(e.Stages) == 0 {
		return []int64{total}
	}
	out := make([]int64, len(e.Stages))
	var sum int64
	for i, st := range e.Stages {
		out[i] = max(1, ticks(st.NoOverlap))
		sum += out[i]
	}
	// Rounding each stage can drift from the rounded whole by a tick a stage; the last stage
	// absorbs it, and a total too short for one tick a stage widens to that.
	if d := total - sum; d != 0 {
		out[len(out)-1] = max(1, out[len(out)-1]+d)
	}
	return out
}

// QueueingTime is the host work before a request can be scheduled: tokenization and
// prompt preprocessing. It excludes queue waiting, which depends on engine busyness and
// is the simulator's own concern rather than a pure function's.
func (m *Model) QueueingTime(req *sim.Request) int64 {
	return ticks(m.k.AdmissionOverhead(int(req.InputLen())))
}

// OutputTokenProcessingTime is per-emitted-token host work: incremental detokenization
// and streaming.
func (m *Model) OutputTokenProcessingTime() int64 { return m.outputTokenTicks }

// PostDecodeFixedOverhead is fixed per-request work at completion.
func (m *Model) PostDecodeFixedOverhead() int64 { return m.completionTicks }

// batchOf translates a BLIS batch into the kernel's.
//
// Under speculative decoding a decode verifies its whole draft every step: the engine runs
// 1 + num_spec_tokens positions per decoding request whatever was later accepted, and the
// blis-schemas contract states Scheduled that way ("the draft length plus one"). BLIS's
// NumNewTokens is the ADVANCE -- 1 + the accepted drafts, set by batch formation from the
// acceptance rate -- which decides how far the request moves, not what the forward pass
// cost. So a decode's Scheduled is the verify width here, and NumNewTokens keeps its
// meaning for the simulator.
//
// INV-K1 (no BLIS-side draft cost): the step price is the kernel's StepTime of exactly this
// verify-width batch, floored at one tick, and nothing else. blis-latency-kernel v0.3.0 prices
// the drafter's passes, its context stack and its head inside StepTime, so a draft term added
// here, or a Scheduled widened past 1 + K, would charge the drafts twice.
func (m *Model) batchOf(batch []*sim.Request) kernel.Batch {
	b := kernel.Batch{
		Reqs:            make([]kernel.ReqShape, 0, len(batch)),
		DecodeThreshold: m.decodeThreshold,
		SMBudget:        m.smBudget,
	}
	for _, req := range batch {
		r := shapeOf(req)
		if m.specTokens > 0 && req.ProgressIndex >= req.InputLen() {
			r.Scheduled = 1 + m.specTokens
		}
		b.Reqs = append(b.Reqs, r)
	}
	return b
}

// specTokensOf is the draft length of the pool a kernel prices, from the pool's engine block.
// decodeThresholdOf is the pool's decode threshold: the kernel's floor, or max_decode_query_len
// when wider (lower.MaxDecodeQueryLen).
func decodeThresholdOf(k kernel.Kernel) int {
	spec := specTokensOf(k)
	return max(DecodeThreshold, lower.MaxDecodeQueryLen(&spec, draftingSlotsOf(k)))
}

// draftingSlotsOf is the pool's max_num_new_slots_for_drafting (lower.DraftingSlots), 0 without
// speculation.
func draftingSlotsOf(k kernel.Kernel) int {
	if e, err := decodeEngine(k.Deployment()); err == nil && e.Speculative != nil && e.Speculative.NumSpecTokens > 0 {
		return lower.DraftingSlots(e.Speculative.Method)
	}
	return 0
}

// blockQueriesOf is the pool's parallel-block query rows a request (vllmsettings.BlockQueries),
// 0 when it drafts none or drafts otherwise.
func blockQueriesOf(k kernel.Kernel) int {
	if e, err := decodeEngine(k.Deployment()); err == nil && e.Speculative != nil && e.Speculative.NumSpecTokens > 0 {
		return vllmsettings.BlockQueries(e.Speculative.Method, e.Speculative.NumSpecTokens)
	}
	return 0
}

func specTokensOf(k kernel.Kernel) int {
	if e, err := decodeEngine(k.Deployment()); err == nil && e.Speculative != nil && e.Speculative.NumSpecTokens > 0 {
		return e.Speculative.NumSpecTokens
	}
	return 0
}

// shapeOf translates one BLIS request into the kernel's request shape.
//
// The mapping, and why each field is what it is:
//
//	Scheduled    <- NumNewTokens. Tokens this step, set by FormBatch -- the ADVANCE.
//	                Under speculation batchOf replaces it, for a decode, with the verify
//	                width 1 + num_spec_tokens, which is what the forward pass runs.
//	Computed     <- ProgressIndex. Tokens already computed. BLIS advances it after the
//	                step, so at batch formation it is the pre-step value the kernel wants.
//	PromptLen    <- InputLen(): the prompt. Computed against PromptLen is what separates a
//	                chunked-prefill tail from a decode, and the two use different
//	                attention laws.
//	CachedTokens <- 0. A prefix-cache hit is already reflected in Computed: BLIS's
//	                batch_formation sets numNewTokens = InputLen() - ProgressIndex, and
//	                the cache-aware allocation path is what advances ProgressIndex. So the
//	                hit is excluded from Scheduled before the adapter sees it, and passing
//	                a cached count here would subtract the same tokens twice. The kernel's
//	                field exists for a caller that has NOT yet subtracted it.
//
//	                Note what this does NOT rest on: BLIS implements prefix caching
//	                unconditionally, in sim/kv, not behind a flag. An earlier version of
//	                this comment said BLIS "subtracts hits before setting NumNewTokens",
//	                which is the right conclusion from a premise that would have been
//	                false if caching were the thing being relied on.
func shapeOf(req *sim.Request) kernel.ReqShape {
	return kernel.ReqShape{
		Scheduled:    req.NumNewTokens,
		Computed:     int(req.ProgressIndex),
		PromptLen:    int(req.InputLen()),
		CachedTokens: 0,
	}
}

// ticks converts a kernel Duration to BLIS's int64 microsecond tick.
//
// Truncation rather than rounding, as the coefficient backends this kernel replaced did
// (they truncated a float microsecond value). The largest error is 1 tick, which on the
// smallest step in the evaluation corpus (553 us for an empty batch) is under 0.2%.
func ticks(d interface{ Microseconds() int64 }) int64 { return d.Microseconds() }

// DPLoadBalancing is the pool's parallel.data_parallel_load_balancing as stated ("" is
// internal; https://github.com/inference-sim/blis-schemas/issues/76).
func (m *Model) DPLoadBalancing() deployment.DPLoadBalancing {
	return m.k.Deployment().Parallel.DataParallelLoadBalancing
}

// DataParallelWidth is the pool's attention data-parallel width.
//
// vLLM runs this many independent EngineCores, each with its own sequence cap, token budget
// and KV budget, and splits requests disjointly across them. A single-instance simulator
// modelling the aggregate must scale all three.
func (m *Model) DataParallelWidth() int {
	return m.k.Resolved().DataParallel()
}

// StepEstimate exposes the kernel's full band for one batch: the overlap edge, the serialized
// edge, the binding resource and the per-resource breakdown.
//
// StepTime returns only the NoOverlap edge, because sim.LatencyModel is a single int64. A
// caller diagnosing WHY a step costs what it does needs the rest, and asking the kernel again
// through this method is cheaper and less error-prone than rebuilding the batch translation.
func (m *Model) StepEstimate(batch []*sim.Request) kernel.StepEstimate {
	b := m.batchOf(batch)
	return m.k.StepTime(b)
}

// Deployment reports the scenario facts that identify the deployment this kernel models:
// the model name, chip, parallel widths and precisions, read from the SAME scenario the
// kernel was opened from, so a caller configuring a simulator describes one deployment.
//
// Nothing here is a latency coefficient: this is deployment identity, not calibration.
func (m *Model) Deployment() Deployment {
	// The layout comes from the Deployment and the identity from the Scenario, which is
	// exactly the v0.2.0 split: what traffic runs on which hardware is the problem, how
	// it is laid out is the choice. Both are the pair this model was opened from, so the
	// arms cannot describe different deployments.
	e := m.engine
	r := m.k.Resolved()
	return Deployment{
		Model:    m.id.model,
		Hardware: m.id.hardware,
		TP:       r.TensorParallel(),
		DP:       r.DataParallel(),
		// The RESOLVED width, not the request: expert parallelism is on when the group is
		// wider than one rank, which is what the kernel settled.
		ExpertParallel: r.ExpertParallel() > 1,
		MoE:            m.id.experts > 0,
		Experts:        m.id.experts,
		ExpertsPerTok:  m.id.expertsPerTok,
		VocabSize:      m.vocabSize(),
		Quantization:   e.Quantization,
		CacheDType:     e.CacheDType,
		// The chip's total memory, which is what vLLM resolves its batch defaults from.
		DeviceMemoryGiB: m.id.memoryGiB,
		// Tri-state in the scenario, resolved here to the engine's default. vLLM caches
		// unless told not to, so nil means ON and only an explicit false disables it.
		PrefixCachingDisabled: e.EnablePrefixCaching != nil &&
			!*e.EnablePrefixCaching,
		BlockSize:  int64(e.BlockSize),
		GPUMemUtil: e.GPUMemoryUtilization,
	}
}

// Deployment is the scenario identity the simulator's deployment is built from.
type Deployment struct {
	Model    string
	Hardware string
	TP       int
	DP       int
	// ExpertParallel is the pool's parallel.enable_expert_parallel. Carried because a
	// caller deriving its deployment from the scenario needs every field that sets step
	// time, and expert parallelism changes which GEMM a routed layer runs.
	ExpertParallel bool
	// MoE reports whether the model routes tokens through experts, read from the graph
	// (a layer kind carrying a GroupedGEMM) rather than from an HF config. A caller
	// gating data parallelism on "is this MoE" needs it, and on this backend the graph
	// is the only thing that was parsed.
	MoE bool
	// Experts and ExpertsPerTok are the routed geometry, from the same graph node. A
	// caller whose library boundary validates "DP > 1 needs >= 2 experts" needs the
	// counts themselves, not just the boolean, so that invariant is checked against the
	// model rather than waived for this backend.
	Experts       int
	ExpertsPerTok int
	// VocabSize is the graph's vocab_size, a checkpoint fact: the ids a prompt may carry. Zero when the
	// graph states none.
	VocabSize    int
	Quantization string
	CacheDType   string
	// PrefixCachingDisabled is the engine's --no-enable-prefix-caching, already resolved
	// from the scenario's tri-state against vLLM's default of ON.
	PrefixCachingDisabled bool
	// DeviceMemoryGiB is the chip's total memory. vLLM resolves max_num_seqs and
	// max_num_batched_tokens from it for a deployment that passes neither, so reproducing
	// that resolution needs it.
	DeviceMemoryGiB float64
	BlockSize       int64
	GPUMemUtil      float64
}

// Shape is what a scenario's deployment states beyond any one pool, read without building a
// kernel: its pools' roles, in declaration order, and whether it states an offload hierarchy;
// what its Scenario states that no kernel prices: its acceptance pin and its workload
// binding, which the simulator's speculative acceptance resolves from (#1939); and the llm-d
// router's inputs -- the router block and each pool's pod labels.
type Shape struct {
	Roles         []deployment.Role
	StatesOffload bool
	// PDConnector is the deployment's pd_transfer.connector, "" when it states none: the default a
	// pool that states no pd_transfer of its own runs. PoolPDConnectors are each pool's, parallel to
	// Roles, with that default applied.
	PDConnector      string
	PoolPDConnectors []string
	// Offload is the deployment's offload block, nil when it states none: the default a pool that
	// states none of its own runs. PoolOffloads are each pool's, parallel to Roles, with that
	// default applied; nil for a pool with no offload (one that states none, or an empty block).
	Offload      *deployment.Offload
	PoolOffloads []*deployment.Offload
	// LongPrefillTokenThresholds and DPLoadBalancings are each pool's
	// engine.long_prefill_token_threshold (https://github.com/inference-sim/blis-schemas/issues/75; 0 = unstated) and
	// parallel.data_parallel_load_balancing (#76; "" = unstated), in pool order.
	LongPrefillTokenThresholds []int
	DPLoadBalancings           []deployment.DPLoadBalancing
	// Router is the deployment's router block, or nil when it states none. Its paths are
	// relative to Dir.
	Router *deployment.Router
	// Labels are each pool's pod labels, parallel to Roles; nil for a pool that states none.
	Labels []map[string]string
	// Dir is the directory of the scenario file, against which the router block's paths resolve.
	Dir string

	Model           string
	Acceptance      *acceptance.Pin
	WorkloadBinding *workload.Binding
	// EngineVersion is the engine release the build runs (EngineRelease); a scenario states none.
	EngineVersion string
	// Unmodelled are each pool's stated engine settings that the compatibility engine does not
	// model, by their scenario field names (unmodelledSettings), parallel to Roles.
	Unmodelled [][]string
}

// unmodelledSettings are the engine settings a deployment states that the compatibility engine
// does not model: the ones blis-schemas added for the core/vllm engine (https://github.com/inference-sim/blis-schemas/issues/102), which
// core/vllm reads. It returns their scenario field names, in declaration order.
func unmodelledSettings(e engineconfig.Engine) []string {
	var out []string
	add := func(stated bool, name string) {
		if stated {
			out = append(out, name)
		}
	}
	add(e.LongPrefillTokenThresholdAdaptive != nil, "long_prefill_token_threshold_adaptive")
	add(e.EnableChunkedPrefill != nil, "enable_chunked_prefill")
	add(e.MaxNumScheduledTokens != 0, "max_num_scheduled_tokens")
	add(e.MaxNumActiveSeqs != 0, "max_num_active_seqs")
	add(e.Watermark != nil, "watermark")
	add(e.PrefillScheduleInterval != 0, "prefill_schedule_interval")
	add(e.StreamInterval != 0, "stream_interval")
	add(e.DisableHybridKVCacheManager != nil, "disable_hybrid_kv_cache_manager")
	add(e.LanguageModelOnly != nil, "language_model_only")
	add(e.KVCacheMemoryBytes != nil, "kv_cache_memory_bytes")
	add(e.PrefixMatchUnit != 0, "prefix_match_unit")
	// The compatibility engine models vLLM's default interval 0, which keeps only the semantic
	// checkpoints (vLLM's own prefix-hit rule), so a stated 0 is what it runs.
	add(e.PrefixCacheRetentionInterval != nil && *e.PrefixCacheRetentionInterval != 0, "prefix_cache_retention_interval")
	add(e.KVEvents != nil, "kv_events_config")
	add(e.MaxLoRAs != 0, "max_loras")
	add(e.MaxCPULoRAs != 0, "max_cpu_loras")
	add(e.Speculative != nil && e.Speculative.DraftModel != "", "speculative_config.model")
	// engine.env: blis-schemas requires a consumer to refuse or disclose every key it cannot
	// honour (spec/deployment/deployment.go Engine.Env), and the compatibility engine reads none,
	// so each stated key is named.
	if len(e.Env) > 0 {
		keys := make([]string, 0, len(e.Env))
		for k := range e.Env {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		out = append(out, "env ("+strings.Join(keys, ", ")+")")
	}
	return out
}

// ShapeOf reads a scenario's Shape.
func ShapeOf(scenario string, r Repos) (Shape, error) {
	path := filepath.Join(r.Scenarios, scenario)
	sc, dep, err := blisschemas.LoadBundle(path)
	if err != nil {
		return Shape{}, err
	}
	release, err := EngineRelease(sc)
	if err != nil {
		return Shape{}, fmt.Errorf("%s: %w", scenario, err)
	}
	sh := Shape{Roles: make([]deployment.Role, len(dep.Pools)), StatesOffload: dep.StatesOffload(),
		Model: sc.Model, Acceptance: sc.Acceptance, WorkloadBinding: sc.Workload, EngineVersion: release,
		Router: dep.Router, Labels: make([]map[string]string, len(dep.Pools)), Dir: filepath.Dir(path)}
	if dep.PDTransfer != nil {
		sh.PDConnector = dep.PDTransfer.Connector
	}
	if dep.Offload != nil {
		o := *dep.Offload
		o.Tiers = append([]deployment.Tier(nil), dep.Offload.Tiers...)
		sh.Offload = &o
	}
	for i, p := range dep.Pools {
		e, err := decodeEngine(p)
		if err != nil {
			return Shape{}, fmt.Errorf("%s: %w", scenario, err)
		}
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
		sh.LongPrefillTokenThresholds = append(sh.LongPrefillTokenThresholds, e.LongPrefillTokenThreshold)
		sh.DPLoadBalancings = append(sh.DPLoadBalancings, p.Parallel.DataParallelLoadBalancing)
		sh.Unmodelled = append(sh.Unmodelled, unmodelledSettings(e))
		// The engine block's synthetic_acceptance_length is the run's supplied acceptance, at the
		// rank of the scenario's pin (AcceptanceWithEngine); every pool must state the same one.
		if sh.Acceptance, err = AcceptanceWithEngine(sh.Acceptance, e); err != nil {
			return Shape{}, fmt.Errorf("%s: pools[%d]: %w", scenario, i, err)
		}
	}
	return sh, nil
}

// checkSpeculativeMethod refuses a pool whose engine.speculative_config.method the scenario's engine
// release does not accept, read from that release's rules (rules.EngineRules
// SpeculativeMethodAccepted), so the accepted set moves with the engine release: dspark is
// accepted at the pinned vLLM because that release ships it.
//
// The kernel does not check it itself. It refuses a method the model graph's speculator
// does not describe, and a combination vLLM refuses (MTP on DeepSeek-V4.1), but it applies
// only the field layer of blis-schemas validation, so on a graph with no speculator any
// label would price. The whole rule layer is not applied here either: it also checks the
// graph's own speculator name against the release, which refuses committed fixtures that do
// not speculate at all.
func checkSpeculativeMethod(in latencykernel.Inputs, engine engineconfig.Engine) error {
	sp := engine.Speculative
	if sp == nil {
		return nil
	}
	if in.Rules == nil {
		return fmt.Errorf("engine.speculative_config.method %q cannot be checked: no engine rules for "+
			"version %q", sp.Method, in.Scenario.EngineRelease())
	}
	if !in.Rules.SpeculativeMethodAccepted(sp.Method) {
		return fmt.Errorf("engine.speculative_config.method %q is not accepted by engine %s; it accepts %s",
			sp.Method, in.Rules.EngineVersion(), strings.Join(in.Rules.SpeculativeMethodNames(), ", "))
	}
	return nil
}

// parallelModelRules are the release rules that read the model graph beside a pool's parallel
// widths and that a run is refused on (ModelConfig.verify_with_parallel_config,
// vllm/config/model.py:1680-1702@3b3ffc97): a tensor width that does not divide the model's
// attention heads, and expert parallelism on a model with no routed experts. With EPLB on, an
// expert-parallel width that does not divide the experts plus the redundant ones is refused too
// (FusedMoEFactory, vllm/model_executor/layers/fused_moe/layer.py:284-291@3b3ffc97), as is
// EPLB without expert parallelism ("enable_expert_parallel must be True to use EPLB.",
// vllm/config/parallel.py:738-739@3b3ffc97) or with a single rank, and redundant experts
// without EPLB, which the same EPLB checks of vllm/config/parallel.py refuse.
var parallelModelRules = []string{"tp-divides-attention-heads", "expert-parallelism-needs-experts",
	"expert-divisibility-under-eplb", "eplb-needs-expert-parallelism"}

// checkParallelAgainstModel refuses the pool's layout where the release's rules in
// parallelModelRules do, with the engine's own message.
func checkParallelAgainstModel(in latencykernel.Inputs) error {
	set, ok := in.Rules.(pack.RuleSet)
	if !ok || in.Model == nil || in.Deployment == nil {
		return nil
	}
	one := *in.Deployment
	one.Pools = []deployment.Pool{in.Deployment.Pools[in.PoolIndex]}
	for _, p := range set.Check(pack.Input{Deployment: &one, Model: in.Model}).Errors() {
		for _, r := range parallelModelRules {
			if p.Rule == r {
				return fmt.Errorf("%s", p.Message)
			}
		}
	}
	return nil
}

// museSparkArchitecture is the architecture of the Muse-Spark checkpoints (the catalog graphs'
// global.architecture).
const museSparkArchitecture = "MuseSparkForConditionalGeneration"

// checkMuseSparkParallel refuses what vLLM refuses for Muse-Spark on a Hopper part: data or
// prefill-context parallelism above 1. Its MoE layers take the route-major Marlin and Triton path
// on every capability-90 device (MuseSparkModelOptNvFp4FusedMoE.__init__ for NVFP4 experts, and
// MuseSparkUnquantizedFusedMoE.__init__ for the layers the checkpoint excludes), and that path
// calls _validate_route_major_deployment, which raises NotImplementedError "Muse Spark
// Triton/Marlin currently requires DP1 and PCP1." (vllm/models/muse_spark/nvidia/muse_moe_runner.py
// :165-171,608-620,790-797@3b3ffc97; c3a347a548 renamed MuseSpark1x to Muse Spark). Blackwell takes
// the TRT-LLM path, which has no such check.
func checkMuseSparkParallel(arch string, chip *hardware.Chip, pl deployment.Parallelism) error {
	if arch != museSparkArchitecture || chip == nil {
		return nil
	}
	if fam, ok := chip.CapabilityMajor(); !ok || fam != 9 {
		return nil
	}
	if pl.DP > 1 || pl.PCP > 1 {
		return fmt.Errorf("Muse-Spark on %s (compute capability %s) requires data parallelism 1 and prefill-context "+
			"parallelism 1 (got dp %d, pcp %d): its MoE layers take the route-major Marlin path on Hopper, which "+
			"vLLM refuses to build with more (\"Muse Spark Triton/Marlin currently requires DP1 and PCP1.\", "+
			"vllm/models/muse_spark/nvidia/muse_moe_runner.py:165-171@3b3ffc97). Blackwell is not affected",
			chip.Name, chip.ComputeCapability, pl.DP, pl.PCP)
	}
	return nil
}

// checkDPLocal refuses a stated parallel.dp_local that places a replica's ranks on other nodes
// than PlacementOf's packing does. vLLM puts local data-parallel rank i at devices
// [i x world, i x world + local_world) of its node (get_physical_gpu_ids_for_local_dp_rank,
// vllm/v1/engine/utils.py:458-495@3b3ffc97), dp_local ranks to a node, while PlacementOf packs
// the ranks onto the pool's nodes in order. The two agree when every rank of a replica lands on
// the same node either way; otherwise endpoint hosts and P/D transfer prices would come from
// another layout than the deployment's, so the setting is refused rather than dropped.
// A rank wider than a node agrees only one replica to a node group (dp_local 1) of whole nodes.
// An unstated dp_local is the engine's own inference from the launch, which is the packing.
func checkDPLocal(pl deployment.Parallelism, gpusPerNode int) error {
	local := pl.DPLocal
	if local < 1 || gpusPerNode < 1 {
		return nil
	}
	rankGPUs := max(1, pl.PP) * max(1, pl.TP) * max(1, pl.PCP)
	refuse := func() error {
		return fmt.Errorf("parallel.dp_local %d puts %d data-parallel ranks of %d GPUs on each %d-GPU node, which "+
			"the compatibility engine does not model: it packs a replica's ranks onto the pool's nodes in order "+
			"(%d to a node), so it would price and host the ranks on other nodes. Leave dp_local unset, or state %d",
			local, local, rankGPUs, gpusPerNode, max(1, gpusPerNode/rankGPUs), max(1, gpusPerNode/rankGPUs))
	}
	if rankGPUs > gpusPerNode {
		if local != 1 || rankGPUs%gpusPerNode != 0 {
			return refuse()
		}
		return nil
	}
	for i := 0; i < max(1, pl.DP); i++ {
		node := i / local
		first, last := i*rankGPUs/gpusPerNode, ((i+1)*rankGPUs-1)/gpusPerNode
		if first != node || last != node {
			return refuse()
		}
	}
	return nil
}

// allLatent reports whether the model's attention layers all store a latent KV (MLA and its
// sparse form), and it has at least one.
func allLatent(g *model.Graph) bool {
	n := 0
	for _, k := range g.LayerKinds {
		for _, nd := range k.Nodes {
			// The DSA indexer's keys (block_index_scores) live in the MLA group and are one head
			// that every TP rank holds alike, so they keep the layout replicated.
			if nd.Op != model.OpAttention || nd.Role == "block_index_scores" {
				continue
			}
			if !nd.AttentionKind.LatentKV() {
				return false
			}
			n++
		}
	}
	return n > 0
}

// envMNNVL is the UCX variable that lets NIXL's cuda_ipc transport cross nodes over multi-node NVLink.
const envMNNVL = "UCX_CUDA_IPC_ENABLE_MNNVL"

// rackHandoffAssumptions discloses how a handoff between two nodes of one NVLink rack is priced.
// It speaks only for a part whose rack is one NVLink domain (gpus_per_rack above one node).
func rackHandoffAssumptions(id identity) []string {
	if id.gpusPerRack <= 0 || id.gpusPerNode <= 0 || id.gpusPerRack <= id.gpusPerNode {
		return nil
	}
	if id.rackHandoff {
		return []string{"kv_handoff_path: " + envMNNVL + "=y is stated, so a handoff between nodes of one rack is " +
			"priced over NVLink; that KV is registered as VMM, which NIXL needs for it " +
			"(docs/features/nixl_connector_usage.md:466@3b3ffc97), is not checked"}
	}
	return []string{"kv_handoff_path: " + envMNNVL + "=y is not stated, so a handoff between nodes is priced over " +
		"the NIC at the cluster fabric's rate even inside one NVLink rack; NIXL uses multi-node NVLink only with " +
		"that flag and VMM-registered KV (docs/features/nixl_connector_usage.md:466@3b3ffc97)"}
}

// defaultWindowOf is the window an unstated max_model_len takes, by vLLM's rule over the graph's
// position facts (engineconfig.MaxModelLenWindow); zero when the graph states none.
func defaultWindowOf(g *model.Graph) int {
	_, def, _ := engineconfig.MaxModelLenWindow(g)
	return def
}
