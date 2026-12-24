// Original to blis-sglang.

package sglangengine

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/contracts/units"

	blissglang "github.com/inference-sim/inference-sim/engines/sglang"
	"github.com/inference-sim/inference-sim/engines/sglang/config"
	"github.com/inference-sim/inference-sim/engines/sglang/core/cache"
	"github.com/inference-sim/inference-sim/engines/sglang/core/sched"
	"github.com/inference-sim/inference-sim/engines/sglang/core/sglang"
	"github.com/inference-sim/inference-sim/engines/sglang/lower"
)

// Pool is what a host holds for the pool a spec selects and an engine cannot read through the
// contracts: the pool's cost model, the device and the model it runs, as SGLang's resolution
// reads them. The host opens its catalog and registry; the engine imports neither (X7).
type Pool struct {
	Kernel kernel.Kernel
	Chip   config.Chip
	Model  config.ModelFacts
	// PreModelLoadGiB is the device's free memory before the weights load.
	PreModelLoadGiB float64
	ContextLen      int
	// Graph is the graph the kernel priced, including any separate draft checkpoint.
	Graph *model.Graph
	// HostKVTier is a host KV tier (offload tiers) in the pool's deployment: HiCache's host tier.
	HostKVTier bool
	// Nodes is the nodes of the pool the engine's instance belongs to and Fabric the network between them
	// (a pool of several nodes names it): the plan of a P/D node's transfers states them.
	Nodes       int
	Fabric      string
	EOSTokenIDs []int64
	VocabSize   int
	// Args are the pool's ServerArgs fields by SGLang's names, as the host lowered the pool with
	// them (the engine block with the pool's tensor- and data-parallel widths: lower.Args). Nil
	// reads the spec's engine block alone.
	Args map[string]any
	// Env is the process environment the settings read; the zero value is the defaults.
	Env *sglang.Env
}

// RootScenario is the key of engine.Spec.Roots that names the scenario file a host opens the
// pool from.
const RootScenario = "scenario"

// Host opens the pool a spec selects.
type Host interface {
	Open(s engine.Spec) (Pool, error)
}

// RegisterWith makes the factory available under its kind, building each engine from the pool the
// host opens for its spec.
func RegisterWith(h Host) { engine.Register(FactoryFor(h)) }

// FactoryFor builds engines of kind "sglang" from a deployment document's engine block.
func FactoryFor(h Host) engine.Factory { return factory{host: h} }

// resolution is a pool's configuration as SGLang resolves it: the ServerArgs, the process
// environment its settings read, the scheduler's arguments and the pool sizes they produce. The
// engine and the memory report are both built from it, so neither describes a pool the other did
// not size.
type resolution struct {
	pool Pool
	args config.ServerArgs
	env  sglang.Env
	sa   sglang.SchedArgs
	rt   sglang.Runtime
}

// resolvePool opens the pool s selects and resolves it (resolveFromPool).
func resolvePool(h Host, s engine.Spec) (resolution, error) {
	// The release check runs before anything is opened: a spec naming a release this build does
	// not model is refused without sizing (and recording) a pool the run can never use.
	if err := checkUpstreamVersion(s); err != nil {
		return resolution{}, err
	}
	pool, err := h.Open(s)
	if err != nil {
		return resolution{}, err
	}
	return resolveFromPool(pool, s)
}

// checkUpstreamVersion refuses a spec that names a release this build does not model. It is
// called before a pool is opened and again where an already-opened pool is resolved, so both
// paths refuse by name.
func checkUpstreamVersion(s engine.Spec) error {
	if s.UpstreamVersion != "" && s.UpstreamVersion != blissglang.Upstream.Version {
		return fmt.Errorf("sglangengine: this build models SGLang %s, not %s", blissglang.Upstream.Version, s.UpstreamVersion)
	}
	return nil
}

// resolveFromPool resolves an opened pool's ServerArgs as SGLang resolves them, and sizes the
// pools. Anything the engine does not model is refused by name.
func resolveFromPool(pool Pool, s engine.Spec) (resolution, error) {
	if err := checkUpstreamVersion(s); err != nil {
		return resolution{}, err
	}
	args := pool.Args
	var err error
	if args == nil {
		if err := s.Config.Decode(&args); err != nil {
			return resolution{}, fmt.Errorf("sglangengine: the engine block: %w", err)
		}
	}
	// The engine block's env map is the process environment the scheduler's settings read: it is
	// not a ServerArgs field, so it comes out of the arguments before they are resolved.
	env := sglang.DefaultEnv()
	if pool.Env != nil {
		env = *pool.Env
	}
	if raw, ok := args["env"]; ok {
		m, isMap := raw.(map[string]any)
		if !isMap {
			return resolution{}, fmt.Errorf("sglangengine: the engine block's env must be a map of variable names to values, got %T", raw)
		}
		if env, err = sglang.EnvFrom(env, m); err != nil {
			return resolution{}, fmt.Errorf("sglangengine: %w", err)
		}
		rest := make(map[string]any, len(args))
		for k, v := range args {
			if k != "env" {
				rest[k] = v
			}
		}
		args = rest
	}
	res, err := config.Resolve(config.Input{Args: args, Chip: pool.Chip, Model: pool.Model})
	if err != nil {
		return resolution{}, err
	}
	a := res.Args
	if err := config.CheckServerArgs(&a); err != nil {
		return resolution{}, err
	}
	if err := lower.CheckAttentionBackends(&a, pool.Model.AttentionArch, pool.Chip.Capability[0]); err != nil {
		return resolution{}, err
	}
	if err := refuseUnmodelled(&a); err != nil {
		return resolution{}, err
	}
	sa, err := schedArgs(&a, s.Seed)
	if err != nil {
		return resolution{}, err
	}
	if pool.HostKVTier {
		return resolution{}, fmt.Errorf("sglangengine: a host KV tier (the deployment's offload tiers) is HiCache's host tier, which is not modelled at this release; refused until it is ported (%s)", sched.HiCacheRefusal)
	}
	in := sglang.PoolInput{PreModelLoadGiB: pool.PreModelLoadGiB, MemFractionStatic: *a.MemFractionStatic,
		PageSize: sa.PageSize, MaxTotalTokens: a.MaxTotalTokens, MaxRunningRequests: a.MaxRunningRequests,
		ContextLen: pool.ContextLen, AttnDPSize: max(a.AttnDpSize, 1)}
	// A hybrid model holds a state slot per running request whether or not its radix cache keeps the
	// states of cached prefixes: with the radix cache disabled the pool is still allocated, one slot per
	// running request (MambaRatio is 1; kv_cache_configurator.py:3119-3229@297e54fd). The pool is
	// planned from the state a request holds, which the graph states when there is one and the cost
	// model's per-sequence bytes otherwise.
	var perReq int64
	if pool.Graph != nil {
		if perReq, err = lower.StatePerRequestBytes(pool.Graph, max(a.TpSize, 1), a.MambaSsmDtype); err != nil {
			return resolution{}, err
		}
	}
	if a.UsesMambaRadixCache || (a.DisableRadixCache && config.HoldsMambaStates(pool.Model.Architecture)) {
		// Its state pool shares the cache budget (mamba_full_memory_ratio, 0.9 unset:
		// arg_groups/fields/schedule.py:261-268).
		ratio := 0.9
		if a.MambaFullMemoryRatio != nil {
			ratio = *a.MambaFullMemoryRatio
		}
		in.Mamba = &sglang.MambaPoolInput{StatePerReqBytes: perReq, Strategy: cache.MambaStrategy(a.MambaRadixCacheStrategy),
			DisableOverlap: a.DisableOverlapSchedule, MaxMambaCacheSize: a.MaxMambaCacheSize, FullMemoryRatio: ratio,
			SpecDraftTokens: sa.SpeculativeNumDraftTokens, DisableRadixCache: a.DisableRadixCache}
		if a.UsesMambaRadixCache {
			sa.MambaStrategy = a.MambaRadixCacheStrategy
		}
	}
	if pool.Graph != nil && sa.SpeculativeNumDraftTokens > 0 {
		in.EagleFullCellBytes, err = lower.EagleFullCellBytes(pool.Graph, lower.ParallelOf(&a).AttnTPSize, a.KvCacheDtype)
		if err != nil {
			return resolution{}, err
		}
	}
	if pool.Graph != nil && !a.DisableHybridSwaMemory {
		if in.SWA, err = hybridSWA(&a, sa, pool.Graph); err != nil {
			return resolution{}, err
		}
	}
	rt, err := sglang.PoolPlan(pool.Kernel, in)
	if err != nil {
		return resolution{}, err
	}
	rt.EOSTokenIDs, rt.VocabSize = pool.EOSTokenIDs, pool.VocabSize
	return resolution{pool: pool, args: a, env: env, sa: sa, rt: rt}, nil
}

// hybridSWA is how SGLang splits a hybrid sliding-window model's KV budget between its full and its SWA
// pools: by swa_full_tokens_ratio (HybridSWAPoolConfigurator), or from the request cap when
// SWARequestCapPoolConfigurator applies, which create_memory_pool_configurator tries first
// (model_executor/pool_configurator.py:1124-1138, 1893-1905@c4af57ff). Nil is a model SGLang sizes otherwise.
func hybridSWA(a *config.ServerArgs, sa sglang.SchedArgs, g *model.Graph) (*cache.HybridSWA, error) {
	cell, err := lower.SWACellBytes(g, lower.ParallelOf(a).AttnTPSize, a.KvCacheDtype)
	if err != nil || cell == 0 {
		return nil, err
	}
	// swa_full_tokens_ratio falls back to 0.8 when unset (arg_groups/fields/schedule.py:186-197@c4af57ff).
	ratio := 0.8
	if a.SwaFullTokensRatio != nil {
		ratio = *a.SwaFullTokensRatio
	}
	s := &cache.HybridSWA{SWACellBytes: cell, Ratio: ratio, Window: lower.SlidingWindowSize(g)}
	chunk, extra := 0, 0
	if a.ChunkedPrefillSize != nil {
		chunk = *a.ChunkedPrefillSize
	}
	if a.DisaggregationDecodeExtraSlots != nil {
		extra = *a.DisaggregationDecodeExtraSlots
	}
	// get_decode_reserve at top-k 1 (mem_cache/allocation_sizing.py:39-73@c4af57ff): twice the larger of
	// the steps and the draft tokens.
	s.RequestCap = cache.SWARequestCapOf(a.MaxRunningRequests, a.DisableRadixCache, cache.SWARequestCapInput{
		PageSize: sa.PageSize, Window: s.Window, AttnDPSize: max(a.AttnDpSize, 1),
		EvictionInterval: blissglang.SWAEvictionInterval,
		DraftTokens:      sa.SpeculativeNumDraftTokens, DecodeReserve: 2 * max(sa.SpeculativeNumSteps, sa.SpeculativeNumDraftTokens),
		Decode: a.DisaggregationMode == "decode", DecodeExtraSlots: extra, DisableOverlap: a.DisableOverlapSchedule, ChunkedPrefill: chunk,
	})
	return s, nil
}

// newFromDocument resolves the document's ServerArgs as SGLang resolves them, sizes the pools,
// and builds the engine (resolvePool), then derives the scheduler's settings and capture buckets
// from that one resolution.
func newFromDocument(h Host, s engine.Spec) (engine.Engine, error) {
	r, err := resolvePool(h, s)
	if err != nil {
		return nil, err
	}
	a, rt := r.args, r.rt
	cfg, err := sglang.SchedConfig(r.sa, rt, r.env)
	if err != nil {
		return nil, err
	}
	var buckets []int
	// A verify pass carries the target's whole draft width per request (num_draft_tokens), and the
	// decode runner captures its batch sizes at that width (base_cuda_graph_runner.py:65-110).
	width := max(r.sa.SpeculativeNumDraftTokens, 1)
	if !a.DisableCudaGraph {
		if buckets, err = lower.CaptureBatchSizes(&a, rt.ReqPoolSize, width); err != nil {
			return nil, err
		}
	}
	list, err := blissglang.Fields()
	if err != nil {
		return nil, err
	}
	pr := &pricer{k: r.pool.Kernel, buckets: buckets, width: width}
	var eng pdNode
	if a.AttnDpSize > 1 {
		g, err := newDPGroup(r, cfg, pr, list)
		if err != nil {
			return nil, err
		}
		eng = g
	} else {
		e, err := sglang.New(cfg, pr, list)
		if err != nil {
			return nil, err
		}
		e.SetHost(lower.HostPlan(&a))
		e.SetHostFacts(hostFactsOf(&a, cfg))
		if r.sa.SpeculativeNumDraftTokens > 0 {
			e.SetDrafting(draftingOf(&a, r.pool.Graph))
		}
		eng = e
	}
	if a.DisaggregationMode == "prefill" || a.DisaggregationMode == "decode" {
		// The address the peer reaches the node at: SGLang's bootstrap server of a prefill node
		// (host and disaggregation_bootstrap_port), the server of a decode node (host and port). Every
		// instance of a pool is built from one engine block, so a host that runs several assigns each
		// its own (Engine.SetPeerAddr).
		port := a.Port
		if a.DisaggregationMode == "prefill" {
			port = a.DisaggregationBootstrapPort
		}
		if err := eng.SetPeerAddr(fmt.Sprintf("%s:%d", a.Host, port)); err != nil {
			return nil, err
		}
		eng.SetKVBytesPerToken(sglang.KVCellBytes(r.pool.Kernel))
		// The pool's nodes and the network between them, which its transfers' plan names.
		if err := eng.SetPoolPlacement(r.pool.Nodes, r.pool.Fabric); err != nil {
			return nil, err
		}
	}
	if cfg.PPSize > 1 {
		if err := ppAwaitsOracle(cfg.PPSize); err != nil {
			return nil, err
		}
		colocated, ok := eng.(*sglang.Engine)
		if !ok {
			return nil, fmt.Errorf("sglangengine: pipeline parallelism runs on a colocated pool only (event_loop_pp); a disaggregated node runs event_loop_pp_disagg_*, which the port does not run")
		}
		return ppEngine{colocated, pr}, nil
	}
	return eng, nil
}

// ppAwaitsOracle is the one refusal left of pipeline parallelism: the pool resolves, lowers and sizes
// as SGLang's does (pp_size, its stages and the event_loop_pp scheduler, core/sched pp.go), and is
// refused after every other check until the scheduler oracle records event_loop_pp traces for the
// port to be compared with (X9: a loop runs once it is modelled with oracle evidence). A test that
// drives the ported loop replaces it.
var ppAwaitsOracle = func(pp int) error {
	return fmt.Errorf("sglangengine: pipeline parallelism (pp_size %d, event_loop_pp) runs once the scheduler oracle records its traces (%s)", pp, sched.PPRefusal)
}

// ppEngine is a pipeline-parallel engine: its passes run through pp_size stages, each priced over its
// own layers (Plan.Stages), so a simulator overlaps the stages of successive batches (engine.Pipelined).
// An engine at pp_size 1 is not wrapped and prices each pass once.
type ppEngine struct {
	*sglang.Engine
	pr *pricer
}

// StageTimes implements engine.Pipelined.
func (e ppEngine) StageTimes(b engine.Batch) []engine.Duration { return e.pr.StageTimes(b) }

// hostFactsOf states what the host adopts of the pool beside its plan, from the settings SGLang
// resolved: the request bound and where it is enforced (validate_input_length runs in the
// tokenizer manager and again in the scheduler), the stream interval (SGLang has no per-request
// value), the series the pool publishes, the roles, and the values recorded and not interpreted.
func hostFactsOf(a *config.ServerArgs, cfg sched.Config) engine.HostFacts {
	over := engine.OverBoundRefuse
	if cfg.AllowAutoTruncate {
		over = engine.OverBoundTruncate
	}
	// With priority scheduling every series carries the priority label, "" for the total.
	var labels []engine.Label
	if cfg.EnablePriorityScheduling {
		labels = []engine.Label{{Name: "priority", Value: ""}}
	}
	sel := func(name string) engine.Selector { return engine.Selector{Series: name, Labels: labels} }
	kvEvents := engine.None[engine.SeriesFormat]()
	if cfg.EnableKVEvents {
		kvEvents = engine.Some(engine.SeriesFormat("sglang"))
		if cfg.KVEventsDynamo {
			kvEvents = engine.Some(engine.SeriesFormat("dynamo"))
		}
	}
	spec := "none"
	if a.SpeculativeAlgorithm != nil && *a.SpeculativeAlgorithm != "" {
		spec = *a.SpeculativeAlgorithm
	}
	chunk := "off"
	if cfg.ChunkedPrefillSize != nil {
		chunk = strconv.Itoa(*cfg.ChunkedPrefillSize)
	}
	st := engine.Some(engine.Stated{})
	return engine.HostFacts{
		Plan: engine.PlanStatement{Page: st, Batch: st, Context: st},
		Admission: engine.Admission{
			MaxInput:           engine.Some(units.Tokens(cfg.MaxReqInputLen - 1)),
			MaxTotal:           engine.Some(units.Tokens(cfg.MaxReqLen)),
			SpeculationReserve: engine.None[units.Tokens](),
			OverBound:          over,
			Layers:             []engine.Layer{engine.LayerTokenizerManager, engine.LayerScheduler},
		},
		Stream: engine.Some(engine.Stream{Interval: max(a.StreamInterval, 1), Layer: engine.LayerScheduler, PerRequest: engine.PerRequestIgnore}),
		Series: engine.SeriesSet{
			Queued: sel("sglang:num_queue_reqs"), Running: sel("sglang:num_running_reqs"), KVUsage: sel("sglang:token_usage"),
			PageSize: engine.Some(sel("sglang:page_size")), BlockCount: engine.Some(sel("sglang:num_pages")),
			KVEvents: kvEvents,
		},
		Roles: engineRoles(),
		Recorded: []engine.Labelled{
			{Name: "draft_method", Value: spec},
			{Name: "long_prefill_chunk", Value: chunk},
			{Name: "preemption", Value: "retract"},
			{Name: "prefix_cache", Value: strconv.FormatBool(!cfg.Disable)},
			{Name: "queue_order", Value: cfg.Policy},
		},
	}
}

// draftingOf states how a speculating pool drafts, in the acceptance registry's words. EAGLE and
// the other algorithms the model's own speculator serves take the method its graph states for it
// ("mtp" when it states none); DSPARK and DFLASH name a separate drafter checkpoint, the catalog
// drafter named for the repository its speculative_draft_model_path ends in. SGLang's EAGLE chain
// drafts greedily (top-k 1) and verifies token by token, which is also what it does unstated.
func draftingOf(a *config.ServerArgs, g *model.Graph) engine.DraftSpec {
	d := engine.DraftSpec{Engine: Kind, Method: "mtp",
		DraftSampler: "greedy", DefaultDraftSampler: "greedy", Verifier: "standard", DefaultVerifier: "standard"}
	alg := ""
	if a.SpeculativeAlgorithm != nil {
		alg = strings.ToUpper(*a.SpeculativeAlgorithm)
	}
	switch alg {
	case "DSPARK":
		d.Method = "dspark"
	case "DFLASH", "DFLASH2":
		d.Method = "dflash"
	case "EAGLE3":
		// The head's vocabulary may be reduced: its lm_head spans draft_vocab_size (ParallelLMHead,
		// srt/models/llama_eagle3.py:309-314@c4af57ff) and d2t maps drafted ids to the target's (:350-353).
		// EAGLE3 drafts with a separate head checkpoint (the catalog drafter named for the repository its
		// speculative_draft_model_path ends in); without a path it reads the target's own speculator.
		if a.SpeculativeDraftModelPath == nil || *a.SpeculativeDraftModelPath == "" {
			return d
		}
		d.Method = "eagle3"
	default:
		if g != nil && g.Speculator != nil && g.Speculator.Method != "" {
			d.Method = g.Speculator.Method
		}
		return d
	}
	if a.SpeculativeDraftModelPath != nil && *a.SpeculativeDraftModelPath != "" {
		d.Drafter = lower.DrafterName(*a.SpeculativeDraftModelPath)
	}
	return d
}

// pdNode is what the engine builds for a pool: one scheduler or an attention-DP group, either of which
// can be a node of a P/D pair.
type pdNode interface {
	engine.Engine
	SetPeerAddr(addr string) error
	SetKVBytesPerToken(n int64)
	SetPoolPlacement(nodes int, fabric string) error
}

type factory struct{ host Host }

func (factory) Kind() string { return Kind }

func (f factory) New(s engine.Spec) (engine.Engine, error) { return newFromDocument(f.host, s) }

// refuseUnmodelled names what a resolved configuration asks for that the engine does not run.
func refuseUnmodelled(a *config.ServerArgs) error {
	switch {
	case a.SpeculativeEagleTopk != nil && *a.SpeculativeEagleTopk > 1:
		return fmt.Errorf("sglangengine: tree drafting and tree verification (speculative_eagle_topk %d) are not modelled by the engine (inference-sim/inference-sim#2355)", *a.SpeculativeEagleTopk)
	case a.DpSize > 1:
		return fmt.Errorf("sglangengine: data-parallel replicas behind the DP controller (dp_size %d) are not modelled by the engine: state the pool's data parallelism as its attention groups", a.DpSize)
	case a.UsesMambaRadixCache && (a.EnableLinearReplayssm || a.EnableLinearReplayssmSpec):
		return fmt.Errorf("sglangengine: the replay-SSM state ring (enable_linear_replayssm, enable_linear_replayssm_spec) is not modelled by the engine (inference-sim/inference-sim#2355)")
	case a.UsesMambaRadixCache && a.EnableInt8MambaCheckpoint:
		return fmt.Errorf("sglangengine: int8 mamba checkpoints are not modelled by the engine (inference-sim/inference-sim#2460)")
	case a.EnableHierarchicalCache:
		return fmt.Errorf("sglangengine: HiCache (enable_hierarchical_cache) is not modelled at this release; refused until it is ported (%s)", sched.HiCacheRefusal)
	}
	return nil
}

func schedArgs(a *config.ServerArgs, seed int64) (sglang.SchedArgs, error) {
	if a.PageSize == nil || a.MemFractionStatic == nil {
		return sglang.SchedArgs{}, fmt.Errorf("sglangengine: page_size and mem_fraction_static must resolve")
	}
	rs := int(seed)
	if a.RandomSeed != nil {
		rs = *a.RandomSeed
	}
	return sglang.SchedArgs{
		PageSize: *a.PageSize, SchedulePolicy: a.SchedulePolicy, MaxPrefillTokens: a.MaxPrefillTokens,
		ChunkedPrefillSize: a.ChunkedPrefillSize, EnableMixedChunk: a.EnableMixedChunk,
		DisableRadixCache: a.DisableRadixCache, DisableOverlapSchedule: a.DisableOverlapSchedule,
		ScheduleConservativeness: a.ScheduleConservativeness, PrefillDecodeInterval: a.PrefillDecodeInterval,
		PrefillDecodeIntervalMinBs: a.PrefillDecodeIntervalMinBs,
		EnablePriorityScheduling:   a.EnablePriorityScheduling, DisablePriorityPreemption: a.DisablePriorityPreemption,
		PriorityPreemptionThreshold: a.PrioritySchedulingPreemptionThreshold, ScheduleLowPriorityValuesFirst: a.ScheduleLowPriorityValuesFirst,
		AbortOnPriorityWhenDisabled: a.AbortOnPriorityWhenDisabled, MaxQueuedRequests: a.MaxQueuedRequests,
		HiCache:            a.EnableHierarchicalCache,
		PrefillMaxRequests: a.PrefillMaxRequests, RetractionPolicy: a.RetractionPolicy, AllowAutoTruncate: a.AllowAutoTruncate,
		PD:         pdArgs(a),
		RandomSeed: rs, DisaggregationMode: a.DisaggregationMode, PPSize: a.PpSize, PPMaxMicroBatchSize: a.PpMaxMicroBatchSize,
		RadixEvictionPolicy: a.RadixEvictionPolicy, EnableMetrics: a.EnableMetrics, DecodeLogInterval: a.DecodeLogInterval,
		HybridCacheCheckpointsLevel: a.HybridCacheCheckpointsLevel, MambaTrackInterval: a.MambaTrackInterval,
		MambaMaxStatesPerPath:     a.MambaMaxStatesPerPath,
		SpeculativeNumSteps:       specValue(a.SpeculativeAlgorithm, a.SpeculativeNumSteps),
		SpeculativeNumDraftTokens: specValue(a.SpeculativeAlgorithm, a.SpeculativeNumDraftTokens),
		SchedulerRecvInterval:     a.SchedulerRecvInterval,
	}, nil
}

// specValue is a speculative setting when an algorithm is on, and zero otherwise.
func specValue(algorithm *string, v *int) int {
	if algorithm == nil || v == nil {
		return 0
	}
	return *v
}

// pricer prices a pass with the host's cost model. A decode-only pass is padded to the CUDA graph
// bucket that holds it (decode_cuda_graph_runner.py, base_cuda_graph_runner.py:166-180).
type pricer struct {
	k       kernel.Kernel
	buckets []int
	// width is the tokens a decode request carries in a pass: 1, or num_draft_tokens under
	// speculation (the verify pass feeds the pending token and the drafts after it).
	width int
	// gather is whether the MoE input is gathered across attention-DP groups (require_mlp_tp_gather),
	// so each group's batch states the tokens of the whole group.
	gather bool
}

func (p *pricer) StepTime(b engine.Batch) engine.Duration {
	// NoOverlap is the edge the vLLM engine measured nearly unbiased (engines/vllm/core/kernelmodel); microseconds,
	// at least one so a pass always takes time.
	return max(engine.Duration(p.k.StepTime(p.shape(b)).NoOverlap.Microseconds()), 1)
}

// StageTimes is the pass split by pipeline stage, in stage order (the kernel's StepEstimate.Stages):
// each stage's NoOverlap in microseconds, at least one, the last absorbing the rounding so they sum to
// StepTime. A kernel that states no stages gives the one StepTime.
func (p *pricer) StageTimes(b engine.Batch) []engine.Duration {
	e := p.k.StepTime(p.shape(b))
	total := max(engine.Duration(e.NoOverlap.Microseconds()), 1)
	if len(e.Stages) == 0 {
		return []engine.Duration{total}
	}
	out := make([]engine.Duration, len(e.Stages))
	var sum engine.Duration
	for i, st := range e.Stages {
		out[i] = max(engine.Duration(st.NoOverlap.Microseconds()), 1)
		sum += out[i]
	}
	if d := total - sum; d != 0 {
		out[len(out)-1] = max(out[len(out)-1]+d, 1)
	}
	return out
}

// StepClassNanos is where the pass's time goes by kernel class (core/sglang.ClassPricer), from the same shape StepTime priced.
func (p *pricer) StepClassNanos(b engine.Batch) map[string]int64 {
	return classNanos(p.k.StepTime(p.shape(b)))
}

// StepTimeClasses is StepTime and StepClassNanos from one estimate (core/sglang.ClassStepPricer).
func (p *pricer) StepTimeClasses(b engine.Batch) (engine.Duration, map[string]int64) {
	e := p.k.StepTime(p.shape(b))
	return max(engine.Duration(e.NoOverlap.Microseconds()), 1), classNanos(e)
}

// classNanos is an estimate's time by kernel class, in nanoseconds; nil when it states none.
func classNanos(e kernel.StepEstimate) map[string]int64 {
	if len(e.PerClass) == 0 {
		return nil
	}
	out := make(map[string]int64, len(e.PerClass))
	for c, d := range e.PerClass {
		out[string(c)] = d.Nanoseconds()
	}
	return out
}

// shape is the batch the cost model prices for a pass.
func (p *pricer) shape(b engine.Batch) kernel.Batch {
	kb := p.shapeOf(b)
	decode := len(b.Reqs) > 0
	width := max(p.width, 1)
	for _, r := range b.Reqs {
		decode = decode && r.Tokens == width && r.Drafts == width-1
	}
	if decode && len(p.buckets) > 0 {
		if padded, ok := lower.PadToBucket(len(b.Reqs), p.buckets); ok {
			kb.PadTokens = (padded - len(b.Reqs)) * width
		}
	}
	return kb
}

// kernelBatch is a rank's batch in a lock-step step and whether the rank ran requests.
type kernelBatch struct {
	b   kernel.Batch
	run bool
}

// shapeOf is the batch's requests as the cost model states them, without padding.
func (p *pricer) shapeOf(b engine.Batch) kernel.Batch {
	// A request that schedules its decode width is a decode: SGLang's decode pass runs one token per
	// request, a verify pass num_draft_tokens, so the kernel counts a request as a prefill only above it.
	// With the threshold left at zero the kernel prices every decode request through the prefill
	// attention path (kernel/step.go: `Scheduled > DecodeThreshold`). the vLLM engine sets 8 for its own
	// classifier (engines/vllm/core/kernelmodel DecodeThreshold); SGLang has no such short-chunk class.
	width := max(p.width, 1)
	kb := kernel.Batch{Reqs: make([]kernel.ReqShape, len(b.Reqs)), DecodeThreshold: width}
	for i, r := range b.Reqs {
		kb.Reqs[i] = kernel.ReqShape{Scheduled: r.Tokens, Computed: r.Computed, PromptLen: r.PromptLen, CachedTokens: r.CachedTokens}
	}
	return kb
}

// engineRoles are the roles the engine serves, in the engine contract's words.
func engineRoles() []engine.Role {
	out := make([]engine.Role, 0, 1)
	for _, r := range Roles() {
		out = append(out, engine.Role(r))
	}
	return out
}

// pdArgs is the disaggregation settings of a prefill or decode node, as Resolve left them; nil for a
// colocated engine. The settings Resolve refuses (a decode radix cache, KV offload, an allocation policy
// other than early, optimistic prefill) never reach here set; they are carried so the scheduler states
// its own refusal if one does.
func pdArgs(a *config.ServerArgs) *sglang.PDArgs {
	if a.DisaggregationMode != "prefill" && a.DisaggregationMode != "decode" {
		return nil
	}
	extra := 0
	if a.DisaggregationDecodeExtraSlots != nil {
		extra = *a.DisaggregationDecodeExtraSlots
	}
	return &sglang.PDArgs{NumReservedDecodeTokens: a.NumReservedDecodeTokens, DecodePollingInterval: a.DisaggregationDecodePollingInterval,
		DecodeExtraSlots: extra, TransferBackend: a.DisaggregationTransferBackend, AllocationPolicy: a.DisaggregationDecodeAllocationPolicy,
		OptimisticPrefillAttempts: a.OptimisticPrefillAttempts, KVChecksum: a.DisaggregationEnableKvChecksum,
		DecodeRadixCache: a.DisaggregationDecodeEnableRadixCache, DecodeOffload: a.DisaggregationDecodeEnableOffloadKvcache}
}
