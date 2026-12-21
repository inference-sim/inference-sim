// Original to blis-vllm.
// The engine-settings resolution the cost model ran until engine lowering took it over, moved
// unchanged from blis-substrate's kernel/new.go, its async-scheduling file, draft.go and internal/resolve at
// 00817b10798cbc00f560e51921c30c7084fa5e0c (inference-sim/inference-sim#2479).

// Package lowering resolves a vLLM pool's settings into the neutral settings of the pool's plan
// that the cost model prices (plan.Lowered): every default, backend choice, graph mode and
// capture size, in the plan's words, with the record of how each was resolved (SUB-6, design
// §6.1). The cost model applies no default to the plan and reads no vLLM setting.
//
// The resolution encodes the engine behaviour of the release blisvllm.BehaviourVersion names,
// whatever release a scenario declares, and says so in its notes where the two differ.
package lowering

import (
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strconv"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/scenario"
	"github.com/inference-sim/inference-sim/substrate/contracts/units"

	blisvllm "github.com/inference-sim/inference-sim/engines/vllm"
	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/quantization"
	"github.com/inference-sim/inference-sim/engines/vllm/core/rulepack/pack"
	"github.com/inference-sim/inference-sim/engines/vllm/core/rulepack/v0_35"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
)

// Input is what the lowering of one pool reads: the documents the cost model is built from, the
// release's rules, and the pool's settings as blis-vllm decoded and pre-resolved them.
type Input struct {
	Scenario   *scenario.Scenario
	Deployment *deployment.Deployment
	PoolIndex  int
	// Model is the target's graph as the catalog states it, and Draft the graph of the drafter
	// the pool names as a checkpoint of its own (speculative.draft_model), nil for none.
	Model *model.Graph
	Draft *model.Graph
	Chip  *hardware.Chip
	Rules enginefacts.EngineRules
	// Settings are the pool's settings.
	Settings vllmsettings.Settings
}

// lowerContext is what the resolution reads beside the settings: the pool, the chip and its
// generation, the layout, and the drafter's layer kinds.
type lowerContext struct {
	pool            deployment.Pool
	chip            hardware.Chip
	family          int
	lay             layout
	rackIsOneDomain bool
	// grafted are the layer kinds of the target with its drafter: the target's, less those only a
	// replaced speculator of its own ran, and the drafter's.
	grafted []model.LayerKind
	// speculatorKinds are the layer kinds the running speculator's stacks name.
	speculatorKinds []model.LayerKind
	// shard answers the engine's sharding rules for the target graph, and draftShard for the graph
	// the speculator belongs to: the drafter checkpoint's where one is grafted on, else the target's.
	shard, draftShard sharding
}

// hopper reports whether the chip is the SM90 family: the stated compute capability, or for a
// chip that states none, no native NVFP4.
func (c *lowerContext) hopper() bool {
	if c.chip.EffectivePlatform() == "xpu" {
		return false
	}
	if c.family > 0 {
		return c.family == 9
	}
	return c.chip.NVFP4Peak <= 0
}

// preHopper reports whether the chip's compute capability is below 9.0, which no sparse-MLA
// backend runs on; a chip that states none is refused.
func (c *lowerContext) preHopper() (bool, error) {
	if c.family <= 0 {
		return false, fmt.Errorf("chip %q states no usable ComputeCapability (%q), which the "+
			"DSA sparse-MLA backend choice needs to place the part below or at SM90",
			c.chip.Name, c.chip.ComputeCapability)
	}
	return c.family < 9, nil
}

// Lower resolves one pool's settings into the plan's resolved settings.
//
// The rules are the caller's code, so a rules value that cannot answer, or a rules method that
// panics while the pool is lowered, is a refusal naming the rules, not a panic out of Lower: a
// configuration search gets an error it can report and move past.
func Lower(in Input) (low *plan.Lowered, err error) {
	if in.Scenario == nil || in.Deployment == nil || in.Model == nil || in.Chip == nil {
		return nil, fmt.Errorf("lowering a pool needs its scenario, deployment, model graph and chip")
	}
	if in.PoolIndex < 0 || in.PoolIndex >= len(in.Deployment.Pools) {
		return nil, fmt.Errorf("pool index %d is outside the deployment's %d pool(s)",
			in.PoolIndex, len(in.Deployment.Pools))
	}
	if in.Chip.EffectivePlatform() == "xpu" {
		pool := in.Deployment.Pools[in.PoolIndex]
		if pool.Role != deployment.RoleColocated || in.Deployment.StatesPDTransfer() {
			return nil, fmt.Errorf("B60 XPU supports only aggregated deployments; P/D disaggregation is not supported")
		}
		if pool.Parallel.EnableExpertParallel {
			return nil, fmt.Errorf("B60 XPU does not support expert parallelism")
		}
		if (in.Settings.AttentionBackend != "" && !strings.EqualFold(in.Settings.AttentionBackend, "auto")) ||
			(in.Settings.AttentionConfigBackend != "" && !strings.EqualFold(in.Settings.AttentionConfigBackend, "auto")) {
			return nil, fmt.Errorf("B60 XPU requires automatic attention backend selection")
		}
		e, err := engineconfig.Decode(pool.Engine)
		if err != nil {
			return nil, fmt.Errorf("decoding B60 XPU engine settings: %w", err)
		}
		if e.KVCacheMemoryBytes == nil || *e.KVCacheMemoryBytes <= 0 {
			return nil, fmt.Errorf("B60 XPU requires a positive kv_cache_memory_bytes; XPU runtime residency is not modeled")
		}
	}
	if isNil(in.Rules) {
		return nil, fmt.Errorf("lowering a pool needs engine rules for version %q",
			in.Scenario.EngineRelease())
	}
	if err := rulesAnswer(in.Rules); err != nil {
		return nil, fmt.Errorf("the engine rules for version %q cannot answer: %w",
			in.Scenario.EngineRelease(), err)
	}
	defer func() {
		if p := recover(); p != nil {
			rp, ok := p.(rulesPanic)
			if !ok {
				panic(p)
			}
			low, err = nil, fmt.Errorf("the engine rules for version %q cannot answer: %v",
				in.Scenario.EngineRelease(), rp.v)
		}
	}()
	in.Rules = panicTagged{in.Rules}
	c := lowerContext{pool: in.Deployment.Pools[in.PoolIndex], chip: *in.Chip}
	c.family, _ = in.Chip.CapabilityMajor()
	g, err := in.Model.ForCapability(c.family)
	if err != nil {
		return nil, fmt.Errorf("resolving the model graph for %s: %w", in.Chip.Name, err)
	}
	sp := g.Speculator
	var draftGraph *model.Graph
	c.shard = shardingOf(in.Rules, g)
	c.draftShard = c.shard
	c.speculatorKinds = g.LayerKinds
	c.grafted = g.LayerKinds
	if in.Draft != nil {
		d, err := in.Draft.ForCapability(c.family)
		if err != nil {
			return nil, fmt.Errorf("resolving the drafter graph for %s: %w", in.Chip.Name, err)
		}
		if err := refuseDraftHeads(d, c.pool.Parallel.TP); err != nil {
			return nil, err
		}
		sp, c.speculatorKinds, draftGraph = d.Speculator, d.LayerKinds, d
		c.draftShard = shardingOf(in.Rules, d)
		c.grafted = append(withoutSpeculatorKinds(g), d.LayerKinds...)
	}
	pk, err := in.Scenario.Cluster.Packaging(in.Chip)
	if err != nil {
		return nil, fmt.Errorf("resolving the cluster's packaging: %w", err)
	}
	c.rackIsOneDomain = pk.GPUsPerRack > 0 && in.Chip.IntraRackBwGBps > 0
	if c.lay, err = geometry(pk, c.pool); err != nil {
		return nil, fmt.Errorf("resolving the layout: %w", err)
	}
	if low, err = lower(in, in.Settings.Clone(), g, sp, c); err != nil {
		return nil, err
	}
	// The pages a request holds in each window ring, which the cost model reads and derives none
	// of (SUB-6, X3). Stated here, after the plan's batch, page and context settings are final.
	paging, err := cachePaging(in.Rules, c.family, g, draftGraph)
	if err != nil {
		return nil, err
	}
	low.Plan.Cache.Paging = paging
	low.Plan.Cache.WindowHolds = windowHolds(in, &low.Plan, c.pool.Parallel.PP, paging, g, draftGraph)
	low.Plan.Stages = ppStages(len(g.Stack.Expand()), c.pool.Parallel.PP)
	// The behaviour lowered here is the release blisvllm.BehaviourVersion names, whatever release
	// the scenario declares; the rules pack follows the declared release. Where they differ, a
	// behaviour that changed between the two is priced at BehaviourVersion, and that is disclosed
	// rather than left for a reader to infer from the version string.
	if v := in.Scenario.EngineRelease(); v != blisvllm.BehaviourVersion {
		low.Release = append(low.Release, plan.Note{Name: "engine_version", Value: blisvllm.BehaviourVersion,
			Reason: "the scenario declares vLLM " + v + " and its rules pack is that release's, but " +
				"the engine behaviour this kernel encodes -- backend selection, defaults, " +
				"refusals -- is v" + blisvllm.BehaviourVersion + "'s (README, Sources of truth)"})
	}
	return low, nil
}

// rulesAnswer asks a rules value the one question every value answers, its release, and reports
// a value that cannot: a forwarding struct around a nil rules value is not nil, but its first
// call dereferences nil.
func rulesAnswer(r enginefacts.EngineRules) (err error) {
	defer func() {
		if p := recover(); p != nil {
			err = fmt.Errorf("EngineVersion panicked: %v", p)
		}
	}()
	r.EngineVersion()
	return nil
}

// isNil reports whether v is nil or an interface holding a nil pointer, map, slice, func or
// channel: a value that cannot answer for a release.
func isNil(v any) bool {
	if v == nil {
		return true
	}
	switch rv := reflect.ValueOf(v); rv.Kind() {
	case reflect.Pointer, reflect.Map, reflect.Slice, reflect.Func, reflect.Chan, reflect.Interface:
		return rv.IsNil()
	}
	return false
}

// refuseDraftHeads refuses a drafter checkpoint whose attention heads the pool's tensor width does
// not divide, as vLLM 3b3ffc97 does at startup: the draft runs at the target's tensor width unless
// draft_tensor_parallel_size says otherwise (SpeculativeConfig._verify_and_get_draft_tp,
// vllm/config/speculative.py:1719-1722@3b3ffc97; the engine models no other draft width), and the
// draft's model config is verified against that width (speculative.py:2020-2023 ->
// ModelConfig.verify_with_parallel_config, vllm/config/model.py:1692-1698@3b3ffc97). The heads are the
// most query heads of an attention node that holds engine KV, the count the target's own rule reads
// (rulepack tp-divides-attention-heads). Beam's DFlash2 drafter has 40, so a TP16 pool is refused.
func refuseDraftHeads(d *model.Graph, tp int) error {
	heads := 0
	for _, lk := range d.LayerKinds {
		for _, n := range lk.Nodes {
			if n.ReadsEngineKV() {
				heads = max(heads, n.NumQHeads)
			}
		}
	}
	if tp = max(tp, 1); heads > 0 && heads%tp != 0 {
		return fmt.Errorf("speculative_config: the draft model runs at the target's tensor_parallel_size %d "+
			"(vllm/config/speculative.py:1719-1722@3b3ffc97), and vLLM raises at startup: \"Total number of attention "+
			"heads (%d) must be divisible by tensor parallel size (%d).\" (draft model_config.verify_with_parallel_config, "+
			"vllm/config/speculative.py:2021-2023, vllm/config/model.py:1692-1698@3b3ffc97)", tp, heads, tp)
	}
	return nil
}

// withoutSpeculatorKinds is the target's layer kinds less those that only its own speculator ran,
// which a named drafter replaces.
func withoutSpeculatorKinds(target *model.Graph) []model.LayerKind {
	out := append([]model.LayerKind{}, target.LayerKinds...)
	sp := target.Speculator
	if sp == nil {
		return out
	}
	runs := map[string]bool{}
	for _, id := range target.Stack.Expand() {
		runs[id] = true
	}
	only := map[string]bool{}
	for _, id := range sp.Stack.Expand() {
		only[id] = !runs[id]
	}
	if sp.ContextStack != nil {
		for _, id := range sp.ContextStack.Expand() {
			only[id] = !runs[id]
		}
	}
	kept := out[:0]
	for _, lk := range out {
		if !only[lk.ID] {
			kept = append(kept, lk)
		}
	}
	return kept
}

func lower(in Input, eng vllmsettings.Settings, g *model.Graph, sp *model.Speculator, c lowerContext) (*plan.Lowered, error) {
	out := &plan.Lowered{}
	p := &out.Plan
	note := func(name, value, reason string) {
		out.Notes = append(out.Notes, plan.Note{Name: name, Value: value, Reason: reason})
	}
	override := func(field, requested, resolved, reason string) {
		out.Overrides = append(out.Overrides, plan.Override{Field: field, Requested: requested,
			Resolved: resolved, Reason: reason})
	}
	pl := c.pool.Parallel
	arch := g.Global.Architecture

	// The engine's decisions that follow from the layout.
	lay := c.lay
	lay.SequenceParallelMoE = in.Rules.SequenceParallelMoE(eng.All2AllBackend,
		pl.EnableExpertParallel, pl.TP, pl.DP)
	if arch != "" {
		lay.ModelSequenceParallel = in.Rules.ModelSequenceParallel(arch, pl, eng.MoEBackend)
	}
	// A model whose code token-shards its residual stream itself under MegaMoE routes the rank's
	// shard through the MegaMoE launch, without FusedMoE's sequence-parallel MoE (megaMoE).
	mega := megaMoEOf(g, eng, c.family)
	if why := megaMoENotModelled(g, eng, c.family); mega == nil && why != "" {
		note("mega_moe", "not modelled", why)
	}
	megaSP := mega != nil && mega.sequenceParallel != nil && mega.sequenceParallel(pl)
	if megaSP {
		lay.ModelSequenceParallel, lay.SequenceParallelMoE = true, false
	}
	if err := refuseBeamStartup(g, eng, pl, lay.SequenceParallelMoE); err != nil {
		return nil, err
	}
	p.Collectives = plan.CollectivePlan{SequenceParallelMoE: lay.SequenceParallelMoE,
		SequenceParallelModel: lay.ModelSequenceParallel}
	if in.Chip.EffectivePlatform() == "xpu" {
		if lay.TP > 1 {
			p.Collectives.AllReduce = plan.AllReduceXCCL
		}
	} else {
		var ar []plan.Override
		lay.CustomAllReduce, ar = customAllReduce(eng, lay, c.rackIsOneDomain, in.Rules)
		for _, o := range ar {
			override(o.Field, o.Requested, o.Resolved, o.Reason)
		}
	}
	targetKinds, draftKinds := g.LayerKinds, []model.LayerKind(nil)
	if in.Draft != nil {
		targetKinds, draftKinds = withoutSpeculatorKinds(g), c.speculatorKinds
	}
	runs, err := collectiveRuns(lay, c.shard, c.draftShard, g, sp, draftKinds, targetKinds)
	if err != nil {
		return nil, err
	}
	p.Collectives.Runs = runs
	p.Collectives.Added = wholeWidthQKNormReductions(targetKinds, lay.TP)
	if megaSP {
		p.Collectives.Added = append(p.Collectives.Added,
			megaMoESequenceParallelCollectives(g, targetKinds, runs, mega.denseMLPPairs)...)
	}
	if len(p.Collectives.Added) > 0 {
		// At most MINIMAX_QK_NORM_MAX_TOKEN_NUM (2048) tokens vLLM runs the reduction and the norm in one
		// fused kernel, the Lamport all-reduce minimax_allreduce_rms_qk where it is built, else AITER's
		// custom_fused_qknorm_ar on ROCm (minimax_qk_norm_fusion,
		// model_executor/layers/minimax_rms_norm/rms_norm_tp.py:23, 209-252@3b3ffc97); otherwise the
		// variance kernel, the all-reduce and the apply kernel run apart (:153-206).
		note("qk_norm_allreduce_fusion", "fused at most 2048 tokens",
			"at most 2048 tokens a step, vLLM runs the QK norm's variance all-reduce and the norm in one fused kernel; "+
				"the plan prices the reduction and the graph's norm node apart, so such a step is priced as the "+
				"unfused path vLLM takes above 2048 tokens")
	}
	p.Collectives.Added = append(p.Collectives.Added, ergoRoutedOutputGathers(g, targetKinds, lay)...)
	// The method the deployment states; a shard with none stated falls back to its checkpoint's own.
	c.shard.quantization, c.draftShard.quantization = strings.ToLower(eng.Quantization), strings.ToLower(eng.Quantization)
	p.Sharding = nodeLayouts(c.shard, c.draftShard, g, sp, draftKinds, targetKinds)
	out.Reported.SMAllReduce = lay.CustomAllReduce
	out.Encoder = encoderRun(eng, g, pl.TP, pl.PP)
	if out.Encoder != nil && out.Encoder.Resident {
		out.Encoder.Sharding = c.shard.towerLayouts(g)
	}

	// The served weight format.
	quantization := eng.Quantization
	if eng.OnlineMoE() != "" {
		// Online quantization of the routed experts only: the linear layers are served as stored
		// (quantization_config states no linear spec), and the experts' format is the plan's MoE
		// (ergoServedExperts).
		quantization = ""
	}
	if deepseekV4Family(g) && g.Global.WeightDType == model.DTypeFP8 && quantization != "" {
		if quantization != "deepseek_v4_fp8" {
			override("quantization", quantization, "deepseek_v4_fp8",
				"vLLM serves a DeepSeek-V4-family FP8 checkpoint with its own "+
					"quantization method whatever is requested (core/quantization/resolved.json, "+
					"recorded at 3b3ffc97)")
		}
		quantization = ""
	}
	// An MXFP4 method quantizes the routed experts only, which the graph already states in MXFP4,
	// so the linear layers are served at the checkpoint's width (mxfp4ExpertsOnly).
	if ok, err := mxfp4ExpertsOnly(g, quantization); err != nil {
		return nil, err
	} else if ok {
		quantization = ""
	}
	if sw := eng.ServedWeights; sw != nil {
		out.ServedLayout = &plan.WeightLayout{Linear: sw.Linear, LinearScaleElements: sw.LinearScaleElements,
			RoutedExperts: sw.RoutedExperts, Router: sw.Router, Head: sw.Head, Embedding: sw.Embedding}
	}
	served, err := servedDType(g, quantization)
	if err != nil {
		return nil, err
	}
	p.WeightFormat = string(served)

	// The cache formats.
	if err := checkCacheDTypes(eng.CacheDType, eng.MambaCacheDType, attentionKinds(g)); err != nil {
		return nil, err
	}
	p.Cache.ElementBytes = cacheDTypeBytes(eng.CacheDType, served)
	p.Cache.SlidingWindowElementBytes = skippedSlidingWindowBytes(eng, served)
	record := in.Rules.ResolveCacheDType(arch, c.family, lay.TP, eng.CacheDType)
	if stated := eng.CacheDType; stated != "" && record != stated {
		override("cache_dtype", stated, record, "the attention backend of "+arch+
			" serves this cache as "+record+" (rules pack CacheDTypeResolutions)")
	}
	p.Cache.Record = record
	if arch == enginefacts.ArchDeepseekV41 {
		p.Cache.BlockStrideAlignment = lowerV41BlockStride(g, c.family, record, pl, note)
	}
	p.SparsePrefillHeadPad, p.SparsePrefillGather = sparsePrefillForm(g, c.chip, record, pl.DCP)
	p.Cache.StateElementBytes = cacheDTypeBytes(eng.MambaCacheDType, model.DTypeFP32)
	// The small kernels a decoder layer makes a prefill token, in passes over the hidden state (smallKernelPasses).
	p.PrefillSmallKernelPasses = smallKernelPasses(g)
	out.DefaultCacheRecord = in.Rules.ResolveCacheDType(arch, c.family, lay.TP, "")
	if s := eng.Speculative; s != nil {
		out.Drafter = s.DraftModel
	}
	if err := refuseV4Layouts(in, c.grafted, eng, record); err != nil {
		return nil, err
	}
	if arch == enginefacts.ArchDeepseekV41 && v41PCPExpertsGathered(pl, in.Rules.EffectiveAll2AllBackend(eng.All2AllBackend)) {
		p.PrefillExpertsGathered = true
		// Fixed-length DSpark uses inferred cache exchanges for both prefill and verification.
		if !eng.Speculating() {
			resolved := eng
			if resolved.MaxNumSeqs <= 0 {
				resolved.MaxNumSeqs = defaultMaxNumSeqs(c.chip)
			}
			p.PrefillExchanges = v41PrefillExchanges(g, resolved)
			p.GatheredTokenRoles = []string{"index_wk", "compressor_rope_quant_insert", "index_k_norm_rope_store"}
			p.GatheredCacheWrites = true
			p.PrefillMetadataBytes = v41PrefillMetadata(g)
			p.PrefillTailMetadataBytes = []int{8}
			p.PrefillMetadataSegmentLimit = 2 * resolved.MaxNumSeqs
		} else {
			note("speculative_config", "dspark",
				"the routed expert input is priced from every prefill-context rank, but the "+
					"cache-input exchanges keep the gather inferred from each layer's attention "+
					"geometry: what a fixed-length DSpark verify step moves through the compressor "+
					"is not audited. This applies to the deployment, so an ordinary prompt-prefill "+
					"step in it takes the inferred gather too, not only a verify step")
		}
	}

	// The recurrent cache as it runs. vLLM 3b3ffc97 has no mamba_cache_mode (9a4930a797): a
	// recurrent layer's state is kept at each block boundary when prefix caching is on, and only
	// the latest state otherwise (MambaModelConfig sets mamba_block_size to block_size under
	// prefix caching and to max_model_len without it,
	// vllm/model_executor/models/config.py:1361-1368@3b3ffc97). Prefix caching is on unless
	// disabled (vllm/config/cache.py:271@3b3ffc97). A stated mode is refused, as vLLM's argument
	// parser refuses the flag.
	hybrid := stackHasRecurrent(g)
	prefixCaching := eng.EnablePrefixCaching == nil || *eng.EnablePrefixCaching
	if eng.MambaCacheMode != "" {
		return nil, fmt.Errorf("mamba_cache_mode %q: vLLM 3b3ffc97 has no mamba_cache_mode (9a4930a797); "+
			"whether a recurrent layer's state is cached follows enable_prefix_caching (%t here)",
			eng.MambaCacheMode, prefixCaching)
	}
	mode := "none"
	if hybrid && prefixCaching {
		mode = "align"
	}
	if hybrid {
		note("mamba_cache_mode", mode,
			"how vLLM 3b3ffc97 keeps a hybrid model's recurrent state: at each block boundary "+
				"with prefix caching on, the latest state with it off "+
				"(vllm/model_executor/models/config.py:1361-1368@3b3ffc97)")
	}
	p.Cache.Recurrent = plan.RecurrentLatest
	if mode == "align" {
		p.Cache.Recurrent = plan.RecurrentPageAligned
	}

	// The context bound: a count, auto, or unstated.
	maxLen := lowerMaxModelLen(eng.MaxModelLen, g, note)
	p.MaxContext = units.Tokens(maxLen)

	// The KV block size.
	block := eng.BlockSize
	dsa := isDSA(g)
	v4 := deepseekV4Family(g)
	blockFinal := !hybrid && (block > 0 || dsa || v4)
	switch {
	case v4 && block > 0 && block%v4BlockSize(arch, c.hopper) != 0:
		return nil, fmt.Errorf("block_size %d on a DeepSeek-V4-family model: its sparse "+
			"attention and indexer run %d-token kernel blocks on this part, so a stated size "+
			"must be a multiple of it, and the engine refuses this layout at startup",
			block, v4BlockSize(arch, c.hopper))
	case v4 && block <= 0:
		block = v4BlockSize(arch, c.hopper)
		note("block_size", strconv.Itoa(block),
			"what vLLM picks for a DeepSeek-V4-family model on this part, the only "+
				"kernel block its sparse backends accept (vllm/models/deepseek_v41/"+
				"sparse_mla.py:115-117@3b3ffc97; vllm/models/deepseek_v4/sparse_mla.py:59-61@3b3ffc97)")
	case dsa && block > 0 && block%dsaBlockSize != 0:
		return nil, fmt.Errorf("block_size %d on a DSA sparse-MLA model: its indexer runs "+
			"on %d-token kernel blocks, so a stated size must be a multiple of %d, and the "+
			"engine refuses this layout at startup (see dsaBlockSize)",
			block, dsaBlockSize, dsaBlockSize)
	case dsa && block <= 0:
		block = dsaBlockSize
		note("block_size", strconv.Itoa(dsaBlockSize),
			"what vLLM picks for a DSA sparse-MLA model, whose indexer accepts "+
				"only 64-token blocks (vllm/v1/attention/backends/mla/indexer.py:240-241@3b3ffc97; "+
				"vllm/platforms/interface.py:797-828@3b3ffc97)")
	case block <= 0:
		block = 64
		note("block_size", "64",
			"CacheConfig.DEFAULT_BLOCK_SIZE (vllm/config/cache.py:185@3b3ffc97, applied at :488); the "+
				"platform substitutes a size every attention backend supports where the "+
				"default is not one, and aligns a hybrid model's block to its recurrent "+
				"page even over a stated size (vllm/platforms/interface.py:797-840@3b3ffc97), "+
				"neither of which the kernel can see")
	}
	p.PageTokens = units.Tokens(block)

	// Decode-context parallelism, as vLLM resolves it (dcp.go). A replicated
	// query projection is not priced, so it is refused where a stated value would take effect
	// (dcp > 1, pcp <= 1, on a latent layer).
	latent := false
	for _, a := range stackPrimaryAttentions(g) {
		if a.NumQHeads > 0 && latentAttention(a.AttentionKind) {
			latent = true
		}
	}
	if q := eng.DCPQReplicate; q != nil && *q && pl.DCP > 1 && pl.PCP <= 1 && latent {
		return nil, fmt.Errorf("resolving decode-context parallelism: "+
			"dcp_q_replicate is requested with dcp %d on a latent-attention model; "+
			"the replicated query projection it costs is not priced by this "+
			"kernel, so the knob is refused rather than credited for the "+
			"collective it saves", pl.DCP)
	}
	accepted := in.Rules.DCPCommBackendNames()
	if b := eng.DCPCommBackend; b != "" && accepted == nil {
		note("dcp_comm_backend", b,
			"stated, and checked against the backends this kernel prices, but not against "+
				"the names the engine release accepts: the rules value carries no list")
	}
	dc, dcOverrides, err := resolveDecodeContext(decodeContextInput{pool: c.pool, settings: eng,
		dep: in.Deployment, poolIndex: in.PoolIndex, blockSize: block, blockFinal: blockFinal,
		accepted: accepted, architecture: arch, latentText: latent})
	if err != nil {
		return nil, fmt.Errorf("resolving decode-context parallelism: %w", err)
	}
	for _, o := range dcOverrides {
		override(o.Field, o.Requested, o.Resolved, o.Reason)
	}
	if dc.CommBackend == DCPAllToAll {
		p.DecodeContext.Combine = plan.CombineAllToAll
	}
	p.DecodeContext.Interleave = units.Tokens(dc.Interleave)
	if pl.DCP > 1 && eng.DCPCommBackend == "" {
		note("dcp_comm_backend", dc.CommBackend,
			"the combine the engine runs when none is stated: the model's configuration hook "+
				"chooses first (ParallelConfig.set_dcp_defaults, called from "+
				"vllm/model_executor/models/config.py for GlmMoeDsaForCausalLM and "+
				"MistralLarge4ForCausalLM), then the stock default ag_rs "+
				"(vllm/config/vllm.py:1725-1728@3b3ffc97)")
	}
	if dc.QReplicate && pl.DCP > 1 && pl.PCP <= 1 && latent && (eng.DCPQReplicate == nil || !*eng.DCPQReplicate) {
		note("dcp_q_replicate", "true",
			"the model's configuration hook turns the query replication on when none is stated "+
				"(GlmMoeDsaForCausalLM, vllm/model_executor/models/config.py:188-207@3b3ffc97); the replicated "+
				"projection and the query gather it skips are not priced, so the step is priced "+
				"with the query gathered")
	}

	// Asynchronous scheduling, on unless refused (vllm/config/vllm.py:1851-1891@3b3ffc97). The
	// draft methods that keep it on are the rules pack's: at the pin every accepted one, since
	// the config reads no speculative method (rulepack v0_35 AsyncCompatibleSpec).
	spec := 0
	method := ""
	if s := eng.Speculative; s != nil && s.NumSpecTokens > 0 {
		spec, method = s.NumSpecTokens, s.Method
	}
	var compatible, known bool
	if method != "" {
		compatible, known = in.Rules.AsyncCompatibleSpeculative(method)
	}
	knownIncompatible := method != "" && known && !compatible
	if method != "" && !known {
		note("async_scheduling_spec", method,
			"the rules value carries no async-compatible draft list, so the draft method is "+
				"taken as compatible with async scheduling")
	}
	async := !knownIncompatible
	if a := eng.AsyncScheduling; a != nil {
		if *a && knownIncompatible {
			return nil, fmt.Errorf("async_scheduling is requested with draft method %q, which "+
				"the rules pack's vLLM refuses with async scheduling (its AsyncCompatibleSpec "+
				"does not list it)", method)
		}
		async = *a
	}
	p.InFlight = 1
	if async {
		p.InFlight = 2
	}

	p.Host.NativeFrontend = eng.RustFrontend()
	// CUDA_LAUNCH_BLOCKING is read by the CUDA runtime, not by vLLM; the cost model prices what
	// it does to a step (the kernel's host_launch_blocking_per_kernel).
	p.Host.BlockingLaunch = eng.LaunchBlocking

	// The identity of the code that does the host and the launch work (Table DC): the engine-path
	// coefficients are keyed by it, so a release that changes that code is priced by its own.
	p.Host.CodeID = blisvllm.CodeIDOf(coefficient.CodePathHost)
	p.Graphs.CodeID = blisvllm.CodeIDOf(coefficient.CodePathGraphs)

	// The CUDA graph mode, per batch (vllm/config/compilation.py:750-786@3b3ffc97).
	// FULL_AND_PIECEWISE is the default at optimization levels 2 and 3
	// (vllm/config/vllm.py:366, 387@3b3ffc97).
	if err := refuseAll2AllBinding(in.Rules, eng.All2AllBackend, eng.MoEBackend); err != nil {
		return nil, err
	}
	backend, autoWhy := resolvedAll2AllBackendIn(in, &c, eng)
	graphMode := strings.ToUpper(eng.CUDAGraphMode)
	if graphMode == "" {
		graphMode = "FULL_AND_PIECEWISE"
		note("cudagraph_mode", graphMode,
			"vLLM's default (vllm/config/vllm.py:366, 387@3b3ffc97); the engine "+
				"downgrades it where an attention backend does not support full graphs, "+
				"which the kernel cannot see")
	}
	// Two MoE dispatch backends cannot be captured, and the engine turns graphs off for them
	// whatever was stated: DeepEP high-throughput with dp above one
	// (vllm/config/compilation.py:1415-1431@3b3ffc97), and MoonEP wherever the all-to-all runs
	// (vllm/config/vllm.py:2323-2335@3b3ffc97; use_all2all, vllm/config/parallel.py).
	useAll2All := lay.DP > 1 || lay.SequenceParallelMoE || (pl.EnableExpertParallel && lay.PCP > 1)
	if graphMode != "NONE" && ((backend == "deepep_high_throughput" && lay.DP > 1) ||
		(backend == "moonep" && useAll2All)) {
		override("cudagraph_mode", graphMode, "NONE",
			"the "+backend+" all-to-all cannot be captured, so vLLM "+
				"runs this layout with no CUDA graphs")
		graphMode = "NONE"
	}
	// enforce_eager turns compilation and CUDA graphs off whatever cudagraph_mode was stated
	// (vllm/config/vllm.py:1951-1953, :2175-2180@3b3ffc97).
	if eng.EnforceEager && graphMode != "NONE" {
		override("cudagraph_mode", graphMode, "NONE",
			"enforce_eager is stated, so vLLM runs every step eagerly with no CUDA graph "+
				"(vllm/config/vllm.py:2175-2180@3b3ffc97)")
		graphMode = "NONE"
	}
	switch graphMode {
	case "PIECEWISE":
		p.Graphs.Decode, p.Graphs.Other = plan.LaunchPiecewise, plan.LaunchPiecewise
	case "FULL":
		p.Graphs.Decode, p.Graphs.Other = plan.LaunchGraph, plan.LaunchGraph
	case "FULL_AND_PIECEWISE":
		p.Graphs.Decode, p.Graphs.Other = plan.LaunchGraph, plan.LaunchPiecewise
	case "FULL_DECODE_ONLY":
		p.Graphs.Decode, p.Graphs.Other = plan.LaunchGraph, plan.LaunchEager
	case "NONE":
		p.Graphs.Decode, p.Graphs.Other = plan.LaunchEager, plan.LaunchEager
	default:
		return nil, fmt.Errorf(
			"cudagraph_mode %q is not one this kernel prices; add it with its launch "+
				"count rather than letting it fall through", eng.CUDAGraphMode)
	}
	uniformDecodeWidth := 1 + spec

	// The sequence cap and the capture ceiling (VllmConfig._set_cudagraph_sizes,
	// vllm/config/vllm.py:2587-2819@3b3ffc97).
	// use_batched_dp_moe (vllm/config/parallel.py:1020-1032@3b3ffc97; 944ec109da adds mooncake_ep).
	batchedDPMoE := (backend == "deepep_low_latency" || backend == "nixl_ep" || backend == "mooncake_ep" || backend == "alltoall_batched") &&
		pl.EnableExpertParallel && lay.DP > 1
	defaultBatched := defaultMaxNumBatchedTokens(c.chip)
	if batchedDPMoE {
		defaultBatched = 256
	}
	seqs := eng.MaxNumSeqs
	if seqs <= 0 {
		// An unstated max_num_seqs is capped at the token budget, stated or defaulted
		// (vllm/engine/arg_utils.py:3316-3318@3b3ffc97).
		budget := eng.MaxNumBatchedTokens
		if budget <= 0 {
			budget = defaultBatched
		}
		seqs = min(defaultMaxNumSeqs(c.chip), budget)
		note("max_num_seqs", strconv.Itoa(seqs),
			"vLLM's OpenAI-API-server default for this part's memory, capped at max_num_batched_tokens "+
				"(EngineArgs.get_batch_defaults, vllm/engine/arg_utils.py:3024-3123,3316-3318@3b3ffc97); it sets "+
				"the cudagraph capture ceiling and the MLA context-gather chunk")
	}
	p.Batch.Requests = seqs
	if p.Graphs.Decode != plan.LaunchEager || p.Graphs.Other != plan.LaunchEager {
		e := enginefacts.CUDAGraphCaptureInput{Mode: graphMode, MaxCaptureSize: eng.MaxCUDAGraphCaptureSize,
			CaptureSizes: eng.CUDAGraphCaptureSizes, MaxNumBatchedTokens: eng.MaxNumBatchedTokens}
		if e.MaxNumBatchedTokens <= 0 {
			e.MaxNumBatchedTokens = defaultBatched
		}
		capture, stated, err := in.Rules.CUDAGraphCaptureSizes(e)
		if err != nil {
			return nil, fmt.Errorf("resolving the CUDA graph capture sizes: %w", err)
		}
		if stated {
			p.Graphs.Ceiling = units.Tokens(capture.Max)
			p.Graphs.Buckets = capture.Sizes
			if m := eng.MaxCUDAGraphCaptureSize; m != nil && *m != capture.Max {
				override("max_cudagraph_capture_size", strconv.Itoa(*m), strconv.Itoa(capture.Max),
					"vLLM caps the capture at max_num_batched_tokens and "+
						"captures only the sizes on its ladder (1, 2, 4, every 8 below 256, "+
						"every 16 from it), so the largest graph that runs is this")
			}
			if len(capture.Dropped) > 0 {
				override("cudagraph_capture_sizes", fmt.Sprint(eng.CUDAGraphCaptureSizes),
					fmt.Sprint(capture.Sizes), "vLLM drops the sizes above max_num_batched_tokens")
			}
		} else {
			// vLLM's default capture at the pin: the shared ladder, then a
			// prefill token grid and a decode request grid per platform, recorded as the
			// union of every graph's token count (pack.DefaultCUDAGraphCapture).
			sm100 := c.chip.NVFP4Peak > 0
			dc := pack.DefaultCUDAGraphCapture(pack.DefaultCaptureInput{
				MaxNumSeqs: seqs, MaxNumBatchedTokens: e.MaxNumBatchedTokens,
				DecodeQueryLen: uniformDecodeWidth, Family100: sm100,
				MixedGraphs: p.Graphs.Other != plan.LaunchEager,
				DraftDecode: spec >= 2 && (method == "eagle" || method == "eagle3" || method == "draft_model" ||
					(method == "mtp" && (sp == nil || min(sp.NumSpec, spec) <= 1))),
			})
			p.Graphs.Ceiling = units.Tokens(dc.Max)
			p.Graphs.Buckets = dc.Sizes
			platform := "the interface default: one shared token ladder up to " + strconv.Itoa(dc.LegacyMax)
			if sm100 {
				platform = "the SM100 split defaults: a prefill token grid up to 8192 and a decode request grid up to max_num_seqs"
			}
			note("max_cudagraph_capture_size", strconv.Itoa(dc.Max),
				"vLLM main's default (VllmConfig._set_cudagraph_sizes and "+
					"_split_cudagraph_capture_sizes, vllm/config/vllm.py:2587-3003@3b3ffc97), "+
					"as the deployment states neither max_cudagraph_capture_size nor "+
					"cudagraph_capture_sizes: "+platform+" (CudaPlatformBase."+
					"get_cudagraph_capture_defaults, vllm/platforms/cuda.py:640-652); a step "+
					"above it runs with no graph")
		}
	}

	// A stated dispatch backend that cannot take effect: with expert parallelism on and none
	// of dp > 1, pcp > 1 or a sequence-parallel MoE input, no backend's kernels are built
	// (vllm/model_executor/layers/fused_moe/config.py:1093-1096@3b3ffc97, all2all_utils.py:203-245@3b3ffc97).
	if b := eng.All2AllBackend; b != "" && stackRoutedExperts(g) > 0 &&
		pl.EnableExpertParallel && !lay.moeDispatches() {
		override("all2all_backend", b, "none",
			"expert parallelism with dp 1, pcp 1 and no sequence-parallel MoE input "+
				"runs no dispatch in vLLM: the experts run on the replicated tokens "+
				"and the tensor-parallel all-reduce combines them")
	}
	if e := eng.EPLB; e != nil && e.Enabled {
		p.MoE.RedundantExperts = engineconfig.RedundantExperts(e.NumRedundantExperts,
			stackRoutedExperts(g), pl.ExpertParallelWidth())
	}
	p.MoE.Dispatch = dispatchKernel(backend)
	if backend == "passthrough" {
		p.MoE.Dispatch = megaMoEDispatch(eng.MoEBackend)
		if p.MoE.Dispatch != (plan.KernelImpl{}) && pl.EnableExpertParallel && lay.moeDispatches() && stackRoutedExperts(g) > 0 {
			note("mega_moe", "priced as its parts",
				"moe_backend "+p.MoE.Dispatch.Library+" runs dispatch, the routed experts and combine as one FlashInfer "+
					"MoE-EP kernel (vllm/model_executor/layers/fused_moe/flashinfer_moe_ep.py:409-631@3b3ffc97), which no "+
					"coefficient measures: the routed experts are priced by their weight format's grouped GEMM and the "+
					"dispatch and combine as a routed all-to-all over the expert group, with no overlap credit")
		}
	}
	// The MoE's dispatch is the engine's to state (X3, SUB-6): the width of the group it spans,
	// whether it runs, and whether it moves the routed bytes point to point. With expert
	// parallelism off, a data-parallel MoE always falls back to the all-gather and
	// reduce-scatter dispatch, whatever backend is named (all2all_utils.py:216-244@3b3ffc97).
	p.Collectives.MoEGroupWidth = lay.MoEGroupWidth
	p.Collectives.MoEDispatches = lay.moeDispatches()
	p.Collectives.MoERoutedAll2All = pl.EnableExpertParallel && p.Collectives.MoEDispatches &&
		p.MoE.Dispatch != (plan.KernelImpl{})
	// A MegaMoE launch moves its dispatch and combine itself, over a symmetric buffer (megaMoE),
	// whatever routed all2all backend is stated: DeepGemmMegaMoEExperts never reads the all2all
	// manager (deep_gemm_mega_moe.py:989-1108@3b3ffc97), and a stated backend is bound to passthrough
	// only beside FLASHINFER_MOE_EP_BACKENDS (bind_passthrough_all2all_backend,
	// vllm/config/kernel.py:223-256@3b3ffc97), so it is accepted and runs no dispatch.
	if mega != nil && p.Collectives.MoERoutedAll2All {
		note("mega_moe_all2all_backend", "not run",
			"the stated all2all_backend "+strconv.Quote(backend)+" is accepted beside moe_backend "+
				strconv.Quote(eng.MoEBackend)+", but the MegaMoE launch never uses the all2all manager "+
				"(DeepGemmMegaMoEExperts.forward, vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:"+
				"989-1108@3b3ffc97; bind_passthrough_all2all_backend binds only FLASHINFER_MOE_EP_BACKENDS, "+
				"vllm/config/kernel.py:223-256@3b3ffc97), so the dispatch and combine are priced in-kernel, "+
				"not as that backend's all-to-all")
		p.MoE.Dispatch = plan.KernelImpl{}
		p.Collectives.MoERoutedAll2All = false
	}
	p.Collectives.MoEDispatchInKernel = mega != nil && p.Collectives.MoEDispatches &&
		!p.Collectives.MoERoutedAll2All
	if stackRoutedExperts(g) > 0 && backend != eng.All2AllBackend && (eng.All2AllBackend != "" || backend != in.Rules.EffectiveAll2AllBackend("")) {
		// The plan states the backend the engine runs, which is not the one stated: a deprecated
		// alias or the binding to passthrough beside a self-communicating MoE backend.
		why := "the backend vLLM runs for the stated all2all_backend " +
			strconv.Quote(eng.All2AllBackend) + " beside moe_backend " + strconv.Quote(eng.MoEBackend) +
			" (_resolve_all2all_backend, vllm/config/parallel.py:129-168@3b3ffc97; " +
			"bind_passthrough_all2all_backend, vllm/config/kernel.py:223-257@3b3ffc97; " +
			"vllm/distributed/device_communicators/cuda_communicator.py:213-306@3b3ffc97)"
		if backend == "passthrough" {
			why += "; the MoE kernel dispatches and combines the tokens itself, and where the layout dispatches " +
				"that communication is priced as the routed all-to-all its megakernel runs (megaMoEDispatch), " +
				"not as a framework collective"
		}
		if (eng.All2AllBackend == "" || eng.All2AllBackend == "auto") && backend != "passthrough" {
			why = "the backend vLLM's all2all_backend \"auto\" runs here: flashinfer_nvlink_one_sided with expert " +
				"parallelism on GB200, GB300, VR200 or one HGX B200 or B300 node for a model it supports " +
				"(_resolve_all2all_backend and _maybe_fall_back_from_auto_one_sided_all2all, " +
				"vllm/config/parallel.py:129-172, :708 and vllm/config/vllm.py:1195-1211, :2033@3b3ffc97)"
		}
		note("all2all_backend", backend, why)
	} else if autoWhy != "" && stackRoutedExperts(g) > 0 {
		note("all2all_backend", backend, autoWhy+" (vllm/config/vllm.py:1195-1211@3b3ffc97)")
	}
	if p.MoE.Experts, err = expertsKernel(g, &c, eng.MoEBackend); err != nil {
		return nil, err
	}
	p.DecodeShards = decodeShards(arch, c.family, lay, in.Rules.MegaMoEBackend(eng.MoEBackend))
	if lay.ModelSequenceParallel {
		p.TokenShardedRoles = tokenShardedRoles(arch)
	}
	if megaSP {
		p.TokenShardedRoles = slices.Clone(mega.tokenSharded)
	}
	if mega != nil {
		if mega.fused != nil {
			p.FusedGEMMRoles = mega.fused(g, lay)
		}
		mega.notes(eng, megaSP || (lay.ModelSequenceParallel && mega.sequenceParallel == nil), note)
	}
	if p.Sampling, err = ergoTerms(g, deploymentParallel{TP: pl.TP}, eng.MaxNumSeqs, eng, note); err != nil {
		return nil, err
	}
	if err := fp8ChannelTRTLLMRefusal(g, c.family, eng.MoEBackend); err != nil {
		return nil, err
	}
	r, why := routingMode(g, &c, eng.MoEBackend, moeDispatch{
		dp:      lay.DP,
		all2all: pl.EnableExpertParallel && (lay.DP > 1 || lay.PCP > 1 || lay.SequenceParallelMoE),
		sp:      lay.SequenceParallelMoE,
		eplb:    eng.EPLB != nil && eng.EPLB.Enabled,
		agrs:    backend == "allgather_reducescatter",
		// A stated backend is known; "auto" (or unstated) is known where the release's rules resolve
		// it for the deployment (resolvedAll2AllBackendIn), as the v0_35 pack does.
		agrsKnown: (eng.All2AllBackend != "" && eng.All2AllBackend != "auto") || autoResolved(in),
	})
	if er, ewhy, ok, err := ergoMoE(g, &c, eng); err != nil {
		return nil, err
	} else if ok {
		r, why = er, ewhy
		p.MoE.ServedExperts = ergoServedExperts(eng.OnlineMoE())
	}
	if br, ok, err := beamMoE(g, c.family, pl, eng); err != nil {
		return nil, err
	} else if ok {
		r, why = br, ""
	}
	if r != plan.RoutingNotStated || why != "" {
		p.MoE.Routing = r
		if why != "" {
			note("moe_routing", string(r), why)
		}
	}

	// The packed latent cell: the stated layout, or on a DSA model the one its backend
	// allocates, which can differ from the stated dtype; a layout no backend serves is refused
	// (sparseMLABackend).
	layout := eng.CacheDType
	sparseAuto := ""
	if dsa || nopeSparseMLA(g, v4) {
		heads, rank, rope, topK := 0, 0, 0, 0
		for _, a := range stackPrimaryAttentions(g) {
			if a.AttentionKind == model.AttentionSparseMLA && a.NumQHeads > 0 {
				heads = max(heads, a.NumQHeads)
				rank, rope, topK = max(rank, a.KVLoRARank), max(rope, a.QKRopeHeadDim), max(topK, a.IndexTopK)
			}
		}
		// The head size vLLM's MLA layer hands the selector (mla_attention.py:543-551@3b3ffc97).
		headSize := rank + rope
		preHopper, err := c.preHopper()
		if err != nil {
			return nil, err
		}
		be, dsaLayout, err := sparseMLABackend(sparseMLABackendRequest{
			cache:         eng.CacheDType,
			headsPerRank:  heads / max(lay.TP, 1),
			kvLoRARank:    rank,
			qkRopeHeadDim: rope,
			indexTopK:     topK,
			sm100:         c.chip.NVFP4Peak > 0,
			preHopper:     preHopper,
			tp:            lay.TP,
			dcp:           lay.DCP,
			pcp:           lay.PCP,
		})
		if err != nil {
			return nil, err
		}
		sparseAuto = be
		if be == backendFlashInferSM90 {
			note("sparse_mla_backend", be,
				"chosen as vLLM would choose it (head size "+strconv.Itoa(headSize)+"), which assumes "+
					"FlashInfer 0.6.18 or later is installed, the backend's own gate "+
					"(has_flashinfer_sm90_nope_mla, vllm/utils/flashinfer.py:463-469@3b3ffc97; flashinfer_mla_sparse_sm90.py:217-222@3b3ffc97); "+
					"without it vLLM runs "+backendFlashAttnMLASparse+" (_get_backend_priorities, cuda.py:138-146@3b3ffc97)")
			if p.Layers, err = sparseMLAKernels(g, &c, pl.PP, be, note); err != nil {
				return nil, err
			}
		}
		// The layout a backend allocates is stated for the DSA family; a NoPE sparse-MLA model
		// (GLM-5.3-Flash) is given the backend vLLM selects and the refusals it makes, and keeps the
		// stated cache and the graph's own cell (its block size and cell are not DSA's).
		if dsa {
			if st := eng.CacheDType; dsaLayout != st && st != "" {
				override("cache_dtype", st, dsaLayout, be+" serves this cache as "+dsaLayout+
					" (_canonicalize_sparse_mla_kv_cache_dtype, "+
					"vllm/model_executor/layers/attention/mla_attention.py:380-398@3b3ffc97)")
			}
			layout = dsaLayout
		}
	}
	p.Cache.LatentCellBytes = dsMLAStateBytes[layout]

	// The attention backend and FlashInfer's prefill kernel of each non-latent layer.
	backends, err := resolveAttentionBackends(in, eng, g, sp, c, sparseAuto, note)
	if err != nil {
		return nil, err
	}
	// A MegaMoE refusal follows the attention backends', as vLLM builds each decoder layer's
	// attention before its MoE (Glm5NextDecoderLayer, vllm/models/glm5next/common/model.py:494-539@3b3ffc97;
	// MiniMaxM3DecoderLayer, vllm/models/minimax_m3/nvidia/model.py:1267-1304@3b3ffc97).
	if err := refuseMegaMoE(g, eng, pl, c.family); err != nil {
		return nil, err
	}
	tl, err := trtllmPrefillKernels(g, &c, eng, served, lay.DCP, pl.PP, backends, note)
	if err != nil {
		return nil, err
	}
	p.Layers = append(p.Layers, tl...)
	ncclNotes(eng, lay, note)
	if err := checkGEMMRS(eng, g); err != nil {
		return nil, err
	}

	// Speculative decoding.
	if spec > 0 {
		s := eng.Speculative
		p.Drafts.Chain = spec
		p.Drafts.Adaptive = s.EnableAdaptiveVerification
		p.Drafts.OwnWorkspace = s.Method == "dspark"
		p.Drafts.BlockQueries = vllmsettings.BlockQueries(s.Method, spec)
		method := specMethod(s.Method)
		if method == "" && sp != nil {
			method = specMethod(sp.Method)
		}
		p.Drafts.TargetEmbedOnLastStage = pl.PP > 1 && targetEmbedOnLastStage(arch, method)
		// A different method is a different drafter, which this graph does not describe, so it
		// is refused rather than priced as the graph's.
		if sp != nil {
			if s.Method != "" && sp.Method != "" && specMethod(s.Method) != specMethod(sp.Method) {
				return nil, fmt.Errorf("the deployment drafts with %q and the model graph states a %q "+
					"speculator; a %s drafter is not described by this graph, so it cannot be priced",
					s.Method, sp.Method, s.Method)
			}
			// extra_retained_tokens, num_reprefillable_tokens = max(0, num_prefill_lookahead_tokens - 1)
			// (vllm/v1/core/kv_cache_planning.py:1551-1562@3b3ffc97, config/vllm.py:750-755@3b3ffc97): num_speculative_tokens - 1 for
			// multi-module MTP, zero for every other drafter.
			if s.Method == "mtp" && min(len(sp.Stack.Expand()), spec) > 1 {
				p.Drafts.RetainedTokens = units.Tokens(spec - 1)
			}
		}
	}

	// Where an Engram table lives and how the pool splits its hash heads.
	heads := engramHeads(g, sp, c.speculatorKinds, spec > 0)
	p.Engram, err = lowerEngram(in, &c, eng.EngramConfig, heads)
	if err != nil {
		return nil, err
	}

	// Weight offload: cpu_offload_gb keeps that many GiB of each rank's weights in pinned host
	// memory, read through UVA on every forward pass (UVAOffloader, offloader/uva.py; "auto" picks
	// it when cpu_offload_gb is set and no prefetch group is, config/offload.py:116-134). Each
	// pipeline stage would offload its own modules' parameters in turn, which the plan does not
	// describe, so pipeline parallelism is refused by name.
	if gb := eng.CPUOffloadGB; gb > 0 {
		if pl.PP > 1 {
			return nil, fmt.Errorf("cpu_offload_gb %g beside pipeline_parallel_size %d: each stage offloads the parameters of its own "+
				"modules in turn, which is not modelled", gb, pl.PP)
		}
		p.WeightOffload = plan.WeightOffload{Bytes: units.Bytes(gb * (1 << 30)), Backend: "uva"}
	}
	if heads > 0 {
		ec := eng.EngramConfig
		if ec == nil || ec.CPUOffload == nil {
			where := "HBM"
			if p.Engram.Host {
				where = "host memory"
			}
			note("engram_cpu_offload", strconv.FormatBool(p.Engram.Host),
				"unstated, so the release's EngramConfig.cpu_offload default places the Engram "+
					"tables in "+where+" (vllm/config/engram.py)")
		}
		if (ec == nil || ec.DPSharedMemory == nil) && lay.DP > 1 {
			if v0_35.IsFlashEngram(arch) {
				note("engram_dp_shared_memory", "false",
					"Flash Engram keeps a private table per replica, split only over TP "+
						"(vllm/config/engram.py:190-206 and vllm/models/hy_v4_flash/common/engram.py:200-215@3b3ffc97)")
			} else {
				note("engram_dp_shared_memory", strconv.Itoa(p.Engram.Shards)+" shards",
					"unstated, so it resolves as the engine resolves it: on when cpu_offload is on, "+
						"use_thp off, no Engram peer group, dp above one, elastic EP off and the model not a "+
						"Flash Engram one (resolve_dp_shared_memory, vllm/config/engram.py:190-206@3b3ffc97); the kernel cannot see "+
						"whether /dev/shm holds the tables, where the engine falls back to splitting them")
			}
		}
	}

	p.Microbatch = eng.DBO != nil && eng.DBO.Enabled
	out.Reported.CascadeAttention = eng.DisableCascadeAttn != nil && !*eng.DisableCascadeAttn
	p.MemoryFraction = eng.GPUMemoryUtilization

	// The token budget.
	p.Batch.Tokens = units.Tokens(eng.MaxNumBatchedTokens)
	if p.Batch.Tokens <= 0 {
		p.Batch.Tokens = units.Tokens(defaultBatched)
		why := "vLLM's OpenAI-API-server default for this part's memory " +
			"(EngineArgs.get_batch_defaults, vllm/engine/arg_utils.py:3024-3123@3b3ffc97); " +
			"the offline LLM class defaults higher on every part below 160 GiB"
		if batchedDPMoE {
			why = "vLLM's default under a batched data-parallel MoE " +
				"(DEFAULT_MAX_NUM_BATCHED_TOKENS_FOR_BATCHED_DP, vllm/config/scheduler.py:41@3b3ffc97; " +
				"vllm/engine/arg_utils.py:3250-3254@3b3ffc97), which also sizes the DeepEP " +
				"low-latency buffer"
		}
		note("max_num_batched_tokens", strconv.Itoa(defaultBatched), why)
	}
	// Beam's own kernels (beam.go), once the batch limits and attention backends are settled.
	if err := beamLowering(g, &c, eng, backends, p, note); err != nil {
		return nil, err
	}
	return out, nil
}

// lowerMaxModelLen settles the context bound: a count is the bound; unstated, the model's
// derived window; auto, that window as the cap (vllm/config/model.py _get_and_verify_max_len).
func lowerMaxModelLen(mml vllmsettings.MaxModelLen, g *model.Graph, note func(name, value, reason string)) int {
	if n, ok := mml.Stated(); ok {
		return n
	}
	_, n, _ := engineconfig.MaxModelLenWindow(g)
	switch {
	case mml.Auto() && n > 0:
		note("max_model_len", strconv.Itoa(n),
			"auto fits the bound to the KV memory the engine finds at startup, capped at the "+
				"model's derived window (vllm/config/model.py _get_and_verify_max_len); the "+
				"kernel cannot profile memory, so it takes the cap, which the engine lowers "+
				"where the cache cannot hold one sequence of it")
	case mml.Auto():
		note("max_model_len", "auto",
			"auto, on a graph that states no context_window: the bound is unknown, and the "+
				"terms that read it say what they take instead")
	case n > 0:
		note("max_model_len", strconv.Itoa(n),
			"unstated, so the engine derives it from the model configuration, which the "+
				"graph states as its context window")
	}
	return n
}

// lowerEngram settles where an engram_cpu_offload table lives and how many ways its heads split.
func lowerEngram(in Input, c *lowerContext, ec *vllmsettings.EngramConfig, heads int) (plan.EngramPlacement, error) {
	p := plan.EngramPlacement{Host: in.Rules.EngramOnHostByDefault(), Shards: max(c.lay.TP, 1)}
	arch := in.Model.Global.Architecture
	if ec != nil {
		if err := v0_35.CheckEngramSharing(arch, ec.DPSharedMemory); err != nil {
			return plan.EngramPlacement{}, err
		}
		if ec.CPUOffload != nil {
			p.Host = *ec.CPUOffload
		}
	}
	// FlashEmbedding assigns whole hash heads to TP ranks within each replica
	// (vllm/models/hy_v4_flash/common/engram.py:92-102,200-215@3b3ffc97).
	if v0_35.IsFlashEngram(arch) {
		if heads > 0 && p.Shards > heads {
			return plan.EngramPlacement{}, fmt.Errorf("parallel.tp %d with %d hash heads: Engram requires at least one complete hash head per TP rank", p.Shards, heads)
		}
		return p, nil
	}
	dp := max(c.lay.DP, 1)
	shared := p.Host && dp > 1
	if ec != nil && ec.UseTHP != nil && *ec.UseTHP {
		shared = false
	}
	if ec != nil && ec.DPSharedMemory != nil {
		shared = *ec.DPSharedMemory
	}
	local := c.pool.Parallel.DPLocal
	if local <= 0 {
		local = dp
	}
	if !shared && local > 1 {
		p.Shards *= local
	}
	return p, nil
}

// expertsKernel names the kernel the routed experts' grouped GEMMs run on, in the plan's words,
// where the lowering knows it: block-FP8 experts on an SM90 part. vLLM orders the FP8
// MoE backends and, for 128-block FP8 weights on SM90, moves Triton to the front at
// expert-parallel width 1 and FlashInfer's CUTLASS experts above it
// (model_executor/layers/fused_moe/oracle/fp8.py:85-136@3b3ffc97); a stated moe_backend is
// taken as stated (:288-312, 476-490@3b3ffc97). A stated backend outside those two is named by its own word, and
// the cost model prices it by weight format and records that. Any other format or part states
// none.
func expertsKernel(g *model.Graph, c *lowerContext, stated string) (plan.KernelImpl, error) {
	if trtllmMXFP4Experts(g, c, stated) {
		return plan.ExpertsFlashInferTRTLLMMXFP4, nil
	}
	if name, ok := statedMXExperts(g, c, stated); ok {
		return plan.KernelImpl{Library: name}, nil
	}
	if !c.hopper() || stackRoutedExperts(g) == 0 || !blockFP8Experts(g) {
		return plan.KernelImpl{}, nil
	}
	// The engine normalises the name before it validates it (vllm/config/kernel.py
	// _normalize_moe_backend): lower case, dashes as underscores.
	backend := strings.ReplaceAll(strings.ToLower(stated), "-", "_")
	if backend == "" || backend == "auto" {
		backend = "triton"
		if c.lay.ExpertWidth > 1 {
			backend = "flashinfer_cutlass"
		}
	}
	// The build the release runs, from its kernel table (kernel_impls.json): the coefficient
	// lookup binds the routed term's ramp to it (VAL-8). A part the table does not cover states
	// the kernel unidentified, and the cost model reads no keyed entry for it.
	var member, library, variant string
	switch backend {
	case "triton":
		member, library, variant = "TRITON", "vllm-csrc", plan.ExpertsTriton.Variant
	case "flashinfer_cutlass":
		member, library, variant = "FLASHINFER_CUTLASS", plan.ExpertsFlashInferCutlass.Library, plan.ExpertsFlashInferCutlass.Variant
	default:
		return plan.KernelImpl{Library: backend}, nil
	}
	major, minor := capability(c.chip)
	return blisvllm.Implementation(plan.PrimMoEGroupedGEMM, blisvllm.MoESelection("fp8", member), library, variant, major, minor)
}

// statedMXExperts names the experts kernel a run states with moe_backend for microscaled (MXFP8 or MXFP4)
// routed experts on a compute-capability-10 part, where the registry has no grouped ramp for it: Marlin,
// DeepGEMM and the rest. The plan carries the name, so the cost model records that the routed term is priced
// by its weight format and not by the kernel the engine runs; unstated, the Result priced a Marlin or
// DeepGEMM run as FlashInfer TRT-LLM without saying so. A TRT-LLM backend is left unstated: its class is what
// the weight format's ramp prices (and the MXFP4 form is stated by trtllmMXFP4Experts).
func statedMXExperts(g *model.Graph, c *lowerContext, stated string) (string, bool) {
	backend := strings.ReplaceAll(strings.ToLower(stated), "-", "_")
	if backend == "" || backend == "auto" || strings.Contains(backend, "trtllm") {
		return "", false
	}
	if major, _ := capability(c.chip); major != 10 || stackRoutedExperts(g) == 0 {
		return "", false
	}
	found := false
	for _, lk := range stackKinds(g.LayerKinds, g.Stack) {
		for _, n := range lk.Nodes {
			if n.Op != model.OpGroupedGEMM || n.TopK <= 0 || n.IsSharedExpert() {
				continue
			}
			d := n.WeightDType
			if d == "" {
				d = g.Global.WeightDType
			}
			mxfp8 := d == model.DTypeFP8 && g.Global.WeightScale != nil && g.Global.WeightScale.Elements == 32
			if !mxfp8 && d != model.DTypeMXFP4 {
				return "", false
			}
			found = true
		}
	}
	return backend, found
}

// trtllmMXFP4Experts reports whether vLLM runs the routed experts of this model on FlashInfer's TRT-LLM
// routed MoE with MXFP4 weights and MXFP8 activations (TrtLlmMxfp4ExpertsModular, which wraps
// trtllm_fp4_block_scale_routed_moe: experts/trtllm_mxfp4_moe.py:288-511@3b3ffc97). A DeepSeek-V4 family
// checkpoint with MXFP4 experts is served by Mxfp4MoEMethod, whose backend selection
// (select_deepseek_v4_mxfp4_moe_backend, oracle/mxfp4.py:895-972@3b3ffc97) takes the first of
// FLASHINFER_TRTLLM_MXFP4_MXFP8, DEEPGEMM_MXFP4, MARLIN, BATCHED_MARLIN, HUMMING
// (_get_priority_backends, :501-526) the part supports; the TRT-LLM one supports a compute-capability-10
// family part with FlashInfer (_supports_current_device, trtllm_mxfp4_moe.py:123-125@3b3ffc97). A stated
// moe_backend is honoured as stated (:913-940, map_mxfp4_backend :408-459@3b3ffc97): "flashinfer_trtllm" and "flashinfer_trtllm_afp8" name it (the BF16
// variant is gated to SM90), any other names another kernel, which the plan then leaves unstated. gpt-oss
// has its own method and priority list (GptOssMxfp4MoEMethod, BF16 activations first) and is not stated here.
func trtllmMXFP4Experts(g *model.Graph, c *lowerContext, stated string) bool {
	if major, _ := capability(c.chip); major != 10 || !deepseekV4Family(g) || stackRoutedExperts(g) == 0 {
		return false
	}
	switch strings.ReplaceAll(strings.ToLower(stated), "-", "_") {
	case "", "auto", "flashinfer_trtllm", "flashinfer_trtllm_afp8":
	default:
		return false
	}
	found := false
	for _, lk := range stackKinds(g.LayerKinds, g.Stack) {
		for _, n := range lk.Nodes {
			if n.Op != model.OpGroupedGEMM || n.TopK <= 0 || n.IsSharedExpert() {
				continue
			}
			d := n.WeightDType
			if d == "" {
				d = g.Global.WeightDType
			}
			if d != model.DTypeMXFP4 {
				return false
			}
			found = true
		}
	}
	return found
}

// sparseMLAKernels states, for each layer whose primary attention is a sparse MLA run by
// FLASHINFER_MLA_SPARSE_SM90, the kernel that backend runs for the prefill and for the decode: its
// FlashInferMLASparseSM90Impl builds a BatchMLAPagedAttentionWrapper with backend="fa3"
// (v1/attention/backends/mla/flashinfer_mla_sparse_sm90.py:297-305@3b3ffc97) and is supported on
// compute capability 9.x (:201-202). The registry keys the GLM-5.3 sparse-MLA family to that build
// (VAL-8), so without the statement the cost model reads no entry of it. The stage of a layer is
// the pipeline partition's, which the lowering does not compute: at pipeline width above 1 nothing is
// stated (the family is then not read, as before), and the lowering says so. No other sparse-MLA
// backend has a registry family keyed to its kernel, so none is stated. The draft model's layers
// (DraftLayers) are not stated either. The decode is always this kernel (forward_mqa); a prefill of at most
// the top-k tokens is dense multi-head attention in vLLM, which the pool names (kernelmodel
// sparseMLAPrefillSubstitution) because the plan states the primitive for the pool, not for a step.
func sparseMLAKernels(g *model.Graph, c *lowerContext, pp int, backend string, note func(name, value, reason string)) ([]plan.LoweredLayer, error) {
	major, minor := capability(c.chip)
	if backend != backendFlashInferSM90 || major != 9 {
		return nil, nil
	}
	if pp > 1 {
		note("sparse_mla_kernel", "unstated",
			"the pipeline stage of each layer is not computed here, so at pipeline-parallel width above 1 the "+
				"sparse-MLA kernel is not stated and no coefficient keyed to it is read")
		return nil, nil
	}
	byID := map[string]model.LayerKind{}
	for _, lk := range g.LayerKinds {
		byID[lk.ID] = lk
	}
	var out []plan.LoweredLayer
	for i, id := range g.Stack.Expand() {
		sparse := false
		for _, n := range byID[id].Nodes {
			if n.Op == model.OpAttention && n.ReadsEngineKV() {
				sparse = n.AttentionKind == model.AttentionSparseMLA
				break
			}
		}
		if !sparse {
			continue
		}
		for _, prim := range []plan.Primitive{plan.PrimAttentionPrefill, plan.PrimAttentionDecode} {
			k, err := blisvllm.Implementation(prim, blisvllm.AttentionSelection(backend), "flashinfer",
				"BatchMLAPagedAttentionWrapper[fa3]", major, minor)
			if err != nil {
				return nil, err
			}
			out = append(out, plan.LoweredLayer{Layer: i, Primitive: prim, KernelImpl: k})
		}
	}
	if len(out) > 0 {
		note("sparse_mla_kernel", out[0].KernelImpl.Library+" "+out[0].KernelImpl.Variant,
			"the kernel FlashInferMLASparseSM90Impl runs for the prefill and the decode of each sparse-MLA layer; the "+
				"registry's GLM-5.3 family is keyed to its build")
	}
	return out, nil
}

// capability is the chip's compute capability, major and minor; 0, 0 when it states none.
func capability(chip hardware.Chip) (int, int) {
	major, ok := chip.CapabilityMajor()
	if !ok {
		return 0, 0
	}
	_, m, _ := strings.Cut(chip.ComputeCapability, ".")
	minor, _ := strconv.Atoi(m)
	return major, minor
}

// blockFP8Experts reports whether every routed expert of the stack stores block-scaled FP8 weights:
// FP8 whose scale is not the 32-element microscaling one (MXFP8 runs another family of kernels).
func blockFP8Experts(g *model.Graph) bool {
	if routedExpertFormat(g) == fp8Channel {
		return false
	}
	found := false
	for _, lk := range stackKinds(g.LayerKinds, g.Stack) {
		for _, n := range lk.Nodes {
			if n.Op != model.OpGroupedGEMM || n.TopK <= 0 || n.IsSharedExpert() {
				continue
			}
			d := n.WeightDType
			if d == "" {
				d = g.Global.WeightDType
			}
			if d != model.DTypeFP8 || (g.Global.WeightScale != nil && g.Global.WeightScale.Elements == 32) {
				return false
			}
			found = true
		}
	}
	return found
}

// resolvedAll2AllBackend is the backend the engine runs for the stated one beside the stated MoE
// backend. A pack that knows the binding to passthrough beside a self-communicating MoE backend
// (core/rulepack/pack ResolvedAll2AllBackend) applies it; any other rules value gives the effective backend.
func resolvedAll2AllBackend(r enginefacts.EngineRules, backend, moeBackend string) string {
	if b, ok := r.(interface {
		ResolvedAll2AllBackend(backend, moeBackend string) string
	}); ok {
		return b.ResolvedAll2AllBackend(backend, moeBackend)
	}
	return r.EffectiveAll2AllBackend(backend)
}

// autoResolved reports whether the release's rules resolve all2all_backend "auto" against the
// platform and the model (core/rulepack/pack ResolvedAll2AllBackendFor: _resolve_all2all_backend and
// _maybe_fall_back_from_auto_one_sided_all2all, vllm/config/parallel.py:105-168,
// vllm/config/vllm.py:1195-1211@3b3ffc97), so the backend resolvedAll2AllBackendIn gives is the one
// that runs.
func autoResolved(in Input) bool {
	_, ok := in.Rules.(interface {
		ResolvedAll2AllBackendFor(backend, moeBackend string, d pack.All2AllDeployment) (string, string)
	})
	return ok
}

// resolvedAll2AllBackendIn is the backend the engine runs for the pool's stated all2all_backend
// beside its MoE backend, in the pool's deployment: a pack that resolves "auto" against the
// platform and the model (core/rulepack/pack ResolvedAll2AllBackendFor) answers with the
// deployment it reads; any other rules value gives resolvedAll2AllBackend's answer. The second
// value is vLLM's reason when "auto" fell back from the one-sided backend.
func resolvedAll2AllBackendIn(in Input, c *lowerContext, eng vllmsettings.Settings) (string, string) {
	r, ok := in.Rules.(interface {
		ResolvedAll2AllBackendFor(backend, moeBackend string, d pack.All2AllDeployment) (string, string)
	})
	if !ok {
		return resolvedAll2AllBackend(in.Rules, eng.All2AllBackend, eng.MoEBackend), ""
	}
	pl := c.pool.Parallel
	d := pack.All2AllDeployment{
		ExpertParallel:    pl.EnableExpertParallel,
		ComputeCapability: c.chip.ComputeCapability,
		HostCPU:           c.chip.HostCPU,
		OneNode:           oneNodeLaunch(pl, c.lay.GPUsPerNode),
		LoRA:              len(in.Deployment.Adapters) > 0,
		MoEBackend:        eng.MoEBackend,
		// VLLM_BATCH_INVARIANT is not a variable the engine block accepts (fields.json: not
		// modelled), so it is unset. The speculative config states no moe_backend: "auto".
		Model: oneSidedModel(in.Model, eng),
	}
	if in.Draft != nil {
		dm := oneSidedModel(in.Draft, vllmsettings.Settings{})
		d.Draft = &dm
	}
	return r.ResolvedAll2AllBackendFor(eng.All2AllBackend, eng.MoEBackend, d)
}

// oneNodeLaunch is _prefers_one_sided_all2all's HGX launch condition (vllm/config/parallel.py:
// 119-126@3b3ffc97): nnodes 1 and data_parallel_size_local 0 or data_parallel_size, with vLLM's
// own executor (mp: a deployment here states no other). One engine's world fits one node, and every
// data-parallel rank is local: an unstated dp_local is data_parallel_size (vllm/engine/
// arg_utils.py:2586-2587@3b3ffc97), and external load balancing launches each rank alone
// (data_parallel_size_local 1).
func oneNodeLaunch(pl deployment.Parallelism, gpusPerNode int) bool {
	world := max(pl.TP, 1) * max(pl.PP, 1) * max(pl.DP, 1) * max(pl.PCP, 1)
	if gpusPerNode > 0 && world > gpusPerNode {
		return false
	}
	if pl.DP > 1 && pl.DataParallelLoadBalancing.Mode() == deployment.DPLBExternal {
		return false
	}
	return pl.DPLocal == 0 || pl.DPLocal == pl.DP
}

// oneSidedModel is what _one_sided_model_unsupported_reason reads of graph g served with eng:
// the routed experts' count and top_k, whether they differ between MoE layers, and
// model_config.quantization as _verify_quantization settles it (vllm/config/model.py:
// 1475-1567@3b3ffc97): the checkpoint's own method where the quantization registry covers it
// (core/quantization), else the stated --quantization ("online" for an online recipe), else the
// checkpoint's quant_method, with a ModelOpt checkpoint of NVFP4 experts as modelopt_fp4
// (ModelOptNvFp4Config.override_quantization_method).
//
// APPROXIMATIONS: vLLM finds heterogeneous MoE layers only in hf_text_config.block_configs; the
// graph's MoE layers stand for them. weight_block_size [128, 128] is read as a 128 x 128 block
// scale (16384 elements a scale). model_config.dtype is the graph's weight dtype. A stated
// "nvfp4", which vLLM does not name, is read as modelopt_fp4.
func oneSidedModel(g *model.Graph, eng vllmsettings.Settings) pack.OneSidedModel {
	var m pack.OneSidedModel
	if g == nil {
		return m
	}
	type shape struct{ experts, topK int }
	shapes := map[shape]bool{}
	nvfp4Experts := false
	for _, lk := range stackKinds(g.LayerKinds, g.Stack) {
		for _, n := range lk.Nodes {
			if n.Op != model.OpGroupedGEMM || n.TopK <= 0 || n.IsSharedExpert() {
				continue
			}
			shapes[shape{n.Experts, n.TopK}] = true
			m.Experts, m.TopK = n.Experts, n.TopK
			if n.WeightDType == model.DTypeNVFP4 {
				nvfp4Experts = true
			}
		}
	}
	m.MoE = len(shapes) > 0
	m.HeterogeneousMoE = len(shapes) > 1
	m.DType = string(g.Global.WeightDType)
	switch {
	case eng.ServedWeights != nil:
		if low, err := quantization.Lower(g.DerivedFrom.SHA256, ""); err == nil && low != nil {
			m.Quantization = low.Method
		}
	case eng.Quantization == "nvfp4":
		// Not a vLLM method name at the pin: the AISimulate scenarios state it for a ModelOpt NVFP4
		// checkpoint, which the lowering prices as modelopt_fp4 (v031.go), and so it is read here.
		m.Quantization = "modelopt_fp4"
	case eng.Quantization != "":
		m.Quantization = eng.Quantization
	default:
		m.Quantization = g.Global.QuantMethod
		if m.Quantization == "modelopt" && nvfp4Experts {
			m.Quantization = "modelopt_fp4"
		}
	}
	m.FP8Block128 = g.Global.WeightScale != nil && g.Global.WeightScale.Elements == 128*128
	return m
}

// refuseAll2AllBinding refuses what bind_passthrough_all2all_backend refuses: the pack's own
// statement of it, the one its rule uses (core/rulepack/pack All2AllBindingRefusal), since a caller
// can reach the lowering without the rules pack's Check. A release whose pack does not know the
// binding refuses nothing here.
func refuseAll2AllBinding(r enginefacts.EngineRules, backend, moeBackend string) error {
	b, ok := r.(interface {
		All2AllBindingRefusal(backend, moeBackend string) string
	})
	if !ok {
		return nil
	}
	if msg := b.All2AllBindingRefusal(backend, moeBackend); msg != "" {
		return errors.New(msg)
	}
	return nil
}

// dispatchKernel names the all-to-all kernel an MoE dispatch backend runs, in the plan's words:
// none for the gather-and-scatter dispatches, DeepEP's three by their own names, and any other
// by its library.
func dispatchKernel(backend string) plan.KernelImpl {
	switch backend {
	case "", "naive", "allgather_reducescatter", "passthrough":
		// passthrough runs no framework all-to-all: the MoE backend dispatches and combines
		// itself (vllm/config/parallel.py:365-367@3b3ffc97).
		return plan.KernelImpl{}
	case "deepep_high_throughput":
		return plan.DispatchDeepEPHighThroughput
	case "deepep_low_latency":
		return plan.DispatchDeepEPLowLatency
	case "deepep_v2":
		return plan.DispatchDeepEPV2
	}
	return plan.KernelImpl{Library: backend}
}

// megaMoEDispatch is the dispatch a self-communicating MoE backend runs when vLLM binds the all2all
// backend to passthrough (bind_passthrough_all2all_backend, vllm/config/kernel.py:223-257@3b3ffc97):
// FlashInfer's MoE-EP megakernels, flashinfer_moe_ep_cutedsl and flashinfer_moe_ep_mega_deep_gemm
// (FLASHINFER_MOE_EP_BACKENDS), each one kernel that sends every token's hidden state to the ranks
// holding its top-k experts and returns their outputs over the expert-parallel group
// (FlashInferMoeEp, vllm/model_executor/layers/fused_moe/flashinfer_moe_ep.py:409-447,
// 610-631@3b3ffc97: its FleetParams take the experts, the tokens a rank holds and the hidden size,
// and its call takes the top-k ids and weights). passthrough runs no framework all-to-all, so the plan
// names the megakernel as the dispatch: where the layout dispatches (moeDispatches) the cost model
// prices it as a routed all-to-all over top-k bytes, as it prices a dispatch kernel the registry
// measures nothing for (generic routed all-to-all, recorded), rather than as the gather-and-scatter
// pair a plan with no dispatch kernel gets. No overlap of the communication with the GEMMs is
// credited.
func megaMoEDispatch(moeBackend string) plan.KernelImpl {
	switch b := strings.ReplaceAll(strings.ToLower(moeBackend), "-", "_"); b {
	case "flashinfer_moe_ep_cutedsl", "flashinfer_moe_ep_mega_deep_gemm":
		return plan.KernelImpl{Library: b}
	}
	return plan.KernelImpl{}
}

// refuseV4PCP refuses prefill-context parallelism where vLLM 3b3ffc97 refuses it on DeepSeek V4 and
// V4.1 (vLLM fa75d3456d added V4.1's):
//   - V4's sparse attention backends declare no PCP support, so the engine's assertion stops it
//     (check_attention_cp_compatibility, vllm/v1/worker/cp_utils.py:31-36@3b3ffc97;
//     vllm/models/deepseek_v4/nvidia/flashmla.py:46-52@3b3ffc97, no supports_pcp).
//   - V4.1 on SM80 runs its own kernels and takes no PCP
//     (vllm/models/deepseek_v41/nvidia/model.py:237-245@3b3ffc97).
//   - V4.1 under PCP runs the FlashMLA sparse layer, whose backends support PCP
//     (model.py:249-259@3b3ffc97; deepseek_v41/sparse_mla.py:272-274@3b3ffc97, nvidia/flashmla.py:57-60@3b3ffc97), and
//     refuses any other stated attention backend.
//   - V4.1 PCP needs dcp 1, no micro-batching, no KV transfer, no MegaMoE backend, and a drafter,
//     if any, of fixed-length DSpark at pp 1 (model.py:862-885@3b3ffc97). Its last condition, prefix
//     caching with SWA bounded replay, is kernelmodel's (decoderReplayOf), which reads the replay.
func refuseV4PCP(in Input, eng vllmsettings.Settings, family int) error {
	arch := in.Model.Global.Architecture
	pool := in.Deployment.Pools[in.PoolIndex]
	pcp := pool.Parallel.PCP
	if arch != enginefacts.ArchDeepseekV41 {
		return fmt.Errorf("prefill-context parallelism (pcp %d) on %s: its sparse attention "+
			"backends do not support PCP, and vLLM refuses it at startup (vllm/v1/worker/cp_utils.py:31-36@3b3ffc97)",
			pcp, arch)
	}
	if family == 8 {
		return fmt.Errorf("prefill-context parallelism (pcp %d) on %s on SM80: \"DeepSeek-V4.1 on SM80 runs its own "+
			"sparse-MLA kernels: it takes no attention backend choice and no prefill context parallelism\" "+
			"(vllm/models/deepseek_v41/nvidia/model.py:237-245@3b3ffc97)", pcp, arch)
	}
	switch strings.ToUpper(eng.AttentionBackend) {
	case "", "FLASHMLA_SPARSE", "FLASHMLA_SPARSE_DSV4", "FLASHMLA_SPARSE_DSV41":
	default:
		return fmt.Errorf("prefill-context parallelism (pcp %d) on %s with attention_backend %s: \"DeepSeek-V4.1 PCP "+
			"requires FlashMLA sparse attention\" (vllm/models/deepseek_v41/nvidia/model.py:249-257@3b3ffc97)",
			pcp, arch, eng.AttentionBackend)
	}
	sp := eng.Speculative
	var why string
	switch {
	case pool.Parallel.DCP > 1:
		why = fmt.Sprintf("dcp %d", pool.Parallel.DCP)
	case eng.DBO != nil && eng.DBO.Enabled:
		why = "micro-batching"
	case in.Deployment.PoolPDTransfer(in.PoolIndex) != nil || in.Deployment.PoolOffload(in.PoolIndex) != nil:
		why = "a KV transfer connector"
	case in.Rules.MegaMoEBackend(eng.MoEBackend):
		why = "moe_backend " + eng.MoEBackend
	case sp != nil && sp.NumSpecTokens > 0 && (pool.Parallel.PP > 1 || sp.Method != "dspark" || sp.EnableAdaptiveVerification):
		why = "speculative decoding other than fixed-length DSpark at pp 1"
	default:
		return nil
	}
	return fmt.Errorf("prefill-context parallelism (pcp %d) on %s with %s: \"DeepSeek-V4.1 PCP currently requires DCP=1, "+
		"with no microbatching, KV transfer, or MegaMoE. Speculative decoding requires fixed-length DSpark with PP=1\" "+
		"(vllm/models/deepseek_v41/nvidia/model.py:862-885@3b3ffc97)", pcp, arch, why)
}

// refuseV4Layouts refuses the DeepSeek-V4-family layouts vLLM refuses at startup,
// which no field validation catches and which would otherwise price as a deployment that
// runs.
//
//   - V4.1's packed attention serves only fp8 caches: a cache dtype that resolves to neither
//     packed record is a ValueError ("DeepseekV4 packed KV layouts only support fp8
//     kv-cache", vllm/models/deepseek_v41/attention.py:245-253@3b3ffc97).
//   - A mega-MoE backend needs expert parallelism ("DeepSeek V4 MegaMoE currently requires
//     expert parallel", vllm/models/deepseek_v41/nvidia/model.py:891-898@3b3ffc97; the V4 model
//     is the same, vllm/models/deepseek_v4/nvidia/model.py:870@3b3ffc97).
//   - V4.1 with Engram layers refuses dual-batch overlap ("DeepseekV41ForCausalLM Engram does not
//     support DBO or microbatching", vllm/config/vllm.py:1609-1622@3b3ffc97).
//   - V4.1 refuses MTP drafting: its drafter is DSpark (the rules pack's
//     deepseek-v41-refuses-mtp).
func refuseV4Layouts(in Input, grafted []model.LayerKind, eng vllmsettings.Settings, cacheDType string) error {
	arch := in.Model.Global.Architecture
	if arch != enginefacts.ArchDeepseekV4 && arch != enginefacts.ArchDeepseekV41 {
		return nil
	}
	pool := in.Deployment.Pools[in.PoolIndex]
	family, _ := in.Chip.CapabilityMajor()
	if in.Rules.MegaMoEBackend(eng.MoEBackend) {
		if !pool.Parallel.EnableExpertParallel {
			return fmt.Errorf("moe_backend %q on %s needs expert parallelism: vLLM "+
				"refuses mega-MoE without it", eng.MoEBackend, arch)
		}
		switch family {
		case 10:
		case 9:
			// At the pin the mega-MoE kernels also run on SM90 (capability 9.0) for MXFP4 and
			// block-FP8 experts: DeepGEMM's (check_deep_gemm_mega_moe_supported,
			// vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:213-241@3b3ffc97) and
			// FlashInfer's CuTeDSL one (_FORMAT_CAPABILITIES,
			// vllm/model_executor/layers/fused_moe/flashinfer_moe_ep.py:51-61@3b3ffc97). No
			// coefficient prices an SM90 mega-MoE kernel, so BLIS refuses it rather than price
			// it as another kernel.
			return fmt.Errorf("moe_backend %q on %s (SM90): vLLM runs a mega-MoE kernel here for MXFP4 and "+
				"block-FP8 experts (vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:226-236@3b3ffc97, "+
				"flashinfer_moe_ep.py:51-61@3b3ffc97), and no coefficient prices an SM90 mega-MoE kernel, so "+
				"BLIS does not model it (https://github.com/inference-sim/inference-sim/issues/2889)",
				eng.MoEBackend, in.Chip.Name)
		default:
			return fmt.Errorf("moe_backend %q on %s needs an SM90 or SM100 part: \"DeepGEMM MegaMoE "+
				"requires SM90 or SM100 GPUs\" (vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:234@3b3ffc97)",
				eng.MoEBackend, in.Chip.Name)
		}
	}
	if pool.Parallel.PCP > 1 {
		if err := refuseV4PCP(in, eng, family); err != nil {
			return err
		}
	}
	// Nor does the family's attention implement decode-context sharding.
	if pool.Parallel.DCP > 1 {
		return fmt.Errorf("decode-context parallelism (dcp %d) on %s: its attention "+
			"implements no DCP sharding, and its window cache asserts dcp_world_size == 1",
			pool.Parallel.DCP, arch)
	}
	if arch != enginefacts.ArchDeepseekV41 {
		return nil
	}

	if family == 9 && cacheDType == "nvfp4_ds_mla" {
		return fmt.Errorf("cache_dtype nvfp4_ds_mla on %s on SM90: \"nvfp4_ds_mla needs the "+
			"V4.1 KV records, which FlashMLA decodes only on SM100\" "+
			"(vllm/models/deepseek_v41/attention.py:513-517)", arch)
	}
	if (family == 9 || family == 10) && !strings.HasSuffix(cacheDType, "_ds_mla") {
		return fmt.Errorf("cache_dtype %q on %s: its packed attention serves only fp8 "+
			"caches, as fp8_ds_mla or nvfp4_ds_mla, and vLLM refuses any other",
			eng.CacheDType, arch)
	}
	if s := eng.Speculative; s != nil && s.NumSpecTokens > 0 &&
		strings.Contains(strings.ToLower(s.Method), "mtp") {
		return fmt.Errorf("speculative method %q on %s: its drafter is DSpark, and vLLM "+
			"refuses MTP for it (the rules pack's deepseek-v41-refuses-mtp)", s.Method, arch)
	}
	if d := eng.DBO; d != nil && d.Enabled && kindsHaveEngram(grafted) {
		return fmt.Errorf("dual-batch overlap on %s with Engram layers: vLLM "+
			"refuses it at startup (vllm/config/vllm.py:1609-1622@3b3ffc97)", arch)
	}
	return nil
}

// stackKinds is the layer kinds of a stack in first-use order, as the plan builder walks them.
func stackKinds(kinds []model.LayerKind, st model.Stack) []model.LayerKind {
	byID := map[string]model.LayerKind{}
	for _, lk := range kinds {
		byID[lk.ID] = lk
	}
	seen := map[string]bool{}
	var out []model.LayerKind
	for _, id := range st.Expand() {
		if !seen[id] {
			seen[id] = true
			out = append(out, byID[id])
		}
	}
	return out
}

// stackHasRecurrent reports whether the target stack has a recurrent layer.
func stackHasRecurrent(g *model.Graph) bool {
	for _, lk := range stackKinds(g.LayerKinds, g.Stack) {
		for _, n := range lk.Nodes {
			if n.Op == model.OpRecurrentUpdate {
				return true
			}
		}
	}
	return false
}

// stackPrimaryAttentions is each target layer kind's primary attention: its first attention
// node that reads the engine's KV cache. A kind with none is left out.
func stackPrimaryAttentions(g *model.Graph) []model.Node {
	var out []model.Node
	for _, lk := range stackKinds(g.LayerKinds, g.Stack) {
		for _, n := range lk.Nodes {
			if n.Op == model.OpAttention && n.ReadsEngineKV() {
				out = append(out, n)
				break
			}
		}
	}
	return out
}

// stackRoutedExperts is the routed expert count of the target stack's widest routed layer.
func stackRoutedExperts(g *model.Graph) int {
	experts := 0
	for _, lk := range stackKinds(g.LayerKinds, g.Stack) {
		for _, n := range lk.Nodes {
			if n.Op == model.OpGroupedGEMM && n.TopK > 0 {
				experts = max(experts, n.Experts)
			}
		}
	}
	return experts
}

// engramHeads returns the smallest hash-head count of the Engram lookups a step
// runs, or zero for none. A lookup reads one row per head per token.
func engramHeads(g *model.Graph, sp *model.Speculator, spKinds []model.LayerKind, speculating bool) int {
	groups := [][]model.Node{g.Head, g.Embedding}
	for _, lk := range stackKinds(g.LayerKinds, g.Stack) {
		groups = append(groups, lk.Nodes)
	}
	if sp != nil && speculating {
		for _, lk := range stackKinds(spKinds, sp.Stack) {
			groups = append(groups, lk.Nodes)
		}
		if sp.ContextStack != nil {
			for _, lk := range stackKinds(spKinds, *sp.ContextStack) {
				groups = append(groups, lk.Nodes)
			}
		}
		groups = append(groups, sp.Embedding, sp.Head, sp.SequentialHead)
	}
	heads := 0
	for _, nodes := range groups {
		for _, n := range nodes {
			if n.Op == model.OpGather && n.ResidencyControl == model.ResidencyEngramCPUOffload &&
				!n.ResidentOnly && (heads == 0 || n.RowsPerToken < heads) {
				heads = n.RowsPerToken
			}
		}
	}
	return heads
}

// kindsHaveEngram reports whether any of the layer kinds runs an Engram lookup.
func kindsHaveEngram(kinds []model.LayerKind) bool {
	for _, lk := range kinds {
		for _, n := range lk.Nodes {
			if n.Op == model.OpGather && n.ResidencyControl == model.ResidencyEngramCPUOffload {
				return true
			}
		}
	}
	return false
}
