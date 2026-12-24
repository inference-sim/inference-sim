package plan

import (
	"fmt"
	"slices"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/units"
)

// The settings an engine resolves that the cost model prices, stated in neutral words (design
// §6.1, SUB-6). The engine's lowering works out each one from its own settings and defaults, and
// the cost model prices what the plan says: it applies no default and reads no engine setting.
// Each field's zero value is stated in its comment.

// BatchLimits is the most one step may schedule, as the engine resolved it. Zero is not stated:
// the cost model refuses to price a term that needs a limit the plan leaves out.
type BatchLimits struct {
	// Requests is the most requests one step may hold.
	Requests int
	// Tokens is the most tokens one step may schedule.
	Tokens units.Tokens
}

// WeightLayout is the format each class of a checkpoint's weights is served in, in the catalog's
// dtype words (model.DType: bf16, fp8, nvfp4, ...). A class the model does not have is empty.
type WeightLayout struct {
	// Linear is the format of every dense projection and of the shared experts.
	Linear string
	// LinearScaleElements is how many weights share one resident scale byte (32 for MXFP8); zero
	// for none.
	LinearScaleElements int
	// RoutedExperts is the format of the routed experts.
	RoutedExperts string
	// Router is the format of the router, the GEMM with one row per routed expert.
	Router string
	// Head is the format of the output head.
	Head string
	// Embedding is the format of the token embedding table.
	Embedding string
}

// CacheFormat is how the engine stores KV and recurrent state, as its attention backends
// allocate it.
type CacheFormat struct {
	// Record is the key the catalog's cache records are looked up by (model.Cache.EntryBytes):
	// the format the KV cache is stored in, as the engine's attention backend resolves it. "" is
	// the model's own format.
	Record string
	// ElementBytes is the bytes of one KV element of a layer whose caches the catalog does not
	// state; 0 is not stated.
	ElementBytes float64
	// SlidingWindowElementBytes is the bytes of one KV element of a sliding-window layer where the
	// engine stores it at another width than ElementBytes: vLLM's kv_cache_dtype_skip_layers
	// sliding_window keeps those layers at the model dtype under a quantized cache. 0 is
	// ElementBytes.
	SlidingWindowElementBytes float64
	// LatentCellBytes is the bytes one token of a latent-attention layer takes when the backend
	// packs the latent and its scales into one cell; 0 when the per-element width applies.
	LatentCellBytes float64
	// StateElementBytes is the bytes of one element of a recurrent layer's state; 0 is not
	// stated.
	StateElementBytes float64
	// Recurrent is how many states a recurrent layer keeps for a request.
	Recurrent RecurrentStates
	// TrackingSlots is, under RecurrentTracked, how many slots beside its working slot a request
	// holds to snapshot its state for the prefix cache; it is 0 under every other word.
	TrackingSlots int
	// WindowHolds states, for each window ring the pool's graph names (model.WindowRings), how many
	// pages one request holds in it, in the cases the cost model reads without a request in hand.
	// How many pages an engine lets a request hold is its KV manager's rule (X3), so the cost model
	// reads the count and derives none (SUB-6). A ring with no entry is refused.
	WindowHolds []WindowHold
	// Paging states the page the engine's attention backends give each cache the model's graph names
	// that they fix the page of, by the cache's name: its tokens and the alignment its page's bytes
	// round up to (SUB-15). A cache with no entry takes the engine's block size and no padding.
	Paging []CachePaging
	// BlockStrideAlignment is the least common multiple of the block-stride alignments the
	// engine's KV cache specs state, which the graph does not carry: a block-outermost pool's
	// block rounds up to a multiple of it. 0 or 1 is none.
	BlockStrideAlignment int
}

// CachePaging is the page of one owned cache of the pool's model graph.
type CachePaging struct {
	// Cache is the cache's name in the graph.
	Cache string
	// BlockSize is the tokens one page holds, and PageAlignment the byte multiple a page's size
	// rounds up to; zero is the engine's block size, and no padding.
	BlockSize, PageAlignment int
}

// WindowHold is the pages one request holds in one window ring (a window of Window tokens in
// pages of Block tokens, zero for the engine's block), where the request's context reaches the
// engine's maximum model length.
type WindowHold struct {
	Window, Block int
	// Steady is the pages of a decoding request: one token plus every drafted token in flight. A
	// ring that holds none is refused, because its bytes would be free.
	Steady int
	// Admission is the pages the engine reserves at admission, for the most tokens in flight at
	// once, with no tokens retained for a drafter. AdmissionRetained is the same where the
	// deployment speculates and the drafter retains tokens.
	Admission, AdmissionRetained int
}

// RecurrentStates is how many states a recurrent layer keeps for one request.
type RecurrentStates string

const (
	// RecurrentLatest keeps the latest state only, so a cached prefix cannot resume it.
	RecurrentLatest RecurrentStates = ""
	// RecurrentPageAligned keeps one state at the end of each full KV page, so a prefix that
	// ends on a page boundary resumes from it.
	RecurrentPageAligned RecurrentStates = "page_aligned"
	// RecurrentEveryPage keeps a state for every KV page, so the state grows with the context.
	RecurrentEveryPage RecurrentStates = "every_page"
	// RecurrentTracked keeps a working state and TrackingSlots more a request holds beside it to
	// snapshot the state at intervals of the engine's own, so a cached prefix resumes from a
	// snapshot. SGLang's mamba radix cache with the extra_buffer strategy holds two such slots
	// with the overlap schedule and one without it or with extra_buffer_lazy
	// (get_mamba_tracking_slots, mem_cache/allocation_sizing.py:11-19@297e54fd).
	RecurrentTracked RecurrentStates = "tracked"
)

// Valid reports whether r is a known word.
func (r RecurrentStates) Valid() bool {
	return r == RecurrentLatest || r == RecurrentPageAligned || r == RecurrentEveryPage || r == RecurrentTracked
}

// MoEPlan is how the engine runs a mixture-of-experts layer.
type MoEPlan struct {
	// Dispatch is the all-to-all kernel that moves tokens to their experts and back, when one
	// runs; the zero value is none, the experts then running on gathered or replicated tokens.
	Dispatch KernelImpl
	// Experts is the kernel the engine runs the routed experts' grouped GEMMs with, as its MoE
	// backend selection resolves it (a stated backend, or the engine's own choice for the weight
	// format, part and parallelism), with the build it runs where the engine's kernel table
	// identifies it (CodeHash, Toolkit). The cost model prices the routed term on the ramp
	// measured for that kernel (ExpertsTriton, ExpertsFlashInferCutlass name the kernels) where the
	// registry carries one, and binds the coefficients to the build (VAL-8). The zero value is not
	// stated, and the routed term is then priced by weight format alone.
	Experts KernelImpl
	// RedundantExperts is how many extra copies of experts the engine places beside the model's
	// own to balance the load; 0 is none.
	RedundantExperts int
	// Routing is whether expert selection (top-k, or grouped top-k with a score-correction
	// bias) is a launch of its own in each routed MoE layer. It depends on the experts backend
	// the engine resolves, not on the checkpoint: a modular backend runs router.select_experts
	// first, a monolithic one takes the router logits and selects inside its kernel. The zero
	// value is not stated, and no selection launch is counted.
	Routing MoERouting
	// ServedExperts is the format the engine quantizes the routed experts to when it loads them
	// (vLLM's online quantization, --quantization online with a moe spec), where the checkpoint
	// stores them wider; the zero value is the stored format.
	ServedExperts ServedFormat
}

// SamplingPlan is how the engine turns the head's output into sampled tokens each step: the width
// of the logits it gathers and samples from. The zero value is the activation width (two bytes an
// element).
type SamplingPlan struct {
	// LogitsElementBytes is the bytes of one logits element as the head writes it, which the
	// vocabulary-parallel gather moves and the sampler reads: 4 where the head accumulates into and
	// returns fp32 logits from bf16 operands, 0 for the activation width.
	LogitsElementBytes float64
	// RowSharded is the engine sampling by request across the tensor-parallel ranks: each rank
	// computes its vocabulary shard of every logits row and the ranks exchange the shards
	// (an all-to-all), so each holds the whole vocabulary of its own requests' rows, about 1/TP of
	// them, and samples only those. false is the gather of every row's whole vocabulary to every
	// rank. Read only above one tensor-parallel rank.
	RowSharded bool
	// ProcessorLaunches is the kernels the engine's logits processors launch in each step that
	// samples, outside any captured graph, so each is an eager launch; 0 is none.
	ProcessorLaunches int
	// ProcessorBytesPerElement is the HBM bytes those processors move for each logits element of the
	// rows a rank samples (reads and writes together); 0 is none.
	ProcessorBytesPerElement float64
	// AwaitsHost is the engine sampling a step only after the host has processed the previous
	// step's output (for example, to fill a grammar bitmask from the tokens it accepted). Under
	// asynchronous scheduling the device then runs the next step's forward pass while the host
	// works, but not its head, sampling or drafter passes, so the cost model lets the host's per-step
	// work overlap only the forward pass (an approximation it states, latencykernel hostAwaited).
	// false is a sampler that waits for nothing on the host.
	AwaitsHost bool
}

// ServedFormat is a weight format the engine serves: a dtype word of the model schema and, for a
// block-scaled format, the weights one scale covers and the scale's bytes (MXFP8: fp8, 32, 1).
type ServedFormat struct {
	DType         string
	ScaleElements int
	ScaleBytes    int
}

// MoERouting says where an MoE layer's expert selection runs.
type MoERouting string

const (
	// RoutingNotStated counts no launch for expert selection.
	RoutingNotStated MoERouting = ""
	// RoutingSeparate runs expert selection as its own kernel before the experts, one launch a
	// routed MoE layer.
	RoutingSeparate MoERouting = "separate"
	// RoutingFused selects experts inside a monolithic experts kernel: no launch of its own.
	RoutingFused MoERouting = "fused"
)

// Valid reports whether r is a known word.
func (r MoERouting) Valid() bool {
	return r == RoutingNotStated || r == RoutingSeparate || r == RoutingFused
}

// The MoE dispatch kernels a cost model prices by name (MoEPlan.Dispatch): the three kernel
// families of the DeepEP library. Any other dispatch kernel is named by its library alone.
var (
	DispatchDeepEPHighThroughput = KernelImpl{Library: "deepep", Variant: "high_throughput"}
	DispatchDeepEPLowLatency     = KernelImpl{Library: "deepep", Variant: "low_latency"}
	DispatchDeepEPV2             = KernelImpl{Library: "deepep", Variant: "v2"}
)

// The grouped-expert kernels a cost model prices by name (MoEPlan.Experts), by the kernel's own
// name: Triton's fused grouped GEMM (fused_moe_kernel) and FlashInfer's CUTLASS fused MoE. An
// engine states the build it runs in full (library, code hash, toolkit), and the cost model binds a
// coefficient to that build (design VAL-8); these name the kernels its ramps are measured for. Any
// other experts kernel is priced by its weight format.
var (
	ExpertsTriton            = KernelImpl{Variant: "fused_moe_kernel"}
	ExpertsFlashInferCutlass = KernelImpl{Library: "flashinfer", Variant: "cutlass_fused_moe"}
	// ExpertsFlashInferTRTLLMMXFP4 is FlashInfer's TRT-LLM routed MoE on MXFP4 weights with MXFP8
	// activations (trtllm_fp4_block_scale_routed_moe), which SGLang's flashinfer_mxfp4 runner and vLLM's
	// TrtLlmMxfp4ExpertsModular both call on a compute-capability-10 part. The registry measures its
	// ramp and floor on those parts (gemm_*_mxfp4_grouped_trtllm).
	ExpertsFlashInferTRTLLMMXFP4 = KernelImpl{Library: "flashinfer", Variant: "trtllm_fp4_block_scale_routed_moe"}
)

// CollectivePlan says which collectives a layer runs, where the engine decides it.
type CollectivePlan struct {
	// SequenceParallelMoE is true when an MoE layer's input is split by token across the
	// tensor-parallel ranks, so its all-reduce becomes a reduce-scatter and an all-gather.
	SequenceParallelMoE bool
	// SequenceParallelModel is true when the model's own residual stream is split by token across
	// the tensor-parallel ranks, so each attention all-reduce becomes an all-gather and a
	// reduce-scatter.
	SequenceParallelModel bool
	// AllReduce is the kernel the engine resolved for the tensor-parallel all-reduce, after
	// every request it declined (an unsupported width, a group that leaves the node). The cost
	// model prices the lane measured for that kernel and resolves nothing itself (SUB-6).
	// Unstated is read from ReportedSettings.SMAllReduce: true is AllReduceCustom, false is
	// AllReduceNCCL, which is what an engine that predates this field states.
	AllReduce AllReduceBackend
	// MoEGroupWidth is how many ranks an MoE layer's dispatch and combine span, where the engine
	// runs the MoE over a group wider than the expert-parallel group (a data-parallel MoE with
	// expert parallelism off shares its experts across the data-parallel ranks). Zero, or a width
	// below the expert-parallel width, is the expert-parallel width. Which ranks an engine's MoE
	// spans is the engine's lowering of the layout (X3), so the cost model reads the width and
	// derives none (SUB-6).
	MoEGroupWidth int
	// MoEDispatches is true when an MoE layer runs a dispatch and combine at all. False is the
	// layer whose experts see every token already, so the tensor-parallel all-reduce is the only
	// collective it runs.
	MoEDispatches bool
	// MoERoutedAll2All is true when the dispatch moves each token's top-k-selected bytes point to
	// point, rather than gathering every rank's tokens. It is false whenever MoEDispatches is.
	MoERoutedAll2All bool
	// MoEDispatchInKernel is true when the MoE kernel moves the dispatch and combine itself, over
	// memory every rank of the group maps (a symmetric buffer), so no collective is launched for
	// them. The cost model prices the same bytes at the group's link rates with no collective's
	// launch floor, and credits no overlap with the expert GEMMs. It is read only where the
	// dispatch is the dense one (MoEDispatches, not MoERoutedAll2All).
	MoEDispatchInKernel bool
	// Runs states, for each collective node of the pool's model graph, whether the engine
	// runs it under this layout. Which collectives an engine's layers launch -- an all-reduce
	// where the layout is tensor-parallel, an all-gather and reduce-scatter where its
	// sequence-parallel mode replaces it, an all-to-all where its MoE dispatch runs -- is the
	// engine's lowering of the model (SUB-15), so the cost model asks this list rather than
	// evaluating a condition of its own (SUB-6). A collective node of the graph that the pool
	// runs and that has no entry is refused.
	Runs []CollectiveRun
	// Added are the collectives a layer launches that no node of the graph states: the engine's
	// lowering of a node the graph does state, such as a norm whose weight spans a width the
	// layout splits, which then reduces its statistics across the tensor-parallel group. Whether
	// such a collective exists, and what it moves, depends on the layout and on the engine's code,
	// so it is lowering and not a checkpoint fact (SUB-15). The cost model prices each once per
	// layer of its section, beside the graph's own collectives, and decides none (SUB-6).
	Added []AddedCollective
}

// AddedCollective is one collective an engine adds to every layer of one layer kind (Section, as
// LayerSection names it), over the tensor-parallel group, moving BytesPerToken bytes a token.
type AddedCollective struct {
	Section       string
	Op            string
	BytesPerToken int
}

// The parts of a graph outside its layer kinds that a CollectiveRun can name as its Section.
const (
	SectionHead           = "head"
	SectionEmbedding      = "embedding"
	SectionDraftEmbedding = "draft_embedding"
	SectionDraftHead      = "draft_head"
	SectionDraftSeqHead   = "draft_sequential_head"
	sectionLayerPrefix    = "layer:"
	// DraftKindPrefix is how a drafter that is a checkpoint of its own names its layer kinds
	// once it joins the target graph, so neither graph's kind ids collide.
	DraftKindPrefix = "draft."
)

// LayerSection is the Section of a layer kind's nodes, by the kind's id as the pool's graph
// names it. A drafter's kinds join the target graph under DraftKindPrefix, and that is the id here.
func LayerSection(kindID string) string { return sectionLayerPrefix + kindID }

// CollectiveRun is whether one collective node of the pool's model graph runs. A node is named
// by the part of the graph it is in (Section), its primitive (Op: AllReduce, AllGather,
// ReduceScatter or All2All) and its Role, which together are unique in a graph.
type CollectiveRun struct {
	Section string
	Op      string
	Role    string
	Runs    bool
}

// AllReduceBackend is the kernel that runs a tensor-parallel all-reduce, in neutral words.
type AllReduceBackend string

const (
	// AllReduceUnstated leaves the choice to ReportedSettings.SMAllReduce.
	AllReduceUnstated AllReduceBackend = ""
	// AllReduceCustom is the engine's own streaming-multiprocessor kernel over peer memory.
	AllReduceCustom AllReduceBackend = "custom"
	// AllReduceNCCL is the communication library's all-reduce.
	AllReduceNCCL AllReduceBackend = "nccl"
	// AllReduceFlashInferTRTLLM is FlashInfer's all-reduce on the TensorRT-LLM kernels.
	AllReduceFlashInferTRTLLM AllReduceBackend = "flashinfer_trtllm"
	// AllReduceFlashInferMNNVL is FlashInfer's all-reduce over multi-node NVLink.
	AllReduceFlashInferMNNVL AllReduceBackend = "flashinfer_mnnvl"
	// AllReduceXCCL is Intel's oneCCL/XCCL collective library all-reduce for XPU.
	AllReduceXCCL AllReduceBackend = "xccl"
)

// Valid reports whether b is a known word; the unstated word is valid.
func (b AllReduceBackend) Valid() bool {
	switch b {
	case AllReduceUnstated, AllReduceCustom, AllReduceNCCL, AllReduceFlashInferTRTLLM, AllReduceFlashInferMNNVL, AllReduceXCCL:
		return true
	}
	return false
}

// UsesSMs reports whether the kernel runs on the GPU's streaming multiprocessors over peer
// memory (every word but NCCL and XCCL); it is meaningful for a stated word only.
func (b AllReduceBackend) UsesSMs() bool { return b != AllReduceNCCL && b != AllReduceXCCL }

// DecodeContextPlan is how a decode-context-parallel group combines its partial attention and
// stripes a sequence's KV across its ranks.
type DecodeContextPlan struct {
	// Combine is the collectives that merge the ranks' partial outputs.
	Combine DecodeCombine
	// Interleave is how many consecutive tokens one rank holds before the next takes over; 0 is
	// read as 1.
	Interleave units.Tokens
}

// DecodeCombine is how a decode-context-parallel group merges its partial outputs.
type DecodeCombine string

const (
	// CombineGatherScatter all-gathers the log-sum-exp, then reduce-scatters the output.
	CombineGatherScatter DecodeCombine = ""
	// CombineAllToAll exchanges the packed partial output and log-sum-exp in one all-to-all.
	CombineAllToAll DecodeCombine = "all_to_all"
)

// Valid reports whether c is a known word.
func (c DecodeCombine) Valid() bool { return c == CombineGatherScatter || c == CombineAllToAll }

// EngramPlacement is where a model's Engram lookup tables live.
type EngramPlacement struct {
	// Host is true when the tables are in host memory and read over the host link.
	Host bool
	// Shards is how many ways one copy of a table is split across the ranks that read it; 0 is
	// read as 1.
	Shards int
}

// ValidateResolved refuses resolved settings no engine can mean: a negative count, a fraction
// outside (0, 1], a word outside its list.
func (p PoolPlan) ValidateResolved() error {
	var bad []string
	negative := func(field string, v int64) {
		if v < 0 {
			bad = append(bad, fmt.Sprintf("%s is %d; it is never negative", field, v))
		}
	}
	width := func(field string, v float64) {
		if v < 0 {
			bad = append(bad, fmt.Sprintf("%s is %v bytes; it is never negative", field, v))
		}
	}
	word := func(field string, v string, ok bool) {
		if !ok {
			bad = append(bad, fmt.Sprintf("%s %q is not a known word", field, v))
		}
	}
	negative("Batch.Requests", int64(p.Batch.Requests))
	negative("Batch.Tokens", int64(p.Batch.Tokens))
	negative("MaxContext", int64(p.MaxContext))
	negative("PageTokens", int64(p.PageTokens))
	if p.MemoryFraction < 0 || p.MemoryFraction > 1 {
		bad = append(bad, fmt.Sprintf("MemoryFraction is %v; it is a share of the GPU's memory, in "+
			"(0, 1], or 0 for not stated", p.MemoryFraction))
	}
	word("Cache.Recurrent", string(p.Cache.Recurrent), p.Cache.Recurrent.Valid())
	negative("Cache.TrackingSlots", int64(p.Cache.TrackingSlots))
	if tracked := p.Cache.Recurrent == RecurrentTracked; tracked != (p.Cache.TrackingSlots > 0) && p.Cache.TrackingSlots >= 0 {
		bad = append(bad, fmt.Sprintf("Cache.TrackingSlots is %d under Cache.Recurrent %q; the tracked "+
			"word states at least one slot and every other word states none", p.Cache.TrackingSlots, p.Cache.Recurrent))
	}
	width("Cache.ElementBytes", p.Cache.ElementBytes)
	width("Cache.LatentCellBytes", p.Cache.LatentCellBytes)
	width("Cache.StateElementBytes", p.Cache.StateElementBytes)
	negative("MoE.RedundantExperts", int64(p.MoE.RedundantExperts))
	word("MoE.Routing", string(p.MoE.Routing), p.MoE.Routing.Valid())
	word("Collectives.AllReduce", string(p.Collectives.AllReduce), p.Collectives.AllReduce.Valid())
	word("DecodeContext.Combine", string(p.DecodeContext.Combine), p.DecodeContext.Combine.Valid())
	negative("DecodeContext.Interleave", int64(p.DecodeContext.Interleave))
	negative("Engram.Shards", int64(p.Engram.Shards))
	word("Graphs.Decode", string(p.Graphs.Decode), p.Graphs.Decode.Valid())
	word("Graphs.Other", string(p.Graphs.Other), p.Graphs.Other.Valid())
	negative("Graphs.Ceiling", int64(p.Graphs.Ceiling))
	for field, id := range map[string]string{"Host.CodeID": p.Host.CodeID, "Graphs.CodeID": p.Graphs.CodeID} {
		if id != "" && !validCodeID(id) {
			bad = append(bad, fmt.Sprintf("%s %q is not a lower-case hexadecimal digest of at least 12 digits", field, id))
		}
	}
	negative("Drafts.RetainedTokens", int64(p.Drafts.RetainedTokens))
	negative("InFlight", int64(p.InFlight))
	for i, c := range p.Launches {
		switch {
		case c.FromTokens < 1 || c.ToTokens < c.FromTokens:
			bad = append(bad, fmt.Sprintf("Launches[%d] covers %d to %d tokens; a range starts at 1 "+
				"token or more and ends at or after its start", i, c.FromTokens, c.ToTokens))
		case c.PerLayer == 0:
			bad = append(bad, fmt.Sprintf("Launches[%d] changes no launch; a range the engine "+
				"fuses nothing in is left out", i))
		}
		for j := range i {
			if o := p.Launches[j]; c.FromTokens <= o.ToTokens && o.FromTokens <= c.ToTokens {
				bad = append(bad, fmt.Sprintf("Launches[%d] (%d to %d tokens) overlaps Launches[%d] "+
					"(%d to %d); a step's launches change one way", i, c.FromTokens, c.ToTokens, j,
					o.FromTokens, o.ToTokens))
			}
		}
	}
	for i, d := range p.DecodeShards {
		switch {
		case d.Role == "":
			bad = append(bad, fmt.Sprintf("DecodeShards[%d] names no role", i))
		case d.FromTokens < 1 || d.ToTokens < d.FromTokens:
			bad = append(bad, fmt.Sprintf("DecodeShards[%d] covers %d to %d tokens; a range starts at 1 "+
				"token or more and ends at or after its start", i, d.FromTokens, d.ToTokens))
		}
		for j := range i {
			if p.DecodeShards[j].Role == d.Role {
				bad = append(bad, fmt.Sprintf("DecodeShards[%d] names role %q, which DecodeShards[%d] already does", i, d.Role, j))
			}
		}
	}
	for i, r := range p.TokenShardedRoles {
		if r == "" {
			bad = append(bad, fmt.Sprintf("TokenShardedRoles[%d] names no role", i))
		}
		for j := range i {
			if p.TokenShardedRoles[j] == r {
				bad = append(bad, fmt.Sprintf("TokenShardedRoles[%d] names role %q, which TokenShardedRoles[%d] already does", i, r, j))
			}
		}
	}
	for i, r := range p.GatheredTokenRoles {
		if r == "" || slices.Contains(p.GatheredTokenRoles[:i], r) {
			bad = append(bad, fmt.Sprintf("GatheredTokenRoles[%d] is empty or repeated", i))
		}
	}
	checkBytes := func(field string, values []int) {
		for i, b := range values {
			if b <= 0 {
				bad = append(bad, fmt.Sprintf("%s[%d] must be positive", field, i))
			}
		}
	}
	checkBytes("PrefillMetadataBytes", p.PrefillMetadataBytes)
	checkBytes("PrefillTailMetadataBytes", p.PrefillTailMetadataBytes)
	if p.PrefillMetadataSegmentLimit < 0 || (len(p.PrefillTailMetadataBytes) > 0 && p.PrefillMetadataSegmentLimit == 0) {
		bad = append(bad, "PrefillMetadataSegmentLimit must be positive for tail metadata")
	}
	for i, e := range p.PrefillExchanges {
		at := fmt.Sprintf("PrefillExchanges[%d]", i)
		if e.LayerKind == "" {
			bad = append(bad, at+" names no layer kind")
		}
		for j := range i {
			if p.PrefillExchanges[j].LayerKind == e.LayerKind {
				bad = append(bad, at+" repeats a layer kind")
			}
		}
		if e.SegmentLimit < 0 || (len(e.TailBytes) > 0 && e.SegmentLimit == 0) {
			bad = append(bad, at+" requires a positive segment limit for tail exchanges")
		}
		checkBytes(at+".TokenBytes", e.TokenBytes)
		checkBytes(at+".TailBytes", e.TailBytes)
	}
	for i, r := range p.FusedGEMMRoles {
		if r == "" {
			bad = append(bad, fmt.Sprintf("FusedGEMMRoles[%d] names no role", i))
		}
		for j := range i {
			if p.FusedGEMMRoles[j] == r {
				bad = append(bad, fmt.Sprintf("FusedGEMMRoles[%d] names role %q, which FusedGEMMRoles[%d] already does", i, r, j))
			}
		}
	}
	for i, c := range p.Cache.Paging {
		switch {
		case c.Cache == "":
			bad = append(bad, fmt.Sprintf("Cache.Paging[%d] names no cache", i))
		case c.BlockSize < 0 || c.PageAlignment < 0:
			bad = append(bad, fmt.Sprintf("Cache.Paging[%d] (%s) states a negative size", i, c.Cache))
		}
		for j := range i {
			if p.Cache.Paging[j].Cache == c.Cache {
				bad = append(bad, fmt.Sprintf("Cache.Paging[%d] names cache %q, which Cache.Paging[%d] already does", i, c.Cache, j))
			}
		}
	}
	for i, l := range p.Sharding {
		switch {
		case l.Section == "" || l.Op == "" || l.Position < 0:
			bad = append(bad, fmt.Sprintf("Sharding[%d] names no section or no op, or a negative position", i))
		case l.TP == TPDefault || !l.TP.ValidFor(l.Op):
			bad = append(bad, fmt.Sprintf("Sharding[%d] states the layout %q for a %s node, which is not a layout it accepts", i, l.TP, l.Op))
		}
		for j := range i {
			if o := p.Sharding[j]; o.Section == l.Section && o.Position == l.Position {
				bad = append(bad, fmt.Sprintf("Sharding[%d] names position %d of %q, which Sharding[%d] already does", i, l.Position, l.Section, j))
			}
		}
	}
	for i, r := range p.Collectives.Runs {
		switch {
		case r.Section == "" || r.Op == "":
			bad = append(bad, fmt.Sprintf("Collectives.Runs[%d] names no section or no op", i))
		case r.Op != "AllReduce" && r.Op != "AllGather" && r.Op != "ReduceScatter" && r.Op != "All2All":
			bad = append(bad, fmt.Sprintf("Collectives.Runs[%d] names op %q, which is not a collective", i, r.Op))
		}
		for j := range i {
			if o := p.Collectives.Runs[j]; o.Section == r.Section && o.Op == r.Op && o.Role == r.Role {
				bad = append(bad, fmt.Sprintf("Collectives.Runs[%d] names %s %q in %q, which Collectives.Runs[%d] already does", i, r.Op, r.Role, r.Section, j))
			}
		}
	}
	for i, c := range p.Collectives.Added {
		switch {
		case !strings.HasPrefix(c.Section, sectionLayerPrefix) || c.Section == sectionLayerPrefix:
			bad = append(bad, fmt.Sprintf("Collectives.Added[%d] names section %q, which is not a layer kind", i, c.Section))
		case c.Op != "AllReduce" && c.Op != "AllGather" && c.Op != "ReduceScatter":
			bad = append(bad, fmt.Sprintf("Collectives.Added[%d] names op %q, which is not a tensor-parallel collective", i, c.Op))
		case c.BytesPerToken <= 0:
			bad = append(bad, fmt.Sprintf("Collectives.Added[%d] moves %d bytes a token", i, c.BytesPerToken))
		}
	}
	if len(bad) > 0 {
		return fmt.Errorf("the plan's resolved settings: %s", strings.Join(bad, "; "))
	}
	return nil
}

// Lowered is what an engine's lowering hands the cost model for one pool: the plan with every
// setting the engine resolved, and the record of how it resolved them. The cost model prices the
// plan and reports the record as it received it, pricing nothing from it.
type Lowered struct {
	Plan PoolPlan
	// Overrides are the settings the deployment states that the engine resolves to something
	// else, each with the reason.
	Overrides []Override
	// Notes are the values the engine took where the deployment stated none, each with the rule
	// that set it.
	Notes []Note
	// Release are the engine's notes on the upstream release it models, such as a behaviour that is
	// another release's than the one the scenario declares. The cost model reports them after its own
	// assumptions, as it received them, and prices nothing from them.
	Release []Note
	// ServedLayout is the engine's statement of the format each class of weights is served in,
	// which the cost model checks against the catalog graph and refuses when they differ; nil
	// states none. It is a check, not a price: the plan's WeightFormat and the graph's own
	// formats are what the cost model prices.
	ServedLayout *WeightLayout
	// Reported are settings the engine resolved that the cost model reports in its resolution
	// (kernel.Resolution) as it received them, and prices nothing from.
	Reported ReportedSettings
	// Drafter is the catalog model whose graph is the drafter, when the drafter is a checkpoint of
	// its own; "" is the target graph's own speculator. The cost model checks that the drafter
	// graph it is given is this one, and prices that graph.
	Drafter string
	// DefaultCacheRecord is the record the engine stores a cache in when the deployment states
	// no cache format; "" is the model's own format (an unstated cache, "auto"), the record the
	// graph's base description of each cache assumes. The cost model reports a stated cache sized
	// at its base record only when the cache runs under a record other than this one; it prices
	// nothing from it.
	DefaultCacheRecord string
	// Encoder states what the engine does with the graph's towers. Nil states nothing: the cost
	// model prices the decoder alone, holds no tower weights and refuses an encode step. It is
	// read only for a graph that prices an encoder.
	Encoder *EncoderRun
}

// EncoderRun is what an engine does with a graph's towers for one pool.
type EncoderRun struct {
	// Resident is true when the engine builds the towers and runs them for a request with
	// images. False is a deployment that serves the decoder only: no tower weights are held
	// and no image can be encoded.
	Resident bool
	// Mode is how a resident tower divides over the pool's tensor-parallel ranks.
	Mode EncoderMode
	// Sharding is how the engine divides each node of the priced tower across the ranks, for the
	// nodes it states a layout for, by the tower's part: Section is "embedding", "layer:<kind id>"
	// or "projector". An absent entry is replicated.
	Sharding []NodeLayout
}

// EncoderMode is how the engine divides a tower over the tensor-parallel ranks.
type EncoderMode string

const (
	// EncoderWeightsSharded: the tower's column- and row-parallel linears are sharded over
	// the ranks and every rank encodes every image.
	EncoderWeightsSharded EncoderMode = "weights_sharded"
	// EncoderBatchSplit: every rank holds the whole tower and encodes its share of the images,
	// after which the output tokens are gathered.
	EncoderBatchSplit EncoderMode = "batch_split"
)

// Valid reports whether m is a recognized mode.
func (m EncoderMode) Valid() bool { return m == EncoderWeightsSharded || m == EncoderBatchSplit }

// ReportedSettings are settings the engine resolved that the cost model reports and does not
// price.
type ReportedSettings struct {
	// CascadeAttention is true when the engine may run attention over a shared prefix once for
	// the requests that share it.
	CascadeAttention bool
	// SMAllReduce is true when a tensor-parallel all-reduce runs on a kernel that uses the GPU's
	// streaming multiprocessors over peer memory, false when it runs through the communication
	// library.
	SMAllReduce bool
}

// Override is one stated setting the engine resolved to another value, and why. Field names
// the setting in the engine's own words.
type Override struct {
	Field, Requested, Resolved, Reason string
}

// Note is one value the engine took where the deployment stated none, and the rule that set it.
// Name is the setting in the engine's own words.
type Note struct {
	Name, Value, Reason string
}

// validCodeID reports whether id is a lower-case hexadecimal digest of at least 12 digits, the
// form of a coefficient's code_ids entries.
func validCodeID(id string) bool {
	if len(id) < 12 {
		return false
	}
	for _, c := range id {
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}
