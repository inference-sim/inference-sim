// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/model_executor/pool_configurator.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).
// Also derived from, at the same release: python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py
// (get_compress_state_ring_size, resolve_compress_state_ring_size, collect_sources_by_ratio,
// get_compress_state_write_pad, get_swa_ring_size, get_dsv4_indexer_bytes_per_token,
// select_dsv4_kv_layout, resolve_compressed_kv_layout, _num_dsv4_physical_kv_pages) and
// python/sglang/srt/mem_cache/allocation_sizing.py (get_decode_reserve, get_decode_reach), and
// python/sglang/kernels/ops/attention/dsv4/kv_layout.py (KVLayout.page_bytes).

package cache

import (
	"fmt"
	"math/bits"
	"strings"
)

// This file sizes the KV pools of a DeepSeek-V4 model as SGLang's DSV4PoolConfigurator does
// (pool_configurator.py:1179-1900@c4af57ff): the full, sliding-window (SWA), c4 and c128 token
// pools, the c4 and c128 compress-state pools, and the fixed bytes that come off the budget
// before the per-token pools are sized. The model is a coefficient and a bias: the bytes one full
// token costs across every layer, and the pools that do not scale with it.
//
// What the run reaches on CUDA is ported: the non-unified pool (unified_kv is HIP only,
// srt/layers/attention/dsv4/unified_kv_gate.py:12-15@c4af57ff), the FlashMLA and TRT-LLM attention backends, the V4 KV layout, no
// HiSparse, the compress-state dtypes, the online c128 switch off and on, speculation off and
// on (the EAGLE family, STANDALONE and NGRAM), the SWA cap mode and the SWA ratio mode, a
// pipeline stage's slice of the layers, and prefill/decode disaggregation's request slots. What
// is not ported is refused by name with the SGLang setting that selects it (DSV4NotPorted).
//
// Arithmetic follows Python's, operation by operation: the per-token bytes are floats and are
// combined in the order SGLang combines them, every product is converted to float64 before it is
// added (so no fused multiply-add changes a rounding), and integer divisions floor.

// DSV4Env holds the environment variables the configurator reads, each with SGLang's default
// from DefaultDSV4Env (environ.py:820, 2138-2141, 2209-2211@c4af57ff). The pool module reads
// SGLANG_OPT_USE_ONLINE_COMPRESS once, at import (deepseek_v4_memory_pool.py:62@c4af57ff), and the
// configurator reads it again; both give OnlineCompress.
type DSV4Env struct {
	OnlineCompress            bool   // SGLANG_OPT_USE_ONLINE_COMPRESS, default false
	ExperimentalOnlineC128MTP bool   // SGLANG_EXPERIMENTAL_ONLINE_C128_MTP, default false
	SWAEvictionInterval       int    // SGLANG_SWA_EVICTION_INTERVAL, default 128
	CompressStateDtype        string // SGLANG_DSV4_COMPRESS_STATE_DTYPE, default "float32"
	KVLayout                  string // SGLANG_DSV4_KV_LAYOUT, default "v4"
	CompressedKVLayout        string // SGLANG_DSV4_COMPRESSED_KV_LAYOUT, default "auto"
}

// DefaultDSV4Env is SGLang's defaults for the variables DSV4Env holds.
func DefaultDSV4Env() DSV4Env {
	return DSV4Env{SWAEvictionInterval: 128, CompressStateDtype: "float32", KVLayout: "v4", CompressedKVLayout: "auto"}
}

// DefaultDSV4SWAFullTokensRatio is the SWA to full token ratio when the operator gave none
// (arg_groups/model_overrides/deepseek_v4.py:20@c4af57ff).
const DefaultDSV4SWAFullTokensRatio = 0.1

// DSV4SizingInput is everything the configurator reads, as explicit values. A pointer field is a
// value SGLang may hold as None.
type DSV4SizingInput struct {
	// The model (kvc.model_config).
	QKNopeHeadDim    int   // head_dim - qk_rope_head_dim
	QKRopeHeadDim    int   // qk_rope_head_dim
	IndexHeadDim     int   // index_head_dim
	ContextLen       int   // model_config.context_len, used only when max_running_requests is unset
	WindowSize       int   // model_config.window_size (the sliding window)
	CompressRatios   []int // per layer: 0, 1, 2, 4 or 128
	KVSourceLayerIDs []int // hf_config.kv_source_layer_ids: the layers owning ratio-1 and ratio-2 storage
	// The pipeline stage's layer range (kvc.layer_info): [StageStart, StageEnd). A run without
	// pipeline parallelism gives 0 and the number of target layers.
	StageStart, StageEnd int

	// The runner (kvc).
	PageSize            int  // kvc.page_size, the allocator page
	AttnDPSize          int  // kvc.attn_dp_size, at least 1
	SlidingWindowSize   *int // kvc.sliding_window_size; nil on a runner without SWA layers
	DSV4AttnBackend     string
	IndexPageSize       int  // DSV41_INDEX_PAGE_SIZE (deepseek_v4_memory_pool.py:539-549): 128 with DeepGEMM's paged sparse MQA logits on Blackwell, else 64; required
	IsSM100             bool // the GPU is SM100 or SM103 (only the V4.1 layouts need it)
	EnableHiSparse      bool // get_memory().enable_hisparse; refused
	EncoderSWAReplay    bool // get_exec().features.enable_encoder_swa_bounded_replay; refused
	DisableRadixCache   bool // get_memory().disable_radix_cache
	DisableOverlap      bool // get_schedule().disable_overlap_schedule
	MaxRunningRequests  *int // get_schedule().max_running_requests
	ChunkedPrefillSize  *int // get_schedule().chunked_prefill_size
	SWAFullTokensRatio  *float64
	SWAPrefixTails      *int   // get_schedule().swa_prefix_tails
	DisaggregationMode  string // "null", "prefill" or "decode"
	DecodeExtraSlots    *int   // get_disagg().disaggregation_decode_extra_slots
	SpeculativeAlgo     string // "" for none
	SpeculativeSteps    *int   // speculative_num_steps
	SpeculativeTopk     *int   // speculative_eagle_topk
	SpeculativeDraft    *int   // speculative_num_draft_tokens
	SpeculativeMaxDraft *int   // max_speculative_num_draft_tokens, published with the spec bag; nil unless speculative

	Env DSV4Env
}

// DSV4PoolConfig is the MemoryPoolConfig a DSV4 configurator returns (pool_configurator.py:74-107@c4af57ff).
type DSV4PoolConfig struct {
	MaxTotalNumTokens     int
	MaxRunningRequests    *int
	FullMaxTotalNumTokens int
	SWAMaxTotalNumTokens  int
	C4MaxTotalNumTokens   int
	C128MaxTotalNumTokens int
	C4StatePoolSize       int
	C128StatePoolSize     int
}

// DSV4Error is an exception SGLang raises: its Python type and message, which a refusal compares.
type DSV4Error struct{ Type, Message string }

func (e *DSV4Error) Error() string { return e.Type + ": " + e.Message }

// DSV4NotPorted is a configuration the port refuses by the SGLang setting that selects it.
type DSV4NotPorted struct{ Setting, Why string }

func (e *DSV4NotPorted) Error() string {
	return fmt.Sprintf("DeepSeek-V4 pool sizing for %s is not modelled: %s", e.Setting, e.Why)
}

func pyErr(typ, format string, args ...any) error {
	return &DSV4Error{Type: typ, Message: fmt.Sprintf(format, args...)}
}

// pyRepr is Python's repr of a str without escapes, as an f-string "!r" prints it.
func pyRepr(s string) string {
	if strings.Contains(s, "'") && !strings.Contains(s, `"`) {
		return `"` + s + `"`
	}
	return "'" + strings.ReplaceAll(s, "'", `\'`) + "'"
}

func ceilAlign(x, y int) int { return ceilDiv(x, y) * y }

// floorDivInt is Python's x // y for y > 0, which rounds toward negative infinity where Go's / truncates.
func floorDivInt(x, y int) int {
	q := x / y
	if x%y != 0 && x < 0 {
		q--
	}
	return q
}

// pySum is Python 3.12's sum() of floats, which adds with Neumaier compensation
// (Python/bltinmodule.c builtin_sum_impl). The oracle runs CPython 3.12 (oracle/requirements.lock).
// A sum of no terms is the int 0, which the caller adds as 0.
func pySum(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	f, comp := xs[0], 0.0
	for _, x := range xs[1:] {
		t := f + x
		if absF(f) >= absF(x) {
			comp += (f - t) + x
		} else {
			comp += (x - t) + f
		}
		f = t
	}
	if comp != 0 {
		f += comp
	}
	return f
}

func absF(x float64) float64 {
	if x < 0 {
		return -x
	}
	return x
}

// ratioOrder is the order collect_sources_by_ratio inserts ratios in, which the per-token sum follows.
var ratioOrder = [4]int{4, 128, 1, 2}

// v4PageBytes is KVLayout.V4.page_bytes (python/sglang/kernels/ops/attention/dsv4/kv_layout.py:51-105@c4af57ff): 576 data bytes and 8 scale
// bytes per token, the page stride padded to the reader's 576-byte row.
func v4PageBytes(pageSize int) int {
	const bytesPerToken, pageAlign = 576 + 8, 576
	return ceilDiv(pageSize*bytesPerToken, pageAlign) * pageAlign
}

// indexerBytesPerToken is get_dsv4_indexer_bytes_per_token (deepseek_v4_memory_pool.py:65-69@c4af57ff).
func indexerBytesPerToken(indexHeadDim int, fp4 bool) int {
	if fp4 {
		return indexHeadDim/2 + indexHeadDim/32
	}
	return indexHeadDim + indexHeadDim/128*4
}

// compressStateWritePad is get_compress_state_write_pad (deepseek_v4_memory_pool.py:130-135@c4af57ff):
// the largest draft-token count a ring can serve.
func compressStateWritePad(ratio, ringSize int) int {
	window := ratio
	if ratio == 4 {
		window = ratio * 2
	}
	if ringSize > window {
		return ringSize - window + 2
	}
	return 0
}

// specAlgo is a speculative algorithm name SGLang's SpeculativeAlgorithm.from_string accepts
// (spec_info.py:30-66, 95-132, 173@c4af57ff), with the properties the sizing reads. A plugin
// algorithm registered at run time is not known to the port.
type specAlgo struct{ none, eagle, ngram, uno bool }

func parseSpecAlgo(name string) (specAlgo, error) {
	if name == "" {
		return specAlgo{none: true}, nil
	}
	switch strings.ToUpper(name) {
	case "EAGLE", "EAGLE3", "FROZEN_KV_MTP", "NEXTN":
		return specAlgo{eagle: true}, nil
	case "STANDALONE", "DFLASH", "DSPARK":
		return specAlgo{}, nil
	case "NGRAM":
		return specAlgo{ngram: true}, nil
	case "UNO":
		return specAlgo{uno: true}, nil
	case "NONE":
		return specAlgo{}, &DSV4NotPorted{"--speculative-algorithm NONE", "SGLang's own configuration refuses the name before sizing"}
	}
	return specAlgo{}, pyErr("ValueError", "Unknown speculative algorithm name: %s", name)
}

// DSV4Configurator is DSV4PoolConfigurator after its constructor.
type DSV4Configurator struct {
	in               DSV4SizingInput
	algo             specAlgo
	kvBytes          int
	attnHeadDim      int
	indexerBytes     int
	lowRatioIdxBytes int
	numLayersTotal   int
	ownerOrder       []int
	owners           map[int][]int
	ringSizes        map[int]int
	extraSlots       int
	operatorRatio    *float64
	swaRatio         float64
	perWorkerMRR     *int
	maxDraftTokens   int
	swaPrefixTails   int
	swaCapTokens     *int
	bytesPerSWA      float64
	bytesPerFull     float64
	specInfl         float64
	trtllm           bool
}

func maxDraft(in *DSV4SizingInput) *int {
	var best *int
	for _, b := range []*int{in.SpeculativeDraft, in.SpeculativeMaxDraft} {
		if b != nil && (best == nil || *b > *best) {
			v := *b
			best = &v
		}
	}
	return best
}

func orInt(p *int, def int) int {
	if p == nil || *p == 0 {
		return def
	}
	return *p
}

// NewDSV4Configurator is DSV4PoolConfigurator.__init__ (pool_configurator.py:1207-1457@c4af57ff).
func NewDSV4Configurator(in DSV4SizingInput) (*DSV4Configurator, error) {
	c := &DSV4Configurator{in: in, specInfl: 1.0}
	if in.EnableHiSparse {
		return nil, &DSV4NotPorted{"--enable-hisparse", "the c4 pool's host-to-device ratio (parse_hisparse_config) is not read"}
	}
	if in.EncoderSWAReplay {
		return nil, &DSV4NotPorted{"enable_encoder_swa_bounded_replay", "the request-window and draft-ring byte budget of DeepSeek-V4.1 encoder replay (pool_configurator.py:1346-1424@c4af57ff) is not ported"}
	}
	if in.AttnDPSize < 1 {
		return nil, pyErr("ZeroDivisionError", "integer division or modulo by zero")
	}
	if in.IndexPageSize <= 0 {
		return nil, pyErr("ValueError", "IndexPageSize is DSV41_INDEX_PAGE_SIZE, 64 or 128, and is required")
	}
	var err error
	if c.algo, err = parseSpecAlgo(in.SpeculativeAlgo); err != nil {
		return nil, err
	}
	c.attnHeadDim = in.QKNopeHeadDim + in.QKRopeHeadDim
	c.trtllm = in.DSV4AttnBackend == "trtllm"
	if c.trtllm {
		c.kvBytes = c.attnHeadDim
	} else {
		// One FlashMLA-layout latent slot, in bytes.
		c.kvBytes = in.QKNopeHeadDim + in.QKRopeHeadDim*2 + 8
	}
	// HIP takes the FP4-accurate byte count; the NVIDIA FP4 path keeps the FP8 estimate.
	c.indexerBytes = indexerBytesPerToken(in.IndexHeadDim, false)

	// PP-local slice, as DeepSeekV4TokenToKVPool's stage_ratios.
	if in.StageStart < 0 {
		return nil, pyErr("ValueError", "stage starts at layer %d; a stage's layers are counted from 0", in.StageStart)
	}
	// compress_ratios[start:stop] clamps to the list, and an inverted range is empty.
	end := min(in.StageEnd, len(in.CompressRatios))
	start := min(in.StageStart, end)
	c.numLayersTotal = end - start
	if err := c.collectSources(); err != nil {
		return nil, err
	}

	c.operatorRatio = in.SWAFullTokensRatio
	c.swaRatio = DefaultDSV4SWAFullTokensRatio
	if c.operatorRatio != nil {
		c.swaRatio = *c.operatorRatio
	}
	isSpeculative := !c.algo.none
	if md := maxDraft(&in); md != nil {
		c.maxDraftTokens = *md
	}
	if in.MaxRunningRequests != nil {
		v := max(1, floorDivInt(*in.MaxRunningRequests, in.AttnDPSize))
		c.perWorkerMRR = &v
	}
	if in.DecodeExtraSlots != nil {
		c.extraSlots = *in.DecodeExtraSlots
	}

	// Ratio 1 keeps no compress state, so it has no ring.
	c.ringSizes = map[int]int{}
	for _, ratio := range c.ownerOrder {
		if ratio == 1 {
			continue
		}
		r, err := c.resolveRingSize(ratio)
		if err != nil {
			return nil, err
		}
		c.ringSizes[ratio] = r
	}
	// The low-ratio indexer pools are built with force_fp4=True, so they are fp4 whatever c4 uses.
	c.lowRatioIdxBytes = indexerBytesPerToken(in.IndexHeadDim, true)

	// get_swa_ring_size reads speculative_num_draft_tokens - 1, which raises when it is unset
	// (deepseek_v4_memory_pool.py:162-166@c4af57ff).
	if isSpeculative && in.SpeculativeDraft == nil {
		return nil, pyErr("TypeError", "unsupported operand type(s) for -: 'NoneType' and 'int'")
	}
	if isSpeculative {
		if err := c.assertRingServesDraftTokens(c.maxDraftTokens); err != nil {
			return nil, err
		}
	}

	c.swaPrefixTails = c.resolveSWAPrefixTails()
	if c.swaCapTokens, err = c.resolveSWACapTokens(); err != nil {
		return nil, err
	}
	if c.bytesPerSWA, err = c.getBytesPerSWAToken(); err != nil {
		return nil, err
	}
	if c.bytesPerFull, err = c.getBytesPerFullToken(); err != nil {
		return nil, err
	}
	if isSpeculative {
		// Reserve the draft worker by inflating per-token bytes by (target+draft)/target.
		const draftLayers = 1
		target := c.numLayersTotal
		if target == 0 {
			return nil, pyErr("ZeroDivisionError", "division by zero")
		}
		c.specInfl = float64(target+draftLayers) / float64(target)
		c.bytesPerFull *= c.specInfl
		c.bytesPerSWA *= c.specInfl
	}

	// Online c128 keeps one in-progress (max, sum, kv) state per index and assumes forward-only.
	if in.Env.OnlineCompress {
		allow := in.Env.ExperimentalOnlineC128MTP && c.algo.eagle
		if !(c.algo.none || allow) {
			return nil, pyErr("AssertionError", "SGLANG_OPT_USE_ONLINE_COMPRESS does not support speculative decode "+
				"(MTP) yet, except the experimental EAGLE topk=1 path gated by "+
				"SGLANG_EXPERIMENTAL_ONLINE_C128_MTP=1")
		}
		if allow && !(c.maxDraftTokens > 0) {
			return nil, pyErr("AssertionError", "SGLANG_EXPERIMENTAL_ONLINE_C128_MTP requires "+
				"speculative_num_draft_tokens to be set.")
		}
	}
	return c, nil
}

// collectSources is collect_sources_by_ratio (deepseek_v4_memory_pool.py:106-127@c4af57ff): every layer of
// ratio 4 or 128 in the stage owns compressed storage; of ratios 1 and 2, only the kv_source layers.
func (c *DSV4Configurator) collectSources() error {
	in := &c.in
	for idx := in.StageStart; idx < in.StageEnd; idx++ {
		if idx >= len(in.CompressRatios) {
			return pyErr("IndexError", "list index out of range")
		}
		switch in.CompressRatios[idx] {
		case 0, 1, 2, 4, 128:
		default:
			return pyErr("ValueError", "Unsupported compression ratio: %d", in.CompressRatios[idx])
		}
	}
	c.owners = map[int][]int{}
	inStage := func(l int) bool { return l >= in.StageStart && l < in.StageEnd }
	for _, ratio := range ratioOrder {
		var layers []int
		if ratio == 1 || ratio == 2 {
			for _, l := range in.KVSourceLayerIDs {
				if !inStage(l) {
					continue
				}
				if in.CompressRatios[l] == ratio {
					layers = append(layers, l)
				}
			}
		} else {
			for l := in.StageStart; l < in.StageEnd; l++ {
				if in.CompressRatios[l] == ratio {
					layers = append(layers, l)
				}
			}
		}
		if len(layers) > 0 {
			c.owners[ratio] = layers
			c.ownerOrder = append(c.ownerOrder, ratio)
		}
	}
	return nil
}

func (c *DSV4Configurator) numLayers(ratio int) int { return len(c.owners[ratio]) }

// resolveRingSize is resolve_compress_state_ring_size (deepseek_v4_memory_pool.py:94-103@c4af57ff): the
// ring under the published spec config. The pool allocates by this and the configurator budgets
// by it, so both call the same function.
func (c *DSV4Configurator) resolveRingSize(ratio int) (int, error) {
	numDraft := 0
	if !c.algo.none {
		numDraft = orInt(c.in.SpeculativeDraft, 0)
	}
	return compressStateRingSize(ratio, numDraft, c.in.Env)
}

// compressStateRingSize is get_compress_state_ring_size (deepseek_v4_memory_pool.py:72-92@c4af57ff): the
// rows per request ring; numDraft == 0 means no speculative decoding.
func compressStateRingSize(ratio, numDraft int, env DSV4Env) (int, error) {
	spec := numDraft > 0
	switch ratio {
	case 2:
		// Two positions are one pair, addressed by position % ring_size; a speculative ring must
		// be wider than the draft window: pow2 >= 2 + drafts.
		if !spec {
			return 2, nil
		}
		return 1 << bits.Len(uint(numDraft+1)), nil
	case 4, 128:
	default:
		return 0, pyErr("AssertionError", "Unsupported compress_ratio = %d", ratio)
	}
	// Online c128 keeps one (max, sum, kv) state per index, so its ring collapses to 1.
	if ratio == 128 && env.OnlineCompress {
		if spec && !env.ExperimentalOnlineC128MTP {
			return 0, pyErr("AssertionError", "online c128 does not support MTP")
		}
		return 1, nil
	}
	switch {
	case spec && ratio == 4:
		return 16, nil
	case spec:
		return 256, nil
	case ratio == 4:
		return 8, nil
	}
	return 128, nil
}

// assertRingServesDraftTokens is _assert_ring_serves_draft_tokens (pool_configurator.py:1463-1479@c4af57ff).
func (c *DSV4Configurator) assertRingServesDraftTokens(numDraft int) error {
	for _, ratio := range []int{4, 128} {
		if c.numLayers(ratio) == 0 {
			continue
		}
		if ratio == 128 && c.in.Env.OnlineCompress {
			continue
		}
		ring := c.ringSizes[ratio]
		most := compressStateWritePad(ratio, ring)
		if !(numDraft <= most) {
			return pyErr("AssertionError", "speculative_num_draft_tokens=%d exceeds what the c%d "+
				"compress state ring can keep resident (ring_size=%d serves at most "+
				"%d draft tokens). Lower the draft count, or grow the ring in "+
				"get_compress_state_ring_size().", numDraft, ratio, ring, most)
		}
	}
	return nil
}

// resolveSWAPrefixTails is _resolve_swa_prefix_tails (pool_configurator.py:1481-1498@c4af57ff).
func (c *DSV4Configurator) resolveSWAPrefixTails() int {
	if c.in.SWAPrefixTails != nil {
		return *c.in.SWAPrefixTails
	}
	if c.in.DisableRadixCache {
		return 0
	}
	if c.perWorkerMRR == nil {
		return 0
	}
	return 4 * *c.perWorkerMRR
}

// decodeReserve is get_decode_reserve (allocation_sizing.py:39-91@c4af57ff) and get_decode_reach (:94-96): twice one decode step's write.
func (c *DSV4Configurator) decodeReserve() (int, error) {
	in := &c.in
	steps := orInt(in.SpeculativeSteps, 1)
	topk := orInt(in.SpeculativeTopk, 1)
	tokens := maxDraft(in)
	page := in.PageSize // get_alloc_page_size: the schedule page size times the DCP width, which is 1 here
	var writeLen int
	if c.algo.uno {
		// UNO retains an additional clean-root position beside Q/F draft slots.
		if tokens == nil {
			return 0, pyErr("RuntimeError", "UNO requires speculative_num_draft_tokens")
		}
		writeLen = *tokens + 1
	} else if page == 1 || topk == 1 || c.algo.ngram {
		// A decode step writes max(topk * num_steps, num_draft_tokens).
		if tokens == nil {
			return 0, pyErr("TypeError", "'>' not supported between instances of 'NoneType' and 'int'")
		}
		writeLen = max(steps*topk, *tokens)
	} else {
		// spec v2 tree (page>1, topk>1): each topk branch's worst-case page-aligned footprint.
		pages := floorDivInt((page-1)+steps+page-1, page)
		if tokens == nil {
			return 0, pyErr("TypeError", "'>' not supported between instances of 'NoneType' and 'int'")
		}
		writeLen = max(pages*page*topk, *tokens)
	}
	return 2 * writeLen, nil
}

// swaRequestCap is compute_swa_request_cap (pool_configurator.py:1068-1102@c4af57ff): the worst-case SWA
// slots the scheduler holds live at max_running_requests.
func (c *DSV4Configurator) swaRequestCap(window int) (int, error) {
	in := &c.in
	pageSize := in.PageSize
	draftTokens := orInt(in.SpeculativeDraft, 1)
	evictionInterval := max(1, in.Env.SWAEvictionInterval)
	// __________[padding][eviction_interval][window]; the padding keeps the eviction point page-aligned.
	trailing := window + evictionInterval*draftTokens + pageSize
	var decodeAlloc int
	if c.algo.none {
		decodeAlloc = pageSize
	} else {
		reserve, err := c.decodeReserve()
		if err != nil {
			return 0, err
		}
		decodeAlloc = reserve + pageSize - 1
	}
	perRequest := trailing + decodeAlloc
	numReqs := max(1, floorDivInt(*in.MaxRunningRequests, in.AttnDPSize))
	if in.DisaggregationMode == "decode" {
		if in.DecodeExtraSlots == nil {
			return 0, pyErr("TypeError", "unsupported operand type(s) for *: 'int' and 'NoneType'")
		}
		return perRequest*numReqs + (window+pageSize)**in.DecodeExtraSlots, nil
	}
	chunks := 2
	if in.DisableOverlap {
		chunks = 1
	}
	return perRequest*numReqs + chunks**in.ChunkedPrefillSize + pageSize, nil
}

// resolveSWACapTokens is _resolve_swa_cap_tokens (pool_configurator.py:1500-1523@c4af57ff): the SWA slots
// to reserve in cap mode, nil to keep ratio sizing.
func (c *DSV4Configurator) resolveSWACapTokens() (*int, error) {
	in := &c.in
	if c.operatorRatio != nil {
		return nil, nil
	}
	if c.perWorkerMRR == nil || in.SlidingWindowSize == nil {
		return nil, nil
	}
	if in.DisaggregationMode != "decode" && (in.ChunkedPrefillSize == nil || *in.ChunkedPrefillSize <= 0) {
		return nil, nil
	}
	capTokens, err := c.swaRequestCap(*in.SlidingWindowSize)
	if err != nil {
		return nil, err
	}
	headroom := c.swaPrefixTails * (*in.SlidingWindowSize + in.PageSize)
	if in.PageSize == 0 {
		return nil, pyErr("ZeroDivisionError", "integer division or modulo by zero")
	}
	v := ceilAlign(capTokens+headroom, in.PageSize)
	return &v, nil
}

// pagedKVBytesPerToken is _get_paged_kv_bytes_per_token (pool_configurator.py:1525-1543@c4af57ff): the
// bytes one token costs in a pool of compressRatio's pages, with the page padding. The TRT-LLM
// uniform-FP8 pool carries no page pad.
func (c *DSV4Configurator) pagedKVBytesPerToken(compressRatio int) (float64, error) {
	if c.trtllm {
		return float64(c.kvBytes), nil
	}
	option, hasOption, err := c.selectKVLayout()
	if err != nil {
		return 0, err
	}
	pageSize := c.in.PageSize
	if compressRatio != 0 {
		if err := resolveCompressedKVLayout(option, hasOption); err != nil {
			return 0, err
		}
		pageSize = c.in.PageSize / compressRatio
	}
	if pageSize == 0 {
		return 0, pyErr("ZeroDivisionError", "division by zero")
	}
	return float64(v4PageBytes(pageSize)) / float64(pageSize), nil
}

// selectKVLayout is select_dsv4_kv_layout (deepseek_v4_memory_pool.py:210-248@c4af57ff) for the layouts the
// port sizes: it returns the compressed-cache option beside the V4 main layout. The V4.1 layouts
// need an SM100 GPU; a run without one is refused as SGLang refuses it, and one with it is not ported.
func (c *DSV4Configurator) selectKVLayout() (option string, hasOption bool, err error) {
	mode := strings.ToLower(c.in.Env.KVLayout)
	option = strings.ToLower(c.in.Env.CompressedKVLayout)
	if c.in.DSV4AttnBackend == "flashmla_mega" && mode != "v41_new" {
		mode = "v41"
	}
	if mode == "v4" {
		if option == "auto" {
			return "", false, nil
		}
		return option, true, nil
	}
	if mode != "v41" && mode != "v41_new" && mode != "auto" {
		return "", false, pyErr("AssertionError", "unknown SGLANG_DSV4_KV_LAYOUT=%s", pyRepr(mode))
	}
	if mode == "auto" && !c.in.IsSM100 {
		return "", false, nil
	}
	if !c.in.IsSM100 {
		return "", false, pyErr("AssertionError", "the V4.1 KV cache layouts need an SM100 / SM103 GPU")
	}
	return "", false, &DSV4NotPorted{"SGLANG_DSV4_KV_LAYOUT=" + mode + " on SM100", "the V4.1 block layouts' page bytes are not ported"}
}

// resolveCompressedKVLayout is resolve_compressed_kv_layout for a V4 main cache
// (deepseek_v4_memory_pool.py:186-207@c4af57ff): only the fp8 option or none pairs with it.
func resolveCompressedKVLayout(option string, hasOption bool) error {
	if hasOption {
		option = strings.ToLower(option)
		if option != "auto" && option != "fp8" && option != "fp4" {
			return pyErr("AssertionError", "unknown compressed KV layout %s", pyRepr(option))
		}
		if option == "auto" {
			hasOption = false
		}
	}
	if hasOption && option != "fp8" {
		return pyErr("AssertionError", "the V4 main cache only pairs with V4 caches")
	}
	return nil
}

// stateDtypeSizes is _get_dsv4_compress_state_dtype_sizes (pool_configurator.py:191-200@c4af57ff): the
// bytes of a c4 and a c128 compress-state element.
func (c *DSV4Configurator) stateDtypeSizes() (c4, c128 int, err error) {
	name := strings.ToLower(strings.TrimSpace(c.in.Env.CompressStateDtype))
	switch name {
	case "float32", "fp32":
		return 4, 4, nil
	case "bfloat16", "bf16":
		return 2, 2, nil
	}
	return 0, 0, pyErr("ValueError", "Unsupported SGLANG_DSV4_COMPRESS_STATE_DTYPE=%s. Expected one of: float32, fp32, bfloat16, bf16.", pyRepr(name))
}

// getBytesPerSWAToken is _get_bytes_per_swa_token (pool_configurator.py:1548-1564@c4af57ff): the bytes one
// SWA slot costs across the stage. The c4 compress state is priced per SWA slot too, since
// c4_state_pool_size = swa_tokens // page_size * ring.
func (c *DSV4Configurator) getBytesPerSWAToken() (float64, error) {
	c4Size, _, err := c.stateDtypeSizes()
	if err != nil {
		return 0, err
	}
	c4StateBytes := 2 * 2 * c.attnHeadDim * c4Size
	c4IndexerStateBytes := 2 * 2 * c.in.IndexHeadDim * c4Size
	if c.in.PageSize == 0 {
		return 0, pyErr("ZeroDivisionError", "division by zero")
	}
	c4StateRatio := float64(c.ringSizes[4]) / float64(c.in.PageSize)
	paged, err := c.pagedKVBytesPerToken(0)
	if err != nil {
		return 0, err
	}
	base := float64(paged * float64(c.numLayersTotal))
	state := float64(float64(c4StateRatio*float64(c4StateBytes+c4IndexerStateBytes)) * float64(c.numLayers(4)))
	return base + state, nil
}

// compressedBytesPerFullToken is _compressed_bytes_per_full_token (pool_configurator.py:1566-1580@c4af57ff):
// the compressed KV and indexer bytes one full token adds per layer of the ratio.
func (c *DSV4Configurator) compressedBytesPerFullToken(ratio int) (float64, error) {
	switch ratio {
	case 1, 2:
		p, err := c.pagedKVBytesPerToken(ratio)
		if err != nil {
			return 0, err
		}
		return (p + float64(c.lowRatioIdxBytes)) / float64(ratio), nil
	case 4:
		c4Frac := 1 / float64(4*1) // c4_shrink_factor is 1 without HiSparse
		p, err := c.pagedKVBytesPerToken(4)
		if err != nil {
			return 0, err
		}
		return float64(c4Frac*p) + float64(float64(1)/4*float64(c.indexerBytes)), nil
	}
	p, err := c.pagedKVBytesPerToken(128)
	if err != nil {
		return 0, err
	}
	return float64(float64(1) / 128 * p), nil
}

// lowRatioKVPaddingBytes is _get_low_ratio_kv_padding_bytes (pool_configurator.py:1582-1611@c4af57ff): the
// reserved main and indexer pages beyond the token-scaled low-ratio bytes.
func (c *DSV4Configurator) lowRatioKVPaddingBytes(fullTokens int) (float64, error) {
	if c.trtllm {
		return 0, nil
	}
	padding := 0.0
	for _, ratio := range []int{1, 2} {
		n := c.numLayers(ratio)
		if n == 0 {
			continue
		}
		// Main KV reserves a full logical page of compressed slots. The indexer pool reserves its
		// own page on top of the compressed logical page (same page count as the pool).
		p, err := c.pagedKVBytesPerToken(ratio)
		if err != nil {
			return 0, err
		}
		mainPadding := float64(float64(c.in.PageSize) * p)
		indexSize := floorDivInt(fullTokens+c.in.PageSize, ratio)
		// _num_dsv4_physical_kv_pages(size, p, p) = ceil_div(size + p, p).
		ip := c.in.IndexPageSize
		indexSlots := ceilDiv(indexSize+ip, ip) * ip
		indexPadding := (indexSlots - floorDivInt(fullTokens, ratio)) * c.lowRatioIdxBytes
		padding += float64(mainPadding+float64(indexPadding)) * float64(n)
	}
	return padding, nil
}

// getBytesPerFullToken is _get_bytes_per_full_token (pool_configurator.py:1613-1622@c4af57ff). Cap mode
// moves the SWA pool and the c4 state that follows it out of the coefficient and into fixed bytes.
func (c *DSV4Configurator) getBytesPerFullToken() (float64, error) {
	swaRatio := c.swaRatio
	if c.swaCapTokens != nil {
		swaRatio = 0
	}
	var terms []float64
	for _, ratio := range c.ownerOrder {
		b, err := c.compressedBytesPerFullToken(ratio)
		if err != nil {
			return 0, err
		}
		terms = append(terms, float64(b*float64(len(c.owners[ratio]))))
	}
	return float64(swaRatio*c.bytesPerSWA) + pySum(terms), nil
}

// swaFixedBytes is _get_swa_fixed_bytes (pool_configurator.py:1624-1631@c4af57ff): the cap-mode SWA pool.
func (c *DSV4Configurator) swaFixedBytes() float64 {
	if c.swaCapTokens == nil {
		return 0
	}
	return float64(float64(*c.swaCapTokens) * c.bytesPerSWA)
}

// swaTokens is _get_swa_tokens (pool_configurator.py:1633-1637@c4af57ff).
func (c *DSV4Configurator) swaTokens(fullToken, pageSize int) int {
	if c.swaCapTokens == nil {
		return floorDivInt(int(float64(fullToken)*c.swaRatio), pageSize) * pageSize
	}
	return *c.swaCapTokens
}

// validateSWAPoolSize is MemoryPoolConfigurator.validate_swa_pool_size (pool_configurator.py:252-272@c4af57ff).
func validateSWAPoolSize(swaTokens int, window *int, pageSize int) error {
	if window == nil {
		return nil
	}
	if *window+pageSize >= swaTokens {
		return pyErr("ValueError", "SWA pool (%d tokens) cannot hold even one request: "+
			"the prefill admission floor is sliding_window_size "+
			"(%d) + page_size (%d). "+
			"Increase --swa-full-tokens-ratio or the total KV budget.", swaTokens, *window, pageSize)
	}
	return nil
}

// computeSizes is _compute_dsv4_sizes and _to_config (pool_configurator.py:1639-1678, 1778-1796@c4af57ff).
func (c *DSV4Configurator) computeSizes(fullToken, pageSize int) (DSV4PoolConfig, error) {
	if pageSize == 0 {
		return DSV4PoolConfig{}, pyErr("ZeroDivisionError", "integer division or modulo by zero")
	}
	fullToken = floorDivInt(fullToken, pageSize) * pageSize
	swa := c.swaTokens(fullToken, pageSize)
	if c.swaCapTokens == nil {
		// Only ratio sizing can under-size a request: cap mode sizes from the request floor.
		if err := validateSWAPoolSize(swa, c.in.SlidingWindowSize, pageSize); err != nil {
			return DSV4PoolConfig{}, err
		}
	}
	cfg := DSV4PoolConfig{
		MaxTotalNumTokens:     fullToken,
		FullMaxTotalNumTokens: fullToken,
		SWAMaxTotalNumTokens:  swa,
		C4MaxTotalNumTokens:   floorDivInt(fullToken, 4),
		C128MaxTotalNumTokens: floorDivInt(fullToken, 128),
		// The ring is addressed per SWA page (swa_loc // page_size).
		C4StatePoolSize: floorDivInt(swa, pageSize) * c.ringSizes[4],
	}
	// MemoryPoolConfig.__post_init__ (pool_configurator.py:102-107@c4af57ff).
	if cfg.MaxTotalNumTokens <= 0 {
		return cfg, pyErr("RuntimeError", "Not enough memory. Please try to increase --mem-fraction-static.")
	}
	return cfg, nil
}

func (c *DSV4Configurator) numReqSlots(maxRunningRequests int) int {
	if c.in.DisaggregationMode == "decode" {
		return maxRunningRequests + c.extraSlots + 1
	}
	return maxRunningRequests + 1
}

// c128StateFixedBytes is _get_c128_state_fixed_bytes (pool_configurator.py:1685-1704@c4af57ff).
func (c *DSV4Configurator) c128StateFixedBytes(maxRunningRequests int) (int, error) {
	n := c.numLayers(128)
	if n == 0 {
		return 0, nil
	}
	_, size, err := c.stateDtypeSizes()
	if err != nil {
		return 0, err
	}
	slots := c.numReqSlots(maxRunningRequests)
	ring := c.ringSizes[128]
	var rows, lastDim int
	if c.in.Env.OnlineCompress {
		rows = slots + ring + 1
		rows *= 1 + c.maxDraftTokens
		lastDim = 3 * c.attnHeadDim
	} else {
		pool := slots * ring
		rows = pool + ring + 1
		rows = ceilDiv(rows, 128) * 128
		lastDim = 2 * c.attnHeadDim
	}
	return rows * lastDim * size * n, nil
}

// c2StateFixedBytes is _get_c2_state_fixed_bytes (pool_configurator.py:1706-1719@c4af57ff): ratio-2
// pending-pair state, one fp32 (kv, score) ring per request slot on each ratio-2 kv_source layer.
func (c *DSV4Configurator) c2StateFixedBytes(maxRunningRequests int) int {
	n := c.numLayers(2)
	if n == 0 {
		return 0
	}
	slots := c.numReqSlots(maxRunningRequests)
	ring := c.ringSizes[2]
	// CompressStatePool allocates size + ring_size + 1 rows, padded to the ratio.
	rows := slots*ring + ring + 1
	rows = ceilDiv(rows, 2) * 2
	return rows * 2 * c.attnHeadDim * 4 * n
}

// resolveMaxRunningRequestsPerWorker is _resolve_max_running_requests_per_worker
// (pool_configurator.py:1741-1750@c4af57ff), which approximates ModelRunner._resolve_max_num_reqs.
func (c *DSV4Configurator) resolveMaxRunningRequestsPerWorker(availableBytes int) (int, error) {
	if c.perWorkerMRR != nil {
		return *c.perWorkerMRR, nil
	}
	if c.bytesPerFull == 0 {
		return 0, pyErr("ZeroDivisionError", "float division by zero")
	}
	fullToken := int(float64(availableBytes) / c.bytesPerFull)
	estimated := int(float64(fullToken) / float64(c.in.ContextLen) * 512)
	estimated = max(min(estimated, 4096), 2048)
	return min(estimated, floorDivInt(fullToken, 2)), nil
}

// DSV4Sizing is a pool configuration with the quantities it was derived from.
type DSV4Sizing struct {
	Config                     DSV4PoolConfig
	ResolvedMaxRunningRequests int // the per-worker request count the fixed bytes were charged for
	C128StateFixedBytes        int
	C2StateFixedBytes          int
	SWAFixedBytes              float64
	FixedBytes                 float64 // c128 + c2 state + SWA, off the budget before the per-token pools
	BytesPerFullToken          float64
	BytesPerSWAToken           float64
	SWACapTokens               *int // nil in ratio mode
	SWAPrefixTails             int
	RingSizes                  map[int]int
	LayersByRatio              map[int]int
}

// CalculatePoolSizes is DSV4PoolConfigurator.calculate_pool_sizes (pool_configurator.py:1814-1877@c4af57ff):
// the pools a byte budget holds. availableBytes is the KV budget (_profile_available_bytes) and
// pageSize the schedule's page size.
func (c *DSV4Configurator) CalculatePoolSizes(availableBytes int, pageSize int) (DSV4Sizing, error) {
	if pageSize%128 != 0 {
		return DSV4Sizing{}, pyErr("AssertionError", "page_size must be multiple of 128 for compressed attention")
	}
	mrr, err := c.resolveMaxRunningRequestsPerWorker(availableBytes)
	if err != nil {
		return DSV4Sizing{}, err
	}
	c128Fixed, err := c.c128StateFixedBytes(mrr)
	if err != nil {
		return DSV4Sizing{}, err
	}
	c2Fixed := c.c2StateFixedBytes(mrr)
	swaFixed := c.swaFixedBytes() // plus the encoder-replay request window, which is refused
	fixed := float64(float64(c128Fixed)+float64(c2Fixed)) + swaFixed
	// The unified SWA ring and the unified c4 state, which are HIP only, would add here.
	forTokens := float64(availableBytes) - fixed
	if forTokens < 0 {
		forTokens = 0
	}
	if c.bytesPerFull == 0 {
		return DSV4Sizing{}, pyErr("ZeroDivisionError", "float division by zero")
	}
	fullToken := int(forTokens / c.bytesPerFull)
	if pageSize == 0 {
		return DSV4Sizing{}, pyErr("ZeroDivisionError", "integer division or modulo by zero")
	}
	fullToken = floorDivInt(fullToken, pageSize) * pageSize
	// The coefficient excludes reserved pages. Remove the few full pages needed to cover them,
	// including indexer rounding at this capacity.
	for fullToken > 0 {
		pad, err := c.lowRatioKVPaddingBytes(fullToken)
		if err != nil {
			return DSV4Sizing{}, err
		}
		if !(float64(float64(fullToken)*c.bytesPerFull)+pad > forTokens) {
			break
		}
		fullToken -= pageSize
	}
	if fullToken <= 0 && c.swaCapTokens != nil {
		return DSV4Sizing{}, pyErr("RuntimeError", "The DSV4 SWA pool cap (%d tokens, "+
			"%.2f GB) leaves no room for the full "+
			"KV pool within the available %.2f GB. "+
			"Reduce --max-running-requests, lower --swa-prefix-tails "+
			"or SGLANG_SWA_EVICTION_INTERVAL, or increase --mem-fraction-static.",
			*c.swaCapTokens, swaFixed/float64(1<<30), float64(availableBytes)/float64(1<<30))
	}
	cfg, err := c.computeSizes(fullToken, pageSize)
	if err != nil {
		return DSV4Sizing{}, err
	}
	return DSV4Sizing{
		Config: cfg, ResolvedMaxRunningRequests: mrr, C128StateFixedBytes: c128Fixed, C2StateFixedBytes: c2Fixed,
		SWAFixedBytes: swaFixed, FixedBytes: fixed, BytesPerFullToken: c.bytesPerFull, BytesPerSWAToken: c.bytesPerSWA,
		SWACapTokens: c.swaCapTokens, SWAPrefixTails: c.swaPrefixTails, RingSizes: c.ringSizes, LayersByRatio: c.layersByRatio(),
	}, nil
}

func (c *DSV4Configurator) layersByRatio() map[int]int {
	out := map[int]int{}
	for r, l := range c.owners {
		out[r] = len(l)
	}
	return out
}

// CalculatePoolSizesFromMaxTokens is DSV4PoolConfigurator.calculate_pool_sizes_from_max_tokens
// (pool_configurator.py:1879-1889@c4af57ff): the pools of a token count, as when --max-total-tokens caps
// the profile. The fixed pools are not re-subtracted, so the count must not exceed what
// CalculatePoolSizes gave.
func (c *DSV4Configurator) CalculatePoolSizesFromMaxTokens(maxTotalNumTokens, pageSize int) (DSV4PoolConfig, error) {
	if pageSize%128 != 0 {
		return DSV4PoolConfig{}, pyErr("AssertionError", "page_size must be multiple of 128 for compressed attention")
	}
	return c.computeSizes(maxTotalNumTokens, pageSize)
}

// FinalizeWithMaxRunningRequests is DSV4PoolConfigurator.finalize_with_max_running_requests
// (pool_configurator.py:1798-1812@c4af57ff): once the request count is known, the c128 state pool is one
// ring per request slot, or one slot per request with the online c128 state.
func (c *DSV4Configurator) FinalizeWithMaxRunningRequests(cfg DSV4PoolConfig) (DSV4PoolConfig, error) {
	if cfg.MaxRunningRequests == nil {
		return cfg, pyErr("AssertionError", "")
	}
	slots := c.numReqSlots(*cfg.MaxRunningRequests)
	if c.in.Env.OnlineCompress {
		cfg.C128StatePoolSize = slots
	} else {
		cfg.C128StatePoolSize = slots * c.ringSizes[128]
	}
	return cfg, nil
}

// SizeDSV4Pools constructs the configurator and sizes the pools of a byte budget: the first call
// of KVCacheConfigurator.config_from_budget (kv_cache_configurator.py:3525-3565@c4af57ff). Token caps
// (--max-total-tokens, pipeline agreement), resolve_max_num_reqs and the finalize call are the
// caller's, through the methods above.
func SizeDSV4Pools(in DSV4SizingInput, availableBytes int) (DSV4Sizing, error) {
	c, err := NewDSV4Configurator(in)
	if err != nil {
		return DSV4Sizing{}, err
	}
	return c.CalculatePoolSizes(availableBytes, in.PageSize)
}
