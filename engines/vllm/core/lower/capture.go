// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/config/vllm.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408):
// VllmConfig._set_cudagraph_sizes (vllm/config/vllm.py:2587-2818@3b3ffc97),
// _split_cudagraph_capture_sizes (vllm/config/vllm.py:2820-3003@3b3ffc97),
// get_varlen_decode_cudagraph_token_sizes (vllm/config/vllm.py:843-863@3b3ffc97),
// DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES (vllm/config/vllm.py:99-143@3b3ffc97) and
// default_breakable_cudagraph_architectures (vllm/config/vllm.py:146-182@3b3ffc97). Also the capture
// grids and CUDAGraphCaptureDefaults (vllm/config/compilation.py:52-161@3b3ffc97), CUDAGraphMode
// (vllm/config/compilation.py:163-221@3b3ffc97) and CudaPlatformBase.get_cudagraph_capture_defaults
// (vllm/platforms/cuda.py:640-652@3b3ffc97).

// Package lower is the engine's half of the boundary with the cost model (design section 6,
// SUB-6): the decisions vLLM makes about a launch, which the cost model must receive and not
// make. It resolves the CUDA-graph capture sizes, pads a batch to the graph the runner would
// replay, synchronises the padding across data-parallel ranks, and sizes the KV groups a plan
// states, all as the pinned vLLM does. Its outputs are PoolPlan and StepShape fields.
//
// Each rule here is the pinned release's own, and each has a test against that release's code
// run unmodified (oracle/lower/extract.py), except where a function says it has none.
package lower

import (
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"
)

// GraphMode is CUDAGraphMode (vllm/config/compilation.py:163-220@3b3ffc97). The first three are runtime
// modes; the last two name a decode mode and a mixed mode together.
type GraphMode int

const (
	GraphNone GraphMode = iota
	GraphPiecewise
	GraphFull
	GraphFullDecodeOnly
	GraphFullAndPiecewise
)

var graphModeNames = []string{"NONE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"}

func (m GraphMode) String() string { return graphModeNames[m] }

// ParseGraphMode is the mode a cudagraph_mode setting names.
func ParseGraphMode(s string) (GraphMode, error) {
	for i, n := range graphModeNames {
		if strings.EqualFold(s, n) {
			return GraphMode(i), nil
		}
	}
	return 0, fmt.Errorf("lower: cudagraph_mode %q is not one of %s", s, strings.Join(graphModeNames, ", "))
}

// separate is CUDAGraphMode.separate_routine: a tuple mode, one routine for decode and one for
// every other batch.
func (m GraphMode) separate() bool { return m == GraphFullDecodeOnly || m == GraphFullAndPiecewise }

// decode is CUDAGraphMode.decode_mode.
func (m GraphMode) decode() GraphMode {
	switch m {
	case GraphFullDecodeOnly, GraphFullAndPiecewise:
		return GraphFull
	}
	return m
}

// mixed is CUDAGraphMode.mixed_mode.
func (m GraphMode) mixed() GraphMode {
	switch m {
	case GraphFullDecodeOnly:
		return GraphNone
	case GraphFullAndPiecewise:
		return GraphPiecewise
	}
	return m
}

// CaptureInput is what VllmConfig._set_cudagraph_sizes and _split_cudagraph_capture_sizes read.
// The split settings (prefill_cudagraph_capture_token_sizes, max_prefill_cudagraph_capture_tokens,
// decode_cudagraph_capture_request_sizes, max_decode_cudagraph_capture_requests and
// max_decode_cudagraph_capture_tokens) are not modelled: each holds its default None.
type CaptureInput struct {
	// Mode is compilation_config.cudagraph_mode, after the attention backend's override.
	Mode GraphMode
	// EnforceEager is model_config.enforce_eager.
	EnforceEager bool
	// MaxCaptureSize and Sizes are the deprecated compilation_config.max_cudagraph_capture_size
	// and cudagraph_capture_sizes; nil is unstated.
	MaxCaptureSize *int
	Sizes          []int
	// MaxNumSeqs and MaxNumBatchedTokens are the scheduler's resolved limits.
	MaxNumSeqs, MaxNumBatchedTokens int
	// SpecTokens is num_speculative_tokens, 0 without speculation. Dynamic speculative decoding,
	// which gives each batch size its own draft length, is not modelled, nor are the one-token
	// draft decode graphs (get_draft_decode_cudagraph_request_sizes).
	SpecTokens int
	// AdaptiveVerification is speculative_config.enable_adaptive_verification: the decode graphs
	// are varlen graphs of get_varlen_decode_cudagraph_token_sizes. It needs SpecTokens > 0.
	AdaptiveVerification bool
	// Blackwell is current_platform.is_device_capability_family(100): CudaPlatformBase's capture
	// defaults (vllm/platforms/cuda.py:640-652@3b3ffc97) are a legacy ceiling of 1024, a prefill token grid up to 8192, a
	// decode request grid up to max_num_seqs and 8192 decode tokens; every other part has the
	// interface default (vllm/platforms/interface.py:1517-1527@3b3ffc97): a legacy ceiling of 512 and no split limits.
	Blackwell bool
	// Interactivity is performance_mode == "interactivity", which captures every size to 32.
	Interactivity bool
}

// Capture is the resolved capture: compilation_config.max_cudagraph_capture_size and
// cudagraph_capture_sizes (every graph's token count), the prefill token and decode request
// grids _split_cudagraph_capture_sizes resolves, and the mode, which drops to NONE when no size
// is left.
type Capture struct {
	Max   int
	Sizes []int
	// PrefillSizes is prefill_cudagraph_capture_token_sizes and DecodeRequestSizes
	// decode_cudagraph_capture_request_sizes.
	PrefillSizes, DecodeRequestSizes []int
	// MaxDecodeTokens is max_decode_cudagraph_capture_tokens; 0 is None.
	MaxDecodeTokens int
	// VarlenDecodeSizes is get_varlen_decode_cudagraph_token_sizes(uniform_decode_query_len),
	// set under adaptive verification only.
	VarlenDecodeSizes []int
	// Mode is compilation_config.cudagraph_mode after the resolution.
	Mode GraphMode
}

// captureDefaults is CUDAGraphCaptureDefaults (vllm/config/compilation.py:128-153@3b3ffc97); a negative split limit is
// None.
type captureDefaults struct {
	legacyMaxTokens, maxPrefillTokens, maxDecodeRequests, maxDecodeTokens int
}

var stockCaptureDefaults = captureDefaults{512, -1, -1, -1}

// platformCaptureDefaults is current_platform.get_cudagraph_capture_defaults on a CUDA part
// (vllm/platforms/cuda.py:640-652@3b3ffc97, vllm/platforms/interface.py:1517-1527@3b3ffc97).
func platformCaptureDefaults(blackwell bool, maxNumSeqs int) captureDefaults {
	if blackwell {
		return captureDefaults{1024, 8192, maxNumSeqs, 8192}
	}
	return stockCaptureDefaults
}

// walkGrid is _walk_grid (vllm/config/compilation.py:76-84@3b3ffc97): sizes 1, ..., limit, each the next multiple of
// the largest power of two not above step(size).
func walkGrid(limit int, step func(float64) float64) []int {
	if limit <= 0 {
		return []int{}
	}
	grid, size := []int{}, 1
	for size < limit {
		grid = append(grid, size)
		stride := 1 << max(0, int(math.Floor(math.Log2(math.Max(1, step(float64(size)))))))
		size = (size/stride + 1) * stride
	}
	return append(grid, limit)
}

// prefillGrid is prefill_cudagraph_capture_grid (vllm/config/compilation.py:87-97@3b3ffc97).
func prefillGrid(maxTokens int, denseHead bool) []int {
	grid := walkGrid(maxTokens, func(t float64) float64 {
		return math.Min(t, math.Min(math.Max(8, t/4), 0.07*math.Max(t, 4096)))
	})
	if denseHead {
		for t := 1; t < 33; t++ {
			if t < maxTokens {
				grid = append(grid, t)
			}
		}
		grid = dedupSorted(grid)
	}
	return grid
}

// varlenDecodeGrid is varlen_decode_cudagraph_capture_grid (vllm/config/compilation.py:100-117@3b3ffc97).
func varlenDecodeGrid(maxTokens int, denseHead bool) []int {
	if maxTokens == 0 {
		return []int{}
	}
	grid := []int{1, 2, 4}
	if denseHead {
		grid = grid[:0]
		for t := 1; t < 33; t++ {
			grid = append(grid, t)
		}
	}
	low := 8
	grid = append(grid, low)
	for low < 1024 {
		for s := low + low/4; s < 2*low+1; s += low / 4 {
			grid = append(grid, s)
		}
		low *= 2
	}
	for s := 1024; s < 4096; s += 128 {
		grid = append(grid, s)
	}
	for s := 4096; s < maxTokens; s += 256 {
		grid = append(grid, s)
	}
	var out []int
	for _, s := range grid {
		if s < maxTokens {
			out = append(out, s)
		}
	}
	return dedupSorted(append(out, maxTokens))
}

// decodeGrid is decode_cudagraph_capture_grid (vllm/config/compilation.py:120-125@3b3ffc97).
func decodeGrid(maxRequests int) []int {
	return walkGrid(maxRequests, func(n float64) float64 { return 0.65 * math.Pow(n, 2.0/3.0) })
}

// validateGrid is validate_cudagraph_capture_grid (vllm/config/compilation.py:156-160@3b3ffc97).
func validateGrid(sizes []int, limit int) ([]int, error) {
	for _, s := range sizes {
		if s < 1 || s > limit {
			return nil, fmt.Errorf("lower: platform CUDA graph sizes must be integers in [1, %d] "+
				"(vllm/config/compilation.py:158-159)", limit)
		}
	}
	return dedupSorted(append([]int(nil), sizes...)), nil
}

// decodeShape is a (num_reqs, query_len) uniform decode graph.
type decodeShape struct{ reqs, q int }

// decodeShapes is decode_cudagraph_capture_shapes (vllm/config/compilation.py:52-66@3b3ffc97) for the query lengths
// queryLens (each mapped to the most requests its batches have, in ascending query length):
// sorted by query length, then requests.
func decodeShapes(sizes []int, queryLens [][2]int, maxTokens int) []decodeShape {
	sorted := dedupSorted(append([]int(nil), sizes...))
	seen := map[decodeShape]bool{}
	var out []decodeShape
	for _, ql := range queryLens {
		q, maxReqs := ql[0], ql[1]
		limit := min(maxReqs, maxTokens/q)
		if limit < 1 {
			continue
		}
		reachable := sorted[:min(len(sorted), sort.SearchInts(sorted, limit)+1)]
		for _, n := range reachable {
			s := decodeShape{min(n, limit), q}
			if !seen[s] {
				seen[s] = true
				out = append(out, s)
			}
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].q != out[j].q {
			return out[i].q < out[j].q
		}
		return out[i].reqs < out[j].reqs
	})
	return out
}

func cdiv(a, b int) int { return (a + b - 1) / b }

// CaptureSizes is VllmConfig._set_cudagraph_sizes (vllm/config/vllm.py:2587-2818@3b3ffc97) and
// the _split_cudagraph_capture_sizes it ends with (:2820-3003@3b3ffc97). Where they assert or
// raise, it returns an error with the same condition.
func CaptureSizes(in CaptureInput) (Capture, error) {
	if in.EnforceEager || in.Mode == GraphNone {
		return Capture{Sizes: []int{}, Mode: in.Mode}, nil
	}
	q := 1 + in.SpecTokens
	legacy := in.MaxCaptureSize != nil || in.Sizes != nil
	ceiling := 0
	var uniformDecode []int
	if in.MaxCaptureSize != nil {
		ceiling = *in.MaxCaptureSize
	} else {
		platform := platformCaptureDefaults(in.Blackwell, in.MaxNumSeqs).legacyMaxTokens
		ceiling = min(in.MaxNumSeqs*q*2, platform)
		if q > 1 {
			// request_counts (:2687-2694): a request-count ladder, scaled by the query length.
			counts := func(maxReqs int) []int {
				maxReqs = min(maxReqs, platform)
				var c []int
				for _, n := range []int{1, 2, 4} {
					if n <= maxReqs {
						c = append(c, n)
					}
				}
				for n := 8; n < min(maxReqs+1, 256); n += 8 {
					c = append(c, n)
				}
				for n := 256; n <= maxReqs; n += 16 {
					c = append(c, n)
				}
				return dedupSorted(append(c, maxReqs))
			}
			// One decode tier: dynamic speculative decoding is not modelled.
			for _, n := range counts(in.MaxNumSeqs) {
				if n*q <= ceiling {
					uniformDecode = append(uniformDecode, n*q)
				}
			}
			uniformDecode = dedupSorted(uniformDecode)
		} else if in.MaxNumSeqs <= ceiling {
			uniformDecode = []int{in.MaxNumSeqs}
		}
	}
	ceiling = min(in.MaxNumBatchedTokens, ceiling)
	if ceiling < 1 {
		return Capture{}, fmt.Errorf("lower: the maximum cudagraph size is %d; it is at least 1 when graphs are on "+
			"(vllm/config/vllm.py:2715-2718)", ceiling)
	}
	var sizes []int
	if in.Sizes != nil {
		if len(in.Sizes) == 0 {
			return Capture{}, fmt.Errorf("lower: cudagraph_capture_sizes is empty; it holds at least one size when graphs are on " +
				"(vllm/config/vllm.py:2722-2725)")
		}
		for _, s := range dedupSorted(append([]int(nil), in.Sizes...)) {
			if s <= in.MaxNumBatchedTokens {
				sizes = append(sizes, s)
			}
		}
	} else {
		if in.Interactivity {
			for i := 1; i <= min(ceiling, 32); i++ {
				sizes = append(sizes, i)
			}
		} else {
			for _, s := range []int{1, 2, 4} {
				if s <= ceiling {
					sizes = append(sizes, s)
				}
			}
		}
		if ceiling >= 8 {
			for s := 8; s < min(ceiling+1, 256); s += 8 {
				sizes = append(sizes, s)
			}
		}
		if ceiling >= 256 {
			for s := 256; s <= ceiling; s += 16 {
				sizes = append(sizes, s)
			}
		}
		if in.MaxNumBatchedTokens <= ceiling && !slices.Contains(sizes, in.MaxNumBatchedTokens) {
			sizes = append(sizes, in.MaxNumBatchedTokens)
		}
		for _, s := range uniformDecode {
			if s <= in.MaxNumBatchedTokens {
				sizes = append(sizes, s)
			}
		}
		sizes = dedupSorted(sizes)
	}
	valid := 0
	if len(sizes) > 0 {
		valid = sizes[len(sizes)-1]
	}
	if in.MaxCaptureSize != nil && *in.MaxCaptureSize != valid && in.Sizes != nil {
		return Capture{}, fmt.Errorf("lower: max_cudagraph_capture_size %d is not the largest of cudagraph_capture_sizes (%d); "+
			"vLLM refuses the pair at start-up (vllm/config/vllm.py:2776-2786)", *in.MaxCaptureSize, valid)
	}
	if sizes == nil {
		sizes = []int{}
	}
	return splitCaptureSizes(in, legacy, sizes, valid)
}

// splitCaptureSizes is _split_cudagraph_capture_sizes (vllm/config/vllm.py:2820-3003@3b3ffc97)
// with no split setting stated (uses_split_sizes false): the prefill token and decode request
// grids, each from the platform's defaults, or from the shared sizes when the deprecated settings
// are stated or the platform has no split limits, and every graph's token count recorded as the
// shared sizes.
func splitCaptureSizes(in CaptureInput, legacy bool, shared []int, sharedMax int) (Capture, error) {
	q := 1 + in.SpecTokens
	seqs, mnbt := in.MaxNumSeqs, in.MaxNumBatchedTokens
	defaults := stockCaptureDefaults
	if !legacy {
		defaults = platformCaptureDefaults(in.Blackwell, seqs)
	}
	out := Capture{Mode: in.Mode}
	if defaults.maxDecodeTokens >= 0 {
		out.MaxDecodeTokens = defaults.maxDecodeTokens
	}
	var err error
	if defaults.maxPrefillTokens >= 0 {
		limit := min(defaults.maxPrefillTokens, mnbt)
		if out.PrefillSizes, err = validateGrid(prefillGrid(limit, in.Interactivity), limit); err != nil {
			return Capture{}, err
		}
	} else {
		out.PrefillSizes = append([]int{}, shared...)
	}
	if defaults.maxDecodeRequests >= 0 {
		limit := min(defaults.maxDecodeRequests, seqs)
		if out.DecodeRequestSizes, err = validateGrid(decodeGrid(limit), limit); err != nil {
			return Capture{}, err
		}
	} else {
		// The request counts the query length rounds the shared sizes up to within the shared bound.
		var d []int
		for _, s := range shared {
			if cdiv(s, q)*q <= sharedMax {
				d = append(d, min(cdiv(s, q), seqs))
			}
		}
		out.DecodeRequestSizes = dedupSorted(d)
	}
	maxDecodeRequests := 0
	if n := len(out.DecodeRequestSizes); n > 0 {
		maxDecodeRequests = out.DecodeRequestSizes[n-1]
	}
	decodeMaxTokens := mnbt
	if out.MaxDecodeTokens != 0 {
		decodeMaxTokens = min(mnbt, out.MaxDecodeTokens)
	}
	decodeTokens := map[int]bool{}
	for _, s := range decodeShapes(out.DecodeRequestSizes, [][2]int{{q, seqs}}, decodeMaxTokens) {
		decodeTokens[s.reqs*s.q] = true
	}
	if in.AdaptiveVerification && in.SpecTokens > 0 {
		// get_varlen_decode_cudagraph_token_sizes (:843-863@3b3ffc97).
		maxTokens := min(maxDecodeRequests*q, mnbt)
		if out.MaxDecodeTokens != 0 {
			maxTokens = min(maxTokens, out.MaxDecodeTokens)
		}
		if out.VarlenDecodeSizes, err = validateGrid(varlenDecodeGrid(maxTokens, in.Interactivity), maxTokens); err != nil {
			return Capture{}, err
		}
		for _, s := range out.VarlenDecodeSizes {
			decodeTokens[s] = true
		}
	}
	tokens := map[int]bool{}
	for s := range decodeTokens {
		tokens[s] = true
	}
	// FULL_DECODE_ONLY captures no prefill graph, so the prefill sizes are left out, except when
	// the deprecated sizes alone are stated.
	if legacy || in.Mode.mixed() != GraphNone {
		for _, s := range out.PrefillSizes {
			tokens[s] = true
		}
	}
	for s := range tokens {
		out.Sizes = append(out.Sizes, s)
	}
	out.Sizes = dedupSorted(out.Sizes)
	if out.Sizes == nil {
		out.Sizes = []int{}
	}
	if n := len(out.Sizes); n > 0 {
		out.Max = out.Sizes[n-1]
	} else {
		out.Mode = GraphNone
	}
	return out, nil
}

func dedupSorted(x []int) []int {
	sort.Ints(x)
	return slices.Compact(x)
}

// Breakable is whether an architecture runs breakable CUDA graphs by default on CUDA
// (default_breakable_cudagraph_architectures, vllm/config/vllm.py:146-182@3b3ffc97: on CUDA,
// DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES, :99-143, and the Qwen3.5 architectures, :85-96). Such
// a piecewise replay runs one piece for each eager region, which the engine states in the plan
// and the cost model prices.
func Breakable(architecture string) bool {
	_, ok := breakable[architecture]
	_, qwen := qwen35Architectures[architecture]
	return ok || qwen
}

// BreakableArchitectures is DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES, sorted.
func BreakableArchitectures() []string {
	out := make([]string, 0, len(breakable))
	for a := range breakable {
		out = append(out, a)
	}
	sort.Strings(out)
	return out
}

// qwen35Architectures is _QWEN3_5_ARCHITECTURES (vllm/config/vllm.py:85-96@3b3ffc97).
var qwen35Architectures = map[string]struct{}{
	"Qwen3_5ForCausalLM": {}, "Qwen3_5ForConditionalGeneration": {}, "Qwen3_5MTP": {},
	"Qwen3_5MoeForCausalLM": {}, "Qwen3_5MoeForConditionalGeneration": {}, "Qwen3_5MoeMTP": {},
}

// breakable is DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES (vllm/config/vllm.py:99-143@3b3ffc97).
var breakable = map[string]struct{}{
	"AliceAIForCausalLM": {}, "BeamForCausalLM": {},
	"DeepseekV32MTPModel": {}, "DeepseekV32ForCausalLM": {}, "DeepseekV4ForCausalLM": {},
	"DeepseekV4ForConditionalGeneration": {}, "DeepSeekV4MTPModel": {}, "DeepseekV41ForCausalLM": {},
	"Dots3NoteForCausalLM": {}, "Dots3NoteMTPModel": {}, "ErgoForCausalLM": {},
	"Glm5NextForCausalLM": {}, "Glm5NextForConditionalGeneration": {}, "Glm5NextMTPModel": {},
	"GlmMoeDsaForCausalLM": {}, "HYV4ForCausalLM": {}, "HYV4FlashForCausalLM": {},
	"HYV4FlashVLForConditionalGeneration": {}, "HYV4MTPModel": {}, "HYV4DFlyModel": {},
	"InklingForCausalLM": {}, "InklingForConditionalGeneration": {}, "Inkling2ForConditionalGeneration": {},
	"Inkling2LoopForConditionalGeneration": {}, "KimiK3ForConditionalGeneration": {}, "KimiK3MTPModel": {},
	"KimiK31ForConditionalGeneration": {}, "KimiLinearForCausalLM": {}, "MiniCPM5MoEForCausalLM": {},
	"MiniMaxM3SparseForCausalLM": {}, "MiniMaxM3SparseForConditionalGeneration": {},
	"MistralLarge4ForCausalLM": {}, "MuseSparkForCausalLM": {}, "MuseSparkForConditionalGeneration": {},
	"Qwen4ExpForCausalLM": {}, "Qwen4ExpForConditionalGeneration": {}, "Qwen4MoeForConditionalGeneration": {},
	"Qwen4ExpMTP": {}, "Step5ForCausalLM": {}, "Step5ForConditionalGeneration": {},
}
