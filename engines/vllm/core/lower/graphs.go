// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/worker/gpu/cudagraph_utils.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408):
// _is_compatible (:107-134), CudaGraphManager._init_candidates (:281-421) and dispatch (:554-597),
// for a model without LoRA adapters, dynamic speculative decoding or microbatching. Also
// vllm/config/compilation.py (decode_cudagraph_capture_shapes, :52-66, and
// decode_cudagraph_capture_max_tokens, :69-73).

package lower

import (
	"fmt"
	"sort"
)

// Descriptor is BatchExecutionDescriptor: the graph a batch replays, or the shape it runs
// without one. Reqs, Uniform and MaxQueryLen are nil where vLLM's are None.
type Descriptor struct {
	Mode        GraphMode
	Tokens      int
	Reqs        *int
	Uniform     *int
	MaxQueryLen *int
}

func ptr(n int) *int { return &n }

func eq(a, b *int) bool { return a != nil && b != nil && *a == *b }

// GraphManager is the runner's CudaGraphManager for one set of captured graphs: it dispatches a
// batch to the graph that serves it and reports the padded shape.
type GraphManager struct {
	// candidates is _candidates: a token count to the token-keyed descriptors to try.
	candidates map[int][]Descriptor
	// decode is _decode_descs: a query length to the uniform decode descriptors indexed by
	// request count, entry n the smallest graph that takes n requests.
	decode map[int][]Descriptor
}

// ManagerInput is what the manager is built from.
type ManagerInput struct {
	// Mode is the cudagraph mode the runner got (resolve_cudagraph_mode_and_sizes).
	Mode GraphMode
	// Capture is the resolved capture of CaptureSizes.
	Capture Capture
	// MaxNumReqs is max_num_seqs, and DecodeQueryLen the runner's decode_query_len: draft tokens
	// plus the new tokens sampled per step.
	MaxNumReqs, DecodeQueryLen int
	// MaxModelLen is model_config.max_model_len, which bounds the prefill sizes to
	// MaxNumReqs * MaxModelLen tokens; 0 is no bound.
	MaxModelLen int
	// VarlenDecode is the runner's varlen_decode, on under adaptive verification: the decode
	// graphs are Capture.VarlenDecodeSizes.
	VarlenDecode bool
}

// NewGraphManager builds the manager (CudaGraphManager.__init__ and _init_candidates). A manager
// of mode NONE dispatches every batch eagerly.
func NewGraphManager(in ManagerInput) (*GraphManager, error) {
	if in.MaxNumReqs < 1 || in.DecodeQueryLen < 1 {
		return nil, fmt.Errorf("lower: a graph manager of %d requests and decode query length %d", in.MaxNumReqs, in.DecodeQueryLen)
	}
	g := &GraphManager{candidates: map[int][]Descriptor{}, decode: map[int][]Descriptor{}}
	if in.Mode == GraphNone {
		return g, nil
	}
	var prefill []int
	for _, n := range dedupSorted(append([]int(nil), in.Capture.PrefillSizes...)) {
		if in.MaxModelLen <= 0 || n <= in.MaxNumReqs*in.MaxModelLen {
			prefill = append(prefill, n)
		}
	}
	decodeMode, mixed, separate := in.Mode.decode(), in.Mode.mixed(), in.Mode.separate()
	var decodeDescs, tokenKeyed []Descriptor
	captureDecode := separate && decodeMode != GraphNone
	if captureDecode && in.VarlenDecode {
		for _, n := range in.Capture.VarlenDecodeSizes {
			tokenKeyed = append(tokenKeyed, Descriptor{Mode: decodeMode, Tokens: n,
				Reqs: ptr(min(n, in.MaxNumReqs)), MaxQueryLen: ptr(in.DecodeQueryLen)})
		}
	} else if captureDecode {
		// decode_cudagraph_capture_max_tokens: the recorded max within the decode token budget.
		maxTokens := in.Capture.Max
		if in.Capture.MaxDecodeTokens != 0 {
			maxTokens = min(maxTokens, in.Capture.MaxDecodeTokens)
		}
		q := in.DecodeQueryLen
		for _, s := range decodeShapes(in.Capture.DecodeRequestSizes, [][2]int{{q, in.MaxNumReqs}}, maxTokens) {
			decodeDescs = append(decodeDescs, Descriptor{Mode: decodeMode, Tokens: s.reqs * s.q, Reqs: ptr(s.reqs), Uniform: ptr(s.q)})
		}
	}
	if mixed != GraphNone {
		for _, n := range prefill {
			d := Descriptor{Mode: mixed, Tokens: n}
			if mixed == GraphFull {
				d.Reqs = ptr(min(n, in.MaxNumReqs))
			}
			tokenKeyed = append(tokenKeyed, d)
		}
	}
	// A uniform decode batch looks up its request count among the graphs of its own query length.
	groups := map[int][]Descriptor{}
	for _, d := range decodeDescs {
		groups[*d.Uniform] = append(groups[*d.Uniform], d)
	}
	for q, group := range groups {
		sort.SliceStable(group, func(i, j int) bool { return group[i].Tokens < group[j].Tokens })
		var table []Descriptor
		for _, d := range group {
			for len(table) < *d.Reqs+1 {
				table = append(table, d)
			}
		}
		g.decode[q] = table
	}
	for _, mode := range []GraphMode{GraphFull, GraphPiecewise} {
		var ds []Descriptor
		for _, d := range tokenKeyed {
			if d.Mode == mode {
				ds = append(ds, d)
			}
		}
		sort.SliceStable(ds, func(i, j int) bool { return ds[i].Tokens < ds[j].Tokens })
		start := 0
		for i := 0; i < len(ds); {
			j := i
			for j < len(ds) && ds[j].Tokens == ds[i].Tokens {
				j++
			}
			for k := start; k <= ds[i].Tokens; k++ {
				g.candidates[k] = append(g.candidates[k], ds[i:j]...)
			}
			start = ds[i].Tokens + 1
			i = j
		}
	}
	return g, nil
}

// Dispatch is CudaGraphManager.dispatch (:554-597): a uniform decode batch first tries the
// smallest decode graph of its query length that covers the token count; then the first
// token-keyed candidate compatible with the batch, or an eager descriptor of the batch's own
// shape. uniform is the per-request token count of a uniform decode batch and maxQueryLen the
// bound a varlen graph checks; nil is None.
func (g *GraphManager) Dispatch(reqs, tokens int, uniform, maxQueryLen *int) Descriptor {
	if tokens > 0 {
		candidates := g.candidates[tokens]
		if uniform != nil {
			table := g.decode[*uniform]
			if n := cdiv(tokens, *uniform); n < len(table) {
				candidates = append([]Descriptor{table[n]}, candidates...)
			}
		}
		for _, d := range candidates {
			if compatible(d, reqs, tokens, uniform, maxQueryLen) {
				return d
			}
		}
	}
	return Descriptor{Mode: GraphNone, Tokens: tokens, Reqs: ptr(reqs)}
}

// compatible is _is_compatible (:107-134): a graph with no uniform count serves any, one with no
// request count needs no request padding, and a graph that bounds the query length serves only a
// batch that states a bound within it.
func compatible(d Descriptor, reqs, tokens int, uniform, maxQueryLen *int) bool {
	return (d.Uniform == nil || eq(d.Uniform, uniform)) &&
		(d.MaxQueryLen == nil || (maxQueryLen != nil && *d.MaxQueryLen >= *maxQueryLen)) &&
		(d.Reqs == nil || *d.Reqs >= reqs) &&
		d.Tokens >= tokens
}
