// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/disaggregation/decode.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).

package disagg

import (
	"fmt"
	"slices"

	"github.com/inference-sim/inference-sim/engines/sglang/core/cache"
)

// DecodeRequestPool is DecodeReqToTokenPool (decode.py:222-330@c4af57ff): the decode node's request
// rows. It holds size rows for the running requests and preAllocSize more for the requests
// whose KV is being received, so that preallocation can unblock the prefill node. It differs from
// the ordinary pool in the order of its free list: rows are taken from the front and returned
// to the back (decode.py:295-330), the opposite of ReqToTokenPool's.
type DecodeRequestPool struct {
	size, preAlloc, maxContextLen int
	free                          []int
	head                          int
	rows                          map[int][]int64
	generation                    []int64
}

// NewDecodeRequestPool is __init__ (decode.py:243-273): rows 1..size+preAllocSize are free; row
// 0 is padding.
func NewDecodeRequestPool(size, maxContextLen, preAllocSize int) *DecodeRequestPool {
	p := &DecodeRequestPool{size: size, preAlloc: preAllocSize, maxContextLen: maxContextLen,
		rows: map[int][]int64{}, generation: make([]int64, size+preAllocSize+1)}
	p.Clear()
	return p
}

func (p *DecodeRequestPool) Size() int          { return p.size }
func (p *DecodeRequestPool) PreAllocSize() int  { return p.preAlloc }
func (p *DecodeRequestPool) MaxContextLen() int { return p.maxContextLen }

// AvailableSize is decode.py:278-279.
func (p *DecodeRequestPool) AvailableSize() int { return len(p.free) - p.head }

// Alloc is decode.py:295-316: a request that holds a row keeps it, each other request takes the
// next row at the front of the free list, in order.
func (p *DecodeRequestPool) Alloc(reqs []*cache.Req) ([]int, bool) {
	need := 0
	for _, r := range reqs {
		if r.KV.ReqPoolIdx == nil {
			need++
		} else if r.KV.KVAllocatedLen <= 0 {
			panic("a reused row must carry allocated KV")
		}
	}
	if need > p.AvailableSize() {
		return nil, false
	}
	taken := p.free[p.head : p.head+need]
	p.head += need
	k := 0
	out := make([]int, len(reqs))
	for i, r := range reqs {
		if r.KV.ReqPoolIdx == nil {
			row := taken[k]
			k++
			r.KV.ReqPoolIdx = &row
			p.generation[row]++
		}
		out[i] = *r.KV.ReqPoolIdx
	}
	if p.head > 64 && p.head*2 > len(p.free) {
		p.free = slices.Clone(p.free[p.head:])
		p.head = 0
	}
	return out, true
}

// Free is decode.py:318-321: the row joins the back of the free list.
func (p *DecodeRequestPool) Free(req *cache.Req) {
	if req.KV.ReqPoolIdx == nil {
		panic("request must have req_pool_idx")
	}
	p.free = append(p.free, *req.KV.ReqPoolIdx)
	req.KV.ReqPoolIdx = nil
}

// Clear is decode.py:323-325.
func (p *DecodeRequestPool) Clear() {
	p.free = make([]int, p.size+p.preAlloc)
	p.head = 0
	for i := range p.free {
		p.free[i] = i + 1
	}
}

// Write sets row positions [start, start+len(values)) of a row (decode.py:275-276).
func (p *DecodeRequestPool) Write(row, start int, values []int64) {
	if row < 0 || row > p.size+p.preAlloc || start < 0 || start+len(values) > p.maxContextLen {
		panic(fmt.Sprintf("write of %d slots at row %d position %d outside a %dx%d pool", len(values), row,
			start, p.size+p.preAlloc+1, p.maxContextLen))
	}
	r := p.rows[row]
	if end := start + len(values); end > len(r) {
		r = append(r, make([]int64, end-len(r))...)
	}
	copy(r[start:], values)
	p.rows[row] = r
}

// Row is the slots written to a row.
func (p *DecodeRequestPool) Row(row int) []int64 { return slices.Clone(p.rows[row]) }

// SchedulableTokenCapacity is decode.py:284-285.
func (p *DecodeRequestPool) SchedulableTokenCapacity(physicalCapacity int) int {
	return physicalCapacity
}

// AllocAuxToLengths is decode.py:287-293: nothing without an aux cache.
func (p *DecodeRequestPool) AllocAuxToLengths(reqPoolIndices, targetSeqLens []int) {}

// FreeRows lists the free rows in the order they will be taken.
func (p *DecodeRequestPool) FreeRows() []int { return slices.Clone(p.free[p.head:]) }
