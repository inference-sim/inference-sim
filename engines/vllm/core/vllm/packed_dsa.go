// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/models/kimi_k3/common/dsa_cache.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).

package vllm

import (
	"fmt"
)

// packedPDReferenceTP is _PD_REFERENCE_TP: block sizes stay divisible across tensor-parallel sizes up
// to it, so a prefill and a decode pool of different widths can pair blocks (dsa_cache.py:171-173@3b3ffc97).
const packedPDReferenceTP = 16

// mxfp4BlockSize is MXFP4_BLOCK_SIZE, the values one UE8M0 scale covers
// (vllm/model_executor/layers/sparse_attn_indexer.py).
const mxfp4BlockSize = 32

// IndexerCacheEntryBytes is indexer_cache_entry_bytes: the indexer's key bytes a token, FP8 values
// and one 4-byte scale, or MXFP4 values (two a byte) and one UE8M0 byte a block of 32.
func IndexerCacheEntryBytes(headDim int, fp4 bool) int64 {
	if fp4 {
		return int64(headDim/2 + headDim/mxfp4BlockSize)
	}
	return int64(headDim + 4)
}

// PackedDSAInput is what packed_dsa_block_size reads of a Kimi-K3.1 deployment.
type PackedDSAInput struct {
	// NumDSA and NumKDA are the full-attention (DSA) layers and the KDA layers (linear_attn_config's
	// full_attn_layers and kda_layers).
	NumDSA, NumKDA int
	// IndexHeadDim is dsa_config.index_head_dim, and IndexFP4 whether the indexer keeps MXFP4 keys.
	IndexHeadDim int
	IndexFP4     bool
	// MLABytesPerToken is the attention page of one token on a rank (the main latent's), StateBytes the
	// KDA state's Mamba page, and Alignment lcm(backend_block_alignment, checkpoint_alignment).
	MLABytesPerToken, StateBytes, Alignment int64
	// DraftBytesPerToken is a dense MLA draft's bytes a token (dense_mla_draft_bytes_per_token), zero
	// for no such draft.
	DraftBytesPerToken int64
	// TP is tensor_parallel_size.
	TP int
}

// PackedDSABlockSize is packed_dsa_block_size: the block size of the packed cache of a KDA-hybrid DSA
// model. A block row holds every DSA layer's MLA and indexer pages and a dense MLA draft's, and is
// sized to fit as many KDA states as there are DSA layers. The KDA state shards with TP and the row
// does not, so the block is rounded at lcm(16, tp) and scaled by that over tp, which keeps the blocks
// of different TP sizes divisible.
func PackedDSABlockSize(in PackedDSAInput) (int64, error) {
	switch {
	case in.NumDSA < 1 || in.NumKDA < 1:
		return 0, fmt.Errorf("vllm: packed DSA block size: %d DSA and %d KDA layers", in.NumDSA, in.NumKDA)
	case in.TP < 1 || in.Alignment < 1 || in.StateBytes < 1 || in.MLABytesPerToken < 1 || in.IndexHeadDim < 1:
		return 0, fmt.Errorf("vllm: packed DSA block size: tp %d, alignment %d, state %d B, latent %d B, index head %d",
			in.TP, in.Alignment, in.StateBytes, in.MLABytesPerToken, in.IndexHeadDim)
	}
	numDSA, numKDA := int64(in.NumDSA), int64(in.NumKDA)
	statesPerRow := hybridCeilDiv(numKDA, hybridCeilDiv(numKDA, numDSA))
	rowBytesPerToken := numDSA*(in.MLABytesPerToken+IndexerCacheEntryBytes(in.IndexHeadDim, in.IndexFP4)) + in.DraftBytesPerToken
	tp := int64(in.TP)
	refTP := lcm64(packedPDReferenceTP, tp)
	units := hybridCeilDiv(statesPerRow*in.StateBytes*tp, in.Alignment*refTP*rowBytesPerToken)
	return in.Alignment * units * (refTP / tp), nil
}

func lcm64(a, b int64) int64 {
	g, h := uint64(a), uint64(b)
	for h != 0 {
		g, h = h, g%h
	}
	return a / int64(g) * b
}
