// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/platforms/interface.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408):
// Platform._align_hybrid_block_size (:987-1247), which update_block_size_for_backend runs for a
// hybrid attention/Mamba model after the attention backends' block size is chosen (:797-841).

package vllm

import (
	"fmt"
)

// HybridBlockInput is what _align_hybrid_block_size reads. The caller states the backend
// facts; the function is the arithmetic.
type HybridBlockInput struct {
	// Block is cache_config.block_size when the alignment starts: the stated block_size, or the
	// size every attention backend accepts (update_block_size_for_backend phase 1,
	// interface.py:818-830@3b3ffc97).
	Block int
	// AttnPage1Token is the attention page of one token on a rank: an AttentionSpec (or, for an
	// MLA model, MLAAttentionSpec) of block_size 1 after the first backend's customize_spec
	// (interface.py:1020-1124@3b3ffc97; vLLM 43c7ceb404 applies it to the MLA page too), in bytes.
	// For the cache dtypes the caller sizes (auto, float16, bfloat16, fp8) no CUDA backend's
	// customize_spec changes the page: MLACommonBackend adds a scale pair only for per-token-head
	// modes (mla_attention.py:1999-2012@3b3ffc97), and the sparse MLA backends set block_stride_alignment
	// (sparse_utils.py:60-63), which page_size_bytes does not read (kv_cache_interface.py:246-253).
	AttnPage1Token int64
	// MambaPage is the Mamba page, MambaSpec(block_size=-1).page_size_bytes: the state tensors'
	// bytes (interface.py:1137-1153@3b3ffc97). Zero returns the input unchanged (:1154-1155).
	MambaPage int64
	// KernelBlockMin is the smallest kernel block of the first attention backend
	// (get_supported_kernel_block_sizes, a MultipleOf's base), and BackendBlockLCM the least
	// common multiple of every attention backend's smallest (interface.py:1157-1174@3b3ffc97).
	KernelBlockMin, BackendBlockLCM int
	// MLA is model_config.use_mla: the kernel block alignment is at least 128 so a TRTLLM or
	// FlashInfer MLA decode kernel's physical blocks stay aligned (interface.py:1078-1082).
	MLA bool
	// MambaCacheMode is the mode that runs, "align" (prefix caching on) or "none". In align mode
	// mamba_block_size is the aligned block size (interface.py:1220-1221@3b3ffc97). In none mode
	// it stays what MambaModelConfig set, MambaBlockSize (max_model_len).
	MambaCacheMode string
	MambaBlockSize int
	// CheckpointAlignment is get_mamba_prefill_checkpoint_alignment: the least common multiple
	// of every Mamba layer's prefill checkpoint alignment, with prefix caching on, or zero where a
	// layer exports none. In align mode the kernel block alignment is a multiple of it, so an
	// internal prefill checkpoint lands on a block boundary (interface.py:1180-1187@3b3ffc97;
	// vllm/model_executor/layers/mamba/abstract.py:128-159@3b3ffc97).
	CheckpointAlignment int
	// Packed is the block size the model class answers with when it packs every layer's page into
	// one block row (get_packed_hybrid_block_size, interface.py:1190-1209@3b3ffc97), or zero for a
	// model that does not (the method is absent, or answers None). A packed block is taken as the
	// attention block size and no page is padded.
	Packed int64
}

// HybridBlock is the engine settings _align_hybrid_block_size leaves.
type HybridBlock struct {
	// BlockSize is cache_config.block_size: the attention block, no smaller than the input's.
	BlockSize int
	// MambaBlockSize is cache_config.mamba_block_size.
	MambaBlockSize int
	// PageSizePadded is cache_config.mamba_page_size_padded: the attention page, to which the
	// Mamba page is padded so the two are equal; zero when they already are (:1226-1247).
	PageSizePadded int64
}

// AlignHybridBlockSize is _align_hybrid_block_size (vllm/platforms/interface.py:987-1247@3b3ffc97):
// the smallest attention block size, a multiple of the kernel block alignment and of every
// backend's smallest kernel block, whose attention page holds one Mamba page; the engine's block
// size is that or the input's, whichever is larger.
func AlignHybridBlockSize(in HybridBlockInput) (HybridBlock, error) {
	out := HybridBlock{BlockSize: in.Block, MambaBlockSize: in.MambaBlockSize}
	if in.MambaCacheMode == "align" {
		out.MambaBlockSize = in.Block
	}
	switch {
	case in.Block <= 0:
		return HybridBlock{}, fmt.Errorf("vllm: hybrid block alignment: block size %d", in.Block)
	case in.MambaPage < 0 || in.AttnPage1Token <= 0:
		return HybridBlock{}, fmt.Errorf("vllm: hybrid block alignment: attention page %d bytes a token and mamba page %d bytes",
			in.AttnPage1Token, in.MambaPage)
	case in.KernelBlockMin <= 0 || in.BackendBlockLCM <= 0:
		return HybridBlock{}, fmt.Errorf("vllm: hybrid block alignment: kernel block minimum %d and backend lcm %d",
			in.KernelBlockMin, in.BackendBlockLCM)
	case in.MambaCacheMode != "align" && in.MambaCacheMode != "none":
		return HybridBlock{}, fmt.Errorf("vllm: hybrid block alignment: mamba_cache_mode %q", in.MambaCacheMode)
	}
	if in.MambaPage == 0 {
		return out, nil
	}
	align := int64(max(in.KernelBlockMin, in.Block))
	if in.MLA {
		align = max(align, 128)
	}
	if in.MambaCacheMode == "align" && in.CheckpointAlignment > 1 {
		align = hybridLCM(align, int64(in.CheckpointAlignment))
	}
	attn := align * hybridCeilDiv(in.MambaPage, align*in.AttnPage1Token)
	lcm := int64(in.BackendBlockLCM)
	attn = lcm * hybridCeilDiv(attn, lcm)
	if in.Packed > 0 {
		attn = in.Packed
	}
	if int64(in.Block) < attn {
		out.BlockSize = int(attn)
	}
	if in.MambaCacheMode == "align" {
		out.MambaBlockSize = out.BlockSize
	}
	if in.Packed > 0 {
		return out, nil // a packed row sizes itself: no Mamba page is padded (interface.py:1196-1197)
	}
	if page := int64(out.BlockSize) * in.AttnPage1Token; page != in.MambaPage {
		out.PageSizePadded = page
	}
	return out, nil
}

func hybridCeilDiv(a, b int64) int64 { return (a + b - 1) / b }

func hybridLCM(a, b int64) int64 {
	x, y := a, b
	for y != 0 {
		x, y = y, x%y
	}
	return a / x * b
}
