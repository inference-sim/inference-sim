package vllm

import (
	"encoding/json"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/internal/testgz"
)

// vLLM's own packed_dsa_block_size and indexer_cache_entry_bytes (oracle/kimik3/oracle.py, run
// unmodified over a grid of Kimi-K3.1's layer counts and its neighbours) answer the same block size
// and indexer bytes as PackedDSABlockSize and IndexerCacheEntryBytes, for every case.
func TestPackedDSABlockSizeEqualsVLLMs(t *testing.T) {
	raw, err := testgz.ReadFile("testdata/vllm_kimik3_packed.json")
	if err != nil {
		t.Fatal(err)
	}
	var doc struct {
		Cases []struct {
			NumDSA       int   `json:"num_dsa"`
			NumKDA       int   `json:"num_kda"`
			StateBytes   int64 `json:"state_bytes"`
			MLABytes     int64 `json:"mla_bytes"`
			IndexHeadDim int   `json:"index_head_dim"`
			FP4          bool  `json:"fp4"`
			DraftBytes   int64 `json:"draft_bytes"`
			TP           int   `json:"tp"`
			Alignment    int64 `json:"alignment"`
			Block        int64 `json:"block"`
			IndexBytes   int64 `json:"index_bytes"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	if len(doc.Cases) < 2000 {
		t.Fatalf("%d cases; the oracle's grid holds thousands", len(doc.Cases))
	}
	for i, c := range doc.Cases {
		if got := IndexerCacheEntryBytes(c.IndexHeadDim, c.FP4); got != c.IndexBytes {
			t.Fatalf("case %d (%+v): indexer entry %d B, vLLM %d B", i, c, got, c.IndexBytes)
		}
		got, err := PackedDSABlockSize(PackedDSAInput{NumDSA: c.NumDSA, NumKDA: c.NumKDA, IndexHeadDim: c.IndexHeadDim,
			IndexFP4: c.FP4, MLABytesPerToken: c.MLABytes, StateBytes: c.StateBytes, Alignment: c.Alignment,
			DraftBytesPerToken: c.DraftBytes, TP: c.TP})
		if err != nil {
			t.Fatalf("case %d: %v", i, err)
		}
		if got != c.Block {
			t.Fatalf("case %d (%+v): block %d, vLLM %d", i, c, got, c.Block)
		}
	}
}

// A model that packs its pages sizes the row itself: the block is the packed size and no Mamba page
// is padded, where the unpacked alignment pads the Mamba page to the attention page.
func TestAPackedRowPadsNoMambaPage(t *testing.T) {
	in := HybridBlockInput{Block: 16, AttnPage1Token: 656, MambaPage: 9437184, KernelBlockMin: 64, BackendBlockLCM: 64,
		MLA: true, MambaCacheMode: "align"}
	plain, err := AlignHybridBlockSize(in)
	if err != nil {
		t.Fatal(err)
	}
	if plain.PageSizePadded == 0 {
		t.Fatalf("the unpacked alignment padded no page (block %d): the case does not show the difference", plain.BlockSize)
	}
	in.Packed = 4096
	packed, err := AlignHybridBlockSize(in)
	if err != nil {
		t.Fatal(err)
	}
	if packed.BlockSize != 4096 || packed.MambaBlockSize != 4096 || packed.PageSizePadded != 0 {
		t.Errorf("a packed row of 4096: block %d, mamba block %d, padded page %d; want 4096, 4096, 0",
			packed.BlockSize, packed.MambaBlockSize, packed.PageSizePadded)
	}
	in.Block = 8192
	if got, _ := AlignHybridBlockSize(in); got.BlockSize != 8192 {
		t.Errorf("a stated block of 8192 beside a packed 4096 became %d: the platform only raises the block", got.BlockSize)
	}
}
