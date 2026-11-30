package kernelmodel

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/internal/testgz"
)

func packedDSAScenario(t *testing.T, extra string) (string, Repos) {
	t.Helper()
	doc := `kind: Scenario
name: k31
engine: {kind: vllm}
model: kimi-k3.1
coefficients: [cost-model-primitives, cost-model-collectives, cost-model-host-overheads, cost-model-attention, cost-model-recurrent, cost-model-memory, cost-model-fabric, cost-model-offload-tiers]
cluster:
  hardware: b200
  fabric: ib-400g
  nodes: 2
  gpus_per_node: 8
---
kind: Deployment
name: k31
pools:
  - role: colocated
    nodes: 2
    parallel: {tp: 8, pp: 2, dp: 1, enable_expert_parallel: false}
    engine:
      max_model_len: 1048576
` + extra
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "k31.yaml"), []byte(doc), 0o644); err != nil {
		t.Fatal(err)
	}
	r := repos()
	r.Scenarios = dir
	return "k31.yaml", r
}

// Kimi-K3.1 beside its KDA layers was refused ("sparse_mla attention beside recurrent layers is not
// mapped"). Its layers now register the indexer's key cache and the main latent, packed with the KDA
// states into one block row, and the engine's block size is the one vLLM's own packed_dsa_block_size
// answers (oracle/kimik3: the golden's case for this model's layer counts, state page, latent, index
// head, tensor parallelism and alignment), with no Mamba page padded.
func TestKimiK31PacksItsDSALayersAndKDAStatesIntoOneRow(t *testing.T) {
	name, r := packedDSAScenario(t, "      block_size: 64\n")
	m, err := Open(name, r)
	if err != nil {
		t.Fatalf("kimi-k3.1 beside KDA layers is refused: %v", err)
	}
	runs, err := m.KVLayers()
	if err != nil {
		t.Fatal(err)
	}
	var dsa, kda, state, latent, index int
	for _, run := range runs {
		switch {
		case run.Spec == "mamba":
			kda += run.Count
			state = run.StateBytes
			if run.PageSizePadded != 0 {
				t.Errorf("a packed row pads no Mamba page; the KDA run has page_size_padded %d", run.PageSizePadded)
			}
		case run.Spec == "mla" && run.HeadSize == 576:
			dsa += run.Count
			latent = run.HeadSize * run.ElemBytes
			if !run.BlockOutermost {
				t.Error("the main latent's run is not marked block-outermost")
			}
		case run.Spec == "mla":
			index = run.HeadSize
		default:
			t.Errorf("a %s run beside the packed DSA layers: %+v", run.Spec, run)
		}
	}
	if dsa != 24 || kda != 69 {
		t.Fatalf("%d DSA and %d KDA layers; the catalog graph has 24 and 69", dsa, kda)
	}
	if index != 132 {
		t.Errorf("the indexer's key is %d bytes a token, want 132 (128 FP8 values and a 4-byte scale)", index)
	}
	raw, err := testgz.ReadFile("../vllm/testdata/vllm_kimik3_packed.json")
	if err != nil {
		t.Fatal(err)
	}
	var doc struct {
		Cases []struct {
			NumDSA       int64 `json:"num_dsa"`
			NumKDA       int64 `json:"num_kda"`
			StateBytes   int64 `json:"state_bytes"`
			MLABytes     int64 `json:"mla_bytes"`
			IndexHeadDim int64 `json:"index_head_dim"`
			DraftBytes   int64 `json:"draft_bytes"`
			TP           int64 `json:"tp"`
			Alignment    int64 `json:"alignment"`
			Block        int64 `json:"block"`
			FP4          bool  `json:"fp4"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	s, err := m.Settings()
	if err != nil {
		t.Fatal(err)
	}
	want := int64(-1)
	for _, c := range doc.Cases {
		if c.NumDSA == 24 && c.NumKDA == 69 && c.StateBytes == int64(state) && c.MLABytes == int64(latent) && c.IndexHeadDim == 128 &&
			!c.FP4 && c.DraftBytes == 0 && c.TP == 8 && c.Alignment == 64 {
			want = c.Block
		}
	}
	if want < 0 {
		t.Fatalf("the oracle's grid holds no case for this model (state %d B, latent %d B): add it to oracle/kimik3", state, latent)
	}
	if int64(s.BlockSize) != want {
		t.Errorf("block size %d, vLLM's packed_dsa_block_size answers %d", s.BlockSize, want)
	}
}
