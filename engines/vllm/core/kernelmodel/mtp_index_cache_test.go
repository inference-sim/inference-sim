package kernelmodel

import (
	"os"
	"path/filepath"
	"testing"
)

// MiniMax-M3's MTP module is a decoder layer built with a sparse attention
// (MiniMaxM3DecoderLayer force_sparse_attn, vllm/models/minimax_m3/nvidia/mtp.py), which owns a
// lightning indexer, so the drafter registers an indexer key cache beside its main cache exactly as
// a target sparse layer does. The scenario was refused "drafter layer kind sparse_attn_moe states a
// index cache, which is not mapped to a KV cache spec".
func TestMiniMaxM3MTPDrafterRegistersItsIndexerCache(t *testing.T) {
	const doc = `kind: Scenario
name: mtpidx
engine: {kind: vllm}
model: minimax-m3-nvfp4
coefficients: [cost-model-primitives, cost-model-collectives, cost-model-host-overheads, cost-model-attention, cost-model-recurrent, cost-model-memory, cost-model-fabric, cost-model-offload-tiers]
cluster: {hardware: b200, nodes: 1, gpus_per_node: 8}
---
kind: Deployment
name: mtpidx
pools:
  - role: colocated
    nodes: 1
    parallel: {tp: 4, pp: 1, dp: 1, enable_expert_parallel: false}
    engine:
      max_model_len: 9472
      block_size: 16
      speculative_config: {method: mtp, num_speculative_tokens: 3}
`
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "mtpidx.yaml"), []byte(doc), 0o644); err != nil {
		t.Fatal(err)
	}
	r := repos()
	r.Scenarios = dir
	m, err := Open("mtpidx.yaml", r)
	if err != nil {
		t.Fatalf("the MTP scenario is refused: %v", err)
	}
	runs, err := m.KVLayers()
	if err != nil {
		t.Fatal(err)
	}
	var targetIdx, draftIdx, draftMain *KVLayerRun
	for i := range runs {
		switch {
		case runs[i].Spec == "indexer" && !runs[i].Draft:
			targetIdx = &runs[i]
		case runs[i].Spec == "indexer" && runs[i].Draft:
			draftIdx = &runs[i]
		case runs[i].Draft:
			draftMain = &runs[i]
		}
	}
	if targetIdx == nil || draftIdx == nil || draftMain == nil {
		t.Fatalf("runs lack a target indexer, a drafter indexer or a drafter main cache: %+v", runs)
	}
	if draftIdx.ElemBytes != targetIdx.ElemBytes || draftIdx.NumKVHeads != 1 {
		t.Errorf("the drafter's indexer is %d heads of %d bytes, the target's %d bytes: one key head, the same dtype",
			draftIdx.NumKVHeads, draftIdx.ElemBytes, targetIdx.ElemBytes)
	}
	if draftIdx.Count != draftMain.Count {
		t.Errorf("%d drafter indexer caches beside %d main caches: each sparse layer registers one of each",
			draftIdx.Count, draftMain.Count)
	}
}
