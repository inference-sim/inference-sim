// Original to blis-vllm.

package vllmengine

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"gopkg.in/yaml.v3"
)

// The oracle's --draft-kv-pool plan case states what this engine derives for the opt-in Ergo
// scenario: its KV layers, block size, batch limits, context length and KV memory per rank, so the
// plan vLLM records for it (core/vllm TestDraftKVPoolPlanAgainstVLLM) is the plan for that run.
func TestErgoDraftKVPoolPlanInputs(t *testing.T) {
	Register()
	abs, err := filepath.Abs(filepath.Join("..", "..", "..", "testdata", "scenarios", "ergo", "ergo-gb200-dep2-tp4-dspark-pr72024.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	p, err := open(engine.Spec{Kind: "vllm", UpstreamVersion: "0.35.0+3b3ffc977c2a", Roots: map[string]string{RootScenario: abs}}, nil)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	block := p.complete(yaml.Node{})
	var got struct {
		KVLayers            []map[string]any `yaml:"kv_layers"`
		BlockSize           int              `yaml:"block_size"`
		MaxNumSeqs          int              `yaml:"max_num_seqs"`
		MaxNumBatchedTokens int              `yaml:"max_num_batched_tokens"`
		MaxModelLen         int              `yaml:"max_model_len"`
		KVAvailableBytes    int64            `yaml:"kv_available_bytes"`
		KVPageBytes         int64            `yaml:"kv_page_bytes"`
	}
	if err := block.Decode(&got); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join("..", "oracle", "scenarios", "overlay-72024", "ergo-dspark-draft-kv-pool-plan.json"))
	if err != nil {
		t.Fatal(err)
	}
	var sc struct {
		Config struct {
			KVLayers            []map[string]any `json:"kv_layers"`
			BlockSize           int              `json:"block_size"`
			MaxNumSeqs          int              `json:"max_num_seqs"`
			MaxNumBatchedTokens int              `json:"max_num_batched_tokens"`
			MaxModelLen         int              `json:"max_model_len"`
			KVAvailableBytes    int64            `json:"kv_available_bytes"`
		} `json:"config"`
	}
	if err := json.Unmarshal(raw, &sc); err != nil {
		t.Fatal(err)
	}
	// One shape for both: JSON numbers.
	norm := func(v any) any {
		b, _ := json.Marshal(v)
		var out any
		_ = json.Unmarshal(b, &out)
		return out
	}
	if !reflect.DeepEqual(norm(got.KVLayers), norm(sc.Config.KVLayers)) {
		t.Errorf("kv_layers differ:\nengine %v\noracle %v", norm(got.KVLayers), norm(sc.Config.KVLayers))
	}
	if got.BlockSize != sc.Config.BlockSize || got.MaxNumSeqs != sc.Config.MaxNumSeqs ||
		got.MaxNumBatchedTokens != sc.Config.MaxNumBatchedTokens || got.MaxModelLen != sc.Config.MaxModelLen ||
		got.KVAvailableBytes != sc.Config.KVAvailableBytes {
		t.Errorf("engine block_size %d, max_num_seqs %d, max_num_batched_tokens %d, max_model_len %d, kv_available_bytes %d; "+
			"oracle case %+v", got.BlockSize, got.MaxNumSeqs, got.MaxNumBatchedTokens, got.MaxModelLen, got.KVAvailableBytes, sc.Config)
	}
	if got.KVPageBytes <= 0 {
		t.Error("the engine did not state kv_page_bytes, so the shared pool would not be re-planned")
	}
}

// The engine reads draft_kv_pool as YAML decodes it: `True` (a YAML 1.1 spelling the strict decoder
// takes as true) re-plans the shared pool as `true` does, so kv_page_bytes is stated.
func TestDraftKVPoolIsReadAsDecoded(t *testing.T) {
	Register()
	src := filepath.Join("..", "..", "..", "testdata", "scenarios", "ergo")
	dir := t.TempDir()
	if err := os.CopyFS(dir, os.DirFS(src)); err != nil {
		t.Fatal(err)
	}
	f := filepath.Join(dir, "ergo-gb200-dep2-tp4-dspark-pr72024.yaml")
	raw, err := os.ReadFile(f)
	if err != nil {
		t.Fatal(err)
	}
	spelled := strings.Replace(string(raw), "draft_kv_pool: true", "draft_kv_pool: True", 1)
	if spelled == string(raw) {
		t.Fatal("the scenario states no draft_kv_pool: true")
	}
	if err := os.WriteFile(f, []byte(spelled), 0o644); err != nil {
		t.Fatal(err)
	}
	p, err := open(engine.Spec{Kind: "vllm", UpstreamVersion: "0.35.0+3b3ffc977c2a", Roots: map[string]string{RootScenario: f}}, nil)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	if !p.resolved.DraftKVPool {
		t.Fatal("draft_kv_pool: True did not decode true")
	}
	block := p.complete(yaml.Node{})
	if v, ok := mapGet(&block, "kv_page_bytes"); !ok || v.Value == "" || v.Value == "0" {
		t.Error("draft_kv_pool: True did not state kv_page_bytes, so the shared pool keeps the drafter's memory")
	}
}
