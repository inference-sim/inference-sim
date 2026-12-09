package vllmengine

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// Under kv_cache_dtype_skip_layers vLLM raises CacheConfig.block_size itself, so a stated 16 is 32
// for every layer and for the KV manager (Platform._align_heterogeneous_kv_block_size,
// vllm/platforms/interface.py:951-975@3b3ffc97). The engine block the factory is given carries the
// raised size, as Model.Engine does, and a stated 16 reports the capacity a stated 32 does: the pool's
// blocks are cut from one 32-token page either way.
func TestSkipLayersRaiseTheEnginesBlockSize(t *testing.T) {
	Register()
	raw, err := os.ReadFile(filepath.Join("..", "..", "..", "testdata", "scenarios", "ergo", "ergo-gb200-dep2-tp4-dspark.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), "block_size: 64\n") || !strings.Contains(string(raw), "kv_cache_dtype_skip_layers: [sliding_window]") {
		t.Fatal("the Ergo scenario no longer states block_size 64 beside kv_cache_dtype_skip_layers [sliding_window]")
	}
	capacity := map[string]kv.Capacity{}
	for _, stated := range []string{"16", "32"} {
		p := filepath.Join(t.TempDir(), "ergo.yaml")
		if err := os.WriteFile(p, []byte(strings.Replace(string(raw), "block_size: 64\n", "block_size: "+stated+"\n", 1)), 0o644); err != nil {
			t.Fatal(err)
		}
		spec := engine.Spec{Kind: "vllm", UpstreamVersion: "0.35.0+3b3ffc977c2a", Roots: map[string]string{RootScenario: p}, Pool: 0}
		pl, err := open(spec, nil)
		if err != nil {
			t.Fatal(err)
		}
		if got := blockInt(t, pl.complete(yaml.Node{}), "block_size"); got != 32 {
			t.Errorf("stated block_size %s: the engine block states %d, want vLLM's raised 32", stated, got)
		}
		e, err := engine.New(spec)
		if err != nil {
			t.Fatal(err)
		}
		if stated == "16" {
			a, ok := e.(interface{ Assumptions() []string })
			if !ok || !strings.Contains(strings.Join(a.Assumptions(), "\n"), "block_size = 32 (the deployment states 16)") {
				t.Errorf("stated block_size 16: no engine assumption says the engine runs 32")
			}
		}
		c, ok := e.(interface{ KVCacheCapacity() kv.Capacity })
		if !ok {
			t.Fatalf("%T reports no KV capacity", e)
		}
		capacity[stated] = c.KVCacheCapacity()
	}
	if capacity["16"].Tokens != capacity["32"].Tokens || capacity["16"].Tokens <= 0 {
		t.Errorf("KV tokens: stated 16 gives %d, stated 32 gives %d; want one positive figure", capacity["16"].Tokens, capacity["32"].Tokens)
	}
}
