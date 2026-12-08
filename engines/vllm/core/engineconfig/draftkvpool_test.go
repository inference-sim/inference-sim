// Original to blis-vllm.

package engineconfig

import (
	"math"
	"strings"
	"testing"
)

// Build pr-72024 takes both settings into the engine block's own fields; the pin refuses
// draft_kv_pool_cache_fraction by name, as it refuses draft_kv_pool.
func TestDraftKVPool_BuildTakesTheSettings(t *testing.T) {
	e, err := decodeYAML(t, "vllm_build: pr-72024\ndraft_kv_pool: true\ndraft_kv_pool_cache_fraction: 0.5\n")
	if err != nil || !e.DraftKVPool || e.DraftKVPoolCacheFraction == nil || *e.DraftKVPoolCacheFraction != 0.5 {
		t.Fatalf("build pr-72024: got %+v, %v", e, err)
	}
	for _, src := range []string{"draft_kv_pool_cache_fraction: 4\n", "vllm_build: pr-71223\ndraft_kv_pool_cache_fraction: 4\n"} {
		if _, err := decodeYAML(t, src); err == nil || !strings.Contains(err.Error(), "--draft-kv-pool-cache-fraction is not a vLLM 3b3ffc97 flag") {
			t.Errorf("%q: want the pin's refusal by name, got %v", src, err)
		}
	}
}

func TestDraftKVPool_Validate(t *testing.T) {
	yes := true
	frac := func(f float64) *float64 { return &f }
	dspark := &Speculative{Method: "dspark", NumSpecTokens: 3}
	for _, c := range []struct {
		name string
		e    Engine
		want string // "" accepts
	}{
		{"the build without the pool", Engine{VLLMBuild: BuildDraftKVPool}, ""},
		{"a fraction alone, the pool off", Engine{VLLMBuild: BuildDraftKVPool, DraftKVPoolCacheFraction: frac(0)}, ""},
		// Field(default=4.0, ge=0) (vllm/config/cache.py:427@6cec31a2).
		{"a negative fraction", Engine{VLLMBuild: BuildDraftKVPool, DraftKVPoolCacheFraction: frac(-0.5)},
			"draft_kv_pool_cache_fraction"},
		{"a NaN fraction", Engine{VLLMBuild: BuildDraftKVPool, DraftKVPoolCacheFraction: frac(math.NaN())},
			"draft_kv_pool_cache_fraction"},
		// _pop_draft_kv_pool_layers (vllm/v1/core/kv_cache_planning.py:1730-1738@6cec31a2).
		{"no drafter", Engine{VLLMBuild: BuildDraftKVPool, DraftKVPool: true},
			"--draft-kv-pool needs a DFlash or DSpark drafter."},
		{"an EAGLE drafter", Engine{VLLMBuild: BuildDraftKVPool, DraftKVPool: true, Speculative: &Speculative{Method: "eagle3", NumSpecTokens: 3}},
			"--draft-kv-pool needs a DFlash or DSpark drafter."},
		{"the hybrid manager off", Engine{VLLMBuild: BuildDraftKVPool, DraftKVPool: true, Speculative: dspark,
			DisableHybridKVCacheManager: &yes}, "--draft-kv-pool needs the hybrid KV cache manager"},
		// What vLLM runs, BLIS does not model yet: the private block pool.
		{"a DSpark drafter", Engine{VLLMBuild: BuildDraftKVPool, DraftKVPool: true, Speculative: dspark},
			"draft_kv_pool: true is not modelled"},
	} {
		p := engineOnly(c.e).Validate()
		switch {
		case c.want == "" && !p.OK():
			t.Errorf("%s: refused:\n%s", c.name, p.Error())
		case c.want != "" && (p.OK() || !strings.Contains(p.Error(), c.want)):
			t.Errorf("%s: want a refusal containing %q, got %v", c.name, c.want, p.All())
		}
	}
}
