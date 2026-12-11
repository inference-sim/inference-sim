// Original to blis-vllm.

package vllm

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/internal/upstream"
)

// ResolveExtensibleKVCache is VllmConfig._resolve_extensible_kv_cache
// (vllm/config/vllm.py:3465-3555@3b3ffc97) on CUDA: unstated it is on unless kv_cache_memory_bytes
// is stated or a connector exports the cache as FABRIC handles without an IMEX channel (NIXL on
// device memory, NixlConnector.kv_cache_access, nixl/connector.py:85-90@3b3ffc97); a stated value
// is kept, except true beside kv_cache_memory_bytes, which vLLM refuses.
func TestResolveExtensibleKVCacheIsVLLMs(t *testing.T) {
	yes, no := true, false
	for _, c := range []struct {
		name    string
		in      ExtensibleKVCacheInput
		on      bool
		refused bool
	}{
		{"unstated", ExtensibleKVCacheInput{}, true, false},
		{"stated false", ExtensibleKVCacheInput{Stated: &no}, false, false},
		{"stated true", ExtensibleKVCacheInput{Stated: &yes}, true, false},
		{"kv_cache_memory_bytes", ExtensibleKVCacheInput{KVCacheMemoryBytes: true}, false, false},
		{"kv_cache_memory_bytes, stated false", ExtensibleKVCacheInput{KVCacheMemoryBytes: true, Stated: &no}, false, false},
		{"kv_cache_memory_bytes, stated true", ExtensibleKVCacheInput{KVCacheMemoryBytes: true, Stated: &yes}, false, true},
		{"OffloadingConnector (in process)", ExtensibleKVCacheInput{Connectors: []string{"OffloadingConnector"}}, true, false},
		{"MooncakeConnector (registers; CUDA)", ExtensibleKVCacheInput{Connectors: []string{"MooncakeConnector"}}, true, false},
		{"NixlConnector, no IMEX channel", ExtensibleKVCacheInput{Connectors: []string{"NixlConnector"}}, false, false},
		{"NixlPullConnector", ExtensibleKVCacheInput{Connectors: []string{"NixlPullConnector"}}, false, false},
		{"MultiConnector (NIXL + offloading)", ExtensibleKVCacheInput{Connectors: []string{"MultiConnector", "OffloadingConnector"}}, false, false},
		{"NixlConnector, stated true", ExtensibleKVCacheInput{Connectors: []string{"NixlConnector"}, Stated: &yes}, true, false},
		{"LMCacheMPConnector", ExtensibleKVCacheInput{Connectors: []string{"LMCacheMPConnector"}}, false, false},
	} {
		got, err := ResolveExtensibleKVCache(c.in)
		if c.refused {
			if err == nil || !strings.Contains(err.Error(), "kv_cache_memory_bytes overrides") {
				t.Errorf("%s: %+v, %v; want vLLM's ValueError", c.name, got, err)
			}
			continue
		}
		if err != nil || got.On != c.on || got.Source == "" {
			t.Errorf("%s: on %v (%q, %v), want %v", c.name, got.On, got.Source, err, c.on)
		}
	}
}

// The default gpu_memory_utilization follows the sizing mode: 1.0 with the extensible KV cache,
// DEFAULT_GPU_MEMORY_UTILIZATION 0.92 without (vllm/config/cache.py:186, 494-500@3b3ffc97).
func TestDefaultMemoryUtilizationFollowsTheSizingMode(t *testing.T) {
	if d, ok := DefaultMemoryUtilization(upstream.Version, true); !ok || d.Value != 1.0 {
		t.Errorf("extensible: %v %v, want 1.0", d, ok)
	}
	if d, ok := DefaultMemoryUtilization(upstream.Version, false); !ok || d.Value != 0.92 {
		t.Errorf("estimate sizing: %v %v, want 0.92", d, ok)
	}
	if _, ok := DefaultMemoryUtilization("not-a-release", true); ok {
		t.Error("a release the engine does not model has a default")
	}
}
