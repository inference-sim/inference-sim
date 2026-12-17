// Original to blis-vllm.

package vllm

import (
	"fmt"

	"github.com/inference-sim/inference-sim/engines/vllm/internal/upstream"
)

// MemoryUtilization is a release's default CacheConfig.gpu_memory_utilization and where it is
// written.
type MemoryUtilization struct {
	Value  float64
	Source string
}

// memoryUtilization is a release's two defaults of gpu_memory_utilization: the one an unstated
// value takes with the extensible KV cache on, and the one it takes with it off.
type memoryUtilization struct {
	extensible, estimated MemoryUtilization
}

// memoryUtilizationDefaults are the defaults of gpu_memory_utilization (bounds gt=0, le=1) in the
// release the engine models. At the pin an unstated value resolves by the sizing mode
// (CacheConfig.resolved_gpu_memory_utilization, vllm/config/cache.py:494-500@3b3ffc97): 1.0 with
// the extensible KV cache, which sizes the cache from the memory measured after warmup, and
// DEFAULT_GPU_MEMORY_UTILIZATION, 0.92 (:186), with it off. The cost model applies no default
// (SUB-6), so the engine resolves it before the kernel is built (core/kernelmodel resolveEngine).
var memoryUtilizationDefaults = map[string]memoryUtilization{
	upstream.Version: {
		extensible: MemoryUtilization{1.0, "vLLM main 3b3ffc97: an unstated gpu_memory_utilization is 1.0 with the extensible " +
			"KV cache on (resolved_gpu_memory_utilization, vllm/config/cache.py:494-500@3b3ffc97)"},
		estimated: MemoryUtilization{0.92, "vLLM main 3b3ffc97: an unstated gpu_memory_utilization is " +
			"DEFAULT_GPU_MEMORY_UTILIZATION, 0.92, with the extensible KV cache off " +
			"(vllm/config/cache.py:186, 494-500@3b3ffc97)"},
	},
}

// DefaultMemoryUtilization is the release's default gpu_memory_utilization for the sizing mode
// (extensible: the extensible KV cache is on), and false for a release the engine does not model.
func DefaultMemoryUtilization(release string, extensible bool) (MemoryUtilization, bool) {
	d, ok := memoryUtilizationDefaults[release]
	if extensible {
		return d.extensible, ok
	}
	return d.estimated, ok
}

// ExtensibleKVCacheInput is what VllmConfig._resolve_extensible_kv_cache reads, as a deployment
// states it.
type ExtensibleKVCacheInput struct {
	// Stated is enable_extensible_kv_cache (--enable-extensible-kv-cache /
	// --no-enable-extensible-kv-cache); nil is unstated.
	Stated *bool
	// KVCacheMemoryBytes is whether kv_cache_memory_bytes is stated.
	KVCacheMemoryBytes bool
	// Connectors are the kv_connector names the pool runs: its P/D connector, and the
	// OffloadingConnector of an offload tier.
	Connectors []string
}

// ExtensibleKVCache is the resolved enable_extensible_kv_cache and why.
type ExtensibleKVCache struct {
	On     bool
	Source string
}

// fabricExportingConnectors are the connectors whose kv_cache_access includes EXPORTS_FABRIC on
// device memory: NIXL maps the cache to peers within a host through UCX cuda_ipc
// (NixlConnector.kv_cache_access, vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py:85-90@3b3ffc97;
// the pull and push connectors are its subclasses). MultiConnector is the union of its children's
// access (multi_connector.py:253-262@3b3ffc97); BLIS runs it as NIXL beside the
// OffloadingConnector (multiconnector.go), so it exports fabric handles too.
var fabricExportingConnectors = map[string]bool{
	"NixlConnector": true, "NixlPullConnector": true, "NixlPushConnector": true, multiConnector: true,
}

// ResolveExtensibleKVCache is VllmConfig._resolve_extensible_kv_cache
// (vllm/config/vllm.py:3465-3555@3b3ffc97) for a CUDA deployment, which every chip of the catalog
// is. Unstated, it is on unless something rules it out: a stated kv_cache_memory_bytes, or a KV
// connector that exports the cache as FABRIC handles (NIXL on device memory) where no IMEX
// channel exists. Stated true where kv_cache_memory_bytes rules it out is vLLM's ValueError.
//
// num_gpu_blocks_override, elastic EP, a legacy-IPC connector (LMCacheMPConnector without
// use_vmm_api), a connector's custom_mem_pool and ROCm also rule it out; no deployment here can
// state any of them. LMCacheMPConnector is held off as well: its access depends on the lmcache
// package's own settings, which the engine block does not carry.
//
// APPROXIMATION: whether the host has an IMEX channel (imex_channel_available,
// vllm/utils/vmm_driver.py) is a fact of the node's driver setup that no scenario states. It is
// taken to be absent, so an unstated value beside NIXL stays off (vLLM's log: "Extensible KV cache
// off: without an IMEX channel ..."), and the pool keeps the 0.92 sizing; a deployment whose
// hosts have the channel states enable_extensible_kv_cache: true.
func ResolveExtensibleKVCache(in ExtensibleKVCacheInput) (ExtensibleKVCache, error) {
	const at = "vllm/config/vllm.py:3465-3555@3b3ffc97"
	unsupported := ""
	if in.KVCacheMemoryBytes {
		unsupported = "it sizes the KV cache from measured memory, which kv_cache_memory_bytes overrides"
	}
	if in.Stated != nil {
		if *in.Stated && unsupported != "" {
			return ExtensibleKVCache{}, fmt.Errorf("vllm: enable_extensible_kv_cache: %s (%s)", unsupported, at)
		}
		return ExtensibleKVCache{On: *in.Stated, Source: SourceStated}, nil
	}
	if unsupported != "" {
		return ExtensibleKVCache{Source: "off: " + unsupported + " (" + at + ")"}, nil
	}
	for _, c := range in.Connectors {
		if fabricExportingConnectors[c] {
			return ExtensibleKVCache{Source: "off: " + c + " exports the KV cache as FABRIC handles, which need an IMEX " +
				"channel; BLIS takes the host to have none (" + at + "); state enable_extensible_kv_cache: true " +
				"for hosts that do"}, nil
		}
		if c == "LMCacheMPConnector" {
			return ExtensibleKVCache{Source: "off: LMCacheMPConnector's KV cache access depends on the lmcache " +
				"package's settings, which the engine block does not carry (" + at + ")"}, nil
		}
	}
	return ExtensibleKVCache{On: true, Source: "on: vLLM's default on CUDA (" + at + ")"}, nil
}
