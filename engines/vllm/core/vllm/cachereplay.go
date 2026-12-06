package vllm

import "github.com/inference-sim/inference-sim/engines/vllm/core/sched"

// PrefixReplay is the engine's own KV cache manager, built fresh from the engine's settings and
// driven through each request's cache calls with no step loop (sched.CacheReplay), for a caller
// that prices prefix-cache hits without running the engine (blis estimate).
func (e *Engine) PrefixReplay() (*sched.CacheReplay, error) {
	return sched.NewCacheReplay(e.settings.sched)
}
