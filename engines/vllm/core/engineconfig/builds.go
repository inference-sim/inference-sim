// Original to blis-vllm.

package engineconfig

import (
	"fmt"
	"sort"
	"strings"
)

// Build is a named vLLM build a deployment may run instead of the pin: the pin
// 3b3ffc977c2acdaebfd3b02ac61ad88584266408 plus one open vLLM PR's diff (git diff <merge-base>
// <head>, applied cleanly). A deployment names it in the engine block's vllm_build; without it the
// pool runs the pin, and every setting the build adds is refused as the pin refuses it.
type Build struct {
	// PR is the vLLM pull request number.
	PR int
	// Head is the PR head commit the build is modelled at.
	Head string
	// Keys are the engine block settings the build takes that the pin refuses (notInVLLM).
	Keys []string
}

// Named builds.
const (
	// BuildDraftKVPool is `vllm-project/vllm#72024`: --draft-kv-pool.
	BuildDraftKVPool = "pr-72024"
	// BuildMegaMoESP is `vllm-project/vllm#71223`: Ergo's MegaMoE with the sequence-parallel
	// residual and the fused GEMM + reduce-scatter of attention's wo.
	BuildMegaMoESP = "pr-71223"
)

var builds = map[string]Build{
	BuildDraftKVPool: {PR: 72024, Head: "6cec31a283237fa7de954aa80f7b370e25aa4c15",
		Keys: []string{"draft_kv_pool", "draft_kv_pool_cache_fraction"}},
	BuildMegaMoESP: {PR: 71223, Head: "42df5c5d3588efcce8cd643aa311da26443c223f"},
}

// LookupBuild is the named build, false for an unknown name. The empty name is the pin.
func LookupBuild(name string) (Build, bool) {
	b, ok := builds[name]
	return b, ok
}

// takesKey is whether the named build takes a setting the pin refuses.
func takesKey(build, key string) bool {
	for _, k := range builds[build].Keys {
		if k == key {
			return true
		}
	}
	return false
}

func checkBuild(name string) error {
	if name == "" {
		return nil
	}
	if _, ok := builds[name]; ok {
		return nil
	}
	known := make([]string, 0, len(builds))
	for k := range builds {
		known = append(known, k)
	}
	sort.Strings(known)
	return fmt.Errorf("vllm_build %q is not a named vLLM build; known: %s (unset runs the pin)", name, strings.Join(known, ", "))
}
