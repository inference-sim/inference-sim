// Moved from inference-sim/sim/kernelmodel/prefill_backoff_test.go at ca532abca209af41425c007974a5f3ef336f5981.

package kernelmodel

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
)

// NIXL's _prefill_backoff (nixl/base_scheduler.py:459-474@3b3ffc97): 1 for a Mamba-state model
// or a pool running SWA bounded replay, K-1 for multi-module MTP drafting K, and 0 for every
// other drafter -- DSpark included, whose num_prefill_lookahead_tokens is 1
// (vllm/v1/worker/gpu/spec_decode/speculator_config.py:151-155@3b3ffc97).
func TestPrefillBackoffOf(t *testing.T) {
	recurrent := &model.Graph{LayerKinds: []model.LayerKind{{Nodes: []model.Node{{Op: model.OpRecurrentUpdate}}}}}
	attention := &model.Graph{LayerKinds: []model.LayerKind{{Nodes: []model.Node{{Op: model.OpGEMM}}}}}
	drafter := func(layers int) *model.Graph {
		g := *attention
		g.Speculator = &model.Speculator{Stack: model.Stack{Pattern: []string{"draft"}, Repeat: layers}}
		return &g
	}
	spec := func(method string, k int) *engineconfig.Speculative {
		return &engineconfig.Speculative{Method: method, NumSpecTokens: k}
	}
	for _, tc := range []struct {
		name    string
		g       *model.Graph
		sp      *engineconfig.Speculative
		bounded bool
		want    int
	}{
		{"attention, no drafter", attention, nil, false, 0},
		{"recurrent state", recurrent, nil, false, 1},
		{"DSpark K=5 over 3 draft layers", drafter(3), spec("dspark", 5), false, 0},
		{"single-module MTP K=3", drafter(1), spec("mtp", 3), false, 0},
		{"multi-module MTP K=3 over 3 layers", drafter(3), spec("mtp", 3), false, 2},
		{"multi-module MTP K=2 over 3 layers", drafter(3), spec("mtp", 2), false, 1},
		{"bounded replay, no drafter", attention, nil, true, 1},
		{"bounded replay under DSpark K=5", drafter(3), spec("dspark", 5), true, 1},
		{"bounded replay under multi-module MTP K=3", drafter(3), spec("mtp", 3), true, 2},
		{"MTP K=1", drafter(3), spec("mtp", 1), false, 0},
	} {
		if got := prefillBackoffOf(tc.g, tc.sp, tc.bounded); got != tc.want {
			t.Errorf("%s: backoff %d, want %d", tc.name, got, tc.want)
		}
	}
}

// An MTP drafter's layer count is its speculator stack's layers, which the engine's prefill
// lookahead turns on (use_multi_module_mtp, vllm/config/speculative.py:2132-2146@3b3ffc97); a
// pool that drafts otherwise, or a graph without a speculator, has none.
func TestMTPDraftLayersOf(t *testing.T) {
	attention := &model.Graph{LayerKinds: []model.LayerKind{{Nodes: []model.Node{{Op: model.OpGEMM}}}}}
	drafter := func(pattern []string, repeat int) *model.Graph {
		g := *attention
		g.Speculator = &model.Speculator{Stack: model.Stack{Pattern: pattern, Repeat: repeat}}
		return &g
	}
	spec := func(method string) *engineconfig.Speculative {
		return &engineconfig.Speculative{Method: method, NumSpecTokens: 2}
	}
	for _, tc := range []struct {
		name string
		g    *model.Graph
		sp   *engineconfig.Speculative
		want int
	}{
		{"one MTP module", drafter([]string{"mtp"}, 1), spec("mtp"), 1},
		{"three modules, repeated", drafter([]string{"mtp"}, 3), spec("mtp"), 3},
		{"two kinds, twice", drafter([]string{"mtp_a", "mtp_b"}, 2), spec("mtp"), 4},
		{"DSpark's stages", drafter([]string{"dspark_0", "dspark_1", "dspark_2"}, 1), spec("dspark"), 0},
		{"no drafter", drafter([]string{"mtp"}, 3), nil, 0},
		{"a graph without a speculator", attention, spec("mtp"), 0},
	} {
		if got := mtpDraftLayersOf(tc.g, tc.sp); got != tc.want {
			t.Errorf("%s: %d layers, want %d", tc.name, got, tc.want)
		}
	}
}

// A pool runs SWA bounded replay, which NIXL backs off one token for (_bounded_replay,
// nixl/base_scheduler.py:109-111@3b3ffc97), when the model is DeepSeek-V4.1 and the
// resolution KVLayers marks on its sliding-window groups keeps it on: on by default
// (vllm/config/cache.py:376@3b3ffc97), off when the engine block states false, or under
// prefill context parallelism without prefix caching (deepseek_v41/attention.py:632-639@3b3ffc97).
func TestBoundedReplayOf(t *testing.T) {
	v41 := &model.Graph{Global: model.GlobalShape{Architecture: enginefacts.ArchDeepseekV41}}
	v4 := &model.Graph{Global: model.GlobalShape{Architecture: "DeepseekV4ForCausalLM"}}
	off, on := false, true
	pool := func(pcp int) deployment.Pool { return deployment.Pool{Parallel: deployment.Parallelism{PCP: pcp}} }
	for _, tc := range []struct {
		name string
		g    *model.Graph
		pool deployment.Pool
		e    engineconfig.Engine
		want bool
	}{
		{"V4.1, defaults", v41, pool(1), engineconfig.Engine{}, true},
		{"V4.1, stated off", v41, pool(1), engineconfig.Engine{SWABoundedReplay: &off}, false},
		{"V4.1, stated on", v41, pool(1), engineconfig.Engine{SWABoundedReplay: &on}, true},
		{"V4.1, PCP 2 with prefix caching", v41, pool(2), engineconfig.Engine{}, true},
		{"V4.1, PCP 2 without prefix caching", v41, pool(2), engineconfig.Engine{EnablePrefixCaching: &off}, false},
		{"V4.1, PCP 1 without prefix caching", v41, pool(1), engineconfig.Engine{EnablePrefixCaching: &off}, true},
		{"V4 states no bounded replay", v4, pool(1), engineconfig.Engine{SWABoundedReplay: &on}, false},
		{"no graph", nil, pool(1), engineconfig.Engine{}, false},
	} {
		if got := boundedReplayOf(tc.g, tc.pool, tc.e); got != tc.want {
			t.Errorf("%s: bounded replay %v, want %v", tc.name, got, tc.want)
		}
	}
}
