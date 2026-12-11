// Moved from inference-sim/sim/kernelmodel/prefix_hit_test.go at ca532abca209af41425c007974a5f3ef336f5981.

package kernelmodel

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	latencykernel "github.com/inference-sim/inference-sim/substrate/kernel"

	sim "github.com/inference-sim/inference-sim/engines/vllm/core/runconfig"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
)

func boolPtr(b bool) *bool { return &b }

// DeepSeek-V4.1 with DSpark: no drafter drops an EAGLE block at vLLM 3b3ffc97 (7fb48d1567 removed
// EAGLE block dropping), so the replay boundary stays at the prompt's end, as without
// speculation. With SWA bounded replay
// the window groups leave the lookup and a hit replays its last 128 tokens; without it they cut
// the hit to a retained window tail.
func TestPrefixHit_DeepSeekV41LayoutFollowsTheDraftsWindowCache(t *testing.T) {
	m, err := openDrafting(t, dspark, &engineconfig.Speculative{Method: "dspark", NumSpecTokens: 5})
	if err != nil {
		t.Fatal(err)
	}
	r := m.PrefixHit(nil)
	if r.Hit != (sim.KVPrefixHit{ReplayTokens: 128}) || r.Runner != "v2" || r.BoundedReplay == nil || !*r.BoundedReplay {
		t.Errorf("default: got %+v, want the V2 runner with only a 128-token replay", r)
	}
	want := sim.KVPrefixHit{Window: 128, WindowBlock: 32}
	if r := m.PrefixHit(boolPtr(false)); r.Hit != want || r.BoundedReplayFrom != "--swa-bounded-replay" {
		t.Errorf("override false: got %+v, want %+v from the override", r, want)
	}
	plain, err := openDrafting(t, dspark, nil)
	if err != nil {
		t.Fatal(err)
	}
	want = sim.KVPrefixHit{Window: 128, WindowBlock: 32}
	if r := plain.PrefixHit(boolPtr(false)); r.Hit != want {
		t.Errorf("no speculation: got %+v, want %+v (no EAGLE group, prompt-end boundary)", r.Hit, want)
	}
}

// Bounded replay at the pin (deepseek_v41/attention.py:632-639@3b3ffc97): prefill context
// parallelism turns it off only without prefix caching, and nothing the deployment states picks
// another model runner (aac1b2a4f3 removed Model Runner V1): suffix speculation and dual batch
// overlap, which forced V1 before aac1b2a4f3, keep it on.
func TestPrefixHit_PCPWithoutPrefixCachingTurnsBoundedReplayOff(t *testing.T) {
	for _, tt := range []struct {
		name    string
		edit    func(p *deployment.Pool)
		bounded bool
	}{
		{"suffix speculation", func(p *deployment.Pool) {
			editPoolEngine(t, p, func(e *engineconfig.Engine) {
				e.Speculative = &engineconfig.Speculative{Method: "suffix", NumSpecTokens: 3}
			})
		}, true},
		{"dual batch overlap", func(p *deployment.Pool) {
			editPoolEngine(t, p, func(e *engineconfig.Engine) { e.DBO = &engineconfig.DBO{Enabled: true} })
		}, true},
		{"prefill context parallelism with prefix caching", func(p *deployment.Pool) { p.Parallel.PCP = 2 }, true},
		{"prefill context parallelism without prefix caching", func(p *deployment.Pool) {
			p.Parallel.PCP = 2
			editPoolEngine(t, p, func(e *engineconfig.Engine) { e.EnablePrefixCaching = boolPtr(false) })
		}, false},
		{"no prefix caching at pcp 1", func(p *deployment.Pool) {
			editPoolEngine(t, p, func(e *engineconfig.Engine) { e.EnablePrefixCaching = boolPtr(false) })
		}, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			pool := poolWith(t, engineconfig.Engine{BlockSize: 64})
			tt.edit(&pool)
			e := mustDecode(t, pool)
			m := &Model{k: fixedDeployment{pool: pool}, engine: e, id: identity{prefix: prefixLayout{
				known: true, v41: true, window: 128, windowBlock: 32, pcp: max(pool.Parallel.PCP, 1),
				prefixCaching: e.EnablePrefixCaching == nil || *e.EnablePrefixCaching}}}
			got := m.PrefixHit(nil)
			if got.Runner != "v2" || len(got.RunnerForcedBy) != 0 {
				t.Errorf("runner %q (forced by %v); the pin has one runner", got.Runner, got.RunnerForcedBy)
			}
			if got.BoundedReplay == nil || *got.BoundedReplay != tt.bounded {
				t.Fatalf("got %+v, want bounded replay %v", got, tt.bounded)
			}
			if tt.bounded != (got.Hit.ReplayTokens == 128) || tt.bounded == (got.Hit.Window == 128) {
				t.Errorf("layout %+v does not follow bounded replay %v", got.Hit, tt.bounded)
			}
		})
	}
}

// fixedDeployment is a kernel that answers only Deployment.
type fixedDeployment struct {
	kernel.Kernel
	pool deployment.Pool
}

func (f fixedDeployment) Deployment() deployment.Pool { return f.pool }

// A pool's engine.swa_bounded_replay is vLLM's CacheConfig.swa_bounded_replay: false turns
// the replay off, true still yields to PCP without prefix caching (attention.py:632-639@3b3ffc97),
// and the --swa-bounded-replay override replaces both. Each resolution names what decided it.
func TestPrefixHit_ThePoolsStatedBoundedReplayIsTheCacheConfig(t *testing.T) {
	for _, tt := range []struct {
		name          string
		stated        *bool
		pcp, override *bool
		bounded       bool
		from          string
	}{
		{"unstated", nil, nil, nil, true, "the default (vllm/config/cache.py:376@3b3ffc97)"},
		{"stated false", boolPtr(false), nil, nil, false, "engine.swa_bounded_replay"},
		{"stated true", boolPtr(true), nil, nil, true, "engine.swa_bounded_replay"},
		{"stated true under PCP without prefix caching", boolPtr(true), boolPtr(true), nil, false,
			"prefill context parallelism without prefix caching (deepseek_v41/attention.py:632-639@3b3ffc97)"},
		{"stated false under PCP without prefix caching", boolPtr(false), boolPtr(true), nil, false, "engine.swa_bounded_replay"},
		{"the flag over a stated false", boolPtr(false), nil, boolPtr(true), true, "--swa-bounded-replay"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			pool := poolWith(t, engineconfig.Engine{BlockSize: 64, SWABoundedReplay: tt.stated})
			layout := prefixLayout{known: true, v41: true, window: 128, windowBlock: 32, pcp: 1, prefixCaching: true}
			if tt.pcp != nil {
				layout.pcp, layout.prefixCaching = 2, false
			}
			m := &Model{k: fixedDeployment{pool: pool}, engine: mustDecode(t, pool), id: identity{prefix: layout}}
			got := m.PrefixHit(tt.override)
			if got.BoundedReplay == nil || *got.BoundedReplay != tt.bounded || got.BoundedReplayFrom != tt.from {
				t.Fatalf("bounded replay %v from %q, want %v from %q", got.BoundedReplay,
					got.BoundedReplayFrom, tt.bounded, tt.from)
			}
			if tt.bounded != (got.Hit.ReplayTokens == 128) {
				t.Errorf("layout %+v does not follow bounded replay %v", got.Hit, tt.bounded)
			}
		})
	}
}

// mustDecode is a pool's engine block as this package decodes it at open.
func mustDecode(t testing.TB, pool deployment.Pool) engineconfig.Engine {
	t.Helper()
	e, err := decodeEngine(pool)
	if err != nil {
		t.Fatal(err)
	}
	return e
}

// No drafter drops the last block of a prefix hit at vLLM 3b3ffc97, with or without a KV
// connector: EAGLE block dropping is removed and every block's hash covers the tokens a drafter
// reads past it (7fb48d1567, vLLM PR 66234; _resolve_num_hash_lookahead_tokens,
// vllm/config/vllm.py:757-766@3b3ffc97). glm-5 is MLA only: one full-attention group kind.
func TestPrefixHit_MTPDropsNoBlock(t *testing.T) {
	r := repos()
	r.Scenarios = "../../testdata/scenarios"
	for _, tt := range []struct {
		name string
		edit func(d *deployment.Deployment)
	}{
		{"colocated, no connector", func(*deployment.Deployment) {}},
		{"an offload connector", func(d *deployment.Deployment) {
			d.Offload = &deployment.Offload{Connector: "OffloadingConnector"}
		}},
		{"a P/D connector on a prefill pool", func(d *deployment.Deployment) {
			d.PDTransfer = &deployment.PDTransfer{Connector: "NixlConnector"}
			d.Pools[0].Role = deployment.RolePrefill
		}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			in, err := latencykernel.OpenInputs("glm-5-h200-tp8-mtp3.yaml", r, 0)
			if err != nil {
				t.Fatal(err)
			}
			// The connector is edited in after the documents validated, so the layout is built as
			// the pool's open builds it, from the edited deployment.
			tt.edit(in.Deployment)
			pool := in.Deployment.Pools[0]
			e := mustDecode(t, pool)
			m := &Model{k: fixedDeployment{pool: pool}, engine: e,
				id: identity{prefix: prefixLayoutOf(in.Model, in.Deployment, in.PoolIndex, pool, e, func() int { f, _ := in.Chip.CapabilityMajor(); return f }(), pagingOf(in.Rules))}}
			got := m.PrefixHit(nil)
			if want := (sim.KVPrefixHit{}); got.Hit != want {
				t.Errorf("got %+v (%s), want %+v", got.Hit, got.Note, want)
			}
		})
	}
}

// vLLM 3b3ffc97 has one GPU model runner (aac1b2a4f3): every feature that forced V1 before it
// (suffix, custom_class, dual batch overlap) runs on it.
func TestModelRunner_OneRunnerAtThePin(t *testing.T) {
	spec := func(method string) func(e *engineconfig.Engine) {
		return func(e *engineconfig.Engine) {
			e.Speculative = &engineconfig.Speculative{Method: method, NumSpecTokens: 3}
		}
	}
	for _, tt := range []struct {
		name string
		edit func(e *engineconfig.Engine)
	}{
		{"no feature", func(*engineconfig.Engine) {}},
		{"ngram", spec("ngram")},
		{"eagle3", spec("eagle3")},
		{"suffix", spec("suffix")},
		{"custom_class", spec("custom_class")},
		{"dual batch overlap", func(e *engineconfig.Engine) { e.DBO = &engineconfig.DBO{Enabled: true} }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			e := engineconfig.Engine{BlockSize: 64}
			tt.edit(&e)
			got, forcedBy := (&Model{engine: e}).ModelRunner()
			if got != "v2" || len(forcedBy) != 0 {
				t.Errorf("runner %q (forced by %v), want v2", got, forcedBy)
			}
		})
	}
}

// The decode threshold is max_decode_query_len (vllm/v1/attention/backend.py:597-615@3b3ffc97): a
// standalone draft model's verify carries one more slot than an EAGLE or MTP verify of the same
// draft length, so at K = 9 it is 11 and not 10; below the kernel's floor of 8 it is the floor.
func TestTheDecodeThresholdCountsTheDrafterSlots(t *testing.T) {
	for _, tt := range []struct {
		method string
		k      int
		want   int
	}{
		{"eagle3", 9, 10},
		{"draft_model", 9, 11},
		{"draft_model", 3, DecodeThreshold},
	} {
		pool := poolWith(t, engineconfig.Engine{BlockSize: 64,
			Speculative: &engineconfig.Speculative{Method: tt.method, NumSpecTokens: tt.k}})
		if got := decodeThresholdOf(fixedDeployment{pool: pool}); got != tt.want {
			t.Errorf("%s K=%d: threshold %d, want %d", tt.method, tt.k, got, tt.want)
		}
	}
}
