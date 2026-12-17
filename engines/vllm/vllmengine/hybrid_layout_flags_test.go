// Original to blis-vllm.

package vllmengine

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/enginetest"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

// withEngineLines is the scenario with extra lines added to the head of every pool's engine
// block, as a user adds a flag to a deployment file.
func withEngineLines(t *testing.T, scenario, lines string) map[string]string {
	t.Helper()
	body, err := os.ReadFile(filepath.Join("testdata", scenario))
	if err != nil {
		t.Fatal(err)
	}
	const anchor = "    engine:\n"
	if !strings.Contains(string(body), anchor) {
		t.Fatalf("%s has no engine block", scenario)
	}
	path := filepath.Join(t.TempDir(), scenario)
	if err := os.WriteFile(path, []byte(strings.ReplaceAll(string(body), anchor, anchor+lines)), 0o644); err != nil {
		t.Fatal(err)
	}
	r := roots(t, scenario)
	r[RootScenario] = path
	return r
}

func newEngine(r map[string]string) (engine.Engine, error) {
	Register()
	return engine.New(engine.Spec{Kind: "vllm", UpstreamVersion: "0.35.0+3b3ffc977c2a", Roots: r})
}

// engineKVBlocks is the engine's KV pool in blocks, the null block included.
func engineKVBlocks(t *testing.T, r map[string]string) int64 {
	t.Helper()
	e, err := newEngine(r)
	if err != nil {
		t.Fatal(err)
	}
	return e.Snapshot().KVBlocksTotal + 1
}

// secondAdmission sends one prompt twice, the second time after the first has finished, and
// returns the second request's first batch share.
func secondAdmission(t *testing.T, r map[string]string, prompt int) engine.Scheduled {
	t.Helper()
	a, b := req("a", prompt, 4), req("b", prompt, 4)
	copy(b.Prompt, a.Prompt)
	tr, err := enginetest.Drive(func() (engine.Engine, error) { return newEngine(r) },
		[]enginetest.Arrival{{At: 0, Req: a}, {At: 10_000_000, Req: b}}, enginetest.Options{})
	if err != nil {
		t.Fatal(err)
	}
	if len(tr.Finished) != 2 {
		t.Fatalf("finished %d of 2 requests", len(tr.Finished))
	}
	for _, s := range tr.Steps {
		for _, sc := range s.Batch.Reqs {
			if sc.ID == "b" {
				return sc
			}
		}
	}
	t.Fatal("request b never ran")
	return engine.Scheduled{}
}

// swa_bounded_replay: false on DeepSeek-V4.1 under the V2 runner (DSpark needs it) leaves the
// sliding-window caches prefix-cacheable with no replay window (SlidingWindowManager.prefix_cacheable
// and prefix_replay_tokens, vllm/v1/core/single_type_kv_cache_manager.py:1083-1093@3b3ffc97). The default, bounded
// replay, recomputes the last window (128 tokens) of every hit: a repeated 1000-token prompt
// hits 960 tokens either way, but the bounded engine computes the 128 before the hit again and
// the unbounded one only the 40 past it. The pool holds the same blocks (only the sliding-window
// groups' prefix caching changes, not their pages). The prefix-hit and layout rules are those the
// tier-2 scenarios dashboard-deepseek-v4.1-flash-layers (unbounded) and -replay (bounded) pin.
func TestSWABoundedReplayOffRunsTheUnboundedLayout(t *testing.T) {
	bounded := withEngineLines(t, "d034-032.yaml", "")
	off := withEngineLines(t, "d034-032.yaml", "      swa_bounded_replay: false\n")
	on, got := secondAdmission(t, bounded, 1000), secondAdmission(t, off, 1000)
	if on.CachedTokens != 960 || on.Computed != 832 || on.Tokens != 168 {
		t.Errorf("default (bounded replay): %+v, want a hit of 960 replayed from 832 (168 tokens run)", on)
	}
	if got.CachedTokens != 960 || got.Computed != 960 || got.Tokens != 40 {
		t.Errorf("swa_bounded_replay false: %+v, want a hit of 960 with nothing replayed (40 tokens run)", got)
	}
	if a, b := engineKVBlocks(t, bounded), engineKVBlocks(t, off); a != b {
		t.Errorf("swa_bounded_replay false changed the pool from %d to %d blocks", a, b)
	}
}

// disable_hybrid_kv_cache_manager: true unifies a hybrid model's layers to one full-attention
// group (unify_hybrid_kv_cache_specs, vllm/v1/core/kv_cache_planning.py:714-738@3b3ffc97), whose
// block holds every layer's page: gpt-oss-120b's 36 layers instead of the 18 of a hybrid group,
// so the pool holds half the blocks; the 62 layers of Muse-Spark (16 full, 46 windows) instead of
// the 16 of its widest group. Prefix hits of a model whose windows were promoted are full
// attention's.
func TestDisablingTheHybridManagerUnifiesTheKVGroups(t *testing.T) {
	for _, c := range []struct {
		scenario      string
		layers, group int64
	}{
		{"d036-032.yaml", 36, 18},            // gpt-oss-120b: two groups of 18
		{"muse-gb200-nvl-tep8.yaml", 62, 16}, // Muse-Spark: a group of 16 full, three of 16 windows
	} {
		t.Run(c.scenario, func(t *testing.T) {
			hybrid := engineKVBlocks(t, withEngineLines(t, c.scenario, ""))
			unified := engineKVBlocks(t, withEngineLines(t, c.scenario, "      disable_hybrid_kv_cache_manager: true\n"))
			// blocks = available / (layers a block holds pages of), with the null block counted.
			if want := hybrid * c.group / c.layers; unified < want-1 || unified > want+1 {
				t.Errorf("unified pool %d blocks, hybrid %d: want about %d (a block spans %d layers, not %d)",
					unified, hybrid, want, c.layers, c.group)
			}
		})
	}
	// A repeated prompt hits as full attention does, and the engine runs it.
	off := withEngineLines(t, "d036-032.yaml", "      disable_hybrid_kv_cache_manager: true\n")
	if sc := secondAdmission(t, off, 1000); sc.CachedTokens != 992 {
		t.Errorf("gpt-oss-120b with the hybrid manager off: %+v, want a full-attention hit of 992 tokens (62 blocks of 16)", sc)
	}
}

// With the hybrid manager off, vLLM 3b3ffc97 does not start a DeepSeek V4.1 engine: its
// circular-buffer compressor cannot share the promoted full-attention block table, and
// unify_hybrid_kv_cache_specs raises "Failed to promote local KV cache specs to one unified type."
// (vllm/v1/core/kv_cache_planning.py:669-670@3b3ffc97). DeepSeek V4 has no ring: vLLM promotes
// every sliding-window MLA layer to full attention and groups all layers into one group
// (_promote_local_kv_cache_specs, :617-672@3b3ffc97), and it starts (the golden
// core/sched/testdata/golden/dashboard-deepseek-v4-pro-hybrid-disabled.json records groups_error
// null). So the V4.1 refusal says what to do, a user's flag is neither dropped nor priced as a
// layout vLLM does not build, the V4 engine builds with the flag, and without the flag both build.
func TestDisablingTheHybridManagerOnDeepSeekIsVLLMsOwnStartupFailure(t *testing.T) {
	for _, c := range []struct {
		scenario string
		frags    []string // nil: vLLM starts the engine with the flag
	}{
		{"d034-032.yaml", []string{"vLLM does not start", "ValueError",
			"Failed to promote local KV cache specs to one unified type.", "kv_cache_planning.py:669-670@3b3ffc97",
			"drop disable_hybrid_kv_cache_manager"}}, // DeepSeek V4.1
		{"d010-032.yaml", nil}, // DeepSeek V4
	} {
		t.Run(c.scenario, func(t *testing.T) {
			if _, err := newEngine(withEngineLines(t, c.scenario, "")); err != nil {
				t.Fatalf("without the flag: %v", err)
			}
			_, err := newEngine(withEngineLines(t, c.scenario, "      disable_hybrid_kv_cache_manager: true\n"))
			if c.frags == nil {
				if err != nil {
					t.Fatalf("vLLM 3b3ffc97 starts this engine with the hybrid manager off; refused: %v", err)
				}
				return
			}
			if err == nil {
				t.Fatal("built, want a refusal")
			}
			for _, frag := range c.frags {
				if !strings.Contains(err.Error(), frag) {
					t.Errorf("the refusal lacks %q: %v", frag, err)
				}
			}
		})
	}
}

// A P/D pair of Muse-Spark pools with the hybrid manager off runs through NIXL as one
// full-attention group: the prefill hands off its 8192-token prompt, the decoder pulls all of it
// and emits (vLLM keeps the hybrid manager off when a user states it, and NIXL then needs no HMA,
// nixl/base_scheduler.py:100-105@3b3ffc97).
func TestAPDPairWithTheHybridManagerOffRuns(t *testing.T) {
	r := withEngineLines(t, "muse-h100-roce-1p1d.yaml", "      disable_hybrid_kv_cache_manager: true\n")
	var engines [2]engine.Engine
	for i := range engines {
		spec := engine.Spec{Kind: "vllm", UpstreamVersion: "0.35.0+3b3ffc977c2a", Roots: r, Pool: i}
		var err error
		if engines[i], err = engine.New(spec); err != nil {
			t.Fatal(err)
		}
	}
	p, d := engines[0], engines[1]
	r0 := req("a", 8192, 32)
	pre := r0
	pre.RemoteDecode, pre.MaxOutputTokens = true, 1
	if err := p.Add(pre, 0); err != nil {
		t.Fatal(err)
	}
	now := engine.Time(0)
	var held []engine.Handoff
	for len(held) == 0 {
		b, err := p.Schedule(now)
		if err != nil || b.Empty() {
			t.Fatalf("prefill schedule: %v, empty %v", err, b.Empty())
		}
		now += p.StepTime(b)
		res, err := p.Complete(b.ID, engine.Outcome{}, now)
		if err != nil {
			t.Fatal(err)
		}
		held = res.Handoffs
	}
	dec := r0
	at := plan.Endpoint{Node: 0, Rack: 0}
	dec.RemotePrefill, dec.Peer = true, &at
	if err := d.Add(dec, now); err != nil {
		t.Fatal(err)
	}
	b, err := d.Schedule(now)
	if err != nil || len(b.TransfersStarted) != 1 || b.TransfersStarted[0].Tokens != 8192 {
		t.Fatalf("decode schedule: %v, transfers %+v, want one pull of 8192 tokens", err, b.TransfersStarted)
	}
	now += 5000
	if err := d.TransferDone(b.TransfersStarted[0].ID, true, now); err != nil {
		t.Fatal(err)
	}
	if err := p.TransferDone(held[0].Transfer, true, now); err != nil {
		t.Fatal(err)
	}
	emitted := 0
	for steps := 0; emitted < 32 && steps < 200; steps++ {
		b, err := d.Schedule(now)
		if err != nil {
			t.Fatal(err)
		}
		if b.Empty() {
			now += 1000
			continue
		}
		now += d.StepTime(b)
		res, err := d.Complete(b.ID, engine.Outcome{}, now)
		if err != nil {
			t.Fatal(err)
		}
		emitted += res.Emitted["a"]
	}
	if emitted != 32 {
		t.Fatalf("the decoder emitted %d of 32 tokens", emitted)
	}
}
