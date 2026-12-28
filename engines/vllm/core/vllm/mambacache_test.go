// Original to blis-vllm.

package vllm

import (
	"fmt"
	"strings"
	"testing"
)

// The release has no mamba_cache_mode (9a4930a797, #63830): whether a recurrent layer's state is
// cached follows enable_prefix_caching alone (vllm/model_executor/models/config.py:1361-1368@3b3ffc97
// @3b3ffc97). So checkMambaCache refuses any stated mode, for a Mamba model and any other, with
// prefix caching on or off, and an unstated one never.
func TestAStatedMambaCacheModeIsRefused(t *testing.T) {
	for _, mamba := range []bool{true, false} {
		for _, prefix := range []string{"", "enable_prefix_caching: true\n", "enable_prefix_caching: false\n"} {
			for _, mode := range []string{"", "none", "align", "all"} {
				extra := prefix
				if mode != "" {
					extra += "mamba_cache_mode: " + mode + "\n"
				}
				cfg, err := decodeConfig(block(t, extra))
				if err != nil {
					t.Fatal(err)
				}
				cfg.MambaModel = mamba
				err = checkMambaCache(cfg, !strings.Contains(prefix, "false"))
				if want := mode != ""; want != (err != nil) {
					t.Errorf("mamba %t, %q: checkMambaCache = %v, want refused %t", mamba, extra, err, want)
				}
				if err != nil && !strings.Contains(err.Error(), "no mamba_cache_mode") {
					t.Errorf("the refusal does not say the release has no mamba_cache_mode: %v", err)
				}
			}
		}
	}
}

// resolve reaches the answer from a whole engine block. The release has no mamba_cache_mode, so a
// Mamba model builds with it unstated, prefix caching on or off, and any stated mode is refused.
func TestResolveAppliesTheMambaCheckToAMambaModel(t *testing.T) {
	for _, c := range []struct {
		mamba bool
		extra string
		ok    bool
	}{
		{true, "", true},
		{true, "enable_prefix_caching: false\n", true},
		{true, "mamba_cache_mode: none\n", false},
		{true, "mamba_cache_mode: align\n", false},
		{true, "mamba_cache_mode: align\nenable_prefix_caching: false\n", false},
		{false, "mamba_cache_mode: align\n", false},
	} {
		cfg, err := decodeConfig(block(t, c.extra))
		if err != nil {
			t.Fatal(err)
		}
		cfg.MambaModel = c.mamba
		_, err = resolve(cfg)
		if c.ok != (err == nil) {
			t.Errorf("mamba %t, %q: resolve = %v, want ok %t", c.mamba, c.extra, err, c.ok)
		}
	}
}

// mamba_ssm_cache_dtype: the initializer is "auto" (config/cache.py:315@3b3ffc97). NemotronH and Qwen3.5 replace a
// stated "auto" with the checkpoint's value and keep any other stated value
// (config.py:1415-1431, 1585-1601@3b3ffc97), so a stated value equal to that checkpoint value is the
// default; another is away from it. A model with no such hook keeps what is stated.
func TestMambaSSMCacheDTypeIsComparedWithTheResolvedDefault(t *testing.T) {
	for _, c := range []struct {
		name, stated, modelDefault string
		refuse                     bool
	}{
		{"unstated", "", "", false},
		{"auto", "auto", "", false},
		{"auto, model default float32", "auto", "float32", false},
		{"stated float32 equal to the model's", "float32", "float32", false},
		{"stated float16 away from the model's float32", "float16", "float32", true},
		{"stated float32, no hook", "float32", "", true},
	} {
		t.Run(c.name, func(t *testing.T) {
			cfg, err := decodeConfig(block(t, ""))
			if err != nil {
				t.Fatal(err)
			}
			cfg.MambaSSMCacheDType, cfg.MambaSSMCacheDTypeDefault = c.stated, c.modelDefault
			err = checkMambaCache(cfg, true)
			if c.refuse != (err != nil) {
				t.Fatalf("checkMambaCache = %v, want refused %t", err, c.refuse)
			}
			if err != nil && !strings.Contains(err.Error(), "no recurrent layer") {
				t.Errorf("the refusal does not say that no recurrent layer reads the field: %v", err)
			}
			if err != nil && !strings.Contains(err.Error(), "issues/2628") {
				t.Errorf("the refusal does not cite #2628: %v", err)
			}
		})
	}
}

// swa_bounded_replay is the layers' to carry: a stated false builds (a layout, where each
// kv_layers run states no bounded replay), a stated true is the default, and false beside a run
// that states a bounded replay contradicts itself and is refused.
func TestSWABoundedReplayFalseBuildsWhereTheLayersStateNone(t *testing.T) {
	const layers = "kv_layers:\n" +
		"- {count: 1, spec: sliding_window_mla, sliding_window: 128, num_kv_heads: 1, head_size: 512, block_size: 32, state_bytes: 584%s}\n" +
		"- {count: 1, spec: mla, num_kv_heads: 1, head_size: 512, block_size: 128, tokens_per_state: 4, state_bytes: 584}\n"
	for _, c := range []struct {
		extra  string
		refuse bool
	}{
		{"swa_bounded_replay: true\n", false},
		{"swa_bounded_replay: false\n", false},
		{"swa_bounded_replay: false\n" + fmt.Sprintf(layers, ", bounded_replay: true"), true},
	} {
		cfg, err := decodeConfig(block(t, c.extra))
		if err != nil {
			t.Fatal(err)
		}
		_, err = resolve(cfg)
		if c.refuse != (err != nil) {
			t.Errorf("%q: resolve = %v, want refused %t", strings.ReplaceAll(c.extra, "\n", " "), err, c.refuse)
		}
	}
}

// A model with recurrent layers sizes its state at the dtype that runs, which the engine block's
// kv_layers state bytes carry, so a stated mamba_ssm_cache_dtype away from the checkpoint's default
// builds; the same value on a model without recurrent layers would be dropped and is refused.
func TestAModelWithRecurrentLayersBuildsAtAnySSMCacheDType(t *testing.T) {
	for _, c := range []struct {
		mamba  bool
		refuse bool
	}{{true, false}, {false, true}} {
		cfg, err := decodeConfig(block(t, ""))
		if err != nil {
			t.Fatal(err)
		}
		cfg.MambaModel = c.mamba
		cfg.MambaSSMCacheDType, cfg.MambaSSMCacheDTypeDefault = "float16", "float32"
		if err := checkMambaCache(cfg, true); c.refuse != (err != nil) {
			t.Errorf("mamba model %t: checkMambaCache = %v, want refused %t", c.mamba, err, c.refuse)
		}
	}
}

// With 64-token chunks and 16-token blocks, the 145-token prompt has
// a reusable Mamba checkpoint at 144, not at the first chunk boundary.
func TestMambaDefaultRetentionSkipsIntermediateBlocks(t *testing.T) {
	for _, tc := range []struct {
		setting      string
		shared, want int
	}{
		{"", 64, 0},
		{"prefix_cache_retention_interval: 0\n", 64, 0},
		{"", 144, 144},
	} {
		e := mustEngine(t, mambaLayers+tc.setting)
		a := req("a", 145, 1)
		if err := e.Add(a, 0); err != nil {
			t.Fatal(err)
		}
		_, _, now := runOne(t, e, 0)
		b := req("b", 145, 1)
		b.Prompt[tc.shared]++
		if err := e.Add(b, now); err != nil {
			t.Fatal(err)
		}
		batch, err := e.Schedule(now)
		if err != nil {
			t.Fatal(err)
		}
		if got := batch.Reqs[0].CachedTokens; got != tc.want {
			t.Errorf("setting %q, %d shared tokens: got %d cached, want %d", tc.setting, tc.shared, got, tc.want)
		}
	}
}
