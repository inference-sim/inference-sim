// Original to blis-sglang.

package lower

import (
	"errors"
	"testing"

	"github.com/inference-sim/inference-sim/engines/sglang/config"
)

// python/sglang/srt/layers/attention/attention_registry.py:114-117,292-302,340-343@c4af57ff.
const (
	fa3Refusal = "FlashAttention v3 Backend requires SM>=80 and SM<=90. Please use `--attention-backend flashinfer`."
	mhaRefusal = "trtllm_mha backend can only be used with non-MLA models."
	mlaRefusal = "trtllm_mla backend can only be used with MLA models."
)

// The oracle case qwen35-bf16-b200-tp8-attention-fa3 resolves successfully even though the
// hybrid model still needs a full attention backend. DeepSeek-V4 overrides the stated backend
// (python/sglang/srt/arg_groups/model_overrides/deepseek_v4.py:29@c4af57ff).
func TestAttentionBackendBuildAfterResolution(t *testing.T) {
	const registry = "sglang/srt/layers/attention/attention_registry.py:"
	for _, tc := range []struct {
		model, chip, cc, backend, builder, message string
	}{
		{"gpt-oss-120b", "b200", "10.0", "fa3", "create_flashattention_v3_backend", fa3Refusal},
		{"qwen3.5-397b-a17b", "b200", "10.0", "fa3", "create_flashattention_v3_backend", fa3Refusal},
		{"deepseek-r1-0528", "a100-80", "8.0", "fa3", "create_flashattention_v3_backend", fa3Refusal},
		{"deepseek-r1-0528", "b200", "10.0", "trtllm_mha", "create_trtllm_mha_backend", mhaRefusal},
		{"glm-5", "b200", "10.0", "trtllm_mha", "create_trtllm_mha_backend", mhaRefusal},
		{"mixtral-8x7b-v0.1", "b200", "10.0", "trtllm_mla", "create_trtllm_mla_backend", mlaRefusal},
		{"mixtral-8x7b-v0.1", "l40s", "8.9", "fa3", "", ""},
		{"deepseek-r1-0528", "h200", "9.0", "fa3", "", ""},
		{"deepseek-r1-0528", "b200", "10.0", "trtllm_mla", "", ""},
		{"mixtral-8x7b-v0.1", "b200", "10.0", "trtllm_mha", "", ""},
		{"deepseek-v4.1-flash", "b200", "10.0", "fa3", "", ""},
	} {
		t.Run(tc.model+"/"+tc.chip+"/"+tc.backend, func(t *testing.T) {
			in := PoolInput{Deployment: pool(t, 8, "attention_backend: "+tc.backend+"\n"),
				Model: catalogGraph(t, tc.model), Chip: bareChip(tc.chip, tc.cc)}
			if _, err := Resolve(in); err != nil {
				t.Fatalf("server arguments must resolve: %v", err)
			}
			got, err := Pool(in)
			if tc.message == "" {
				if err != nil || got == nil {
					t.Fatalf("expected a plan, got %v", err)
				}
				return
			}
			var up *config.UpstreamRefusal
			if got != nil || !errors.As(err, &up) || up.Site != registry+tc.builder || up.Message != tc.message {
				t.Fatalf("got plan=%t, error=%#v, want %s to refuse with %q", got != nil, err, tc.builder, tc.message)
			}
		})
	}
}

// python/sglang/srt/arg_groups/overrides.py:1521-1528@c4af57ff replaces FA3 before the builder runs.
func TestAttentionBackendFA3FallbackBeforeBuild(t *testing.T) {
	in := PoolInput{Deployment: pool(t, 2, "attention_backend: fa3\nkv_cache_dtype: fp8_e5m2\n"),
		Model: catalogGraph(t, "mixtral-8x7b-v0.1"), Chip: bareChip("b200", "10.0")}
	res, err := Resolve(in)
	if err != nil {
		t.Fatal(err)
	}
	if b := res.Args.AttentionBackend; b == nil || *b != "triton" {
		t.Fatal("FA3 with fp8_e5m2 must resolve to triton")
	}
	if _, err := Pool(in); err != nil {
		t.Fatalf("the FA3 builder must not run after fallback: %v", err)
	}
}

// python/sglang/srt/model_executor/model_runner_components/attention_backend_setup.py:216-230@c4af57ff
// builds decode first. Only the effective backends are built.
func TestAttentionBackendBuildOrder(t *testing.T) {
	g, chip := graph(t, "deepseek-r1-0528"), chipFile(t, "b200")
	res, err := Resolve(PoolInput{Deployment: pool(t, 8, "{}"), Model: g, Chip: chip})
	if err != nil {
		t.Fatal(err)
	}
	a := res.Args
	a.PrefillAttentionBackend = strp("fa3")
	a.DecodeAttentionBackend = strp("trtllm_mha")
	var up *config.UpstreamRefusal
	if _, err := Lower(&a, g, chip); !errors.As(err, &up) || up.Message != mhaRefusal {
		t.Fatalf("two invalid backends: got %v, want the decode refusal", err)
	}
	a.DecodeAttentionBackend = nil
	if _, err := Lower(&a, g, chip); !errors.As(err, &up) || up.Message != fa3Refusal {
		t.Fatalf("valid decode: got %v, want the prefill refusal", err)
	}
	a.AttentionBackend = strp("fa3")
	a.DecodeAttentionBackend = strp("trtllm_mla")
	a.PrefillAttentionBackend = strp("flashinfer")
	if _, err := Lower(&a, g, chip); err != nil {
		t.Fatalf("both phases override the invalid base: %v", err)
	}
}
