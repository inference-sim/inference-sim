// Original to blis-sglang.

package config

import (
	"errors"
	"maps"
	"testing"
)

// python/sglang/srt/arg_groups/overrides.py:1462-1476@c4af57ff and
// python/sglang/srt/arg_groups/attention_hook.py:195-232@c4af57ff.
const (
	mlaSite    = "sglang/srt/arg_groups/overrides.py:_mla_kv_cache_dtype_checks"
	mhaSite    = "sglang/srt/arg_groups/attention_hook.py:handle_attention_backend_compatibility"
	mlaChip    = "TRTLLM MLA backend is only supported on Blackwell GPUs (SM100/SM12x). Please use a different backend."
	mlaDtype   = "TensorRT-LLM MLA backend only supports kv-cache-dtype of fp8_e4m3, bf16, or auto."
	mhaPrefill = "TRTLLM MHA backend for prefill requires Hopper (SM90), Blackwell (SM100), or SM120 GPUs. Please use a different prefill backend."
	mhaSM120   = "TRTLLM FMHAv2 prefill on SM120 does not support fp8_e4m3 KV cache or skip-softmax."
	mhaDecode  = "TRTLLM MHA backend for decode is only supported on Hopper (SM90), Blackwell (SM100) and (SM120) GPUs. Please use a different decode backend."
)

func TestAttentionBackendServerArgs(t *testing.T) {
	mixtral := caseInput(t, "mixtral-h200-tp2", nil, nil)
	r1 := caseInput(t, "dsr1-fp8-b200-tp8", nil, nil)
	for _, tc := range []struct {
		name                          string
		input                         Input
		major                         int
		backend, dtype, site, message string
	}{
		{"MHA checks prefill first", mixtral, 8, "trtllm_mha", "auto", mhaSite, mhaPrefill},
		{"Hopper MHA", mixtral, 9, "trtllm_mha", "fp8_e4m3", "", ""},
		{"SM120 prefill", mixtral, 12, "trtllm_mha", "fp8_e4m3", mhaSite, mhaSM120},
		{"SM120 MHA", mixtral, 12, "trtllm_mha", "bf16", "", ""},
		{"MLA on Hopper", r1, 9, "trtllm_mla", "auto", mlaSite, mlaChip},
		{"MLA checks chip before dtype", r1, 9, "trtllm_mla", "fp8_e5m2", mlaSite, mlaChip},
		{"default MLA on B200", r1, 10, "", "fp8_e5m2", mlaSite, mlaDtype},
		{"MLA checks exact spelling", r1, 10, "trtllm_mla", "bfloat16", mlaSite, mlaDtype},
		{"B200 MLA", r1, 10, "", "fp8_e4m3", "", ""},
		{"SM120 MLA", r1, 12, "trtllm_mla", "bf16", "", ""},
		{"other backend", r1, 9, "flashinfer", "fp8_e5m2", "", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			in := tc.input
			in.Args = maps.Clone(in.Args)
			in.Args["kv_cache_dtype"] = tc.dtype
			if tc.backend != "" {
				in.Args["attention_backend"] = tc.backend
			}
			in.Chip.Capability = [2]int{tc.major, 0}
			got, err := Resolve(in)
			if tc.message == "" {
				if err != nil || got == nil {
					t.Fatalf("expected resolution to succeed, got %v", err)
				}
				return
			}
			var up *UpstreamRefusal
			if got != nil || !errors.As(err, &up) || up.Site != tc.site || up.Message != tc.message {
				t.Fatalf("got %#v, want %q at %s", err, tc.message, tc.site)
			}
		})
	}
}

// The MLA pass reads the base and decode fields. MHA checks each effective phase.
// Exercise the pass directly because the public input surface excludes split fields.
func TestAttentionBackendSplitServerArgs(t *testing.T) {
	for _, tc := range []struct {
		base, prefill, decode, site, message string
	}{
		{"flashinfer", "trtllm_mha", "trtllm_mla", mlaSite, mlaChip},
		{"trtllm_mla", "triton", "flashinfer", mlaSite, mlaChip},
		{"flashinfer", "trtllm_mla", "triton", "", ""},
		{"trtllm_mha", "flashinfer", "", mhaSite, mhaDecode},
		{"trtllm_mha", "flashinfer", "triton", "", ""},
	} {
		r := passResolver(ModelFacts{}, func(a *ServerArgs) {
			a.AttentionBackend = ptr(tc.base)
			a.PrefillAttentionBackend = ptr(tc.prefill)
			a.DecodeAttentionBackend = ptr(tc.decode)
		})
		r.chip.Capability = [2]int{8, 0}
		got := refusalAt(r.handleAttentionBackendCompatibility)
		if tc.message == "" && got == nil {
			continue
		}
		if got == nil || got.Site != tc.site || got.Message != tc.message {
			t.Errorf("%+v: got %#v", tc, got)
		}
	}
}
