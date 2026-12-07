package engineconfig

import (
	"strings"
	"testing"
)

// The Ergo recipe's settings that vLLM 3b3ffc97 does not have are refused by name with the tracking
// issue; the same block without them decodes.
func TestNotInVLLMSettingsAreRefusedByName(t *testing.T) {
	for src, name := range map[string]string{
		"draft_kv_pool: true": "--draft-kv-pool",
		"attention_config: {flashinfer_balanced_decode: true}":                             "flashinfer_balanced_decode",
		"attention_config: {use_trtllm_attention: true, flash_attn_balanced_decode: true}": "flash_attn_balanced_decode",
		"env: {VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS: \"2048\"}":                          "VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS",
	} {
		_, err := Decode(yamlBlock(t, src))
		if err == nil || !strings.Contains(err.Error(), name) || !strings.Contains(err.Error(), "issues/2889") {
			t.Errorf("%s: %v, want a refusal naming %s and #2889", src, err, name)
		}
	}
	if _, err := Decode(yamlBlock(t, "attention_config: {use_trtllm_attention: true}\nenv: {PYTORCH_CUDA_ALLOC_CONF: \"expandable_segments:True\"}")); err != nil {
		t.Errorf("a block without them: %v", err)
	}
}

// quantization "online" with quantization_config {"moe": "mxfp8"} (the Ergo-bf16 recipe,
// vllm/config/quantization.py:44-75,333-338@3b3ffc97) is MXFP8 routed experts; the bare string is the
// weight key, and the forms not modelled are refused.
func TestOnlineMoEWeight(t *testing.T) {
	for _, c := range []struct {
		src, want string
		ok        bool
	}{
		{"quantization: online\nquantization_config: {moe: mxfp8}", "mxfp8", true},
		{"quantization: online\nquantization_config: {moe: {weight: mxfp8}}", "mxfp8", true},
		{"quantization: fp8", "", true},
		{"quantization: online", "", false},
		{"quantization: online\nquantization_config: {moe: mxfp4}", "", false},
		{"quantization: online\nquantization_config: {linear: mxfp8, moe: mxfp8}", "", false},
		{"quantization: fp8\nquantization_config: {moe: mxfp8}", "", false},
	} {
		e, err := Decode(yamlBlock(t, c.src))
		if err != nil {
			t.Fatalf("%s: %v", c.src, err)
		}
		got, err := e.OnlineMoEWeight()
		if got != c.want || (err == nil) != c.ok {
			t.Errorf("%q: OnlineMoEWeight = %q, %v; want %q, ok %t", c.src, got, err, c.want, c.ok)
		}
	}
}
