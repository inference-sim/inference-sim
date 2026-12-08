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
		{"quantization: online", "", true},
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

// The recipe's tool and reasoning flags decode; auto tool choice without a parser and an unknown
// strict level are refused as vLLM refuses them (cli_args.py:582-584,
// tool_parsers/tool_strict_level.py:7@3b3ffc97).
func TestToolAndReasoningFlags(t *testing.T) {
	recipe := "enable_auto_tool_choice: true\ntool_call_parser: ergo\ntool_strict_level: function\nreasoning_parser: ergo"
	check := func(src string) error {
		e, err := Decode(yamlBlock(t, src))
		if err != nil {
			return err
		}
		if p := engineOnly(e).Validate(); !p.OK() {
			return p
		}
		return nil
	}
	if err := check(recipe); err != nil {
		t.Errorf("the recipe's flags: %v", err)
	}
	for src, want := range map[string]string{
		"enable_auto_tool_choice: true":                     "requires tool_call_parser",
		"tool_call_parser: ergo\ntool_strict_level: strict": "not auto, function or parameter",
	} {
		if err := check(src); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%q: %v, want %q", src, err, want)
		}
	}
}
