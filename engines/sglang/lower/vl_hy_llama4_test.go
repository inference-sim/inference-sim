// Original to blis-sglang.

package lower

import (
	"testing"
)

// SGLang serves Qwen3-VL (dense), Hunyuan V3 and Llama 4 Scout; each was refused as "architecture not lowered"
// before. They lower at the oracle's shapes (config TestResolveAgainstSGLang, cases qwen3vl-*, hyv3-*, llama4-*),
// with the attention backend SGLang resolves: Llama 4's own override picks TRT-LLM MHA on SM100 and
// FlashAttention 3 on SM90, and Qwen3-VL's large-Hopper defaults put decode on FlashInfer.
func TestQwen3VLHunyuanV3AndLlama4Lower(t *testing.T) {
	for _, tc := range []struct {
		model, chip       string
		tp                int
		ep                bool
		attention, decode string
	}{
		{"qwen3-vl-32b-instruct", "b200", 2, false, "trtllm_mha", ""},
		{"qwen3-vl-32b-instruct", "h200", 2, false, "fa3", "flashinfer"},
		{"hy3-fp8", "b200", 8, true, "trtllm_mha", ""},
		{"hy3-fp8", "h200", 8, false, "fa3", ""},
		{"llama-4-scout-17b-16e-instruct-fp8-dynamic", "b200", 4, false, "trtllm_mha", ""},
		{"llama-4-scout-17b-16e-instruct-fp8-dynamic", "h200", 8, true, "fa3", ""},
	} {
		name := tc.model + "/" + tc.chip
		d := pool(t, tc.tp, "context_length: 32768\nmem_fraction_static: 0.85\n")
		d.Pools[0].Parallel.EnableExpertParallel = tc.ep
		in := PoolInput{Deployment: d, Model: catalogGraph(t, tc.model), Chip: chipFile(t, tc.chip)}
		res, err := Resolve(in)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		a := res.Args
		if a.AttentionBackend == nil || *a.AttentionBackend != tc.attention {
			t.Errorf("%s: attention_backend %v, want %q", name, a.AttentionBackend, tc.attention)
		}
		if got := ""; tc.decode != "" {
			if a.DecodeAttentionBackend != nil {
				got = *a.DecodeAttentionBackend
			}
			if got != tc.decode {
				t.Errorf("%s: decode_attention_backend %q, want %q", name, got, tc.decode)
			}
		}
		if _, err := Pool(in); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
}
