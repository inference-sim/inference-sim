// Original to blis-sglang.

package lower

import "testing"

// SGLang derives a model's context length from its configuration (get_context_length,
// hf_transformers/common.py:693-716@c4af57ff): the first stated length key, times the RoPE
// scaling factor unless the block states original_max_position_embeddings or rope_type llama3.
// The catalog records only those facts. These graphs carried no context window, so before this
// change every SGLang case on them that stated no context_length was refused.
func TestSGLangDerivesTheContextLengthFromTheCheckpointsPositionFacts(t *testing.T) {
	for _, c := range []struct {
		model string
		want  int
	}{
		{"glm-5.1-nvfp4", 202752},            // rope_parameters of type default: max_position_embeddings
		{"codellama-34b-instruct-hf", 16384}, // no scaling block
		{"deepseek-v2-lite", 163840},         // yarn, factor 40, with original_max_position_embeddings: factor 1
		{"llama-3.1-70b-instruct", 131072},   // llama3: factor 1
	} {
		g := catalogGraph(t, c.model)
		got, ok := DerivedContextLength(g)
		if !ok || got != c.want {
			t.Errorf("%s: SGLang's context length %d (position facts stated %v), want %d", c.model, got, ok, c.want)
		}
	}
}

// A stated context_length at or below the derived one is the context length; one above it is
// refused, as SGLang refuses it unless SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN is set
// (_derive_context_length, model_config.py:1488-1510@c4af57ff).
func TestSGLangRefusesAContextLengthAboveTheDerivedOne(t *testing.T) {
	g := catalogGraph(t, "codellama-34b-instruct-hf")
	for _, c := range []struct {
		stated, want int
		refused      bool
	}{{0, 16384, false}, {8192, 8192, false}, {16384, 16384, false}, {16385, 0, true}} {
		n, ok, err := ContextLength(g, c.stated)
		if (err != nil) != c.refused || (!c.refused && (!ok || n != c.want)) {
			t.Errorf("context_length %d: got %d (known %v, err %v); want %d, refused %v", c.stated, n, ok, err, c.want, c.refused)
		}
	}
}
