// Original to blis-vllm.

package lowering

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// The pin's CacheDType literal (vllm/config/cache.py:44-68@3b3ffc97) adds octave_k3v4,
// octave_k3v3, octave_k3v3_compact, ultraquant_4bit and mxfp4_mla. The engine accepts each, and
// this kernel sizes none of their pages, so each is refused as a format the kernel does not price,
// never as a value the engine does not know.
func TestThePinsNewCacheDTypesAreRefusedAsUnpriced(t *testing.T) {
	kinds := map[model.AttentionKind]bool{model.AttentionMLA: true}
	for _, d := range []string{"octave_k3v4", "octave_k3v3", "octave_k3v3_compact", "ultraquant_4bit", "mxfp4_mla"} {
		err := checkCacheDTypes(d, "", kinds)
		if err == nil || !strings.Contains(err.Error(), "does not price") {
			t.Errorf("cache_dtype %s: %v, want the refusal of a format this kernel does not price", d, err)
		}
	}
}
