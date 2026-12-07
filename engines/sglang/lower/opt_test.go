// Original to blis-sglang.

package lower

import "testing"

// SGLang serves OPT (OPTForCausalLM), an fp16 checkpoint with no model override; it was refused as
// "architecture not lowered" before. It lowers at the oracle's shapes (cases opt-*), its vocabulary-parallel
// embedding reduced over the tensor-parallel group.
func TestOPTLowers(t *testing.T) {
	for _, chip := range []string{"b200", "h200"} {
		for _, tp := range []int{1, 2} {
			d := pool(t, tp, "context_length: 2048\nmem_fraction_static: 0.85\n")
			if _, err := Pool(PoolInput{Deployment: d, Model: catalogGraph(t, "opt-350m"), Chip: chipFile(t, chip)}); err != nil {
				t.Errorf("%s tp %d: %v", chip, tp, err)
			}
		}
	}
}
