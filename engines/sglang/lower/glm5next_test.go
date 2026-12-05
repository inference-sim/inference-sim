// Original to blis-sglang.

package lower

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
)

const glmFlash = "glm-5.3-flash"

func glmFlashPool(t *testing.T, chip, extra string) *plan.Lowered {
	t.Helper()
	l, err := Pool(PoolInput{Deployment: pool(t, 8, "mem_fraction_static: 0.8\ncontext_length: 4096\n"+extra),
		Model: catalogGraph(t, glmFlash), Chip: chipFile(t, chip)})
	if err != nil {
		t.Fatalf("%s on %s: %v", glmFlash, chip, err)
	}
	return l
}

// SGLang serves GLM-5.3 Flash (Glm5NextForConditionalGeneration): DeepSeek sparse attention layers over
// Kimi delta-attention layers. It lowered as "architecture not lowered" before. Resolution is the oracle's
// (config TestResolveAgainstSGLang, cases glm53flash-*): the DSA backend and a 256-token page (64 tokens
// by an index pool of 4 page groups), a 0.25 state-pool share, and the lazy extra buffer where the delta
// attention runs the Triton backend.
func TestGlm5NextLowersAndResolvesAsSGLangDoes(t *testing.T) {
	res, err := Resolve(PoolInput{Deployment: pool(t, 8, "mem_fraction_static: 0.8\n"), Model: catalogGraph(t, glmFlash), Chip: chipFile(t, "b200")})
	if err != nil {
		t.Fatal(err)
	}
	a := res.Args
	if *a.AttentionBackend != "dsa" || *a.PageSize != 256 || *a.MambaFullMemoryRatio != 0.25 || a.MambaRadixCacheStrategy != "extra_buffer_lazy" || !a.UsesMambaRadixCache {
		t.Errorf("attention %q page %d state share %v strategy %q uses mamba cache %v", *a.AttentionBackend, *a.PageSize, *a.MambaFullMemoryRatio, a.MambaRadixCacheStrategy, a.UsesMambaRadixCache)
	}
	low := glmFlashPool(t, "b200", "")
	if low.Plan.Cache.Recurrent != plan.RecurrentTracked || low.Plan.Cache.TrackingSlots != 1 {
		t.Errorf("recurrent %q with %d tracking slots, want the lazy extra buffer's tracked states with 1", low.Plan.Cache.Recurrent, low.Plan.Cache.TrackingSlots)
	}
	// The TRT-LLM runner takes the DeepSeek-V3 method's selection whole (models/glm5_next.py:110).
	if low.Plan.MoE.Routing != plan.RoutingFused {
		t.Errorf("routing %q, want the TRT-LLM runner's fused selection", low.Plan.MoE.Routing)
	}
	h := glmFlashPool(t, "h200", "")
	if h.Plan.PageTokens != 256 {
		t.Errorf("h200 page %d, want 256", h.Plan.PageTokens)
	}
}

// A request holds a convolution state and a temporal state in each delta-attention layer
// (KimiLinearStateShape.create, configs/mamba_utils.py): the convolution tensor has kernel-1 rows of
// the q, k and v channels a rank holds, in bfloat16; the temporal state is heads over the width by
// head_dim squared in float32.
func TestKimiDeltaAttentionStateBytesFollowTheStateShape(t *testing.T) {
	g := catalogGraph(t, glmFlash)
	var layers int64
	for _, id := range g.Stack.Expand() {
		for _, k := range g.LayerKinds {
			if k.ID != id {
				continue
			}
			for _, n := range k.Nodes {
				if n.Op == "RecurrentUpdate" {
					layers++
				}
			}
		}
	}
	if layers == 0 {
		t.Fatal("the graph has no delta-attention layer")
	}
	const heads, headDim, kernel, tp = 64, 128, 4, 8
	perLayer := int64((kernel-1)*3*(heads*headDim/tp)*2) + int64(heads/tp*headDim*headDim*4)
	got, err := StatePerRequestBytes(g, tp, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got != layers*perLayer {
		t.Errorf("state per request %d bytes, want %d layers x %d", got, layers, perLayer)
	}
	if _, err := StatePerRequestBytes(g, 3, nil); err == nil {
		t.Error("a width that does not divide the heads must be refused (divide() asserts it)")
	}
}
