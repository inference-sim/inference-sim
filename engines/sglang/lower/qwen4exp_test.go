// Original to blis-sglang.

package lower

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

func qwen4Pool(t *testing.T, name, chip string, tp int, extra string) *plan.Lowered {
	t.Helper()
	d := pool(t, tp, "context_length: 4096\nmem_fraction_static: 0.85\npage_size: 64\n"+extra)
	d.Pools[0].Parallel.EnableExpertParallel = true
	l, err := Pool(PoolInput{Deployment: d, Model: catalogGraph(t, name), Chip: chipFile(t, chip)})
	if err != nil {
		t.Fatalf("%s on %s: %v", name, chip, err)
	}
	return l
}

// SGLang serves Qwen3.8 Flash Next (Qwen4ExpForConditionalGeneration); it lowered as "architecture not
// lowered" before. Resolution is the oracle's (config TestResolveAgainstSGLang, cases qwen38next-* and
// cov-qwen3-8-*): the compressed QSA indexer fixes a 64-token page, the per-layer embedding table is
// offloaded to pinned host memory (bfloat16 checkpoint on CUDA), and the TRT-LLM runner takes the
// router's logits whole, as for the Qwen3.5 router.
func TestQwen4ExpLowersWithItsPageItsHostTableAndItsStates(t *testing.T) {
	for _, name := range []string{"qwen3.8-flash-next-fp8", "qwen3.8-flash-next-nvfp4-radixark"} {
		chip := "h200"
		if name != "qwen3.8-flash-next-fp8" {
			chip = "b200"
		}
		l := qwen4Pool(t, name, chip, 4, "")
		if l.Plan.PageTokens != 64 {
			t.Errorf("%s: page %v, want the 64 tokens compressed QSA fixes", name, l.Plan.PageTokens)
		}
		if !l.Plan.Engram.Host || l.Plan.Engram.Shards != 1 {
			t.Errorf("%s: the per-layer embedding table is %+v, want one copy in pinned host memory", name, l.Plan.Engram)
		}
		if l.Plan.Cache.Recurrent == "" {
			t.Errorf("%s: no recurrent state is stated for the delta-attention layers", name)
		}
	}
	b := qwen4Pool(t, "qwen3.8-flash-next-nvfp4-radixark", "b200", 1, "")
	if b.Plan.MoE.Routing != plan.RoutingFused {
		t.Errorf("routing %q, want the TRT-LLM runner's fused selection", b.Plan.MoE.Routing)
	}
}

// A request holds, besides the delta-attention states of the mamba pool, the per-layer embedding's
// short-convolution window (ShortConvPool: intermediate_size channels by (kernel - 1) x dilation positions
// in bfloat16, replicated, per layer) and one N-gram context of dilation - 1 int64 token ids.
func TestQwen4ExpStatePerRequestCountsThePerLayerEmbeddingStates(t *testing.T) {
	g := catalogGraph(t, "qwen3.8-flash-next-fp8")
	with, err := StatePerRequestBytes(g, 4, nil)
	if err != nil {
		t.Fatal(err)
	}
	var pleLayers, convBytes, dilation int64
	stripped := *g
	stripped.LayerKinds = nil
	count := map[string]int64{}
	for _, id := range g.Stack.Expand() {
		count[id]++
	}
	for _, k := range g.LayerKinds {
		kept := k
		kept.Nodes = nil
		for _, n := range k.Nodes {
			if n.Op == model.OpRecurrentUpdate && n.RecurrentKind == model.RecurrentShortConv {
				pleLayers += count[k.ID]
				convBytes = int64(n.IntermediateSize) * int64(n.ConvKernel-1) * int64(n.ConvDilation) * 2
				dilation = int64(n.ConvDilation)
				continue
			}
			kept.Nodes = append(kept.Nodes, n)
		}
		stripped.LayerKinds = append(stripped.LayerKinds, kept)
	}
	if pleLayers == 0 {
		t.Fatal("the graph has no per-layer embedding layer")
	}
	base, err := StatePerRequestBytes(&stripped, 4, nil)
	if err != nil {
		t.Fatal(err)
	}
	want := pleLayers*convBytes + 8*(dilation-1)
	if with-base != want {
		t.Errorf("the per-layer embedding states hold %d bytes a request, want %d layers x %d + %d", with-base, pleLayers, convBytes, 8*(dilation-1))
	}
	// The convolution's width is the checkpoint's bfloat16 whatever --mamba-ssm-dtype states.
	bf := "bfloat16"
	withBF, err := StatePerRequestBytes(g, 4, &bf)
	if err != nil {
		t.Fatal(err)
	}
	baseBF, _ := StatePerRequestBytes(&stripped, 4, &bf)
	if withBF-baseBF != want {
		t.Errorf("with mamba_ssm_dtype bfloat16 the embedding states hold %d bytes, want %d", withBF-baseBF, want)
	}
}
