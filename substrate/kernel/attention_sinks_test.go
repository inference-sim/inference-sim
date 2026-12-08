package latencykernel

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// withoutSinks is g with no attention node stating sinks, every other node as it is.
func withoutSinks(g *model.Graph) *model.Graph {
	c := *g
	c.LayerKinds = make([]model.LayerKind, len(g.LayerKinds))
	for i, lk := range g.LayerKinds {
		lk.Nodes = append([]model.Node(nil), lk.Nodes...)
		for j := range lk.Nodes {
			lk.Nodes[j].Sinks = false
		}
		c.LayerKinds[i] = lk
	}
	return &c
}

// gpt-oss-120b's attention layers hold learned sinks (graph sinks), which the kernel folds into
// each softmax: sinkRowFLOPs for every prefill query row of every head a rank runs, and a read of
// the rank's sink logits (64 heads over tp 4, BF16: 32 bytes) once a step. The same graph without
// sinks prices neither term. The terms are small: at 4,096 prefill tokens they come to well under a
// nanosecond a layer, so the steps priced with and without them differ by less than one part in a
// thousand, and never in the sinks' favour.
func TestLearnedAttentionSinksArePriced(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	in := planCase(t, d, "gpt-oss-120b", "b200", 1, "tp: 4, pp: 1, dp: 1", nil)
	sinks := 0
	for _, lk := range in.Model.LayerKinds {
		for _, n := range lk.Nodes {
			if n.Op == model.OpAttention && n.Sinks {
				sinks++
			}
		}
	}
	if sinks != len(in.Model.LayerKinds) {
		t.Fatalf("gpt-oss-120b states sinks on %d attention nodes of %d layer kinds, want every one", sinks, len(in.Model.LayerKinds))
	}
	with := mustKernel(t, in)
	plain := in
	plain.Model = withoutSinks(in.Model)
	without := mustKernel(t, plain)

	const tokens = 4096
	shape := &stepShape{prefillTokens: tokens}
	for name, c := range map[string]struct {
		k             *Kernel
		bytes, flopsA float64
	}{"with": {with, 32, tokens * 16 * sinkRowFLOPs}, "without": {without, 0, 0}} {
		if len(c.k.plan.Layers) == 0 {
			t.Fatalf("%s: no layers planned", name)
		}
		for i := range c.k.plan.Layers {
			l := &c.k.plan.Layers[i]
			if l.AttnQHeads == 0 {
				continue
			}
			heads := c.k.attentionHeads(l.AttnQHeads, l.AttnReplicated, l.AttnKind)
			if b := c.k.sinkBytes(l); b != c.bytes {
				t.Errorf("%s, layer %d: sink read %v bytes a step, want %v", name, i, b, c.bytes)
			}
			if f := c.k.sinkPrefillFLOPs(l, shape, heads); f != c.flopsA {
				t.Errorf("%s, layer %d: sink prefill work %v FLOPs, want %v", name, i, f, c.flopsA)
			}
		}
	}

	decode := kernel.Batch{DecodeThreshold: 1}
	for i := 0; i < 32; i++ {
		decode.Reqs = append(decode.Reqs, kernel.ReqShape{Scheduled: 1, Computed: 900 + i, PromptLen: 512})
	}
	prefill := kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: tokens, Computed: 0, PromptLen: tokens}}}
	for name, b := range map[string]kernel.Batch{"decode": decode, "prefill": prefill} {
		w, o := with.StepTime(b).NoOverlap, without.StepTime(b).NoOverlap
		if w < o || float64(w-o) > 1e-3*float64(o) {
			t.Errorf("%s: %v with sinks, %v without; want no less, and within a part in a thousand", name, w, o)
		}
	}
}
