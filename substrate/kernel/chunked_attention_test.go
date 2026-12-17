package latencykernel

import (
	"math"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/kernel/internal/price"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// bruteChunked counts chunked local attention pairs one query at a time, in the kernel's
// continuum convention: a query at absolute position p reads the keys of its own aligned
// chunk, [floor(p/size)*size, p], less the diagonal's half-token the unbounded term drops.
func bruteChunked(chunks []chunk, size int) float64 {
	var pairs float64
	for _, c := range chunks {
		for i := 0; i < c.sched; i++ {
			p := c.prefix + i
			pairs += float64(p-p/size*size+1) - 0.5
		}
	}
	return 2 * 2 * pairs
}

func TestChunkedCausalFLOPsMatchesBruteForce(t *testing.T) {
	seed := uint64(3)
	for i := 0; i < 5000; i++ {
		cs := []chunk{{sched: 1 + rnd(&seed, 3000), prefix: rnd(&seed, 40000)},
			{sched: 1 + rnd(&seed, 64), prefix: rnd(&seed, 9000)}}
		size := []int{1, 7, 1024, 8192}[rnd(&seed, 4)]
		got, want := chunkedCausalFLOPs(cs, size), bruteChunked(cs, size)
		if math.Abs(got-want) > 1e-6 {
			t.Fatalf("chunks=%v size=%d: got %.1f want %.1f", cs, size, got, want)
		}
		if got, want := chunkedPairs(cs[0].prefix, cs[0].sched, size),
			bruteChunked(cs[:1], size)/4+0.5*float64(cs[0].sched); math.Abs(got-want) > 1e-6 {
			t.Fatalf("chunkedPairs(%d, %d, %d) = %.1f, want %.1f", cs[0].prefix, cs[0].sched, size, got, want)
		}
	}
	// A chunk wider than every position reproduces the unbounded term.
	s, c := 700, 3000
	full := 2.0 * 2.0 * (float64(s)*float64(c) + float64(s)*float64(s)*0.5)
	if got := chunkedCausalFLOPs([]chunk{{sched: s, prefix: c}}, 8192); math.Abs(got-full) > 1e-6 {
		t.Errorf("an inactive chunk gave %.1f, unbounded is %.1f", got, full)
	}
}

// A chunked layer's decode query reads its own chunk up to itself: (ctx-1) mod chunk + 1
// keys, per request, however long the context.
func TestChunkedDecodeReadsItsOwnChunk(t *testing.T) {
	l := price.PlannedLayer{AttnKind: model.AttentionGQA, AttnChunk: 8192}
	for _, c := range []struct{ ctx, want int }{
		{1, 1}, {8192, 8192}, {8193, 1}, {20000, 20000 - 16384}, {65536, 8192},
	} {
		if got := selectedKVTokens(&l, []int{c.ctx}); got != float64(c.want) {
			t.Errorf("ctx %d: read %v, want %d", c.ctx, got, c.want)
		}
	}
	if got := selectedKVTokens(&l, []int{8193, 100}); got != 101 {
		t.Errorf("a batch is bounded per request: read %v, want 101", got)
	}
}

// withChunk is in with every gqa attention node chunked at size (zero: the graph as stated).
func withChunk(in Inputs, size int) Inputs {
	g := *in.Model
	g.LayerKinds = nil
	for _, lk := range in.Model.LayerKinds {
		nodes := append([]model.Node(nil), lk.Nodes...)
		for i := range nodes {
			if nodes[i].Op == model.OpAttention && nodes[i].AttentionKind == model.AttentionGQA {
				nodes[i].AttentionChunk = size
			}
		}
		lk.Nodes = nodes
		g.LayerKinds = append(g.LayerKinds, lk)
	}
	in.Model = &g
	return in
}

// Chunked local attention bounds the work and the read, never the cache: a step whose every
// query sits in the first chunk prices as it did unchunked, a long-context decode or a
// prefill past the chunk prices less, the model's FLOPs fall by exactly the pairs the chunk
// drops, and every layer's KV page is the size it was.
func TestChunkedAttentionBoundsTheReadAndTheWorkNotTheCache(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	plain := quantCase(t, d, "llama-3.1-8b-instruct", "h100")
	const size = 1024
	full, chunked := mustKernel(t, plain), mustKernel(t, withChunk(plain, size))
	step := func(k *Kernel, scheduled, computed int) float64 {
		return k.StepTime(kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{
			{Scheduled: scheduled, Computed: computed, PromptLen: scheduled + computed}}}).NoOverlap.Seconds()
	}
	for _, c := range []struct{ sched, computed int }{{1, 100}, {512, 0}, {1, size - 1}} {
		if a, b := step(full, c.sched, c.computed), step(chunked, c.sched, c.computed); a != b {
			t.Errorf("sched %d on %d, inside the first chunk: chunked %.9f, unchunked %.9f", c.sched, c.computed, b, a)
		}
	}
	for _, c := range []struct{ sched, computed int }{{1, 65536}, {4096, 0}, {2048, 30000}} {
		if a, b := step(full, c.sched, c.computed), step(chunked, c.sched, c.computed); b >= a {
			t.Errorf("sched %d on %d, past the chunk: chunked %.9f is not below unchunked %.9f", c.sched, c.computed, b, a)
		}
	}
	b := kernel.Batch{DecodeThreshold: 1, Reqs: []kernel.ReqShape{{Scheduled: 4096, PromptLen: 4096}}}
	layers, heads, dh := len(plain.Model.Stack.Expand()), 0, 0
	for _, n := range plain.Model.LayerKinds[0].Nodes {
		if n.Op == model.OpAttention {
			heads, dh = n.NumQHeads, n.HeadDim
		}
	}
	dropped := 4096.0*4097/2 - chunkedPairs(0, 4096, size)
	want := full.StepFLOPs(b) - float64(layers)*4*float64(heads*dh)*dropped
	if got := chunked.StepFLOPs(b); math.Abs(got-want) > 1e-9*want {
		t.Errorf("chunked StepFLOPs = %.6g, want %.6g", got, want)
	}
	if a, b := full.KVLayerPageBytes(16), chunked.KVLayerPageBytes(16); a != b {
		t.Errorf("a chunk changed the KV page: %d bytes chunked, %d unchunked", b, a)
	}
}
