package kernelmodel

import (
	"math"

	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

const b60VisibleMemoryBytes int64 = 24385683456

type b60MemoryAnchor struct {
	resident, transient float64
}

type b60MemoryTrack struct {
	width float64
	batch [3]b60MemoryAnchor
}

// Limiting-rank vLLM 0.35.0+xpu profiles from Qwen2.5-1.5B and 7B (BF16 eager).
// At (8,1024), (24,3072), (48,6144) requests/tokens, respectively: non-weight
// resident charge (allocator + driver) and transient peak above that charge.
var b60MemoryProfiles = map[int][2]b60MemoryTrack{
	1: {
		{10496, [3]b60MemoryAnchor{{686875648, 71305216}, {880858112, 205522944}, {1110565888, 409995264}}},
		{22528, [3]b60MemoryAnchor{{767415296, 147326976}, {1103950848, 444073984}, {1164755968, 877660160}}},
	},
	2: {
		{6016, [3]b60MemoryAnchor{{599397376, 41158656}, {661087232, 121899008}, {807928832, 245106688}}},
		{13056, [3]b60MemoryAnchor{{689888256, 89131008}, {829254656, 270010368}, {1063078912, 530057216}}},
	},
	4: {
		{3776, [3]b60MemoryAnchor{{567994368, 28432384}, {626055168, 80611328}, {710002688, 162138112}}},
		{8320, [3]b60MemoryAnchor{{767432704, 58984448}, {869816320, 181929984}, {1005066240, 355731456}}},
	},
}

func estimateB60Memory(g *model.Graph, fixed kernel.MemoryBreakdown, tp, requests, tokens int) (kernel.MemoryBreakdown, string) {
	tracks := b60MemoryProfiles[tp] // XPU lowering restricts TP to 1/2/4.
	h := g.Global.HiddenSize
	var ffn int
	g.EachNode(func(_ string, n model.Node) {
		if n.Op == model.OpGEMM && n.N == h {
			ffn = max(ffn, n.K)
		}
	})
	width := float64(h) + float64(ffn)/float64(tp)
	mix := (width - tracks[0].width) / (tracks[1].width - tracks[0].width)
	lerp := func(a, b, fraction float64) float64 { return a + (b-a)*fraction }
	var batch [3]b60MemoryAnchor
	for i := range batch {
		a, b := tracks[0].batch[i], tracks[1].batch[i]
		batch[i] = b60MemoryAnchor{
			resident:  lerp(a.resident, b.resident, max(0, min(1, mix))),
			transient: lerp(a.transient, b.transient, mix),
		}
	}
	// The profiles vary both batch limits together. Off that track, use the larger
	// normalized limit for resident overhead, but scale transient scratch by tokens.
	interpolate := func(load, small, medium, large float64) float64 {
		if load <= 3072 {
			return lerp(small, medium, (load-1024)/2048)
		}
		return lerp(medium, large, (load-3072)/3072)
	}
	load := max(float64(requests)*128, float64(tokens))
	resident := interpolate(max(load, 1024), batch[0].resident, batch[1].resident, batch[2].resident)
	transient := interpolate(max(float64(tokens), 1024), batch[0].transient, batch[1].transient, batch[2].transient)
	if tokens < 1024 {
		transient *= float64(tokens) / 1024
	}
	fixed.EngineBuffers += int64(math.Ceil(resident))
	fixed.ActivationPeak += int64(math.Ceil(max(transient, 0)))
	note := "B60 vLLM 0.35.0+xpu startup profiles with graph-based weights"
	if g.Global.Architecture == "Qwen2ForCausalLM" {
		fixed.Weights = b60Qwen2WeightBytes(g, int64(tp))
		note = "B60 vLLM 0.35.0+xpu startup profiles with Qwen2 tensor layout"
	}
	if mix < 0 || mix > 1 || load < 1024 || load > 6144 || float64(tokens) != float64(requests)*128 {
		note += " (outside calibration track)"
	}
	return fixed, note
}

// Qwen2's BF16 loader shards fused projections and the padded vocabulary; its
// QKV bias and norms are not stated in older latency graphs. A tied LM head
// shares the embedding and does not allocate a second tensor.
func b60Qwen2WeightBytes(g *model.Graph, tp int64) int64 {
	h, vocab := int64(g.Global.HiddenSize), int64(g.Global.VocabSize)
	params := ((vocab+63)/64*64/tp)*h + h
	if !g.Global.TieWordEmbeddings {
		params += ((vocab + 63) / 64 * 64 / tp) * h
	}
	perLayer := make(map[string]int64, len(g.LayerKinds))
	for _, layer := range g.LayerKinds {
		n := 2 * h
		for _, op := range layer.Nodes {
			switch op.Op {
			case model.OpGEMM:
				n += int64(op.N) * int64(op.K) / tp
			case model.OpAttention:
				q, kv, d := int64(op.NumQHeads), int64(op.NumKVHeads), int64(op.HeadDim)
				// The GEMM charge already includes sharded KV weights. Correct for
				// replicated heads and add the actual per-rank fused QKV bias.
				n += 2 * d * (max(kv/tp, 1)*h - kv*h/tp)
				n += d * (q/tp + 2*max(kv/tp, 1))
			}
		}
		perLayer[layer.ID] = n
	}
	for _, id := range g.Stack.Expand() {
		params += perLayer[id]
	}
	return 2 * params
}
