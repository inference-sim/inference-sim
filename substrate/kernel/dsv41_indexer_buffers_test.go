package latencykernel

import (
	"math"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/kernel/internal/price"
)

// vllmIndexerProfileBytes is what DeepSeek-V4.1's sparse indexer reserves in vLLM's profile run,
// written out from the engine at 3b3ffc97 at its defaults (topk backend "auto", logits dtype
// "auto", DCP and PCP 1): the K-gather workspace of get_max_prefill_buffer_size entries
// (vllm/v1/attention/backends/mla/indexer.py:907-918; the factor from vllm/config/vllm.py:2061-2069)
// over the compress ratio, FP8 values and 4 scale bytes each, the radix top-k workspace, and the
// dummy logits tensor (vllm/model_executor/layers/sparse_attn_indexer.py:668-753).
func vllmIndexerProfileBytes(maxModelLen, ratio, headDim, maxNumSeqs, batched, k, topk int, sm100 bool) (gather, logits float64) {
	factor := 2
	if maxModelLen <= 256*1024 {
		factor = 5
	}
	totalSeqLens := maxModelLen * (576 * 2 / 132) * factor / ratio
	up := func(b int) float64 { return float64((b + 255) / 256 * 256) }
	gather = up(totalSeqLens*headDim) + up(totalSeqLens*4) + 1<<20

	logitsItem, splitKV := 4, 256
	if sm100 {
		logitsItem, splitKV = 2, 384
	}
	chunk := sm100 && (topk == 512 || topk == 1024 || topk == 2048)
	maxDecode := min(maxNumSeqs, batched) * (1 + k)
	gcd := func(a, b int) int {
		for b != 0 {
			a, b = b, a%b
		}
		return a
	}
	rowAlign := splitKV / gcd(splitKV, 1024/logitsItem) * (1024 / logitsItem)
	copyBytes := 0
	if logitsItem != 4 {
		copyBytes = 4
	}
	decodeCopy := copyBytes // fp32_decode_logits: "auto" is not deep_select
	if chunk {
		maxDecode = min(maxDecode, (2048<<20)/(logitsItem*maxModelLen))
		decodeCopy = 0
	}
	prefill := (512 << 20) / 4 * (logitsItem + copyBytes)
	decode := maxDecode * ((maxModelLen + rowAlign - 1) / rowAlign * rowAlign) * (logitsItem + decodeCopy)
	return gather, float64(max(prefill, decode))
}

// A DeepSeek-V4.1 layer's indexer gather is what vLLM's profile run reserves: its factor drops
// from 40 to 16 entries a token above a 256K max_model_len. Before, it stayed 40.
func TestDeepseekV41IndexerReservesWhatTheProfileRunReserves(t *testing.T) {
	const ratio, headDim, topk, tokens, seqs = 4, 128, 512, 8192, 256
	g := &model.Graph{Global: model.GlobalShape{Architecture: enginefacts.ArchDeepseekV41}}
	layer := price.PlannedLayer{
		// An attention of no compressed context and a one-wide head: its own workspace
		// request is smaller than the indexer's at every case below.
		AttnQHeads: 1, AttnHeadDim: 1, AttnIndexTopK: topk,
		Attentions: []price.PlannedAttention{{HeadDim: headDim, CompressRatio: ratio}},
	}
	for _, c := range []struct {
		name   string
		mml    int
		family int
		k      int
	}{
		{"256K sm100", 256 * 1024, 10, 0},
		{"256K+1 sm100", 256*1024 + 1, 10, 0},
		{"1M sm100", 1 << 20, 10, 0},
		{"1M sm100 K3", 1 << 20, 10, 3},
		{"64K sm90", 64 * 1024, 9, 0},
		{"1M sm90 K1", 1 << 20, 9, 1},
		{"1M sm90", 1 << 20, 9, 0},
	} {
		t.Run(c.name, func(t *testing.T) {
			k := &Kernel{
				plan:          &price.Plan{Layers: []price.PlannedLayer{layer}},
				maxModelLen:   c.mml,
				batchedTokens: tokens,
				maxNumSeqs:    seqs,
				family:        c.family,
				low:           plan.PoolPlan{Drafts: plan.DraftPolicy{Chain: c.k}},
			}
			gather, _ := vllmIndexerProfileBytes(c.mml, ratio, headDim, seqs, tokens, c.k, topk, c.family == 10)
			// The logits stand-in is still the flat 512 MiB (COVERAGE LIMIT, engineBufferBytes).
			logits := float64(512 << 20)
			want := gather + logits + tokens*topk*4
			if got := k.engineBufferBytes(g); math.Abs(got-want) > 0.5 {
				t.Errorf("engine buffers %.0f B, want vLLM's %.0f (gather %.0f, logits %.0f)", got, want, gather, logits)
			}
		})
	}
}

// DeepSeek-V4.1 allocates the drafter's hidden-state buffer, max_num_batched_tokens x hc_mult x
// hidden_size in the model dtype, only for a drafter that reads the target's hidden states and
// not its aux hidden states (needs_mtp_hidden_buffer,
// vllm/models/deepseek_v4/common/spec_decode.py:17-25@3b3ffc97). DSpark, a parallel-block
// drafter, reads aux hidden states (dflash/config.py:68-70@3b3ffc97), so it gets none; an
// autoregressive drafter does. Before, every speculating deployment was charged it.
func TestOnlyADrafterOfTheTargetsHiddenStatesGetsTheHiddenBuffer(t *testing.T) {
	const tokens, hidden = 8192, 4096
	g := &model.Graph{Global: model.GlobalShape{Architecture: enginefacts.ArchDeepseekV41, HiddenSize: hidden}}
	held := func(drafting model.Drafting) float64 {
		k := &Kernel{
			plan:          &price.Plan{Draft: &price.DraftPlan{Drafting: drafting}},
			maxModelLen:   1 << 16,
			batchedTokens: tokens,
			maxNumSeqs:    256,
			family:        10,
			speculating:   true,
		}
		return k.engineBufferBytes(g)
	}
	block, chain := held(model.DraftingParallelBlock), held(model.DraftingAutoregressive)
	if want := float64(tokens * 4 * hidden * 2); chain-block != want {
		t.Errorf("an autoregressive drafter holds %.0f B more than DSpark's parallel block, want the %.0f B buffer", chain-block, want)
	}
}
