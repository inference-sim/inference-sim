package latencykernel

import (
	"math"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	"github.com/inference-sim/inference-sim/substrate/kernel/internal/price"
)

// The per-layer and head terms the step composes that are more than a line each.

// decodeReadBytes is what one layer's primary attention reads for these decode requests.
//
// A layer that states its caches reads their records (statedReadBytes). Any other reads
// its inferred cache, at its own per-token width, over the tokens its bound and the
// decode-context shard leave it (dcpDecodeTokens).
//
// A SPARSE layer's read is per query row, not per request. Its kernel takes an explicit set
// of positions for every query -- the window and the selected top-k -- and vLLM
// gathers that set for each query token of a request separately: "We treat queries in the
// same seq as different queries" (vllm/models/deepseek_v41/nvidia/flashmla.py:233-236@3b3ffc97). A
// speculative verify of 1 + K tokens therefore reads 1 + K sets, where dense attention
// over a shared prefix reads it once. The registry's sparse rate was fitted on single-token
// decode rows, where the two agree.
func (k *Kernel) decodeReadBytes(l *price.PlannedLayer, kv []layerKV, i int,
	s *stepShape) float64 {
	contexts := s.decodeContexts
	perQuery := l.AttnKind == model.AttentionSparseMLA
	rows := func(r int) float64 {
		if perQuery {
			return float64(max(s.decodeRows[r], 1))
		}
		return 1
	}
	if kv[i].stated {
		var read float64
		for r, ctx := range contexts {
			if ctx > 0 {
				read += rows(r) * k.statedReadBytes(l.AttnCaches, l.AttnIndexTopK,
					l.AttnWindow, ctx)
			}
		}
		return read
	}
	if perQuery {
		var read float64
		for r, ctx := range contexts {
			if t := k.dcpDecodeTokens(l, l.AttnKind, contexts[r:r+1]); t >= 0 {
				read += rows(r) * t
			} else if ctx > 0 {
				read += rows(r) * float64(ctx)
			}
		}
		return read * kv[i].perToken
	}
	var tokens float64
	if bounded := k.dcpDecodeTokens(l, l.AttnKind, contexts); bounded >= 0 {
		tokens = bounded
	} else {
		for _, ctx := range contexts {
			if ctx > 0 {
				tokens += float64(ctx)
			}
		}
	}
	return tokens * kv[i].perToken
}

// prefillAttention prices one attention kernel's prefill work, given in the units
// causalFLOPs carries times its per-rank heads and head width: the measured floor and the
// work on the ramp at the measured scale, charged to SM. A part with no measured prefill
// form returns the work as FLOPs instead, for the layer's unmodified ramp, which the sweeps
// say understates by over ten times.
func (k *Kernel) prefillAttention(work float64, s *stepShape, kind model.AttentionKind) (smSeconds, flops float64) {
	pair := k.prefillFor(kind)
	if pair.scale <= 0 {
		return 0, work
	}
	// The kernel's efficiency is a function of the query tokens IT runs, the prefill chunks',
	// not of the step's whole token count: a decode row adds no work to this kernel, so it must
	// not make it faster (adding a one-token request to a nine-token prefill chunk lowered the
	// step from 13256 to 13255 us on llama-3.1-70b/H200 under the step's count).
	eps := k.epsMax
	if k.chip.EffectivePlatform() == "xpu" {
		eps = 1
	}
	scale := price.Efficiency(float64(s.prefillTokens), eps, k.mHalf) * pair.scale
	return pair.floor.Seconds() +
		work/(k.computeFLOPsPerSecond*scale)*s.smDerate, 0
}

// attentionHeads is the query heads one rank's attention kernel runs over: its share of
// the heads under tensor parallelism, or all of them for a kernel every rank runs whole.
//
// DeepSeek-V4-family FlashMLA pads them, on SM90 and SM100 alike. Its FP8 kernels take only 64 or 128 query
// heads, so each rank pads its local heads up -- "return 64 if num_heads <= 64 else 128"
// (vllm/models/deepseek_v41/nvidia/flashmla.py:92-100@3b3ffc97) -- and computes the
// padded ones. That happens only where tensor parallelism splits the heads
// (n_local_heads = n_heads // tp_size, vllm/models/deepseek_v41/attention.py:395-404@3b3ffc97): at TP8 a 64-head V4.1 rank
// holds 8 heads and computes 64, and a 128-head V4-Pro rank holds 16 and computes 64. Under
// attention data parallelism a rank keeps every head and pads nothing.
func (k *Kernel) attentionHeads(q int, replicated bool, kind model.AttentionKind) float64 {
	h := float64(q)
	if replicated {
		return h
	}
	h /= k.tp
	if k.dsaPad != nil && kind == model.AttentionSparseMLA && k.tp > 1 {
		return k.dsaPad(h)
	}
	if k.padFlashMLA && kind == model.AttentionSparseMLA && k.tp > 1 {
		if h <= 64 {
			return 64
		}
		return 128
	}
	return h
}

// sinkRowFLOPs is the work a learned attention sink adds to one query row of one head: the online
// softmax folds the sink logit in as one more score with no value row, a max, a subtraction and
// exponential, and an add to the denominator.
const sinkRowFLOPs = 3

// sinkBytes is what one rank reads of a layer's learned sink logits in a step: its heads' share of
// them (attentionHeads), zero for a layer without sinks.
func (k *Kernel) sinkBytes(l *price.PlannedLayer) float64 {
	if l.AttnSinkBytes <= 0 || l.AttnQHeads <= 0 {
		return 0
	}
	return l.AttnSinkBytes / float64(l.AttnQHeads) * k.attentionHeads(l.AttnQHeads, l.AttnReplicated, l.AttnKind)
}

// sinkPrefillFLOPs is the prefill work a layer's learned sinks add, over the heads one rank runs:
// sinkRowFLOPs for every prefill query row of every head. Zero for a layer without sinks.
func (k *Kernel) sinkPrefillFLOPs(l *price.PlannedLayer, s *stepShape, heads float64) float64 {
	if l.AttnSinkBytes <= 0 {
		return 0
	}
	return float64(s.prefillTokens) * heads * sinkRowFLOPs
}

// contextBytes is one layer's context-proportional Elementwise traffic this step (blis-
// schemas model.ContextWork): work that scales with the attended context rather than with
// the scheduled tokens, such as DeepSeek-V4.1's prefill dequantize of a request's whole
// compressed stream into a BF16 workspace (vllm/models/deepseek_v41/nvidia/flashmla.py:
// 338-346@3b3ffc97) and its indexer's logits and candidate masks, which run one row per
// query token over the whole logits width.
func (k *Kernel) contextBytes(l *price.PlannedLayer, s *stepShape) float64 {
	var total float64
	for _, c := range l.Context {
		tpe := float64(c.TokensPerEntry)
		var entries float64
		switch c.Per {
		case model.PerQueryToken:
			// A prefill query covers its own prefix: the chunk's causal pair count.
			for _, ch := range s.prefillChunks {
				sched := float64(ch.sched)
				entries += (sched*float64(ch.prefix) + sched*sched*0.5) / tpe
			}
			if !c.PrefillOnly {
				if c.MaxModelLenExtent && k.maxModelLen > 0 {
					// The decode kernel runs over a buffer padded to max_model_len.
					entries += float64(s.decodeTokens) * float64(k.maxModelLen) / tpe
				} else {
					entries += s.decodeQueryCtx / tpe
				}
			}
		case model.PerRequest:
			for _, p := range s.prefills {
				entries += float64(p.computed+p.scheduled) / tpe
			}
			if !c.PrefillOnly {
				entries += s.decodeKVTokens / tpe
			}
		}
		b := entries * c.BytesPerEntry
		if !c.Replicated {
			b /= k.tp
		}
		total += b
	}
	return total
}

// gatherTraffic is one layer's table lookups this step: the device bytes they move, and
// the seconds a host-resident table's rows take to cross the host link.
//
// A rank reads the rows it holds: under a row split each token's row lives on one rank,
// so a rank reads 1/tp of them; under a head split each rank reads one row from each of
// its own ceil(rows_per_token / shards) heads (common/engram.py part_n_hash_cols); a
// replicated table is read whole. Each rank writes the gathered output.
func (k *Kernel) gatherTraffic(l *price.PlannedLayer, s *stepShape) (bytes, hostSeconds float64) {
	for _, g := range l.Gathers {
		rows := s.tokensF
		if g.TokenSharded && k.layout.ModelSequenceParallel {
			rows = s.spRows
		}
		perToken := float64(g.RowsPerToken)
		switch g.Shard {
		case model.ShardRows:
			perToken /= k.tp
		case model.ShardHeads:
			perToken = math.Ceil(perToken / float64(k.gatherShards(g)))
		}
		read := rows * perToken * float64(g.RowBytes)
		bytes += rows * float64(g.OutBytesPerToken)
		if k.gatherOnHost(g) && k.hostGatherBytesPerSecond > 0 {
			hostSeconds += read / k.hostGatherBytesPerSecond
			continue
		}
		bytes += read
	}
	return bytes, hostSeconds
}

// gatherOnHost reports whether a table resolves to host memory: its stated residency,
// unless the engine setting it names moves it.
func (k *Kernel) gatherOnHost(g price.PlannedGather) bool {
	if g.Control == model.ResidencyEngramCPUOffload {
		return k.engramOnHost
	}
	return g.Residency == model.ResidencyHost
}

// gatherShards is how many ways a head-split table divides.
func (k *Kernel) gatherShards(g price.PlannedGather) int {
	if g.Control == model.ResidencyEngramCPUOffload && k.engramShards > 0 {
		return k.engramShards
	}
	return max(k.layout.TP, 1)
}

// recurrentHeadShare is the share of a recurrent layer's heads one rank runs: 1/tp, or one head's
// share where tp exceeds the head count. A layer that states no head count is run whole.
func (k *Kernel) recurrentHeadShare(l *price.PlannedLayer) float64 {
	h := float64(l.RecurrentHeads)
	if h <= 0 {
		return 1
	}
	return math.Max(h/k.tp, 1) / h
}

// recurrentSeconds is one recurrent layer's mixer time this step, decode rows and prefill
// tokens each at their own phase's form.
//
// Decode rows take the measured decode pair. Prefill tokens take the measured prefill pair
// where the registry carries one; where it does not, they are priced as the chunked scan
// the engine runs, from its FLOPs on the BF16 ramp, and the kernel records that it did
// (liftStepTerms). A chunked delta-rule scan over chunks of C tokens does, per token and
// head of key width dk and value width dv, its intra-chunk products against the chunk
// (2C(dk + dv) multiply-adds with the key-key term of the WY transform) and three state
// products of dk x dv (the output read, the update and the WY correction): 2(2C(dk + dv))
// + 6 dk dv FLOPs, at C = 64, the chunk size of vLLM's chunked KDA and GDN kernels. A
// step's heads are its rank's tp-th share.
func (k *Kernel) recurrentSeconds(l *price.PlannedLayer, s *stepShape) float64 {
	var t float64
	if s.decodeTokens > 0 {
		if fr, ok := k.recurrent[l.RecurrentKind]; ok {
			// The decode pair is fitted at the model's own head count, and the scan's time past its
			// floor is proportional to the heads it runs; a rank runs its tp-th share of them (a head
			// is never split), as recurrentRankBytes holds its share of the state.
			t += fr.floor.Seconds() + float64(s.decodeTokens)/fr.rate*k.recurrentHeadShare(l)
		}
	}
	if s.prefillTokens <= 0 {
		return t
	}
	if fr, ok := k.recurrentPrefill[l.RecurrentKind]; ok {
		return t + fr.floor.Seconds() + float64(s.prefillTokens)/fr.rate
	}
	const chunk = 64
	dk := float64(l.RecurrentStateSize)
	dv := float64(l.RecurrentHeadDim)
	if dv <= 0 {
		dv = dk
	}
	heads := math.Max(float64(l.RecurrentHeads)/k.tp, 1)
	perToken := heads * (4*chunk*(dk+dv) + 6*dk*dv)
	tokens := float64(s.prefillTokens)
	fit := k.prefillFit
	if eff := price.Efficiency(tokens, fit.epsMax, fit.mHalf); eff > 0 && fit.peak > 0 {
		t += tokens * perToken / (fit.peak * eff) * s.smDerate
	}
	return t
}

// expertPadding is how much a rank's slice of the routed experts grows when the engine
// allocates it at padded shapes, as weight and as work.
//
// MXFP4, on every part: vLLM rounds the layer's hidden size up to a multiple of 256
// and each rank's intermediate size up to a multiple of 128 before it creates the weights,
// for the Marlin and TRTLLM backends that serve MXFP4 experts on Hopper and Blackwell
// (mxfp4_round_up_hidden_size_and_intermediate_size, vllm/model_executor/layers/fused_moe/
// oracle/mxfp4.py:974-1016@3b3ffc97, called from Mxfp4MoEMethod.maybe_roundup_sizes,
// quantization/mxfp4.py:198-211@3b3ffc97). The per-rank intermediate is the expert's width over the
// ranks that split it, the whole width under expert parallelism. gpt-oss-120b's 2,880 hidden
// pads to 3,072 and its 1,440 at TP2 to 1,536: 13.8% more expert weight and work a rank holds.
// COVERAGE LIMIT: the CUTLASS and DeepGEMM MXFP4 backends round the hidden size to 128 rather
// than 256, and the FlashInfer EP megakernel and b12x do not pad; this kernel does not know
// which backend the engine picked, and prices the Marlin and TRTLLM rule.
//
// NVFP4, on a part without a four-bit peak: Marlin W4A16 pads each tensor-parallel slice's
// intermediate width up to a multiple of 128 (oracle/mxfp4.py:1002-1007@3b3ffc97): at TP8,
// DeepSeek-V4.1's 2,304 / 8 = 288 pads to 384.
func (k *Kernel) expertPadding(l *price.PlannedLayer) float64 {
	if l.ExpertInner <= 0 {
		return 1
	}
	up := func(x, m float64) float64 { return math.Ceil(x/m) * m }
	slice := float64(l.ExpertInner) / math.Max(k.expertTensorShards, 1)
	switch l.RoutedFormat.DType {
	case model.DTypeMXFP4:
		// The experts' reduction width, the hidden size or a latent one, from the work the plan
		// states for one expert: 2 FLOPs x its matrices (3 gated, 2 ungated) x inner x hidden.
		hidden := l.ExpertFLOPsPerTokenPerExpert / (2 * float64(max(l.ExpertMatrices, 1)) * float64(l.ExpertInner))
		if hidden <= 0 {
			return 1
		}
		return up(slice, 128) * up(hidden, 256) / (slice * hidden)
	case model.DTypeNVFP4:
		if k.expertTensorShards <= 1 || k.chip.NVFP4Peak > 0 {
			return 1
		}
		return up(slice, 128) / slice
	}
	return 1
}

// sparseCausalFLOPs is the prefill attention work of a layer whose query reads a bounded
// set of keys, in causalFLOPs' units: for a query at position p,
//
//	min(p + 1, window) + min((p + 1) / ratio, topk)
//
// keys, the window term absent where the layer states no window and the top-k cap absent
// where it selects nothing. A layer that selects a top-k reads it flat in context; one that
// compresses and selects nothing reads the whole compressed stream.
func sparseCausalFLOPs(chunks []chunk, window, topk, ratio int) float64 {
	pairs := 0.0
	if window > 0 {
		pairs = windowedCausalFLOPs(chunks, window) / 4
	}
	r := float64(max(ratio, 1))
	cap := math.Inf(1)
	if topk > 0 {
		cap = float64(topk)
	}
	for _, c := range chunks {
		// Positions p+1 in [lo, hi]: the queries read min(x / r, cap) keys each.
		lo, hi := float64(c.prefix+1), float64(c.prefix+c.sched)
		if hi < lo {
			continue
		}
		cross := math.Min(hi, cap*r) // last position still below the cap
		if cross >= lo {
			// Summed over the positions, less the half-token the continuum convention of
			// the unbounded term (s*c + s^2/2) does not count, so a cap that never binds
			// reproduces it.
			n := cross - lo + 1
			pairs += ((lo+cross)/2 - 0.5) * n / r
			lo = cross + 1
		}
		if hi >= lo && !math.IsInf(cap, 1) {
			pairs += (hi - lo + 1) * cap
		}
	}
	return 4 * pairs
}

// priceHead prices the head once per step, sharded over the vocabulary: its GEMMs on their
// formats' token ramps and their weight reads, the traffic of the elementwise nodes the
// graph states a width for, and its collectives. It returns the stage time.
//
// The LM head runs over the logits rows, not every scheduled token: vLLM computes logits on
// hidden_states[logits_indices] (vllm/v1/worker/gpu/model_runner.py:1767-1768@3b3ffc97),
// one row per decode token and one per prefill request. An 8,192-token prefill chunk runs
// the head over one row. The norms and collectives before it still see every token. The
// vocabulary-parallel logits are then gathered (logitsGather).
//
// A head norm the graph states no width for is not charged, as it never was: it is one
// hidden-width read and write a step, small beside the LM head. A node that states one --
// DeepSeek-V4.1's mHC collapse, tens of kilobytes a token -- is.
func (k *Kernel) priceHead(head price.PlannedLayer, s *stepShape,
	perResource *acct) float64 {
	var headSM, weightBytes float64
	elementwise := s.tokensF * head.ElementwiseReplicatedBytesPerToken
	if k.layout.ModelSequenceParallel {
		elementwise += s.spRows * head.ElementwiseTokenShardedBytesPerToken
	} else {
		elementwise += s.tokensF * head.ElementwiseTokenShardedBytesPerToken
	}
	if k.chip.EffectivePlatform() == "xpu" {
		for _, node := range k.graph.Head {
			if node.Role == "hidden_row_select" {
				elementwise += (s.logitsRows - s.tokensF) * float64(node.BytesPerToken)
			}
		}
	}
	// The final mHC post, where the measured form covers it.
	mhcSM, mhcBytes := k.mhcSeconds(&head, s, k.layout.ModelSequenceParallel)
	elementwise = math.Max(elementwise-mhcBytes, 0)
	headSM += mhcSM
	for _, g := range head.DenseGEMMs {
		div := k.tp
		rows := s.logitsRows
		switch {
		case g.Replicated:
			div = 1
		case g.WorldSharded:
			// The head's columns split over every rank of the pool and each rank computes them for the
			// tokens of all the data-parallel groups, gathered to it.
			div, rows = k.worldTP(), rows*k.dpGroups()
		}
		weightBytes += g.WeightReadBytes / div
		fit := k.fit(g.Format, false)
		if eff := price.Efficiency(rows, fit.epsMax, fit.mHalf); eff > 0 {
			headSM += rows * g.FLOPsPerToken / div / (fit.peak * eff) * s.smDerate
		}
	}
	// The engine's logits processors' passes over the rows this rank samples (processorBytes).
	elementwise += k.processorBytes(s.logitsRows)
	headHBM := (weightBytes + elementwise) / k.hbmBytesPerSecond
	var onNode, crossNode float64
	for _, c := range head.Collectives {
		key := collKey{Op: c.Op, Group: c.Group}
		if k.crossesNodes(key) {
			crossNode += k.collectiveSeconds(key, s.tokensF*c.BytesPerToken*k.spanFor(key))
		} else {
			onNode += k.collectiveSeconds(key, s.tokensF*c.BytesPerToken)
		}
	}
	gOn, gCross := k.logitsGather(head, k.exchangedLogitsRows(s.logitsRows), k.logitsElementBytes())
	onNode += gOn
	crossNode += gCross
	perResource[idxSM] += headSM
	perResource[idxHBM] += headHBM
	perResource[idxNVLink] += onNode
	perResource[idxNIC] += crossNode
	perResource[clsDense] += headSM - mhcSM + weightBytes/k.hbmBytesPerSecond
	perResource[clsElementwise] += elementwise/k.hbmBytesPerSecond + mhcSM
	perResource[clsCollectives] += onNode + crossNode
	return math.Max(math.Max(headSM, headHBM), math.Max(onNode, crossNode))
}

// logitsGather prices the all-gather that completes a vocabulary-parallel LM head: under
// tensor parallelism each rank holds a vocabulary shard of every logits row, and
// LogitsProcessor gathers them (vllm/model_executor/layers/logits_processor.py:124-134,
// 190-198@3b3ffc97; an all-gather on CUDA, vllm/platforms/interface.py:1456-1458@3b3ffc97). The
// payload is the gathered logits, rows x vocabulary x elem bytes an element: the target's at the
// width the plan states (logitsElementBytes), a drafter's at the activation width. A replicated
// head gathers nothing.
func (k *Kernel) logitsGather(head price.PlannedLayer, rows, elem float64) (onNode, crossNode float64) {
	if k.layout.TP <= 1 || rows <= 0 {
		return 0, 0
	}
	key := collKey{Op: model.OpAllGather, Group: price.GroupTP}
	for _, g := range head.DenseGEMMs {
		if g.Replicated {
			continue
		}
		bytes := rows * float64(g.N) * elem
		if k.crossesNodes(key) {
			crossNode += k.collectiveSeconds(key, bytes*k.spanFor(key))
		} else {
			onNode += k.collectiveSeconds(key, bytes)
		}
	}
	return onNode, crossNode
}

// exchangedLogitsRows is the rows whose whole vocabulary the logits exchange delivers to one rank.
// Gathered, that is every logits row. Row-sharded (plan.SamplingPlan.RowSharded), the ranks
// exchange their vocabulary shards so each receives its own requests' rows, rows / tp of them:
// the all-to-all moves into each rank (tp - 1) / tp of rows / tp x vocabulary, which is what the
// all-gather of that 1/tp payload moves, so it is priced at the registry's all-gather over TP on
// it (noteRowShardedSampling).
func (k *Kernel) exchangedLogitsRows(rows float64) float64 {
	if k.low.Sampling.RowSharded && k.tp > 1 {
		return rows / k.tp
	}
	return rows
}

// sampledRows is the logits rows one rank samples: every row, or its own requests' rows under
// row-sharded sampling (exchangedLogitsRows).
func (k *Kernel) sampledRows(rows float64) float64 { return k.exchangedLogitsRows(rows) }

// processorBytes is the HBM traffic of the engine's logits processors in a step of rows logits rows
// (plan.SamplingPlan.ProcessorBytesPerElement): that many bytes for each element of the whole
// vocabulary of each row the rank samples. Priced with the head's elementwise traffic, at the HBM
// rate.
func (k *Kernel) processorBytes(rows float64) float64 {
	if rows <= 0 {
		return 0
	}
	return k.sampledRows(rows) * float64(k.graph.Global.VocabSize) * k.low.Sampling.ProcessorBytesPerElement
}

// processorHost is the host cost of the engine's logits processors' launches in a step that
// samples (plan.SamplingPlan.ProcessorLaunches): each is launched eagerly, outside the captured
// graph, so each pays the eager launch and the per-kernel dispatch, as an eager drafter launch does.
func (k *Kernel) processorHost(rows float64) time.Duration {
	n := k.low.Sampling.ProcessorLaunches
	if n <= 0 || rows <= 0 {
		return 0
	}
	return time.Duration(float64(k.launchEager+k.launchPerKernel) * float64(n))
}

// noteRowShardedSampling records that the row-sharded logits exchange, an all-to-all over TP, is
// priced at the registry's all-gather over TP on the 1/tp of the gather's payload each rank
// receives, as no registry entry measures an all-to-all over the tensor-parallel group.
func (k *Kernel) noteRowShardedSampling() {
	if k.low.Sampling.RowSharded && k.tp > 1 {
		k.assume("row_sharded_logits_exchange", "all_gather over tp at 1/tp of the payload",
			"each rank receives its own requests' rows of the whole vocabulary from the all-to-all of "+
				"vocabulary shards; that is priced at the registry's all-gather over the tensor-parallel group on "+
				"rows/tp x vocabulary, the bytes the exchange moves, since no entry measures an all-to-all over TP")
	}
}

// logitsElementBytes is the bytes of one of the target's logits elements as the engine's head
// writes them (plan.SamplingPlan.LogitsElementBytes), the activation width where it states none.
func (k *Kernel) logitsElementBytes() float64 {
	if b := k.low.Sampling.LogitsElementBytes; b > 0 {
		return b
	}
	return price.ActivationBytes
}

// shardsAtDecode reports whether the engine splits a replicated GEMM's output columns over the
// tensor-parallel ranks for a step of tokens: the plan names the GEMM and the step is in its
// range (plan.PoolPlan.DecodeShards). When, and for which layouts, the engine splits is its own
// lowering of the model and is decided before the plan is handed over.
func (k *Kernel) shardsAtDecode(g *price.PlannedGEMM, tokens int) bool {
	d := g.ShardedAtDecode
	return d != nil && tokens >= d.From && tokens <= d.To
}

// columnGatherSeconds prices an all-gather over the TP group of a tensor whose whole is bytes,
// returning its on-node and cross-node seconds as a TP collective is booked.
func (k *Kernel) columnGatherSeconds(bytes float64) (onNode, crossNode float64) {
	key := collKey{Op: model.OpAllGather, Group: price.GroupTP}
	if k.crossesNodes(key) {
		return 0, k.collectiveSeconds(key, bytes*k.spanFor(key))
	}
	return k.collectiveSeconds(key, bytes), 0
}

// noteWorldSharded records that a world-sharded GEMM (plan.TPColumnWorld) is priced with its
// columns and tokens as the engine runs them, without the collectives that gather the groups'
// hidden states to it and its logits back, which no registry entry measures for a group of one.
func (k *Kernel) noteWorldSharded() {
	for _, l := range append(append([]price.PlannedLayer{}, k.plan.Layers...), k.plan.Head) {
		for i := range l.DenseGEMMs {
			if l.DenseGEMMs[i].WorldSharded {
				k.assume("world_sharded_head_gather", "not priced",
					"a head whose columns split over every rank of the pool computes them for the tokens of all "+
						"attention groups; the all-gather of those tokens and of the logits is not priced")
				return
			}
		}
	}
}

// noteShardedProjections records that a graph's decode-sharded projections are reassembled by
// an all-gather priced at the registry's NCCL all-gather over TP, where the deployment shards
// them at all. The engine fuses those gathers into the next norm (and, for the pooler, its
// NVFP4 quantize) with its own multi-node NVLink kernels where it can
// (_configure_column_gather and _configure_pooler_gather, maybe_create_all_gather_dual_norm and
// maybe_create_all_gather_norm_quant, vllm/models/muse_spark/nvidia/model.py:1791-1874@3b3ffc97),
// which no registry entry measures.
func (k *Kernel) noteShardedProjections() {
	for _, l := range k.plan.Layers {
		for i := range l.DenseGEMMs {
			if g := &l.DenseGEMMs[i]; g.Replicated && k.shardsAtDecode(g, 1) {
				k.assume("sharded_projection_gather", "nccl all_gather",
					"a replicated projection the engine splits over TP at decode (sharded_at_decode) "+
						"is reassembled by an all-gather priced at the registry's NCCL all_gather over "+
						"TP; the engine fuses it into the next norm with its own NVLink kernels "+
						"(vllm/models/muse_spark/nvidia/model.py:1791-1874@3b3ffc97), which no "+
						"registry entry measures")
				return
			}
		}
	}
}

// prefillHeadWidth is the head width a layer's prefill attention work is charged at. An mla layer that
// states the widths of its multi-head prefill form is charged at their mean, (qk + v) / 2: the work of
// a causal pair is 2 x qk (scores) plus 2 x v (the weighted sum), which is 4 x that mean, the work the
// part-wide prefill pair was fitted on for a layer of equal q, k and v widths. Every other layer, and
// an mla layer that states none, is charged at AttnHeadDim, as before. For a latent layer that is the
// cache width (kv_lora_rank + rope, 576 for DeepSeek-V3 and Kimi-K2.5), the width of the absorbed form
// decode runs in; vLLM prefills a dense latent layer in the multi-head form (MLACommonImpl.forward_mha,
// vllm/model_executor/layers/attention/mla_attention.py at 3b3ffc97), q and k 192 wide, v 128, a mean
// of 160. Sparse MLA keeps the cache width: it runs another kernel and has its own measured forms, and so
// does a plan whose engine prefills in the absorbed form (plan.MLAPrefillAbsorbed).
func (k *Kernel) prefillHeadWidth(l *price.PlannedLayer) float64 {
	if k.multiHeadMLAPrefill && l.AttnKind == model.AttentionMLA && l.AttnPrefillQKDim > 0 && l.AttnPrefillVDim > 0 {
		return float64(l.AttnPrefillQKDim+l.AttnPrefillVDim) / 2
	}
	return float64(l.AttnHeadDim)
}

// mlaContextTokens is the cached tokens a dense latent layer re-expands this step. In the multi-head
// prefill form, a request resuming on a cached prefix (prefix caching, or a long prompt in chunks) does
// not attend over the cached latents directly: _compute_prefill_context gathers them from the cache in
// chunks and runs kv_b_proj over them into per-head keys and values, every step, for every cached token
// (vllm/model_executor/layers/attention/mla_attention.py:_compute_prefill_context at 3b3ffc97). The new
// tokens' own kv_b_proj is the graph's node and is priced with the layer's other GEMMs; this is the
// cached tokens', which the absorbed form avoids. Zero for any layer that does not state prefill
// widths, and under context parallelism, whose gather path (_context_parallel_compute_prefill_context)
// is not priced.
func (k *Kernel) mlaContextTokens(l *price.PlannedLayer, s *stepShape) float64 {
	if !k.multiHeadMLAPrefill || l.AttnKind != model.AttentionMLA || l.AttnPrefillQKDim <= 0 || l.AttnPrefillVDim <= 0 ||
		l.AttnKVLoRARank <= 0 || k.layout.DCP > 1 || k.layout.PCP > 1 {
		return 0
	}
	var tokens float64
	for _, c := range s.prefillChunks {
		tokens += float64(c.prefix)
	}
	return tokens
}

// mlaKVBProj is the index of the layer's kv_b_proj among its dense GEMMs: the projection from the
// latent rank to every head's non-rope key and value, found by its shape (SUB-20), or -1.
func mlaKVBProj(l *price.PlannedLayer) int {
	n := l.AttnQHeads * (l.AttnPrefillQKDim - l.AttnQKRope + l.AttnPrefillVDim)
	for gi := range l.DenseGEMMs {
		if g := &l.DenseGEMMs[gi]; g.K == l.AttnKVLoRARank && g.N == n {
			return gi
		}
	}
	return -1
}

// mlaContextExpandSeconds is the time of kv_b_proj over the cached tokens, at that GEMM's own shape
// and efficiency (the rows are the cached tokens, not the step's), divided over tensor parallelism as
// the GEMM is.
func (k *Kernel) mlaContextExpandSeconds(l *price.PlannedLayer, fits []gemmFit, rows float64) float64 {
	gi := mlaKVBProj(l)
	if gi < 0 {
		return 0
	}
	g := &l.DenseGEMMs[gi]
	var fit gemmFit
	if fits != nil {
		fit = fits[gi]
	} else {
		fit = k.fit(g.Format, false)
	}
	n, kk, div := float64(g.N), float64(g.K), k.tp
	switch {
	case g.Replicated:
		div = 1
	case g.WorldSharded:
		rows, n, div = rows*k.dpGroups(), n/k.worldTP(), k.worldTP()
	case g.ShardN:
		n /= k.tp
	default:
		kk /= k.tp
	}
	eff := price.Efficiency(rows, fit.epsMax, fit.mHalf)
	if fit.shapeAware {
		eff = price.ShapeEfficiency(rows, n, kk, fit.epsMax, fit.mHalf, fit.nHalf, fit.kHalf)
	}
	if eff <= 0 {
		return 0
	}
	peak := fit.peak
	if fit.smallPeak > 0 && rows <= fit.smallRows {
		peak = fit.smallPeak
	}
	return rows * g.FLOPsPerToken / div / (peak * eff)
}

// mlaContextBytes is the HBM traffic of expanding the cached tokens, per layer: the gather reads each
// cached token's latent entry and writes it to the workspace (bf16), kv_b_proj's output (the non-rope
// keys and the values of every local head) is written, and the key is rebuilt by concatenating the
// rope part (the non-rope keys read, the full key written). Bytes at 2 per element, as the
// workspace and the expansion are bf16.
func (k *Kernel) mlaContextBytes(l *price.PlannedLayer, entryBytes float64, s *stepShape) float64 {
	ctx := k.mlaContextTokens(l, s)
	if ctx <= 0 {
		return 0
	}
	heads := k.attentionHeads(l.AttnQHeads, l.AttnReplicated, l.AttnKind)
	nope := float64(l.AttnPrefillQKDim - l.AttnQKRope)
	v := float64(l.AttnPrefillVDim)
	entry := float64(l.AttnKVLoRARank + l.AttnQKRope)
	perToken := entryBytes + entry*2 + heads*(nope+v)*2 + heads*nope*2 + heads*float64(l.AttnPrefillQKDim)*2
	return ctx * perToken
}
