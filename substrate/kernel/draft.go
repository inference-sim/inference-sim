package latencykernel

import (
	"fmt"
	"math"
	"strconv"

	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	"github.com/inference-sim/inference-sim/substrate/kernel/internal/price"
	"github.com/inference-sim/inference-sim/substrate/kernel/internal/resolve"
)

// The speculator: its draft passes, priced per step, and its weights and caches, resident
// while the deployment speculates.
//
// An earlier form never read the graph's speculator. A deployment drafting tokens was
// priced at the target's verify width alone, so its draft passes were free and its draft
// weights were not resident: about 7.9 GB across the model for DeepSeek-V4.1-Flash's three
// DSpark layers and its context layer (1.5 GB a rank at TP8, its layers routing over
// their own 128 experts),
// and a whole decoder layer per MTP model. The drafting mode decides how the stack runs
// (blis-schemas model.Drafting):
//
//	autoregressive   num_spec_tokens passes of one position per request, each feeding
//	                 the next, as MTP and EAGLE drafters run
//	parallel_block   ONE pass of the engine's query rows per request (DraftPolicy.BlockQueries):
//	                 DSpark's "each request emits exactly N = num_speculative_tokens query
//	                 tokens" (vllm/v1/worker/gpu/spec_decode/dspark/speculator.py:10-11@3b3ffc97),
//	                 DFlash's fill-in block one bonus query more, its head over the N
//	                 sampled rows (dflash/speculator.py:93-96, 426-427@3b3ffc97)
//
// Around each pass run the draft's own embedding and head, over the same rows; a
// parallel-block drafter's sequential head runs once per draft position over one row per
// request; and its context stack runs once per step over every token the target
// schedules, prefill tokens included.

// liftDraft resolves the speculator against the deployment: whether it runs, and its
// layers' caches. inferred is the per-token width of a layer whose cache the graph leaves
// to inference.
func (k *Kernel) liftDraft(c *resolve.Coefficients, inferred func(price.PlannedLayer) float64) error {
	d := k.plan.Draft
	switch {
	case k.numSpecTokens() == 0:
		return nil
	case d == nil:
		k.assume("speculator", "not priced",
			"the deployment speculates and the model graph states no speculator, so its draft "+
				"passes cost nothing and its weights are not resident")
		return nil
	}
	if err := k.liftDraftPasses(d, k.drafterName); err != nil {
		return err
	}
	k.speculating = true
	for _, l := range k.plan.Layers {
		if l.AttnKind == model.AttentionSparseMLA && l.AttnQHeads > 0 {
			k.assume("sparse_read_per_query", "1 + num_spec_tokens",
				"a verify step's sparse attention is charged one window-and-top-k read per "+
					"query token, as vLLM gathers them (vllm/models/deepseek_v41/nvidia/"+
					"flashmla.py:220-236@3b3ffc97); the registry's sparse rate was fitted on single-token "+
					"decode, and how much of that read a request's tokens share in cache was "+
					"never measured")
			break
		}
	}
	if n := k.numSpecTokens(); d.NumSpec > 0 && n != d.NumSpec {
		// The graph sizes what depends on the draft length -- a parallel-block drafter's
		// block, a compressor ring's entries (blis-schemas model.Cache.Entries) -- at its
		// own num_spec_tokens.
		k.assume("num_spec_tokens", strconv.Itoa(n),
			"the deployment drafts "+strconv.Itoa(n)+" tokens a step and the graph's "+
				"speculator states "+strconv.Itoa(d.NumSpec)+"; the passes are priced at the "+
				"deployment's count, and what the graph sizes at its own count is taken as "+
				"stated")
	}
	for _, l := range d.Layers {
		if l.Experts > 0 && k.layout.ExpertWidth > 1 {
			if base, _, _, _ := price.ExpertsPerRank(l.Experts, k.layout.ExpertWidth); base == 0 {
				return fmt.Errorf("expert-parallel width %d exceeds the drafter's %d experts, "+
					"so some ranks would hold none", k.layout.ExpertWidth, l.Experts)
			}
		}
	}
	lift := func(layers []price.PlannedLayer) []layerKV {
		kv := make([]layerKV, len(layers))
		for i, l := range layers {
			if l.AttnQHeads <= 0 {
				continue
			}
			per := inferred(l)
			kv[i].inferred = per
			for _, t := range k.cacheTerms(layerCaches(l), l.Count, -1) {
				t.draft = true
				k.caches = append(k.caches, t)
			}
			if len(l.AttnCaches) > 0 {
				kv[i].stated = true
				continue
			}
			kv[i].perToken = per
			if ringed(l) {
				kv[i].window = l.AttnWindow
				continue
			}
			k.draftKVBytesPerToken += per * float64(l.Count)
		}
		return kv
	}
	k.draftLayerKV = lift(d.Layers)
	k.draftContextKV = lift(d.Context)
	return nil
}

// liftDraftPasses reads the engine's statement of how an autoregressive drafter's passes run
// (Inputs.DraftFirstPassRows and DraftPassRequests, plan.DraftPolicy's words) into what
// priceDraft charges, and refuses a deployment for which the engine states none or an unknown
// one. Both are the engine's execution decisions, not facts of the catalog graph: the same graph
// can be run with a first pass over one row per request or over every token the target
// scheduled, and the cost model prices what it is told and does not guess (SUB-6). It knows no
// engine and no method, and its reasons name neither. A parallel-block drafter states its
// target-wide work as its context stack and needs no FirstPassRows, but its query pass, with its
// sequential head, runs for the requests DraftPassRequests names, and the engine states which:
// vLLM's DFlash, and DSpark which subclasses it, run it for every request of the input batch
// (num_reqs * num_query_per_req tokens, vllm/v1/worker/gpu/spec_decode/dflash/speculator.py:
// 538-542@3b3ffc97), a request mid-prompt included.
//
// With FirstPassScheduled the first pass processes every token the target scheduled this step
// (vLLM's draft "prefill", _prefill, vllm/v1/worker/gpu/spec_decode/target_dependent_ar/
// speculator.py:339-389@3b3ffc97), and with PassRequestsAll the head and the later passes run for
// every request, one still in the middle of its prompt included (the same file, propose
// :103-271 and _decode :391-440).
func (k *Kernel) liftDraftPasses(d *price.DraftPlan, drafter string) error {
	if d.Drafting != model.DraftingAutoregressive && d.Drafting != model.DraftingParallelBlock {
		return nil
	}
	who := "the model graph's own speculator"
	if drafter != "" {
		who = "draft_model " + drafter
	}
	type stated struct {
		name, value string
		valid       bool
		words       string
	}
	need := []stated{{"DraftPassRequests", string(k.statedPassRequests), k.statedPassRequests.Valid(),
		string(plan.PassRequestsSampling) + " or " + string(plan.PassRequestsAll)}}
	// A parallel-block drafter's target-wide work is its context stack, so it has no first pass
	// over the scheduled tokens to state; for which requests its query pass runs it does.
	if d.Drafting == model.DraftingAutoregressive {
		need = append([]stated{{"DraftFirstPassRows", string(k.statedFirstPassRows), k.statedFirstPassRows.Valid(),
			string(plan.FirstPassPerRequest) + " or " + string(plan.FirstPassScheduled)}}, need...)
	}
	for _, f := range need {
		switch {
		case f.value == "":
			return fmt.Errorf("draft_passes_unstated: the engine states no %s for %s, so "+
				"the drafter's passes would be priced by guess; the pool's plan must state it (%s)",
				f.name, who, f.words)
		case !f.valid:
			return fmt.Errorf("draft_passes_unknown: %s is %q for %s; it is %s", f.name, f.value,
				who, f.words)
		}
	}
	k.draftFirstPass = d.Drafting == model.DraftingAutoregressive && k.statedFirstPassRows == plan.FirstPassScheduled
	k.draftAllRequests = k.statedPassRequests == plan.PassRequestsAll
	return nil
}

// priceDraft prices one step's draft work, adding each resource's time to per, and returns
// the stage time and the kernels it launches.
//
// The draft passes run at the requests' own draft rows plus the pad the engine states for the
// drafter (Batch.DraftPaddedTokens). vLLM's drafters coordinate their own padded count across the
// data-parallel group, apart from the target's: the drafter's batch is the group's largest request
// count times its query rows per request, uniform on every rank and never eager-by-sync
// (_build_uniform_batch_dp_sync, vllm/v1/worker/gpu/spec_decode/speculator.py:747-765@3b3ffc97).
// It depends on every rank's batch, so it is the engine's to state and not the target's pad
// (Batch.PadTokens). A caller that states none prices the draft at its own rows, as before.
func (k *Kernel) priceDraft(b kernel.Batch, s *stepShape,
	perResource *acct) (float64, int) {
	d := k.plan.Draft
	n := k.numSpecTokens()

	// The requests the head and the passes after the first run for. Where the engine says they
	// run for every request (PassRequests all, as vLLM's propose does), a request still in the
	// middle of its prompt is among them. Where it says only the sampling requests draft, a
	// chunk that leaves prompt to go samples nothing and is left out.
	var drafting []kernel.ReqShape
	for _, r := range b.Reqs {
		ctx := r.Computed + r.Scheduled
		if ctx <= 0 || (!k.draftAllRequests && r.PromptLen > 0 && ctx < r.PromptLen) {
			continue
		}
		drafting = append(drafting, kernel.ReqShape{Computed: ctx, PromptLen: ctx})
	}

	var overlap float64
	kernels := 0
	if len(d.Context) > 0 {
		overlap += k.priceLayers(d.Context, nil, k.draftContextKV, s, perResource)
		kernels += d.ContextKernels
	}
	// The first pass of a drafter the engine says processes every scheduled token: its layers
	// and token lookup over those rows (liftDraftPasses), on the step's own shape. It runs whether or not a request
	// drafts, since the draft KV of a prompt chunk is written all the same; the later passes
	// below are one row per request, and the first one's head is among them.
	if k.draftFirstPass {
		one := []layerKV{{}}
		var per acct
		t := k.priceLayers(d.Layers, nil, k.draftLayerKV, s, &per)
		if d.Embedding.Count > 0 {
			t += k.priceLayers([]price.PlannedLayer{d.Embedding}, nil, one, s, &per)
		}
		overlap += t
		for r := range per {
			perResource[r] += per[r]
		}
	}
	// A rank with no request to draft still launches the drafter when the group's agreed width
	// (Batch.DraftPaddedTokens) is stated: vLLM's idle rank runs the dummy propose so the
	// data-parallel group stays in step (vllm/v1/worker/gpu/model_runner.py:1013-1050@3b3ffc97), all of it pad.
	if len(drafting) == 0 && b.DraftPaddedTokens <= 0 {
		if k.draftFirstPass {
			// No pass is charged below, but the first one was launched: its layers and lookup,
			// not its head.
			kernels += d.Kernels - d.Head.Kernels
		}
		return overlap, kernels
	}

	// A parallel-block drafter's pass runs its query rows a request (blockQueries), and its head
	// the n of them that sample a draft token: a fill-in block's bonus query reaches the layers
	// and not the head.
	passes, positions, sampled := n, 1, 1
	if d.Drafting == model.DraftingParallelBlock {
		passes, positions, sampled = 1, k.blockQueries(), n
	}
	for i := range drafting {
		drafting[i].Scheduled = positions
	}
	pass := kernel.Batch{Reqs: drafting, DecodeThreshold: positions, SMBudget: b.SMBudget}
	// The rows the engine launched beyond the draft's own are the group's agreed padding
	// (Batch.DraftPaddedTokens): they run the GEMMs and the MoE paths, and no attention.
	pass.PadTokens = max(b.DraftPaddedTokens-len(drafting)*positions, 0)
	ps := k.shapeOf(pass)
	one := []layerKV{{}}
	var per acct
	t := k.priceLayers(d.Layers, nil, k.draftLayerKV, &ps, &per)
	if d.Embedding.Count > 0 {
		t += k.priceLayers([]price.PlannedLayer{d.Embedding}, nil, one, &ps, &per)
	}
	// What one pass costs before its head: the first pass of a drafter that runs one over the
	// scheduled tokens has been charged above for these, so one pass fewer is charged here.
	tBody, perBody := t, per
	// The head's rows: the pass's own, or, where the pass runs queries that sample nothing, only
	// the sampled ones, the group's agreed pad scaled to them.
	hs := &ps
	if sampled != positions {
		head := make([]kernel.ReqShape, len(drafting))
		for i := range drafting {
			head[i] = drafting[i]
			head[i].Scheduled = sampled
		}
		hb := kernel.Batch{Reqs: head, DecodeThreshold: sampled, SMBudget: b.SMBudget}
		hb.PadTokens = max(b.DraftPaddedTokens/positions*sampled-len(drafting)*sampled, 0)
		hshape := k.shapeOf(hb)
		hs = &hshape
	}
	if d.Head.Count > 0 {
		t += k.priceLayers([]price.PlannedLayer{d.Head}, nil, one, hs, &per)
	}
	// The draft's logits are gathered like the target's, over every sampled draft row
	// (compute_draft_logits, vllm/models/deepseek_v41/nvidia/dspark.py:489-495@3b3ffc97;
	// sample_indices, vllm/v1/worker/gpu/spec_decode/dflash/speculator.py:426-427@3b3ffc97).
	if d.Head.Count > 0 {
		on, cross := k.logitsGather(d.Head, hs.tokensF, price.ActivationBytes)
		per[idxNVLink] += on
		per[idxNIC] += cross
		per[clsCollectives] += on + cross
		t += math.Max(on, cross)
	}
	// An autoregressive drafter's passes differ only in reading one more token of context
	// each, so one pass is priced and charged passes times.
	overlap += float64(passes) * t
	for r := range per {
		perResource[r] += float64(passes) * per[r]
	}
	kernels += passes * d.Kernels
	if k.draftFirstPass {
		// The first pass's layers and lookup were charged over the scheduled tokens above; its
		// one-row share is not charged twice.
		overlap -= tBody
		for r := range perBody {
			perResource[r] -= perBody[r]
		}
	}

	if d.SequentialHead.Count > 0 && len(drafting) > 0 {
		for i := range drafting {
			drafting[i].Scheduled = 1
		}
		seq := kernel.Batch{Reqs: drafting, DecodeThreshold: 1, SMBudget: b.SMBudget}
		ss := k.shapeOf(seq)
		var per acct
		t := k.priceLayers([]price.PlannedLayer{d.SequentialHead}, nil, one, &ss, &per)
		overlap += float64(n) * t
		for r := range per {
			perResource[r] += float64(n) * per[r]
		}
		kernels += n * d.SequentialKernels
	}
	return overlap, kernels
}

// draftHasOwnGraphs is whether the drafter runs under its own CUDA graph manager rather than
// inside the target's forward. A parallel-block drafter does: DSpark subclasses DFlash
// (vllm/v1/worker/gpu/spec_decode/dspark/speculator.py:48, 54@3b3ffc97), whose speculator builds a
// DFlashCudaGraphManager of its own (dflash/speculator.py:165-193@3b3ffc97; dflash/cudagraph.py:75@3b3ffc97)
// and replays it apart from the target's step (dflash/speculator.py:707-709@3b3ffc97).
//
// COVERAGE LIMIT: an autoregressive drafter (MTP, EAGLE) is charged under the target's
// graph mode and ceiling, as before; its own capture under Model Runner V2 is not modelled.
func (k *Kernel) draftHasOwnGraphs() bool {
	return k.speculating && k.plan.Draft != nil &&
		k.plan.Draft.Drafting == model.DraftingParallelBlock
}

// draftHost is the host cost of a parallel-block drafter's kernels launches in a step, under
// the drafter's own graphs.
//
// Its manager captures FULL graphs only, FULL_DECODE_ONLY when the target's decode mode is
// FULL and the draft attention supports uniform-batch graphs (and the drafter is neither
// context-KV-only nor a replicated PCP draft), NONE otherwise -- "PIECEWISE cudagraphs are
// not supported for dflash" (dflash/speculator.py:165-193@3b3ffc97) -- over the same capture sizes, each rounded to its own
// uniform query width, num_query_per_req (blockQueries): num_speculative_tokens for DSpark's
// anchor-as-first layout and one more for DFlash's fill-in layout (num_query_tokens,
// dflash/config.py:104-107@3b3ffc97), the positions priceDraft runs.
// So its ceiling is its own, the largest capture size rounded up to K that stays within the
// capture ceiling and max_num_seqs (uniformCaptureTokens; _init_candidates,
// gpu/cudagraph_utils.py:330-354@3b3ffc97): at K = 5 under a 64-token capture the target's 6-token
// decode rows graph up to 10 requests and the drafter's 5-token rows up to 12, and under a
// 512-token one up to 100, not 102, as 512 rounds to 515 and is dropped. Every request in the
// batch is drafted (num_query_tokens = num_reqs x num_query_per_req, dflash/speculator.py:542@3b3ffc97) and dispatched on
// that count (dflash/speculator.py:652-662@3b3ffc97); past every captured size it runs eagerly
// (_generate_draft, dflash/speculator.py:710-722@3b3ffc97).
//
// A replay is one graph replay, which also covers the context rows of one verify per request
// (_num_graph_context_tokens, :309-311); a step scheduling more target tokens than that --
// any step with a prefill row -- stores the rest eagerly before the replay
// (_precompute_context_kv, :480-482), so its context kernels are charged as eager launches.
// Both the dispatch and that count are the graph's request count, which under data parallelism is
// the group's agreed width (_prepare_graph_replay, num_graph_reqs), so a lighter rank pays what the
// slow rank's width implies.
func (k *Kernel) draftHost(b kernel.Batch, kernels int) time.Duration {
	n := k.numSpecTokens()
	reqs := 0
	for _, r := range b.Reqs {
		if r.Computed+r.Scheduled > 0 {
			reqs++
		}
	}
	// The graph is dispatched on the rows the engine launched, which its data-parallel group
	// agreed (Batch.DraftPaddedTokens, coordinate_batch_across_dp), not on this rank's own
	// requests: a lighter rank replays the group's graph, and stores context rows up to that
	// graph's width. A caller that states no pad prices the rank's own requests, as before.
	q := k.blockQueries()
	graphReqs := reqs
	if q > 0 && b.DraftPaddedTokens > 0 {
		graphReqs = max(reqs, b.DraftPaddedTokens/q)
	}
	tokens := graphReqs * q
	if k.graphDecode != graphModeFull || tokens == 0 || tokens > k.draftCaptureTokens {
		return time.Duration(float64(k.launchEager) * float64(kernels))
	}
	host := k.replayPerStep
	// _num_graph_context_tokens(num_graph_reqs): one full verify per graph request, bounded by
	// max_num_tokens; the rank's own target tokens past it are stored before the replay.
	graphContext := graphReqs * (n + 1)
	if k.batchedTokens > 0 {
		graphContext = min(graphContext, k.batchedTokens)
	}
	if b.Tokens() > graphContext {
		host += time.Duration(float64(k.launchEager) * float64(k.plan.Draft.ContextKernels))
	}
	return host
}

// liftStepTerms resolves the step terms construction can settle once: recurrent prefill
// forms, per-role attention forms, the host gather rate and where engram tables live, the
// FlashMLA head padding, and the regions a model breaks out of its own capture.
func (k *Kernel) liftStepTerms(c *resolve.Coefficients, g *model.Graph) error {
	k.resolveEngram()
	// Every layer a step can price: the target's, its embedding and head, and, while the
	// deployment speculates, the drafter's. A term needed only by a draft layer is needed.
	layers := append([]price.PlannedLayer{k.plan.Head, k.plan.Embedding}, k.plan.Layers...)
	if d := k.plan.Draft; d != nil && k.speculating {
		layers = append(append(append(layers, d.Layers...), d.Context...), d.Embedding,
			d.Head, d.SequentialHead)
	}
	usedRec := map[model.RecurrentKind]bool{}
	hostGather, maxLenExtent := false, false
	for _, l := range layers {
		if l.RecurrentKind != "" {
			usedRec[l.RecurrentKind] = true
		}
		for _, gt := range l.Gathers {
			hostGather = hostGather || k.gatherResidency(gt) == model.ResidencyHost
		}
		for _, cw := range l.Context {
			maxLenExtent = maxLenExtent || cw.MaxModelLenExtent
		}
	}
	if maxLenExtent && k.maxModelLen <= 0 {
		k.assume("max_model_len", "context",
			"a decode kernel the graph says runs over a buffer padded to max_model_len is "+
				"charged over each request's context instead: neither the deployment nor the "+
				"graph states the bound")
	}

	k.recurrentPrefill = map[model.RecurrentKind]floorRate{}
	for kind, suffix := range map[model.RecurrentKind]string{
		model.RecurrentMamba2: "mamba2",
		model.RecurrentKDA:    "kda",
		model.RecurrentGDN:    "gdn",
	} {
		if !usedRec[kind] {
			continue
		}
		rate := c.ValueOr("recurrent_prefill_rate_"+suffix, 0)
		if rate > 0 {
			floor := k.optional(c, "recurrent_prefill_floor_"+suffix, true,
				"the "+suffix+" mixer's prefill floor is not charged")
			k.recurrentPrefill[kind] = floorRate{
				floor: time.Duration(floor * float64(time.Microsecond)), rate: rate * 1e6,
			}
			continue
		}
		k.assume("recurrent_prefill_rate_"+suffix, "chunked-scan FLOPs",
			"no measured prefill form for the "+suffix+" mixer, so its prefill tokens are "+
				"priced as the chunked scan the engine runs for them, from its FLOPs on the "+
				"BF16 ramp, and not at the decode scan's rate, which is a different kernel")
	}
	if len(usedRec) > 0 {
		bf16 := price.Format{DType: model.DTypeBF16}
		if err := k.addFit(c, bf16, false, false); err != nil {
			return fmt.Errorf("a recurrent prefill is priced on the BF16 ramp: %w", err)
		}
		k.prefillFit = k.fit(bf16, false)
	}

	// A graph that prices a vision tower runs it on the BF16 ramp (encoder.go).
	if g.PricesEncoder() {
		bf16 := price.Format{DType: model.DTypeBF16}
		if err := k.addFit(c, bf16, false, false); err != nil {
			return fmt.Errorf("a vision tower is priced on the BF16 ramp: %w", err)
		}
		k.encoderFit = k.fit(bf16, false)
	}

	k.attentionByRole = map[string]floorRate{}
	for _, l := range layers {
		for _, a := range l.Attentions {
			if a.HoldsKV {
				continue
			}
			if _, done := k.attentionByRole[scorerKernel]; done {
				continue
			}
			rate := k.optional(c, "attention_decode_rate_"+scorerKernel, true,
				"no measured decode form for the "+scorerKernel+" kernel, so it is priced with "+
					"its attention kind's pair")
			if rate <= 0 {
				// Recorded once: the absence above is the record.
				k.attentionByRole[scorerKernel] = floorRate{}
				continue
			}
			floor := k.attentionFloor
			if f := k.optional(c, "attention_decode_floor_"+scorerKernel, true,
				"the "+scorerKernel+" kernel inherits the part-wide attention floor"); f > 0 {
				floor = time.Duration(f * float64(time.Microsecond))
			}
			k.attentionByRole[scorerKernel] = floorRate{floor: floor, rate: rate * 1e6}
		}
	}
	for role, fr := range k.attentionByRole {
		if fr.rate <= 0 {
			delete(k.attentionByRole, role)
		}
	}

	k.liftPrefillForms(c, layers, g.Global.HiddenSize)

	k.hostGatherBytesPerSecond = c.ValueOr("host_gather_rate_uva", 0) * 1e6
	if k.hostGatherBytesPerSecond <= 0 {
		k.hostGatherBytesPerSecond = k.hostBytesPerSecond
		if hostGather && k.hostGatherBytesPerSecond <= 0 {
			return fmt.Errorf("a table is read from host memory and the scenario's sets " +
				"carry neither host_gather_rate_uva nor host_link_bandwidth, so its rows " +
				"have no rate to cross the host link at")
		}
		if hostGather {
			k.assume("host_gather_rate_uva", "host_link_bandwidth",
				"no measured rate for a gather from pinned host memory, so a host-resident "+
					"table's rows are read at the host link's rate")
		}
	}

	// FlashMLA serves the family on SM90 and SM100 alike -- V4's FlashMLA class everywhere
	// but SM120 (vllm/models/deepseek_v4/nvidia/model.py:569-576@3b3ffc97), and V4.1's SM100 mega
	// attention subclasses it, its cost scaling "with *padded* heads -- always 64"
	// (deepseek_v41/nvidia/flash_mla_mega_attn.py:85-89, 185@3b3ffc97) -- so both pad. SM120 runs
	// FlashInfer instead.
	k.padFlashMLA = deepseekV4Family(g) && k.layout.TP > 1 && k.family != 12
	// A DSA model's sparse prefill: the head pad of the kernel the engine chose (plan.SparsePrefillHeadPad,
	// which applies only where tensor parallelism splits the heads) and whether it runs as a gather of the
	// selected cache entries (plan.SparsePrefillGather).
	if pad := k.low.SparsePrefillHeadPad; dsaFamily(g) && k.layout.TP > 1 && len(pad) > 0 {
		k.dsaPad = func(h float64) float64 {
			for _, s := range pad {
				if s.Below == 0 || h < s.Below {
					return s.Heads
				}
			}
			return h
		}
	}
	k.gatherSparsePrefill = dsaFamily(g) && k.low.SparsePrefillGather

	// The eager regions of a breakable capture: one per attention layer -- each layer's
	// indexer and attention are one @eager_break_during_capture region, _sparse_indexer_and_attn
	// (vllm/models/deepseek_v41/attention.py:1111-1134@3b3ffc97; deepseek_v4/attention.py:699-723@3b3ffc97)
	// -- and, on V4.1 with its tables in host memory, each Engram layer's prefetch start and
	// finish (Engram._start_prefetch, _finish_prefetch,
	// vllm/models/deepseek_v41/common/engram.py:1819-1846@3b3ffc97). EngramBatch, which stages
	// every layer's rows of DP-sharded tables in one region a step instead (engram.py:1583-1701@3b3ffc97,
	// chosen at deepseek_v41/nvidia/model.py:1041-1051@3b3ffc97), is built only when every
	// Engram wkv takes FlashInfer's or Torch's MXFP8 linear kernel (can_fuse_query_quant,
	// vllm/models/deepseek_v41/common/ops/query_quant.py:148-171@3b3ffc97). The one Engram
	// checkpoint the catalog holds, DeepSeek-V4.1-Flash, is fp8 block-quantized, its wkv
	// included, and vLLM refuses a stated quantization that differs from the checkpoint's
	// (vllm/config/model.py:1558-1566@3b3ffc97), so EngramBatch.create returns None for every
	// deployment of it on NVIDIA and these per-layer breaks are the ones that run.
	// Not under dual-batch overlap: vLLM leaves the breakable wrapper off when it micro-batches
	// (vllm/v1/worker/gpu_model_runner.py:5396-5407).
	dbo := k.low.Microbatch
	if a := g.Global.Architecture; !dbo && (a == enginefacts.ArchDeepseekV41 || a == enginefacts.ArchDeepseekV4) {
		k.breakableCapture = true
		k.captureBreaks = k.captureBreaksOf(k.plan.Layers)
	}
	return nil
}

// captureBreaksOf is the eager regions a breakable capture leaves in these layers: one per
// attention layer, and an Engram prefetch's start and finish where its table is on the host.
// A pipeline stage counts its own layers' (stageHost).
func (k *Kernel) captureBreaksOf(layers []price.PlannedLayer) int {
	n := 0
	for _, l := range layers {
		if l.AttnQHeads > 0 {
			n += l.Count
		}
		for _, gt := range l.Gathers {
			if gt.Control == model.ResidencyEngramCPUOffload && k.engramOnHost {
				// The prefetch's start and its finish.
				n += 2 * l.Count
			}
		}
	}
	return n
}

// resolveEngram takes where an Engram table lives and how many ways one copy is split, as the
// engine resolved them (Plan.Engram).
func (k *Kernel) resolveEngram() {
	k.engramOnHost = k.low.Engram.Host
	k.engramShards = max(k.low.Engram.Shards, 1)
}

// HostResidentTables is one whole copy of the model's host-resident Engram tables, in bytes, and
// the shards the engine cuts a copy into (every layer's tables, an aliased one counted by the table
// it reads). Zero bytes is a model with no table in host memory. A node holds the shards its ranks
// read, so a caller sizing a node's host memory takes bytes x min(shards, ranks on the node) /
// shards: a shared copy and an unshared one, each cut over the shards, both reduce to that.
func (k *Kernel) HostResidentTables() (copyBytes float64, shards int) {
	for _, l := range k.plan.Layers {
		for _, gt := range l.Gathers {
			if gt.Aliased || gt.Control != model.ResidencyEngramCPUOffload || !k.gatherOnHost(gt) {
				continue
			}
			copyBytes += float64(l.Count) * float64(gt.Rows) * float64(gt.RowBytes)
		}
	}
	return copyBytes, max(k.engramShards, 1)
}

// gatherResidency is where a table resolves to.
func (k *Kernel) gatherResidency(g price.PlannedGather) model.Residency {
	if k.gatherOnHost(g) {
		return model.ResidencyHost
	}
	return model.ResidencyDevice
}
