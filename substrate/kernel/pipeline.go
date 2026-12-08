package latencykernel

import (
	"fmt"
	"math"
	"strconv"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	"github.com/inference-sim/inference-sim/substrate/kernel/internal/price"
)

// Pipeline parallelism: a pp > 1 pool runs the model as pp stages on disjoint ranks, each
// stage tp ranks wide holding a contiguous share of the decoder layers, and hands each
// stage's output to the next over whatever link joins them.
//
// What a stage holds is the engine's split. vLLM gives each of pp ranks
// num_hidden_layers // pp layers and spreads the remainder over all but the last stage,
// counting from the second-to-last backwards (get_pp_indices,
// vllm/distributed/utils.py:211-265@3b3ffc97); the embedding is on the first stage and the
// final norm, LM head and sampling on the last (PPMissingLayer elsewhere,
// vllm/model_executor/models/utils.py:984-1008@3b3ffc97). The drafter runs on the last
// stage, which holds the sampled tokens.
//
// What crosses a boundary is the model's intermediate tensors, sent from one stage's TP
// rank to the same rank of the next with each rank sending only its 1/tp slice
// (isend_tensor_dict with all_gather_group=tp, vllm/distributed/parallel_state.py:
// 1183-1249@3b3ffc97, PPTransport.send, vllm/distributed/pp_transport/__init__.py:144-162@3b3ffc97;
// a tensor the model declares sequence-parallel is already one TP rank's rows and crosses whole,
// the same 1/tp, vllm/v1/worker/gpu/pp_utils.py:182-191@3b3ffc97): per token, the graph's
// pipeline_boundary_bytes_per_token -- vLLM's standard pair, hidden_states and residual, two
// hidden-width activations, when unstated (make_empty_intermediate_tensors_factory(
// ["hidden_states", "residual"]), vllm/model_executor/models/llama.py:399-401@3b3ffc97) -- plus every
// auxiliary hidden state a drafter reads that was captured upstream of the boundary and is
// carried to the last stage (Speculator.AuxHiddenStateLayers;
// pack_local_aux_hidden_states and collect_remote_aux_hidden_states,
// vllm/model_executor/models/interfaces.py:1738-1779@3b3ffc97, the remote half now the model
// runner's; relay_aux_hidden_states, vllm/v1/worker/gpu/pp_utils.py:144-167@3b3ffc97), over tp ranks in parallel. A boundary inside one
// node or one NVLink rack crosses NVLink; one between nodes the fabric's NIC, at its
// effective rate. The receiving stage all-gathers the slices back over its TP group before
// it runs (irecv_tensor_dict's _postprocess, parallel_state.py:1349-1373@3b3ffc97; received at
// gpu_worker.py:1508-1510@3b3ffc97 through NcclTransport.recv,
// vllm/distributed/pp_transport/__init__.py:155-164@3b3ffc97), which is charged to that stage as
// an all-gather over TP. COVERAGE LIMIT: on CUDA, VLLM_PP_TRANSPORT=auto picks the copy-engine
// transport when every PP GPU is an NVLink peer (create_pp_transport, pp_transport/__init__.py:
// 212-262@3b3ffc97), where each TP rank sends all rows of a non-sequence-parallel tensor and
// nothing is all-gathered (vllm/distributed/pp_transport/copy_engine.py:23-26@3b3ffc97); this
// prices the NCCL transport.
//
// How the stages compose into what a simulator sees is the contract's (blis-schemas
// kernel.StepEstimate.Stages, engine.Pipelined): each stage is priced as a step of its own
// over its layers, and the step is their sum. A stage's per-step host cost is its own --
// every stage is a separate worker process launching its own kernels -- and the scheduler's
// is the first stage's, where the engine core runs.
//
// A stage's memory is its own: its layers' weights, KV, recurrent state and window rings,
// the embedding on the first, the head, sampler and drafter on the last, and, where the
// deployment drafts with a drafter that reads the target's hidden states and may reuse its
// embedding, the target's embedding on the last stage too (spec_decode_needs_target_embed,
// vllm/model_executor/models/utils.py:959-972@3b3ffc97,
// llama.py:377-382@3b3ffc97). Every worker sizes its pool from its own free memory and the engine
// keeps the smallest (get_kv_cache_configs step 5, vllm/v1/core/kv_cache_planning.py:
// 1355-1483@3b3ffc97), so the kernel reports the BINDING stage -- the one whose memory left for KV
// over its own KV per token holds the fewest tokens -- through FixedBytes and the sequence
// sizes, and every stage through PipelineStageMemory.
//
// ASSUMED: VLLM_PP_LAYER_PARTITION is unset. A deployment cannot state it, and with it the
// split is the operator's (get_pp_indices, vllm/distributed/utils.py:220-265@3b3ffc97).
//
// What is NOT priced: the engine's PP-specific rank placement of a TP group spanning nodes
// (a TP group stays within its stage), and a stage-level split of DP or context
// parallelism, which vLLM does not combine with PP for these models.

// pipelineStage is one stage's share of the model.
type pipelineStage struct {
	// layers are the plan's layer kinds with each count the stage's share; a kind the stage
	// holds none of is absent.
	layers []price.PlannedLayer
	fits   [][]gemmFit
	kv     []layerKV
	// first and last say whether the stage holds the embedding, or the head and drafter.
	first, last bool
	// kernels is the stage's own launch count: its layers' and, on the end stages, the
	// embedding's and head's.
	kernels, prefillOnlyKernels int
	// totalLayers is how many decoder layers the stage holds.
	totalLayers int
	// lo and hi are the positions in the expanded stack of the layers the stage holds, [lo, hi).
	lo, hi int
	// sendBytesPerToken is what one TP rank sends the next stage a token: its 1/tp slice of
	// the intermediate tensors and the auxiliary states carried past the boundary (zero on
	// the last). recvBytesPerToken is what the stage receives a token, whole: what its TP
	// group all-gathers back from the previous stage's slices (zero on the first).
	sendBytesPerToken, recvBytesPerToken float64
	// crossesNode is whether some rank of the stage sends to a peer on another node.
	crossesNode bool
	// overNIC is whether the boundary send leaves the NVLink domain: it crosses a node and
	// the pool is not inside one NVLink rack domain. The send's rate and the resource it is
	// booked to follow this one test.
	overNIC bool
	// caches are the caches the graph states as the stage's rank holds them (liftStageCaches).
	caches statedCaches
	// memory is the stage's per-rank memory (liftPipelineMemory).
	memory stageMemory
}

// stageMemory is one stage's per-rank memory: what a worker of that stage holds outside its
// KV pool, and what its KV costs a token. KV per token is the context-growing caches only;
// a window ring and recurrent state are per-sequence bounded terms.
type stageMemory struct {
	weights, eplbRedundant, activation float64
	// kvPerToken is the growing inferred KV a context token costs on this stage's rank, and
	// layerPerToken every inferred KV layer's, window rings included: the page sum the
	// engine's KV cache groups are cut from (PipelineStageMemory.LayerPageBytes).
	kvPerToken, layerPerToken float64
	// layers and kv are the stage's layer kinds and their cache views, which the bounded
	// per-sequence terms (recurrent state, window rings) are summed over.
	layers []price.PlannedLayer
	kv     []layerKV
	// drafter is whether the stage holds the drafter.
	drafter bool
	// caches are the stage's stated caches; their growing share is a per-block cost beside
	// kvPerToken's.
	caches statedCaches
}

// KVLayerPageBytes is one page of blockTokens tokens of every KV-holding layer the rank holds
// -- full attention and sliding window alike, the drafter's while the deployment speculates,
// and the growing caches a graph states -- at the cache dtype that runs, page-quantized. It is
// the sum an engine model's KV cache groups are cut from, where SequenceVariableBytes is only
// the share that grows with context: a window layer holds a ring of its window
// (SequenceFixedBytes), but its page is still one of the pool's. Where no layer is a window it
// equals SequenceVariableBytes(blockTokens). Under pipeline parallelism it is the binding
// rank's (PipelineStageMemory has every stage's).
func (k *Kernel) KVLayerPageBytes(blockTokens int) int64 {
	stated := int64(k.cacheVariableBytes(blockTokens))
	if len(k.stages) > 0 {
		return k.pagedKVBytes(blockTokens, k.stages[k.ppKVStage].memory.layerPerToken) + stated
	}
	var per float64
	for i, l := range k.plan.Layers {
		per += k.layerKV[i].perToken * float64(l.Count)
	}
	if k.speculating {
		per += k.draftLayerBytesPerToken()
	}
	return k.pagedKVBytes(blockTokens, per) + stated
}

// draftLayerBytesPerToken is every inferred drafter layer's KV a token, rings included.
func (k *Kernel) draftLayerBytesPerToken() float64 {
	if k.plan.Draft == nil {
		return 0
	}
	var per float64
	for i, l := range k.plan.Draft.Layers {
		if i < len(k.draftLayerKV) {
			per += k.draftLayerKV[i].perToken * float64(l.Count)
		}
	}
	return per
}

// rankMemoryView is the memory view the sequence-size methods read: the binding stage's under
// pipeline parallelism, the whole model's otherwise.
type rankMemoryView struct {
	layers     []price.PlannedLayer
	kv         []layerKV
	kvPerToken float64
	drafter    bool
	caches     statedCaches
}

// rankMemory is the view of the rank whose pool binds.
func (k *Kernel) rankMemory() rankMemoryView {
	if len(k.stages) > 0 {
		m := k.stages[k.ppKVStage].memory
		return rankMemoryView{layers: m.layers, kv: m.kv, kvPerToken: m.kvPerToken,
			drafter: m.drafter, caches: m.caches}
	}
	per := k.kvBytesPerToken
	if k.speculating {
		per += k.draftKVBytesPerToken
	}
	return rankMemoryView{layers: k.plan.Layers, kv: k.layerKV, kvPerToken: per, drafter: true,
		caches: statedCaches{terms: k.caches, pool: k.kvPool}}
}

// liftPipeline splits the plan into stages, once. Called after lift, so every layer kind's
// fits and KV are resolved.
func (k *Kernel) liftPipeline(g *model.Graph) error {
	pp := max(k.layout.PP, 1)
	if pp <= 1 {
		return nil
	}
	seq := g.Stack.Expand()
	// Not an engine refusal: get_pp_indices gives a stage no layers when there
	// are fewer layers than stages (vllm/distributed/utils.py:211-217, 252-260@3b3ffc97) and vLLM
	// checks nothing there, but a stage of no layers is not one this pricing describes.
	if len(seq) < pp {
		return fmt.Errorf("pipeline parallelism (pp %d) over %d decoder layers leaves a stage "+
			"with none, which is not priced", pp, len(seq))
	}
	boundary := float64(g.Global.PipelineBoundaryBytesPerToken)
	if boundary <= 0 {
		// vLLM's standard intermediate tensors: hidden_states and residual, each one
		// hidden-width activation (llama.py:399-401@3b3ffc97, and deepseek_v2.py,
		// qwen3_moe.py, glm4_moe.py, minimax_m2.py, nemotron_h.py alike).
		boundary = 2 * float64(g.Global.HiddenSize) * price.ActivationBytes
	}
	aux, auxBytes, err := k.auxHiddenStates(g, len(seq))
	if err != nil {
		return err
	}
	// The stage's ranks are pp-major consecutive blocks of tp (rank = pp_rank x tp + tp_rank
	// within a DP rank, parallel_state.py:2116-2131@3b3ffc97), and TP rank r of one stage
	// sends to TP rank r of the next. A boundary crosses a node when some rank and its peer
	// sit on different nodes, which for a tp that does not divide the node is not every
	// rank's case: tp 6 on 8-GPU nodes puts stage 0's ranks 2-5 on node 0 and their peers
	// 8-11 on node 1, but ranks 0 and 1 beside theirs.
	tp := max(k.layout.TP, 1)
	gpn := k.layout.GPUsPerNode
	crosses := func(s int) bool {
		if gpn <= 0 {
			return false
		}
		for r := range tp {
			if (s*tp+r)/gpn != ((s+1)*tp+r)/gpn {
				return true
			}
		}
		return false
	}
	k.stages = make([]pipelineStage, pp)
	spans, err := k.stageSpans(len(seq), pp)
	if err != nil {
		return err
	}
	for s, span := range spans {
		counts := map[string]int{}
		for _, id := range seq[span[0]:span[1]] {
			counts[id]++
		}
		st := &k.stages[s]
		st.first, st.last = s == 0, s == pp-1
		st.totalLayers = span[1] - span[0]
		st.lo, st.hi = span[0], span[1]
		for i, l := range k.plan.Layers {
			n := counts[l.ID]
			if n == 0 {
				continue
			}
			l.Count = n
			st.layers = append(st.layers, l)
			st.fits = append(st.fits, k.layerFits[i])
			st.kv = append(st.kv, k.layerKV[i])
			per := l.Kernels
			st.kernels += per * n
			st.prefillOnlyKernels += l.PrefillOnlyKernels * n
		}
		if st.first && k.plan.Embedding.Count > 0 {
			st.kernels += k.plan.Embedding.Kernels
			st.prefillOnlyKernels += k.plan.Embedding.PrefillOnlyKernels
		}
		if st.last {
			st.kernels += k.plan.Head.Kernels
			st.prefillOnlyKernels += k.plan.Head.PrefillOnlyKernels
		} else {
			whole := boundary + auxCarriedBytes(aux, span, auxBytes,
				float64(g.Global.HiddenSize)*price.ActivationBytes)
			st.sendBytesPerToken = whole / float64(tp)
			k.stages[s+1].recvBytesPerToken = whole
			st.crossesNode = crosses(s)
			st.overNIC = st.crossesNode && (!k.fabric.RackIsOneDomain || !k.sameRack())
		}
	}
	if err := k.liftStageCaches(seq); err != nil {
		return err
	}
	if err := k.liftPipelineMemory(); err != nil {
		return err
	}
	k.assume("pipeline_stages", strconv.Itoa(pp),
		"each stage is priced as its own step over its share of the layers (get_pp_indices, "+
			"vllm/distributed/utils.py:211-265@3b3ffc97), the embedding on the first, the head "+
			"and drafter on the last, plus its boundary send and the receiving stage's TP "+
			"all-gather; each stage's per-rank memory is its own, and the rank whose pool "+
			"holds the fewest tokens binds")
	k.assume("pp_layer_partition", "unset",
		"VLLM_PP_LAYER_PARTITION is taken as unset, so the stages split the layers as "+
			"get_pp_indices does by default (vllm/distributed/utils.py:211-265@3b3ffc97); a deployment "+
			"cannot state the variable")
	k.assumePPTransport()
	return nil
}

// assumePPTransport names the transport the boundary sends are priced as where vLLM may pick
// another. Under VLLM_PP_TRANSPORT=auto on CUDA vLLM runs the copy-engine transport when every
// PP GPU is an NVLink peer (create_pp_transport, vllm/distributed/pp_transport/__init__.py:
// 212-262@3b3ffc97; the one-node is_fully_connected check and the multi-node FABRIC mapping,
// copy_engine.py:445-454@3b3ffc97): each TP rank then sends all rows of a non-sequence-parallel
// tensor and the next stage all-gathers nothing (copy_engine.py:23-26@3b3ffc97). That pricing
// needs two facts BLIS does not hold: which catalog parts are NVLink peers (the hardware entry
// states a link rate, not its kind) and the copy engines' transfer floor (the registry measures
// NCCL's only). So every boundary is priced as NCCL's, and a pipeline whose boundaries all stay
// inside one NVLink domain says so (inference-sim/inference-sim#2889). A boundary over a NIC
// leaves the domain, where vLLM runs NCCL too.
func (k *Kernel) assumePPTransport() {
	if len(k.stages) < 2 {
		return
	}
	for _, st := range k.stages[:len(k.stages)-1] {
		if st.overNIC {
			return
		}
	}
	k.assume("pp_transport", "nccl",
		"each stage boundary is priced as vLLM's NCCL transport, a 1/tp slice per TP rank and an all-gather "+
			"on the receiving stage; where every PP GPU is an NVLink peer vLLM's default (VLLM_PP_TRANSPORT=auto) "+
			"runs the copy-engine transport instead, whole tensors per TP rank and no all-gather "+
			"(vllm/distributed/pp_transport/__init__.py:212-262, copy_engine.py:23-26@3b3ffc97), which is not "+
			"priced: the catalog does not state which parts are NVLink peers and the registry holds no "+
			"copy-engine transfer floor (inference-sim/inference-sim#2889)")
}

// auxHiddenStates is the capture ids of the auxiliary hidden states the drafter reads, and one
// state's bytes a token, where the deployment drafts with a speculator that states them.
//
// The engine captures them on the stage that holds the layer and carries them in the
// intermediate tensors to the last stage (EagleModelMixin,
// vllm/model_executor/models/interfaces.py:1686-1802@3b3ffc97; relayed by
// vllm/v1/worker/gpu/pp_utils.py:133-166@3b3ffc97), each a hidden-width tensor
// at the activation dtype (allocate_intermediate_tensors, pp_utils.py:198-207@3b3ffc97)
// unless the graph states a wider one.
func (k *Kernel) auxHiddenStates(g *model.Graph, layers int) ([]int, float64, error) {
	sp := g.Speculator
	if !k.speculating || sp == nil || len(sp.AuxHiddenStateLayers) == 0 {
		return nil, 0, nil
	}
	for _, id := range sp.AuxHiddenStateLayers {
		if id < 0 || id > layers {
			return nil, 0, fmt.Errorf("the speculator reads the auxiliary hidden state of "+
				"target layer %d, outside the target's %d layers", id, layers)
		}
	}
	b := float64(sp.AuxHiddenStateBytesPerToken)
	if b <= 0 {
		b = float64(g.Global.HiddenSize) * price.ActivationBytes
	}
	return sp.AuxHiddenStateLayers, b, nil
}

// auxCarriedBytes is the auxiliary hidden states a stage spanning layers [span[0], span[1])
// sends the next a token: every state captured at or before its boundary (a capture id L is
// the state entering layer L, so one at the boundary's own index is captured upstream,
// bisect_right in _aux_slot_base, vllm/model_executor/models/interfaces.py:1714@3b3ffc97).
// One captured on this stage crosses at own, the width the graph states; one captured on an
// earlier stage is relayed out of the receive slot the engine allocated at the model dtype,
// one hidden-width activation, act (PPHandler.allocate_intermediate_tensors,
// vllm/v1/worker/gpu/pp_utils.py:199-209@3b3ffc97; the slots sized at model_config.dtype,
// gpu/model_runner.py:596-601@3b3ffc97, and copied into by copy_received, gpu/pp_utils.py:249@3b3ffc97;
// relayed as received, gpu/pp_utils.py:144-167@3b3ffc97). The two differ only where the graph states a wider state
// than an activation, and only from the third stage on.
func auxCarriedBytes(aux []int, span [2]int, own, act float64) float64 {
	var b float64
	for _, id := range aux {
		switch {
		case id > span[1]:
		case id > span[0] || span[0] == 0:
			b += own
		default:
			b += act
		}
	}
	return b
}

// pipelineSendSeconds prices one stage's boundary send for a step of tokens: the slice
// each TP rank sends to its peer in the next stage, all tp in parallel over their own
// links, floor plus bytes over the link's rate. The floor is the point-to-point
// collective floor the registry measures (the all-to-all's, a pair exchange).
func (k *Kernel) pipelineSendSeconds(st *pipelineStage, tokens float64) float64 {
	if st.sendBytesPerToken <= 0 || tokens <= 0 {
		return 0
	}
	rate := k.nvlinkBytesPerSecond
	if st.overNIC {
		rate = k.nicBytesPerSecond
	}
	floor := k.collectiveFloors[collKey{Op: model.OpAll2All, Group: price.GroupExpert}].Seconds()
	return floor + tokens*st.sendBytesPerToken/rate
}

// pipelineRecvGatherSeconds prices the receiving stage's reassembly of the previous stage's
// slices: an all-gather over its TP group of the whole intermediate tensors
// (irecv_tensor_dict's _postprocess, all_gather_group.all_gather(slice_tensor, dim=0),
// vllm/distributed/parallel_state.py:1349-1373@3b3ffc97, run when the stage waits on its
// inputs, gpu_worker.py:1508-1510@3b3ffc97, AsyncIntermediateTensors.wait_for_comm,
// vllm/distributed/pp_transport/__init__.py:80-89@3b3ffc97). It returns the
// on-node and cross-node seconds, as a TP collective is booked.
func (k *Kernel) pipelineRecvGatherSeconds(st *pipelineStage, tokens float64) (onNode, crossNode float64) {
	if st.recvBytesPerToken <= 0 || tokens <= 0 || k.layout.TP <= 1 {
		return 0, 0
	}
	key := collKey{Op: model.OpAllGather, Group: price.GroupTP}
	bytes := tokens * st.recvBytesPerToken
	if k.crossesNodes(key) {
		return 0, k.collectiveSeconds(key, bytes*k.spanFor(key))
	}
	return k.collectiveSeconds(key, bytes), 0
}

// sameRack reports whether every stage sits in one NVLink rack domain.
func (k *Kernel) sameRack() bool {
	rack := k.layout.GPUsPerRack // the resolved rack, which is the chip's
	if rack <= 0 {
		return false
	}
	pp := max(k.layout.PP, 1)
	return pp*max(k.layout.TP, 1) <= rack
}

// stagedStepTime prices a pipeline-parallel step: each stage over its layers, with its own
// host cost and boundary send, and the step as their sum (StepEstimate.Stages).
func (k *Kernel) stagedStepTime(b kernel.Batch,
	into map[kernel.Resource]time.Duration) kernel.StepEstimate {
	s := k.shapeOf(b)
	var total acct
	stages := make([]kernel.StageEstimate, len(k.stages))
	var overlap, noOverlap time.Duration
	for i := range k.stages {
		st := &k.stages[i]
		var per acct
		o := k.priceStage(st, b, &s, &per)
		if st.first && k.plan.Embedding.Count > 0 {
			o += k.priceLayers([]price.PlannedLayer{k.plan.Embedding}, nil, []layerKV{{}}, &s, &per)
		}
		draftKernels := 0
		if st.last {
			o += k.priceHead(k.plan.Head, &s, &per)
			if k.speculating {
				var draft float64
				draft, draftKernels = k.priceDraft(b, &s, &per)
				o += draft
			}
		}
		send := k.pipelineSendSeconds(st, s.tokensF)
		if st.overNIC {
			per[idxNIC] += send
		} else {
			per[idxNVLink] += send
		}
		per[clsCollectives] += send
		o += send
		on, cross := k.pipelineRecvGatherSeconds(st, s.tokensF)
		per[idxNVLink] += on
		per[idxNIC] += cross
		per[clsCollectives] += on + cross
		o += on + cross
		host := k.stageHost(b, st, draftKernels)
		if st.last {
			// The last stage samples, and its logits processors launch eagerly (processorHost).
			host += k.processorHost(s.logitsRows)
		}
		per[idxHost] = host.Seconds()
		stageNo, _ := summarize(&per, nil)
		if st.first {
			if sched := k.schedulerHost(b, stageNo); sched > 0 {
				host += sched
				per[idxHost] = host.Seconds()
				stageNo, _ = summarize(&per, nil)
			}
		}
		stageOv := seconds(o) + host
		if stageOv > stageNo {
			stageOv = stageNo
		}
		stages[i] = kernel.StageEstimate{Overlap: stageOv, NoOverlap: stageNo}
		overlap += stageOv
		noOverlap += stageNo
		for r := range total {
			total[r] += per[r]
		}
	}
	per := into
	if per == nil {
		per = make(map[kernel.Resource]time.Duration, numResources)
	}
	_, bottleneck := summarize(&total, per)
	return kernel.StepEstimate{Overlap: overlap, NoOverlap: noOverlap, Bottleneck: bottleneck,
		PerResource: per, PerClass: classTimes(&total), Stages: stages, Trust: trustOf(k.trust, s.inputs())}
}

// stageHost is one stage's launch-and-replay cost, which every stage's worker pays for its
// own kernels: the target's host form (targetHost, launchSeconds) over the stage's launches.
// A piecewise-captured stage replays one segment per layer it holds; the drafter, on the
// last stage, is charged as the single-stage step charges it.
func (k *Kernel) stageHost(b kernel.Batch, st *pipelineStage, draftKernels int) time.Duration {
	mode := k.graphOther
	if k.decodeGraphed(b) {
		mode = k.graphDecode
	}
	kernels := st.kernels + k.fusedLaunches(b)*st.totalLayers
	if !stepPrefills(b) {
		kernels -= st.prefillOnlyKernels
	}
	ownGraphs := draftKernels > 0 && k.draftHasOwnGraphs()
	modeKernels := kernels
	if !ownGraphs {
		modeKernels += draftKernels
	}
	replay := func(m graphMode) time.Duration {
		switch m {
		case graphModeFull:
			return k.replayPerStep
		case graphModePiecewise:
			// The stage's own pieces: a stage's worker compiles and captures only the layers
			// it holds, so its replays are its layers' segments, or its breaks' regions under
			// a breakable capture, not the whole model's.
			if k.breakableCapture {
				return time.Duration(float64(k.replayPerStep) *
					float64(1+k.captureBreaksOf(st.layers)))
			}
			return time.Duration(float64(k.replayPerStep) *
				float64(price.PiecewiseSegmentsOf(st.totalLayers, st.layers)))
		}
		return time.Duration(float64(k.launchEager) * float64(modeKernels))
	}
	host := replay(mode) + k.blockingHost(mode, modeKernels)
	if b.PaddedTokens() > k.captureTokens && mode != graphModeEager {
		if eager := replay(graphModeEager) + k.blockingHost(graphModeEager, modeKernels); eager > host {
			host = eager
		}
	}
	if ownGraphs {
		host += k.draftHost(b, draftKernels)
	}
	return host + seconds(k.launchPerKernel.Seconds()*float64(kernels+draftKernels))
}

// liftStageCaches splits the caches a graph states over the stages. Each stage's rank holds
// the caches of its own layers, in the engine's shared block pool over the global KV cache
// groups projected onto them: the groups are cut from the whole model's layers in stack order
// (get_global_kv_cache_groups, vllm/v1/core/kv_cache_planning.py:1530-1567@3b3ffc97), every group
// stays on every worker with only that worker's layers (_project_kv_cache_groups_to_worker,
// :1298-1333), and the pool's block costs the widest group's page bytes over the worker's own
// layers (_get_kv_cache_bytes_per_block, :436-453; KVCacheGroup.page_size_bytes,
// vllm/v1/kv_cache_interface.py:857-859@3b3ffc97), so a request holds the same blocks on every
// stage and each stage pays them at its own bytes. The drafter's caches are the last stage's.
//
// A cache one layer reads from an owner on an earlier stage is refused: an engine worker holds
// only its own stage's caches, so the owner's cache is not there to read. COVERAGE LIMIT, not
// a priced case.
func (k *Kernel) liftStageCaches(seq []string) error {
	if len(k.caches) == 0 {
		return nil
	}
	kind := make(map[string]int, len(k.plan.Layers))
	for i, l := range k.plan.Layers {
		kind[l.ID] = i
	}
	if err := k.checkStageReaders(seq, kind); err != nil {
		return err
	}
	owned := map[int][]int{}
	for ti, t := range k.caches {
		if !t.draft {
			owned[t.layer] = append(owned[t.layer], ti)
		}
	}
	var layers []enginefacts.KVCacheLayer
	term, stageOf := map[string]int{}, map[string]int{}
	next := make([]int, len(k.caches))
	add := func(ti, stage int) {
		l := packLayer(ti, next[ti], k.caches[ti])
		next[ti]++
		layers = append(layers, l)
		term[l.Name], stageOf[l.Name] = ti, stage
	}
	for s := range k.stages {
		for _, id := range seq[k.stages[s].lo:k.stages[s].hi] {
			for _, ti := range owned[kind[id]] {
				add(ti, s)
			}
		}
	}
	for ti, t := range k.caches {
		if t.draft && k.speculating {
			for range t.count {
				add(ti, len(k.stages)-1)
			}
		}
	}
	if len(layers) == 0 {
		return nil
	}
	g, err := k.packCaches(layers)
	if err == nil {
		err = k.checkPages(g, term)
		if err != nil {
			return err
		}
	} else {
		k.assume("kv_cache_grouping", "per cache",
			"the stated caches are sized at their own pages rather than in the engine's "+
				"shared block pool, because the rules pack cannot group them: "+err.Error())
	}
	for s := range k.stages {
		var c statedCaches
		held := make([]int, len(k.caches))
		for name, ti := range term {
			if stageOf[name] == s {
				held[ti]++
			}
		}
		for ti, t := range k.caches {
			if held[ti] > 0 {
				t.count = held[ti]
				c.terms = append(c.terms, t)
			}
		}
		if err == nil {
			c.pool = k.poolOf(g, term)
			c.pool.bytesPerBlock = 0
			for _, gr := range g.Groups {
				var page int
				for _, name := range gr.Layers {
					if stageOf[name] == s {
						page += g.PageBytes[name]
					}
				}
				c.pool.bytesPerBlock = math.Max(c.pool.bytesPerBlock, float64(page))
			}
		}
		k.stages[s].caches = c
	}
	return nil
}

// checkStageReaders refuses a layer that reads a cache whose owner, the nearest preceding
// layer of the stack to own one of that name (model.Cache.Owned), sits on an earlier stage.
func (k *Kernel) checkStageReaders(seq []string, kind map[string]int) error {
	stageAt := func(p int) int {
		for s := range k.stages {
			if p >= k.stages[s].lo && p < k.stages[s].hi {
				return s
			}
		}
		return 0
	}
	owns := func(p int, name string) bool {
		for _, c := range layerCaches(k.plan.Layers[kind[seq[p]]]) {
			if c.Owned && c.Name == name {
				return true
			}
		}
		return false
	}
	for p, id := range seq {
		for _, c := range layerCaches(k.plan.Layers[kind[id]]) {
			if c.Owned {
				continue
			}
			for q := p - 1; q >= 0; q-- {
				if !owns(q, c.Name) {
					continue
				}
				if s, o := stageAt(p), stageAt(q); o != s {
					return fmt.Errorf("pipeline parallelism (pp %d): layer %d on stage %d reads "+
						"the cache %q that layer %d on stage %d owns, and an engine worker holds "+
						"only its own stage's caches, so a cache shared across a stage boundary "+
						"is not priced", len(k.stages), p, s, c.Name, q, o)
				}
				break
			}
		}
	}
	return nil
}

// liftPipelineMemory sets each stage's per-rank memory and picks the binding stage.
//
// Each worker of vLLM's pipeline loads only its stage's modules (PPMissingLayer elsewhere,
// make_layers, vllm/model_executor/models/utils.py:984-1008@3b3ffc97), profiles its own
// memory, and sizes its own KV pool over the global KV cache groups projected onto its layers
// (_project_kv_cache_groups_to_worker, kv_cache_planning.py:1298-1333@3b3ffc97); the engine then
// keeps the smallest pool (get_kv_cache_configs step 5, kv_cache_planning.py:1468-1483@3b3ffc97). So a stage's memory is its own:
//
//   - weights: its layers'; the embedding on the first (stated, or inferred as a vocab x
//     hidden table); the head and drafter on the last, and the target's embedding there too
//     where the engine builds it there for the drafter (plan.DraftPolicy.TargetEmbedOnLastStage;
//     vLLM's spec_decode_needs_target_embed, vllm/model_executor/models/utils.py:959-972@3b3ffc97);
//   - EPLB's redundant replicas, over its own MoE layers;
//   - activation: every stage runs the profile forward at max_num_batched_tokens; only the
//     last runs the dummy sampler (vllm/v1/worker/gpu/model_runner.py:1119-1125@3b3ffc97);
//   - KV a token: its own layers' growing caches, the drafter's on the last.
//
// The binding stage is the one whose pool holds the fewest blocks: the memory left beside its
// fixed bytes over its KV a block. The budget is the part's memory times the deployment's
// gpu_memory_utilization (requested_memory, vllm/v1/worker/gpu_worker.py:574-579@3b3ffc97),
// and where stages trade fixed bytes against KV a token the binding one depends on it, so the
// stages are compared at the deployment's value. The kernel resolves no default (SUB-6): a
// block that states none is refused, since the default belongs to the engine (vLLM's is
// blis-vllm's, and SGLang's mem_fraction_static is a different setting). An engine model that sizes each stage's
// pool at its own budget reads PipelineStageMemory.
func (k *Kernel) liftPipelineMemory() error {
	embedding := k.embeddingResidentBytes(k.graph)
	targetEmbedOnLast := k.speculating && k.low.Drafts.TargetEmbedOnLastStage && len(k.stages) > 1
	for i := range k.stages {
		st := &k.stages[i]
		m := stageMemory{layers: st.layers, kv: st.kv, drafter: st.last, caches: st.caches}
		for j, l := range st.layers {
			m.weights += float64(l.Count) * k.residentBytes(l)
			m.layerPerToken += st.kv[j].perToken * float64(l.Count)
			if st.kv[j].window == 0 {
				m.kvPerToken += st.kv[j].perToken * float64(l.Count)
			}
		}
		m.eplbRedundant = k.eplbRedundantBytes(st.layers)
		if st.first || (st.last && targetEmbedOnLast) {
			m.weights += embedding
		}
		if st.last {
			m.weights += k.residentBytes(k.plan.Head) + k.draftResidentBytes()
			if k.speculating {
				m.kvPerToken += k.draftKVBytesPerToken
				m.layerPerToken += k.draftLayerBytesPerToken()
			}
		}
		st.memory = m
	}
	return k.bindStage()
}

// bindStage picks the binding pipeline stage from the stages' memory (liftPipelineMemory). It
// refuses a plan whose gpu_memory_utilization is zero: the kernel applies no engine default.
func (k *Kernel) bindStage() error {
	util := k.low.MemoryFraction
	if util <= 0 {
		return fmt.Errorf("pipeline parallelism (pp %d) needs the deployment's "+
			"gpu_memory_utilization to compare the stages' KV pools, and the plan states %v (0 is "+
			"unstated); the cost model resolves no default (SUB-6), the engine does: the "+
			"engine repository resolves its own default into the plan (blis-vllm resolves "+
			"vLLM's) before it builds the kernel", max(k.layout.PP, 1), util)
	}
	part := k.chip.MemoryGiB * (1 << 30) * util
	best, binding := math.Inf(1), 0
	for i := range k.stages {
		st := &k.stages[i]
		act := k.activationBytes(k.graph, st.last)
		st.memory.activation = act
		other := act + float64(k.captureBytes) + float64(k.deepEPBufferBytes(k.graph))
		left := part - st.memory.weights - other
		tokens := math.Inf(1)
		// The growing caches a graph states cost the stage per block, as its pool prices them.
		per := st.memory.kvPerToken +
			k.variableBytesOf(st.memory.caches, k.blockSize)/float64(max(k.blockSize, 1))
		if per > 0 {
			tokens = left / per
		} else if left < 0 {
			tokens = left
		}
		// Ties go to the stage with more fixed bytes, which a smaller budget binds first.
		if tokens < best || (tokens == best && st.memory.weights > k.stages[binding].memory.weights) {
			best, binding = tokens, i
		}
	}
	if math.IsInf(best, 1) {
		// No stage holds growing KV (an all-window or recurrent model): the stage with the
		// most fixed bytes binds.
		for i := range k.stages {
			if k.stages[i].memory.weights > k.stages[binding].memory.weights {
				binding = i
			}
		}
	}
	k.ppKVStage = binding
	k.ppKVBytesPerToken = k.stages[binding].memory.kvPerToken
	k.assume("pipeline_binding_stage", strconv.Itoa(binding),
		"FixedBytes and the sequence sizes are this pipeline rank's: of the stages' pools, "+
			"each its own budget at the deployment's gpu_memory_utilization less its own fixed "+
			"bytes over its own KV a token, it holds the fewest tokens "+
			"(get_kv_cache_configs, vllm/v1/core/kv_cache_planning.py:1450-1483@3b3ffc97); "+
			"PipelineStageMemory reports every stage")
	return nil
}

// StageMemory is one pipeline rank's memory: what the rank holds outside its KV pool, and
// what a block of its KV pool costs. It is what an engine model sizing each stage's pool
// separately reads, as vLLM sizes each worker's (get_kv_cache_configs, vllm/v1/core/
// kv_cache_planning.py:1355-1497@3b3ffc97): a stage's pool is (budget - Fixed.Total()) over PerBlockBytes, and the
// engine keeps the smallest.
type StageMemory struct {
	// Fixed is the stage rank's request-independent occupancy, as FixedBytes reports the
	// binding rank's.
	Fixed kernel.MemoryBreakdown
	// PerBlockBytes is one block of the rank's growing KV, page-quantized: SequenceVariableBytes
	// of one block on that rank.
	PerBlockBytes int64
	// LayerPageBytes is one block of every KV layer the rank holds whose cache the kernel
	// infers, window rings included (KVLayerPageBytes on that rank).
	LayerPageBytes int64
	// Binding is whether this is the rank FixedBytes and the sequence sizes describe.
	Binding bool
}

// PipelineStageMemory returns every pipeline rank's memory, in stage order; nil at pp 1,
// where FixedBytes and SequenceVariableBytes are the one rank's.
//
// FixedBytes and the sequence sizes describe the binding rank -- the stage whose memory
// beside its fixed bytes holds the fewest tokens of its KV -- so a consumer that sizes one
// pool from them gets vLLM's pool wherever the binding stage's per-block bytes are the
// largest. One that sizes each stage separately, as vLLM does, reads this.
func (k *Kernel) PipelineStageMemory() []StageMemory {
	if len(k.stages) == 0 {
		return nil
	}
	out := make([]StageMemory, len(k.stages))
	for i := range k.stages {
		m := k.stages[i].memory
		out[i] = StageMemory{
			Fixed: kernel.MemoryBreakdown{
				Weights:        int64(m.weights - m.eplbRedundant),
				ActivationPeak: int64(m.activation),
				CUDAGraph:      k.captureBytes,
				EPLBRedundant:  int64(m.eplbRedundant),
				CommBuffers:    k.deepEPBufferBytes(k.graph),
			},
			PerBlockBytes: k.pagedKVBytes(k.blockSize, m.kvPerToken) +
				int64(k.variableBytesOf(m.caches, k.blockSize)),
			LayerPageBytes: k.pagedKVBytes(k.blockSize, m.layerPerToken) +
				int64(k.variableBytesOf(m.caches, k.blockSize)),
			Binding: i == k.ppKVStage,
		}
	}
	return out
}

// priceStage prices a stage's layers for a step: on the step's shape, or where the step states a
// tail (Batch.TailFrom), the stage's layers before it on that shape and the rest on the tail's.
func (k *Kernel) priceStage(st *pipelineStage, b kernel.Batch, s *stepShape,
	per *acct) float64 {
	tb, ok := k.tailBatchOf(b)
	if !ok {
		return k.priceLayers(st.layers, st.fits, st.kv, s, per)
	}
	ts := k.shapeOf(tb)
	return k.priceSplit(st.lo, st.hi, b.TailFrom, s, &ts, per)
}

// stageSpans are the layers [start, end) each pipeline stage holds, as the plan states them
// (Plan.Stages): the engine partitions the layers, and the cost model refuses a plan whose stages
// are not pp consecutive ranges that cover the stack (SUB-6).
func (k *Kernel) stageSpans(layers, pp int) ([][2]int, error) {
	st := k.low.Stages
	if len(st) != pp {
		return nil, fmt.Errorf("pipeline parallelism %d needs the plan to state %d stages "+
			"(Plan.Stages) and it states %d; the engine partitions the layers (SUB-6)", pp, pp, len(st))
	}
	out := make([][2]int, pp)
	next := 0
	for i, s := range st {
		if s.Start != next || s.End < s.Start {
			return nil, fmt.Errorf("Plan.Stages[%d] holds layers [%d, %d), where the stages must "+
				"be consecutive ranges and this one starts at %d", i, s.Start, s.End, next)
		}
		out[i] = [2]int{s.Start, s.End}
		next = s.End
	}
	if next != layers {
		return nil, fmt.Errorf("Plan.Stages cover %d layers and the model's stack has %d", next, layers)
	}
	return out, nil
}
