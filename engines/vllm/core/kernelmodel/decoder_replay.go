// Original to blis-vllm.

package kernelmodel

import (
	"fmt"
	"math/bits"
	"slices"
	"sort"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	latencykernel "github.com/inference-sim/inference-sim/substrate/kernel"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/lower"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
)

// Decoder-side SWA bounded replay: the rows the layers after the last KV-producing layer run.
//
// DeepSeek-V4.1 at the pinned vLLM (3b3ffc97) writes the KV of every row in layers 0 to 20, then
// runs layer 20 and the layers after it, which own only sliding-window KV, on each request's
// trailing scheduled tokens (vllm/models/deepseek_v41/nvidia/model.py:1073-1115,1579-1611@3b3ffc97,
// vllm/models/deepseek_v41/decoder_replay_layers.py:1-14@3b3ffc97,
// vllm/models/deepseek_v41/nvidia/model_state.py:528-660@3b3ffc97). The latency kernel prices every
// layer on the scheduled tokens unless the batch states a tail (kernel.Batch.TailFrom,
// ReqShape.TailRows, TailPadTokens); this file is where the engine states it, from vLLM's own rules:
//
//   - The model has the mechanism when it is DeepSeek-V4.1 and its SWA bounded replay resolved on
//     (Model.PrefixHit: the V2 model runner, not switched off). The decoder side adds its own
//     conditions (deepseek_v41/nvidia/model.py:1078-1083@3b3ffc97 and _decoder_replay_supported, model.py:1579-1611@3b3ffc97):
//     the stage that holds the last KV layer holds every layer after it, no model sequence
//     parallelism or micro-batching, no Engram layer at or after the cut, a drafter, if any, with
//     a window no wider than the target's and only sliding-attention layers, and no LoRA (vLLM
//     a5d8174ea0 added the lora_config condition).
//   - A step builds a replay batch when the model runner runs it with no graph, or in a piecewise
//     graph padded to decoder_replay_trim_threshold tokens or more (model_state.py:543-551@3b3ffc97); a full
//     graph, or a small piecewise one, keeps the whole batch. Each request then keeps its rows
//     from its KV floor on (model_state.py:580-599@3b3ffc97): a decode or verify row keeps all of
//     its tokens, and a prefill chunk its last min(scheduled, window). With the far-chunk rule on
//     (vLLM b389f03ff6, vLLM PR 65524; _skip_tail_min_remaining, model_state.py:169-208@3b3ffc97),
//     a prefill chunk keeps only rows in its prompt's last max_cudagraph_capture_size + 2 x window
//     tokens, and at least its last row: a chunk ending before that tail replays one row. An eager
//     step builds the batch only when a prefill trims a row or reads a raised floor
//     (model_state.py:600-609@3b3ffc97).
//   - The trimmed batch runs in a piecewise graph of its own, padded to the smallest size of
//     decoder_replay_cudagraph_capture_sizes that holds it, when cudagraph_decoder_replay is on and
//     the batch fits one; otherwise eager, at its own size
//     (vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py:22-52@3b3ffc97,
//     model_state.py:621-631@3b3ffc97).
//
// What it does not price: layer 20's KV write for the rows outside the window (the kernel prices
// layer 20 wholly on the kept rows), the launch overhead of the replay graph against eager, a
// request that asks for prompt logprobs or a pool that returns routed experts (it keeps every row,
// model_state.py:328-338@3b3ffc97), a piecewise step at the threshold that trims no row (vLLM
// still runs its replay batch), and the
// cross-rank agreement of the data-parallel replay batch (every rank trims its own tail, rather
// than the all-reduced batch sized to the largest rank, model_state.py:613-631@3b3ffc97). Under
// DP vLLM runs the replay on every rank if any does, so a data-parallel pool prices it too
// (StepTimesAcrossDPOfStep).
//
// Under prefill context parallelism (vLLM fa75d3456d) the rule is the global one
// (model_state.py:561-578@3b3ffc97): a trimmed request keeps its last min(scheduled, window)
// tokens of the whole query, with no far-chunk rule, and every rank pads its replay batch to the
// global kept count, num_padded, the replay graph's size when one holds it. A rank builds the
// batch when num_padded is below its own tokens. The rank priced is the busiest one, as the
// kernel prices a PCP step (pcpLocalRows); its own kept rows and the pad make up num_padded.
// vLLM refuses a window under 2 x pcp at startup (model_state.py:265-269@3b3ffc97).
// The lowering admits V4.1 PCP where the pin does (core/lowering refuseV4PCP); a pool with prefix
// caching and bounded replay off is refused here, as vLLM refuses it (model.py:874-885@3b3ffc97).

const (
	// decoderReplayTrimThreshold is CompilationConfig.decoder_replay_trim_threshold's default
	// (vllm/config/compilation.py:711@3b3ffc97). The engine block has no key for it, so it is
	// always the default.
	decoderReplayTrimThreshold = 768
)

// captureSizer is the kernel's report of the capture sizes it prices from (kernel CaptureSizes).
type captureSizer interface {
	graphResolver
	CaptureSizes() []int
}

// decoderReplay is a pool's decoder-side bounded replay as it resolved. A nil one runs none.
type decoderReplay struct {
	// from is the position, in the model's layer stack, of the last layer that owns a compressed KV
	// cache (kv_source_layer_ids' last): the first layer the trimmed batch runs.
	from int
	// window is the sliding window in tokens: the rows each request keeps.
	window int
	// otherMode is the graph mode a step that is not a uniform decode runs under ("FULL",
	// "PIECEWISE" or "NONE"), ceiling the largest step a graph covers and sizes the captured sizes.
	otherMode string
	ceiling   int
	sizes     []int
	// replaySizes are the trimmed batch's graph sizes, ascending; empty when it runs no graph.
	replaySizes []int
	// tailRemain is _skip_tail_min_remaining: how many of a prompt's last tokens a prefill chunk
	// replays, the rest of a far chunk replaying one row; 0 when the rule is off.
	tailRemain int
	// pcp and dcp are the pool's prefill and decode context-parallel widths.
	pcp, dcp int
}

// decoderReplayOf resolves the pool's decoder replay, or the reason it does not run. A pool whose
// model class has no such mechanism returns neither. A stated decoder_replay_cudagraph_capture_sizes
// that vLLM refuses at startup is an error.
func (m *Model) decoderReplayOf(release string, rl sequenceParallelRules, pl poolShape, cuda captureSizer) (*decoderReplay, string, error) {
	g := m.graph
	if g == nil || g.Global.Architecture != enginefacts.ArchDeepseekV41 || release != vllm.Version {
		return nil, "", nil
	}
	e := m.engine
	hit := m.PrefixHit(nil)
	if pl.pcp > 1 && (e.EnablePrefixCaching == nil || *e.EnablePrefixCaching) && hit.BoundedReplay != nil && !*hit.BoundedReplay {
		return nil, "", fmt.Errorf("kernelmodel: prefill context parallelism %d with prefix caching and SWA bounded replay off (%s): "+
			"\"Prefix caching requires SWA bounded replay\" under DeepSeek-V4.1 PCP (vllm/models/deepseek_v41/nvidia/model.py:874-885@3b3ffc97)",
			pl.pcp, hit.BoundedReplayFrom)
	}
	switch {
	case hit.BoundedReplay == nil || !*hit.BoundedReplay:
		return nil, "SWA bounded replay is off (" + hit.BoundedReplayFrom + ")", nil
	case pl.pp > 1:
		return nil, "pipeline parallelism: the stage holding the last KV layer must hold every layer after it", nil
	case e.DBO != nil && e.DBO.Enabled:
		return nil, "micro-batching", nil
	case e.MaxLoRAs > 0:
		return nil, "LoRA is enabled (model.py:1083@3b3ffc97)", nil
	case rl != nil && rl.ModelSequenceParallel(g.Global.Architecture, pl.parallel, e.MoEBackend):
		return nil, "the model's own sequence parallelism", nil
	}
	from, ok := lastKVLayer(g)
	if !ok || from >= g.Stack.Layers()-1 {
		return nil, "no layer follows the last KV layer", nil
	}
	if engram(g, from) {
		return nil, "an Engram layer sits at or after the last KV layer", nil
	}
	if why := drafterOutsideWindow(g, e, m.id.prefix.window); why != "" {
		return nil, why, nil
	}
	if err := pcpReplayWindow(m.id.prefix.window, pl.pcp); err != nil {
		return nil, "", err
	}
	d := &decoderReplay{from: from, window: m.id.prefix.window, pcp: pl.pcp, dcp: pl.dcp}
	d.ceiling, d.sizes = cuda.CaptureTokens(), cuda.CaptureSizes()
	_, other := cuda.GraphModes()
	d.otherMode = strings.ToUpper(other)
	maxGraphTokens := d.ceiling
	if decodeMode, _ := cuda.GraphModes(); strings.ToUpper(decodeMode) == "NONE" && d.otherMode == "NONE" {
		maxGraphTokens = 0 // cudagraph_mode NONE
	}
	d.tailRemain = skipTailMinRemaining(e, d.window, maxGraphTokens, m.resolved.engine.MaxNumSeqs, m.resolved.engine.MaxNumBatchedTokens)
	// cudagraph_decoder_replay is on (the block has no key to turn it off), and needs piecewise
	// graphs and the breakable capture V4.1 defaults to (model_state.py:297-321@3b3ffc97).
	if strings.Contains(d.otherMode, "PIECEWISE") {
		sizes, err := replayGraphSizes(e, d.window, d.ceiling, m.resolved.engine.MaxNumSeqs)
		if err != nil {
			return nil, "", err
		}
		d.replaySizes = sizes
	}
	return d, "", nil
}

// poolShape is the parallel layout the replay conditions read.
type poolShape struct {
	pp, dp, pcp, dcp int
	parallel         deployment.Parallelism
}

// sequenceParallelRules is the release rules' answer to whether the model's own sequence
// parallelism is on (EngineRules.ModelSequenceParallel).
type sequenceParallelRules interface {
	ModelSequenceParallel(architecture string, pl deployment.Parallelism, moeBackend string) bool
}

// lastKVLayer is the position in the stack of the last layer whose kind owns a compressed KV cache:
// max(config.kv_source_layer_ids), the layer that writes every row's KV before the layers that
// read it (model.py:1078@3b3ffc97).
func lastKVLayer(g *model.Graph) (int, bool) {
	owns := map[string]bool{}
	for _, lk := range g.LayerKinds {
		for _, n := range lk.Nodes {
			for _, c := range n.Caches {
				if c.Owned && c.Kind == model.CacheKV {
					owns[lk.ID] = true
				}
			}
		}
	}
	last := -1
	for i, id := range g.Stack.Expand() {
		if owns[id] {
			last = i
		}
	}
	return last, last >= 0
}

// engram reports whether a layer at or after from is an Engram layer (model.py:1598@3b3ffc97).
func engram(g *model.Graph, from int) bool {
	has := map[string]bool{}
	for _, lk := range g.LayerKinds {
		for _, n := range lk.Nodes {
			if strings.HasPrefix(n.Role, "engram") {
				has[lk.ID] = true
			}
		}
	}
	for i, id := range g.Stack.Expand() {
		if i >= from && has[id] {
			return true
		}
	}
	return false
}

// drafterOutsideWindow says why a drafter reads hidden states outside the target's window, or "":
// a drafter whose layers are not all sliding-window attention, or whose window is wider
// (model.py:1600-1608@3b3ffc97). A named drafter checkpoint is not described by this graph, so it is
// taken as outside the window rather than guessed.
func drafterOutsideWindow(g *model.Graph, e engineconfig.Engine, window int) string {
	sp := e.Speculative
	if sp == nil || sp.NumSpecTokens == 0 {
		return ""
	}
	if sp.DraftModel != "" {
		return "a named drafter (" + sp.DraftModel + "), whose window and layer types this graph does not state"
	}
	if g.Speculator == nil {
		return ""
	}
	kinds := map[string]model.LayerKind{}
	for _, lk := range g.LayerKinds {
		kinds[lk.ID] = lk
	}
	for _, id := range g.Speculator.Stack.Expand() {
		for _, n := range kinds[id].Nodes {
			for _, c := range n.Caches {
				if !c.Owned {
					continue
				}
				if c.Kind != model.CacheWindow || c.Window > window {
					return fmt.Sprintf("the drafter's layer kind %s keeps a %s cache of window %d, outside the target's %d-token window",
						id, c.Kind, c.Window, window)
				}
			}
		}
	}
	return ""
}

// replayGraphSizes are the trimmed batch's graph sizes: the stated ones, or, unstated, multiples
// of the window up to min(max_cudagraph_capture_size, max_num_seqs x window), stepping by 1/8 of
// the power-of-two interval once wider than 16 windows, plus the powers of two below
// min(window, that bound), which a prefill chunk far from its prompt's end replays on
// (vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py:29-44@3b3ffc97). A size above
// max_num_batched_tokens is vLLM's startup error (:45-49).
func replayGraphSizes(e engineconfig.Engine, window, ceiling, maxNumSeqs int) ([]int, error) {
	sizes := slices.Clone(e.DecoderReplayCUDAGraphCaptureSizes)
	if len(sizes) == 0 {
		bound := min(ceiling, maxNumSeqs*window)
		sizes = []int{bound}
		for s := window; s < bound; s += max(window, 1<<max(bits.Len(uint(s))-4, 0)) {
			sizes = append(sizes, s)
		}
		small := min(window, bound)
		for p := 1; p < small; p <<= 1 {
			sizes = append(sizes, p)
		}
	}
	sort.Ints(sizes)
	sizes = slices.Compact(sizes)
	if mnbt := e.MaxNumBatchedTokens; mnbt > 0 && sizes[len(sizes)-1] > mnbt {
		return nil, fmt.Errorf("decoder_replay_cudagraph_capture_sizes must not exceed max_num_batched_tokens "+
			"(%d): vLLM refuses a size of %d at startup (vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py:45-49@3b3ffc97)",
			mnbt, sizes[len(sizes)-1])
	}
	return sizes, nil
}

// skipTailMinRemaining is _skip_tail_min_remaining (model_state.py:169-208@3b3ffc97, vLLM
// b389f03ff6): how many of a prompt's last tokens a prefill chunk replays, or 0 when the rule is
// off. It is off under the priority policy, and when the smallest step that can cut a chunk short
// (the scheduled-token cap, less each request's drafting slots and, under adaptive verification,
// every draft) is no larger than maxGraphTokens + window; maxGraphTokens is
// max_cudagraph_capture_size, 0 when cudagraph_mode is NONE. DeepSeek-V4.1 takes no multimodal
// input (DeepseekV41LLMForCausalLM is not SupportsMultiModal, model.py:1865-1871@3b3ffc97), so that
// condition never holds here.
func skipTailMinRemaining(e engineconfig.Engine, window, maxGraphTokens, maxNumSeqs, mnbt int) int {
	if e.SchedulingPolicy == "priority" {
		return 0
	}
	draftSlots, droppedDrafts := 0, 0
	if sp := e.Speculative; sp != nil && sp.NumSpecTokens > 0 {
		draftSlots = lower.DraftingSlots(sp.Method)
		if adaptiveVerification(e) {
			droppedDrafts = sp.NumSpecTokens
		}
	}
	scheduled := e.MaxNumScheduledTokens
	if scheduled == 0 {
		scheduled = mnbt
	}
	minCutStep := min(scheduled, mnbt-maxNumSeqs*draftSlots) - maxNumSeqs*droppedDrafts
	if t := e.LongPrefillTokenThreshold; t > 0 {
		minCutStep = min(minCutStep, t)
	}
	if minCutStep <= maxGraphTokens+window {
		return 0
	}
	return maxGraphTokens + 2*window
}

// trims reports whether a step of tokens scheduled tokens builds a replay batch, and whether it
// must (forced): the model runner runs it with no graph (a mode with none for it, or more tokens
// than the largest captured size), when it builds one only if a prefill needs it; or in a
// piecewise graph padded to the trim threshold or more, when it always does
// (model_state.py:546-551@3b3ffc97).
func (d *decoderReplay) trims(tokens int) (trims, forced bool) {
	if d.otherMode == "NONE" || d.ceiling <= 0 || tokens > d.ceiling {
		return true, false
	}
	if !strings.Contains(d.otherMode, "PIECEWISE") {
		return false, false
	}
	padded := tokens
	if i := sort.SearchInts(d.sizes, tokens); i < len(d.sizes) {
		padded = d.sizes[i]
	}
	return padded >= decoderReplayTrimThreshold, true
}

// tail is the batch with the decoder replay it runs: TailFrom, each request's rows, and the rows
// the trimmed batch is padded with. The batch is returned unchanged when the step builds no replay
// batch, or the replay batch trims no row.
func (d *decoderReplay) tail(b kernel.Batch) kernel.Batch {
	if d == nil {
		return b
	}
	if d.pcp > 1 {
		return d.pcpTail(b)
	}
	trims, forced := d.trims(b.Tokens())
	if !trims {
		return b
	}
	kept, needs := d.keptRows(b)
	if !needs && !forced {
		return b
	}
	cut := false
	for i, r := range kept {
		cut = cut || r < b.Reqs[i].Scheduled
	}
	if !cut {
		return b
	}
	b.Reqs = slices.Clone(b.Reqs)
	rows := 0
	for i := range b.Reqs {
		if kept[i] < b.Reqs[i].Scheduled {
			b.Reqs[i].TailRows = kept[i]
		}
		rows += kept[i]
	}
	b.TailFrom = d.from
	if i := sort.SearchInts(d.replaySizes, rows); i < len(d.replaySizes) {
		b.TailPadTokens = d.replaySizes[i] - rows
	}
	return b
}

// pcpReplayWindow is vLLM's startup check that each trimmed request is represented on every
// prefill-context-parallel rank: a window of at least 2 x pcp
// (vllm/models/deepseek_v41/nvidia/model_state.py:265-269@3b3ffc97).
func pcpReplayWindow(window, pcp int) error {
	if pcp > 1 && window < 2*pcp {
		return fmt.Errorf("kernelmodel: decoder replay under prefill context parallelism %d needs a window of at least "+
			"2 x pcp, got %d: vLLM refuses it at startup (vllm/models/deepseek_v41/nvidia/model_state.py:265-269@3b3ffc97)",
			pcp, window)
	}
	return nil
}

// pcpTail is tail under prefill context parallelism (model_state.py:561-578,610-636@3b3ffc97):
// each request keeps its last min(scheduled, window) tokens of the global query, the replay batch
// is built when forced or when num_padded, the global kept count, is below the rank's tokens, and
// the busiest rank runs num_padded rows (padded to the replay graph's size when one holds it):
// its own kept rows, and the pad.
func (d *decoderReplay) pcpTail(b kernel.Batch) kernel.Batch {
	local := 0
	for _, r := range b.Reqs {
		local += d.pcpLocalRows(r.Scheduled, b.DecodeThreshold)
	}
	trims, forced := d.trims(local)
	if !trims {
		return b
	}
	numPadded, cut := 0, false
	kept := make([]int, len(b.Reqs))
	for i, r := range b.Reqs {
		kept[i] = min(r.Scheduled, d.window)
		numPadded += kept[i]
		cut = cut || kept[i] < r.Scheduled
	}
	if (!forced && numPadded >= local) || !cut {
		return b
	}
	b.Reqs = slices.Clone(b.Reqs)
	localKept := 0
	for i := range b.Reqs {
		if kept[i] < b.Reqs[i].Scheduled {
			b.Reqs[i].TailRows = kept[i]
		}
		localKept += d.pcpLocalRows(kept[i], b.DecodeThreshold)
	}
	b.TailFrom = d.from
	if i := sort.SearchInts(d.replaySizes, numPadded); i < len(d.replaySizes) {
		numPadded = d.replaySizes[i]
	}
	b.TailPadTokens = max(numPadded-localKept, 0)
	return b
}

// pcpLocalRows is how many of a request's rows the busiest prefill-context-parallel rank is
// priced on, as the kernel splits a step (substrate/kernel pcpLocalTokens): a decode (no more rows
// than the decode threshold) is not split; a prefill is cut into 2 x pcp chunks and rank r holds
// chunks r and 2 x pcp - 1 - r, or, under decode context parallelism, every rank holds it whole
// when a chunk comes out empty (vllm/v1/worker/gpu/pcp_manager.py:250-300@3b3ffc97). The kernel
// splits the tail's kept rows the same way, so pcpTail's pad is num_padded less this share: the
// rank is priced on num_padded rows, as vLLM runs it.
func (d *decoderReplay) pcpLocalRows(rows, decodeThreshold int) int {
	if rows <= decodeThreshold || rows <= 0 {
		return rows
	}
	n := 2 * d.pcp
	chunk := (rows + n - 1) / n
	if d.dcp > 1 && (n-1)*chunk >= rows {
		return rows
	}
	most := 0
	for rank := 0; rank < d.pcp; rank++ {
		local := 0
		for _, idx := range [...]int{rank, n - 1 - rank} {
			lo := min(idx*chunk, rows)
			local += min(lo+chunk, rows) - lo
		}
		most = max(most, local)
	}
	return most
}

// keptRows is each request's rows in the replay batch, and whether an eager step needs the batch
// at all: some prefill trims a row or reads a raised KV floor (model_state.py:580-609@3b3ffc97).
// A request's floor is its last window of positions when it schedules more than the window; a
// prefill's floor is then raised to its prompt's tail, at most to its last row, when the far-chunk
// rule is on. It keeps the rows from its floor on.
func (d *decoderReplay) keptRows(b kernel.Batch) ([]int, bool) {
	kept := make([]int, len(b.Reqs))
	needs := false
	for i, r := range b.Reqs {
		q, seq := r.Scheduled, r.Computed+r.Scheduled
		prefilling := r.Computed < r.PromptLen
		floor := 0
		if q > d.window {
			floor = seq - d.window
		}
		if d.tailRemain > 0 && prefilling {
			floor = min(max(floor, r.PromptLen-d.tailRemain), seq-1)
		}
		kept[i] = min(seq-floor, q)
		if prefilling && (kept[i] < q || floor > max(r.Computed-d.window+1, 0)) {
			needs = true
		}
	}
	return kept, needs
}

// resolveDecoderReplay resolves the pool's decoder replay and discloses it: what runs, or why a
// model that has the mechanism does not run it, or that a stated decoder_replay_cudagraph_capture_sizes
// has no effect because the model has no such layers.
func (m *Model) resolveDecoderReplay(in latencykernel.Inputs, pool deployment.Pool) error {
	sizes := m.engine.DecoderReplayCUDAGraphCaptureSizes
	cuda, ok := m.k.(captureSizer)
	if !ok {
		if len(sizes) > 0 {
			return fmt.Errorf("decoder_replay_cudagraph_capture_sizes is stated and the kernel (%T) does not report its capture sizes, so the replay graphs cannot be priced", m.k)
		}
		return nil
	}
	rl, _ := in.Rules.(sequenceParallelRules)
	pl := poolShape{pp: max(pool.Parallel.PP, 1), dp: max(pool.Parallel.DP, 1), pcp: max(pool.Parallel.PCP, 1), dcp: max(pool.Parallel.DCP, 1), parallel: pool.Parallel}
	d, why, err := m.decoderReplayOf(in.Scenario.EngineRelease(), rl, pl, cuda)
	if err != nil {
		return err
	}
	switch {
	case d != nil:
		m.replay = d
		note := fmt.Sprintf("layers %d to %d run on each request's last %d tokens in steps with no graph or a piecewise graph of %d or more tokens",
			d.from, in.Model.Stack.Layers()-1, d.window, decoderReplayTrimThreshold)
		if d.tailRemain > 0 {
			note += fmt.Sprintf("; a prefill chunk keeps only rows in its prompt's last %d tokens, at least one", d.tailRemain)
		}
		if len(d.replaySizes) > 0 {
			note += fmt.Sprintf("; the trimmed batch is padded to the replay graph sizes %v", d.replaySizes)
		} else {
			note += "; the trimmed batch runs eager at its own size"
		}
		m.assumed = append(m.assumed, "decoder_replay = on: "+note+" (vllm/models/deepseek_v41/nvidia/model_state.py:528-660@3b3ffc97); "+
			"layer "+fmt.Sprint(d.from)+"'s KV write for the other rows and the replay graph's launch saving are not priced")
	case why != "":
		m.assumed = append(m.assumed, "decoder_replay = off: "+why+"; every layer is priced on every scheduled token")
	case len(sizes) > 0:
		m.assumed = append(m.assumed, "decoder_replay_cudagraph_capture_sizes = "+fmt.Sprint(sizes)+
			": this model and release have no decoder replay layers, so vLLM does not read the key either")
	}
	return nil
}
