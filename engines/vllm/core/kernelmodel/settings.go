// Moved from inference-sim/sim/kernelmodel/settings.go at ca532abca209af41425c007974a5f3ef336f5981.

package kernelmodel

import (
	"fmt"

	sim "github.com/inference-sim/inference-sim/engines/vllm/core/runconfig"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
)

// Settings is everything a simulator sizes one engine from, every value answered by the
// kernel for the pool it prices. It exists so no consumer re-derives any of it: the KV
// budget comes from the kernel's memory methods, the admission caps and the engine knobs
// from the pool the kernel resolved, the data-parallel width from its resolution.
//
// Values are PER DATA-PARALLEL RANK -- one vLLM EngineCore. A simulator that runs each rank
// as its own replica uses them as they are; one that models the ranks as a single aggregate
// instance multiplies the caps by DataParallel and takes AggregateKVBlocks.
type Settings struct {
	// KVBlocks is one rank's usable KV blocks; AggregateKVBlocks is the budget of all ranks
	// together for an MoE model, and equal to KVBlocks for a dense one, as KVBudget.TotalBlocks
	// reports it (see KVBudget.DPScaled).
	KVBlocks          int64
	AggregateKVBlocks int64
	// KVBytesPerBlock is the kernel's per-sequence KV cost of one block, already
	// page-quantized and sharded by the parallel layout.
	KVBytesPerBlock int64
	// SequenceState is each resident sequence's bounded state in pool blocks, step by step
	// (#1941): Hold is the kernel's SequenceBoundedBytesAt in whole blocks, Gate the admission
	// gate's min(cdiv(tokens), cap). Zero value for a model with no bounded per-sequence state.
	// The byte and block figures beside it are the admission cap and the steady decode hold,
	// for the log and the capacity figure.
	SequenceState           sim.KVSequenceState
	SequenceAdmissionBlocks int64
	SequenceAdmissionBytes  int64
	SequenceSteadyBlocks    int64
	SequenceSteadyBytes     int64

	BlockSize           int
	MaxNumSeqs          int
	MaxNumBatchedTokens int
	// MaxModelLen is the window the engine serves (see resolvedMaxModelLen), or 0 when
	// neither the deployment nor the model graph states one.
	MaxModelLen int
	// MaxModelLenFrom says which of the three resolutions gave MaxModelLen.
	MaxModelLenFrom string
	DataParallel    int

	PrefixCachingDisabled bool

	// SpeculativeTokens and SpeculativeMethod are the pool's draft configuration; zero and
	// empty when it does not speculate. Acceptance is not here: it is a property of the
	// workload against the draft model, not of the deployment.
	SpeculativeTokens int
	SpeculativeMethod string
}

// Settings answers the simulator's sizing questions for this model's pool.
func (m *Model) Settings() (Settings, error) { return m.SettingsReserving(0) }

// SettingsCheckedByGroups is Settings for an engine that runs vLLM's own start-up check over
// the model's KV cache groups itself, as blis-vllm's engine does (checkKVLayersFit,
// core/vllm/kvlayers.go; get_kv_cache_configs,
// vllm/v1/core/kv_cache_planning.py:1426-1447@3b3ffc97). The check here charges every layer's KV at full context, which is the
// compatibility engine's single full-attention group; on a hybrid model -- Muse Spark's 46
// sliding-window layers of 62 -- it refuses a pool vLLM starts, so a group-aware caller skips it.
// A model with no KV groups to check keeps it.
func (m *Model) SettingsCheckedByGroups() (Settings, error) {
	return m.SettingsCheckedByGroupsReserving(0)
}

// SettingsCheckedByGroupsReserving is SettingsCheckedByGroups with reservedBytes of each rank's
// HBM set aside before the KV budget is sized (see KVBudgetReserving).
func (m *Model) SettingsCheckedByGroupsReserving(reservedBytes int64) (Settings, error) {
	runs, err := m.KVLayers()
	if err != nil {
		return Settings{}, err
	}
	return m.settings(reservedBytes, len(runs) == 0)
}

// SettingsReserving is Settings with reservedBytes of each rank's HBM set aside before the KV
// budget is sized (see KVBudgetReserving).
func (m *Model) SettingsReserving(reservedBytes int64) (Settings, error) {
	return m.settings(reservedBytes, true)
}

func (m *Model) settings(reservedBytes int64, startupCheck bool) (Settings, error) {
	e, err := m.Engine()
	if err != nil {
		return Settings{}, err
	}
	// A group-aware engine (startupCheck off) sizes an all-bounded model's pool from its groups'
	// pages (kvBudget).
	b, err := m.kvBudget(reservedBytes, !startupCheck)
	if err != nil {
		return Settings{}, err
	}
	d := m.Deployment()
	s := Settings{
		KVBlocks:                b.PerRankBlocks,
		AggregateKVBlocks:       b.TotalBlocks,
		KVBytesPerBlock:         b.PerBlockBytes,
		SequenceAdmissionBlocks: b.SequenceAdmissionBlocks,
		SequenceAdmissionBytes:  b.SequenceAdmissionBytes,
		SequenceSteadyBlocks:    b.SequenceSteadyBlocks,
		SequenceSteadyBytes:     b.SequenceSteadyBytes,
		SequenceState:           m.sequenceState(b),
		BlockSize:               e.BlockSize,
		MaxNumSeqs:              e.MaxNumSeqs,
		MaxNumBatchedTokens:     e.MaxNumBatchedTokens,
		DataParallel:            m.DataParallelWidth(),
		PrefixCachingDisabled:   d.PrefixCachingDisabled,
	}
	if sp := e.Speculative; sp != nil && sp.NumSpecTokens > 0 {
		s.SpeculativeTokens, s.SpeculativeMethod = sp.NumSpecTokens, sp.Method
	}
	need := m.requestBlocks(s.SequenceState, b.PerBlockBytes)
	s.MaxModelLen, s.MaxModelLenFrom = m.resolvedMaxModelLen(e.MaxModelLen,
		estimateMaxModelLen(need, checkBlocks(b), m.id.defaultWindow))
	if e.MaxModelLen.Auto() && s.MaxModelLen == 0 && m.id.defaultWindow > 0 {
		// _auto_fit_max_model_len's refusal (vllm/v1/core/kv_cache_planning.py:1208-1220@3b3ffc97).
		return Settings{}, fmt.Errorf("kernelmodel: %s", autoFitMessage(m.KVMemoryHint()))
	}
	if !startupCheck {
		return s, nil
	}
	if err := checkEnoughKVCacheMemory(b, need, s.MaxModelLen, m.KVMemoryHint()); err != nil {
		return Settings{}, err
	}
	return s, nil
}

// requestBlocks is the pool blocks one request of tokens tokens needs at most: its full-attention
// pages and each bounded group at its admission cap (Gate). It is vLLM's
// _max_memory_usage_bytes_from_groups over bytes_per_block
// (vllm/v1/core/kv_cache_planning.py:1085-1110@3b3ffc97): every group claims its own blocks from the shared pool.
func (m *Model) requestBlocks(st sim.KVSequenceState, perBlock int64) func(tokens int) int64 {
	return func(tokens int) int64 {
		n := (m.k.SequenceVariableBytes(tokens) + perBlock - 1) / perBlock
		if st.Gate != nil {
			n += st.Gate(int64(tokens))
		}
		return n
	}
}

// checkBlocks is the pool blocks the start-up check plans against: the rank's pool less the
// null block BlockPool permanently holds back
// (kv_cache_planning.py:114-138, 1426-1436@3b3ffc97). vLLM compares bytes, needed =
// bytes_per_block x blocks <= available - bytes_per_block, which in whole blocks is
// blocks <= floor(available / bytes_per_block) - 1.
func checkBlocks(b KVBudget) int64 { return b.PerRankBlocks - 1 }

// estimateMaxModelLen is the longest window whose one request fits avail blocks, at most
// window: vLLM's binary search (_estimate_max_model_len_from_groups,
// kv_cache_planning.py:1113-1159@3b3ffc97); 0 when one token does not fit.
func estimateMaxModelLen(need func(int) int64, avail int64, window int) int {
	if window <= 0 || need(1) > avail {
		return 0
	}
	lo, hi, best := 1, window, 1
	for lo <= hi {
		mid := lo + (hi-lo)/2
		if need(mid) <= avail {
			best, lo = mid, mid+1
		} else {
			hi = mid - 1
		}
	}
	return best
}

// autoFitMessage is _auto_fit_max_model_len's refusal when not one token fits
// (vllm/v1/core/kv_cache_planning.py:1208-1220@3b3ffc97), word for word.
func autoFitMessage(h kv.MemoryHint) string {
	hint := h.String()
	if h.AfterWarmup {
		hint = "CUDA graph capture and warmup left no memory for the KV cache. Increase " +
			"`gpu_memory_utilization`, reduce the memory CUDA graphs take (fewer or smaller capture sizes " +
			"in the compilation config), or use more GPUs."
	}
	return "Cannot auto-fit max_model_len: not enough GPU memory available to serve even a single token. " + hint
}

// checkEnoughKVCacheMemory refuses an engine whose KV cache cannot hold one request of
// max_model_len tokens, as vLLM refuses to start it (_check_enough_kv_cache_memory,
// vllm/v1/core/kv_cache_planning.py:99-138@3b3ffc97, applied per worker at :1444-1447). The
// messages are vLLM's word for word (kv.NoMemoryMessage, kv.TooSmallMessage), with the hint h.
func checkEnoughKVCacheMemory(b KVBudget, need func(int) int64, maxModelLen int, h kv.MemoryHint) error {
	avail := checkBlocks(b)
	if avail <= 0 {
		return fmt.Errorf("kernelmodel: %s", kv.NoMemoryMessage(h))
	}
	if maxModelLen <= 0 {
		return nil // no window: requireWindowFits refuses it, naming the scenario
	}
	needed := need(maxModelLen)
	if needed <= avail {
		return nil
	}
	estimated := estimateMaxModelLen(need, avail, maxModelLen)
	return fmt.Errorf("kernelmodel: %s", kv.TooSmallMessage(maxModelLen, needed*b.PerBlockBytes,
		b.AllocatableBytes-b.PerBlockBytes, estimated, h))
}

// sequenceState is the KV store's view of the kernel's bounded per-sequence state (#1941),
// nil-valued when the kernel reports none, which keeps such models byte-identical.
//
// Hold is SequenceBoundedBytesAt(computed, inFlight) in whole pool blocks: what vLLM's
// allocate_slots holds for the scheduled tokens after remove_skipped_blocks frees what the
// window has passed (single_type_kv_cache_manager.py:287-345, 816-854, 1311-1343@3b3ffc97),
// settling at SequenceFixedBytes while decoding. Gate is vLLM's full_sequence_must_fit check
// with apply_admission_cap (kv_cache_manager.py:580-602@3b3ffc97,
// single_type_kv_cache_manager.py:326-339, 1101-1127@3b3ffc97): each window group at
// min(cdiv(tokens), max_admission_blocks_per_request), which for the stated rings is min(SequenceBoundedBytesAt(0, tokens), SequenceAdmissionBytes).
func (m *Model) sequenceState(b KVBudget) sim.KVSequenceState {
	if b.SequenceAdmissionBytes == 0 {
		return sim.KVSequenceState{}
	}
	state, _ := m.boundedState() // KVBudget refused a kernel that lists no rings
	per := b.PerBlockBytes
	blocks := func(bytes int64) int64 { return (bytes + per - 1) / per }
	return sim.KVSequenceState{
		Hold: func(computed, inFlight int64) int64 {
			return blocks(state.BytesAt(int(computed), int(inFlight)))
		},
		Gate: func(tokens int64) int64 {
			return blocks(min(state.BytesAt(0, int(tokens)), b.SequenceAdmissionBytes))
		},
	}
}

// resolvedMaxModelLen is the window the pinned vLLM starts the engine with:
//
//   - a stated count is the window;
//   - unstated, the window derived from the model configuration, which the graph states as
//     its context window (vllm/config/model.py _get_and_verify_max_len, :2833@3b3ffc97);
//   - auto, that derived window shrunk to the longest one request of which a rank's KV cache
//     holds, fitTokens (estimateMaxModelLen; _auto_fit_max_model_len,
//     vllm/v1/core/kv_cache_planning.py:1162-1220@3b3ffc97, fed the pool less the null block at
//     :1426-1441). The kernel takes auto at the
//     derived cap because it cannot see the KV budget; the simulator can, so it applies the fit.
//
// A window one rank cannot hold is not refused here; checkEnoughKVCacheMemory refuses it.
func (m *Model) resolvedMaxModelLen(stated engineconfig.MaxModelLen, fitTokens int) (int, string) {
	if n, ok := stated.Stated(); ok {
		return n, "stated"
	}
	w := m.id.defaultWindow
	if !stated.Auto() {
		return w, "unstated: the model graph's context window"
	}
	if w > fitTokens {
		return fitTokens, "auto: fitted to one rank's KV cache"
	}
	return w, "auto: the model graph's context window, which one rank's KV cache holds"
}
