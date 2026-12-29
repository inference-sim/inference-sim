// Moved from blis-vllm/compat/engine at 6b1d026: the host report's records of what an engine
// did, which the driver fills from engine.Engine's results (phase 2c). Sources: Completion from
// engine_seams.go, PrefixLookup from batch_formation.go, EngineMetrics from engine_metrics.go,
// KVEvent from kv_store.go, the server series' block from server_series.go, the kernel
// provenance records from provenance.go, KVPrefixHit from config.go, and the scheduler and
// preemption policy names from scheduler.go.

package sim

import (
	"slices"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/metrics"
	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"
)

// completion is one finished request's report values, computed by the engine.
type Completion struct {
	Req          *Request
	TTFT         int64 // FirstTokenTime
	OutputTokens int   // emitted output tokens (>= 0)
	E2E          int64 // end-to-end latency in ticks
	ITL          float64
	Steps        int   // FinishedStepIdx - ScheduledStepIdx
	Clock        int64 // the clock at which the completion was processed
	Overhead     int64 // the post-decode overhead e2e includes
}

// PrefixLookup is one admission's prefix-cache lookup in prompt tokens, as vLLM
// counts it: recorded when a new request is admitted, not when a lookup is attempted
// (vllm/v1/core/sched/scheduler.py:1637-1641@3b3ffc97 "Record at admission so unscheduled lookups are
// not counted"), with queries = the request's tokens and hits = its locally computed prefix
// (vllm/v1/core/kv_cache_manager.py:304-313@3b3ffc97). A previously preempted request is kept out of
// these counts, as PrefixCacheStats keeps it in separate preempted_* fields
// (vllm/v1/metrics/stats.py:139-156@3b3ffc97). Hits partitions the tokens the device and
// connector supplied, including external hits for which the connector named no tier.
type PrefixLookup struct {
	QueryTokens int64
	Hits        metrics.CacheHits
}

// PromptCounters holds cumulative token counts for one model server. A lookup
// advances the prefix counters and CachedBySource at admission. LocalCompute,
// LocalCacheHit, ExternalKVTransfer and Cached advance with the first output,
// which can be several steps later for a chunked prefill.
type PromptCounters struct {
	// Available distinguishes an engine that publishes zeros from one that
	// does not publish these counters.
	Available                           bool
	PrefixCacheQueries, PrefixCacheHits int64
	CachedBySource                      metrics.CacheHits
	LocalCompute, LocalCacheHit         int64
	ExternalKVTransfer, Cached          int64
}

// EngineMetrics is the state a model server publishes on its Prometheus endpoint, as vLLM's
// PrometheusStatLogger records it from the SchedulerStats of one engine step
// (vllm/v1/core/sched/scheduler.py make_stats, vllm/v1/metrics/loggers.py record).
//
// The values describe the engine at the end of the step, and they become visible to a scraper
// only when that step ends: a scrape that lands while a step runs sees the previous step's
// values, exactly as a vLLM scrape does.
type EngineMetrics struct {
	// PublishedAt is the simulated time (µs) at which these values were recorded.
	PublishedAt int64
	// Seq numbers the distinct states the driver has read, per engine, from 1 (DEV-4). Two
	// states read at one instant, such as a step's state and the empty step after an abort at its
	// end, share PublishedAt and differ in Seq, so a reader that caches by both never serves the
	// first for the second. Two publications between two reads get one number: a reader sees only
	// what it reads. The engine contract's Metrics carries only a time, so the driver assigns the
	// number when the values it reads change.
	Seq uint64
	// Waiting is len(scheduler.waiting), including preempted requests (vllm:num_requests_waiting).
	Waiting int
	// Running is len(scheduler.running) (vllm:num_requests_running).
	Running int
	// KVUsage is the fraction of KV blocks in use (vllm:kv_cache_usage_perc). The block pool
	// holds only usable blocks, so used/total is vLLM's BlockPool.get_usage().
	KVUsage float64
	// Preemptions is the cumulative preemption count (vllm:num_preemptions_total).
	Preemptions int64
	// Prompt is the prompt and prefix-cache portion of this publication.
	Prompt PromptCounters
	// PromptTokensHistogram is the engine's vllm:request_prompt_tokens histogram, used by
	// the router's length-class scorer to derive the short/long boundary from observed
	// prompt lengths. Nil for an engine that does not publish the family.
	PromptTokensHistogram *engine.Family
	// RunningAdapters and WaitingAdapters are the LoRA adapters with at least one running or
	// waiting request (vllm:lora_requests_info), sorted.
	RunningAdapters []string
	WaitingAdapters []string
	// OffloadInfoKeys are the vllm:kv_offload_config_info label names the engine's KV offload spec
	// declares, nil without KV offload; OffloadInfo are its series (nil before the engine's first
	// step). OffloadLoadBytes and OffloadStoreBytes are vllm:kv_offload_total_bytes's CPU_to_GPU and
	// GPU_to_CPU values, the bytes the completed offload transfers moved.
	OffloadInfoKeys                     []string
	OffloadInfo                         []map[string]string
	OffloadLoadBytes, OffloadStoreBytes int64
	// OffloadTiering are the TieringOffloadingManager's own series the engine publishes beside the
	// two above (its lookups, promotions, cascades, transfer bytes and the observation counts of its
	// clock histograms), nil without a tiering secondary tier. They accumulate over the run, so the
	// family set and each sample's value stand for them in sameState.
	OffloadTiering []engine.Family
}

// sameState reports whether o carries the same published values as m, whatever their Seq.
func (m EngineMetrics) sameState(o EngineMetrics) bool {
	return m.PublishedAt == o.PublishedAt && m.Waiting == o.Waiting && m.Running == o.Running &&
		m.KVUsage == o.KVUsage && m.Preemptions == o.Preemptions && m.Prompt == o.Prompt &&
		sameFamilyPtr(m.PromptTokensHistogram, o.PromptTokensHistogram) &&
		slices.Equal(m.RunningAdapters, o.RunningAdapters) && slices.Equal(m.WaitingAdapters, o.WaitingAdapters) &&
		slices.Equal(m.OffloadInfoKeys, o.OffloadInfoKeys) && len(m.OffloadInfo) == len(o.OffloadInfo) &&
		m.OffloadLoadBytes == o.OffloadLoadBytes && m.OffloadStoreBytes == o.OffloadStoreBytes &&
		sameFamilies(m.OffloadTiering, o.OffloadTiering)
}

// sameFamilyPtr reports whether two optional families carry the same samples and values.
func sameFamilyPtr(a, b *engine.Family) bool {
	if a == nil || b == nil {
		return a == b
	}
	return sameFamilies([]engine.Family{*a}, []engine.Family{*b})
}

// sameFamilies reports whether two published family lists carry the same samples and values. The
// tiering families accumulate over the run, so a change in any sample marks a new published state.
func sameFamilies(a, b []engine.Family) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i].Name != b[i].Name || a[i].Kind != b[i].Kind || len(a[i].Samples) != len(b[i].Samples) {
			return false
		}
		for j := range a[i].Samples {
			sa, sb := a[i].Samples[j], b[i].Samples[j]
			if sa.Name != sb.Name || sa.Value != sb.Value || len(sa.Labels) != len(sb.Labels) {
				return false
			}
			for k, v := range sa.Labels {
				if sb.Labels[k] != v {
					return false
				}
			}
		}
	}
	return true
}

// KVEvent is a change to the set of block hashes an engine's prefix cache can serve, as vLLM
// publishes it (a stored block, or a removed one). A GPU store carries the block's parent hash (""
// for a first block) and its tokens.
type KVEvent struct {
	Removed bool
	Hash    string
	Parent  string
	Tokens  []TokenID
	// Tier is where the block is cached: "" for the GPU prefix cache, "cpu" for a CPU offload
	// tier. A CPU event moves or drops one location of a block the GPU events introduced; it
	// carries no parent or tokens, as vLLM's offloading events do not.
	Tier string

	// Cleared marks the engine dropping its whole cache (vLLM's AllBlocksCleared): every block
	// stored before it is gone. Tier names the one tier cleared, "" for every tier. Nothing else
	// is set.
	Cleared bool
	// LoRAID, LoRAName, ExtraKeys, CacheSalt, GroupIdx, SpecKind and SlidingWindow are the
	// identity the engine published with a stored block (engine.KVEvent): the adapter, what was
	// folded into the block's hash besides its tokens, and the KV-cache group. Empty or nil for
	// an engine that does not say.
	LoRAID        *int
	LoRAName      string
	ExtraKeys     []any
	CacheSalt     string
	GroupIdx      *int
	SpecKind      string
	SlidingWindow *int
}

// ServerSeriesOutput is the file-only server_series block.
type ServerSeriesOutput struct {
	IntervalS float64              `json:"interval_s"`
	Origin    string               `json:"origin"`
	Engines   []ServerSeriesEngine `json:"engines"`
}

// ServerSeriesEngine is one engine's binned series. Bin k covers [k, k+1) x interval of
// simulated time from time 0.
type ServerSeriesEngine struct {
	ID   string `json:"id"`
	Bins int    `json:"bins"`

	KVCacheUsage           []float64 `json:"kv_cache_usage"`
	KVCacheUsageLast       []float64 `json:"kv_cache_usage_last"`
	NumRequestsRunning     []float64 `json:"num_requests_running"`
	NumRequestsRunningLast []float64 `json:"num_requests_running_last"`
	NumRequestsWaiting     []float64 `json:"num_requests_waiting"`
	NumRequestsWaitingLast []float64 `json:"num_requests_waiting_last"`

	PrefixCacheQueries                     []int64            `json:"prefix_cache_queries"`
	PrefixCacheHits                        []int64            `json:"prefix_cache_hits"`
	PromptTokens                           []int64            `json:"prompt_tokens"`
	PromptTokensLocalCompute               []int64            `json:"prompt_tokens_local_compute"`
	PromptTokensLocalCacheHit              []int64            `json:"prompt_tokens_local_cache_hit"`
	PromptTokensExternalKVTransfer         []int64            `json:"prompt_tokens_external_kv_transfer"`
	PromptTokensExternalKVTransferBySource map[string][]int64 `json:"prompt_tokens_external_kv_transfer_by_source"`
	GenerationTokens                       []int64            `json:"generation_tokens"`
}

// The kernel provenance and routing records the latency kernel's adapter (sim/kernelmodel)
// produces and the host's report embeds unchanged (Metrics' --metrics-path output). They are
// the engine's output, so they are declared with the engine; package sim names them.

// KernelPoolProvenance is the evidence behind one pool's kernel (#1942): how many of the
// coefficients it priced with rest on each evidence method, the registry entries that rest on
// none (copied from another scope, or assumed), the assumptions the kernel made itself, and
// the release rules no one applied to the scenario. Entries are blis-latency-kernel's own
// kernel.CoefficientOrigin records, so their keys are that type's field names.
type KernelPoolProvenance struct {
	// MethodCounts counts the Provenance entries by evidence method; Evidenced and Total are
	// the kernel's Evidence() figures.
	MethodCounts map[vocab.Method]int `json:"method_counts"`
	Evidenced    int                  `json:"evidenced"`
	Total        int                  `json:"total"`
	// EvidenceSource says where Evidenced came from: the kernel's Evidence(), or, for a
	// kernel that does not report it, nothing (Evidenced is 0 and Total counts the entries).
	EvidenceSource string `json:"evidence_source"`
	// NotEvidenced are the registry entries whose method is neither evidenced nor
	// not_charged: copied from another scope (a fallback) or assumed.
	NotEvidenced []kernel.CoefficientOrigin `json:"fallback_or_assumed"`
	// Assumptions are the values the kernel supplied itself (Set == KernelAssumptionSet).
	Assumptions []kernel.CoefficientOrigin `json:"assumptions"`
	// SkippedRules are the scenario's release rules that neither the kernel nor BLIS
	// enforces, and SkippedRuleFindings what they report on this scenario.
	SkippedRules        []string      `json:"skipped_rules"`
	SkippedRuleFindings []RuleFinding `json:"skipped_rule_findings"`
	// Substitutions are the execution modes the cost model prices in place of the one the
	// deployment states, machine-readable: a point with one is not priced in the mode it states,
	// and a grade reads this list and not the assumptions' text. Absent when there is none.
	Substitutions []Substitution `json:"substitutions,omitempty"`
	// EngineAssumptions is what the pool's engines disclosed they assumed in pricing the pool
	// (engine Assumptions()): their own text, each once, sorted. Prose, beside the
	// machine-readable Substitutions; absent when the engines disclosed none.
	EngineAssumptions []string `json:"engine_assumptions,omitempty"`
	// Routing is the pool's resolved expert-parallel routing imbalance: which layer
	// supplied it, from which set and source, and why the default applied when it did.
	Routing *RoutingRecord `json:"routing,omitempty"`
}

// Substitution is one execution mode priced in place of the stated one: Setting is the engine
// setting (language_model_only), Stated what the deployment gives it ("unset" for an absent key),
// Priced the value whose execution the cost model prices, and Reason what differs between the two.
type Substitution struct {
	Setting string `json:"setting"`
	Stated  string `json:"stated"`
	Priced  string `json:"priced"`
	Reason  string `json:"reason"`
}

// RoutingRecord is the provenance of a pool's routing-imbalance resolution
// (blis-schemas routing.Resolve), recorded the way acceptance's source layer is.
type RoutingRecord struct {
	SourceLayer string `json:"source_layer"`
	Set         string `json:"set,omitempty"`
	// Keys are the decode and prefill profiles a profile layer resolved to.
	Keys         []string `json:"keys,omitempty"`
	Source       string   `json:"source,omitempty"`
	Reason       string   `json:"reason,omitempty"`
	MeasuredOn   string   `json:"measured_on,omitempty"`
	FallbackFrom string   `json:"fallback_from,omitempty"`
	// TokenImbalance and ExpertImbalance are an inline value's ratios.
	TokenImbalance  float64 `json:"token_imbalance,omitempty"`
	ExpertImbalance float64 `json:"expert_imbalance,omitempty"`
}

// The values of KernelPoolProvenance.EvidenceSource.
const (
	EvidenceFromKernel     = "kernel"
	EvidenceFromProvenance = "provenance_entries"
)

// RuleFinding is one finding of a blis-schemas release rule.
type RuleFinding struct {
	Rule     string `json:"rule"`
	Severity string `json:"severity"`
	Path     string `json:"path,omitempty"`
	Message  string `json:"message"`
}

// KVPrefixHit is how vLLM's KV cache coordinator reconciles a prefix-cache hit across a model's
// KV cache groups (HybridKVCacheCoordinator.find_longest_cache_hit,
// vllm/v1/core/kv_cache_coordinator.py:710-760@3b3ffc97), beyond the full-attention prefix BLIS
// hashes; the record of runconfig.KVPrefixHit. Every length is in tokens and the full-attention
// block is the store's block, which must be the engine's scheduler block (the LCM of the group
// block sizes) for the hit to land where vLLM's does. No group drops an EAGLE block at the pin
// (vllm-project/vllm 7fb48d1567), so the record carries no EAGLE term.
type KVPrefixHit struct {
	// Window is a prefix-cacheable sliding-window group (SlidingWindowManager), 0 when the
	// model has none or its window caches do not take part in prefix caching. WindowBlock is
	// its page in tokens.
	Window      int64 `json:"window,omitempty"`
	WindowBlock int64 `json:"window_block,omitempty"`
	// ReplayTokens is DeepSeek-V4.1's SWA bounded replay window (prefix_replay_tokens,
	// single_type_kv_cache_manager.py:1089-1093@3b3ffc97): a hit no longer than it is dropped
	// unless a KV load restores the window, and the last min(ReplayTokens, hit) tokens of a hit
	// are computed again (sched/scheduler.py:1302-1321, 1368-1406, 3971-3989@3b3ffc97). 0: off.
	ReplayTokens int64 `json:"replay_tokens,omitempty"`
}
