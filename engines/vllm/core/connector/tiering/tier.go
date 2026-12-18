// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/kv_offload/tiering/base.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/v1/kv_offload/base.py (LookupResult, OffloadPolicy, Medium, Locality, TierMatcher,
// TierFilter, ReqContext, ScheduleEndContext, OffloadingEvent).

// Package tiering is vLLM's offload tiering layer: TieringOffloadingManager
// (vllm/v1/kv_offload/tiering/manager.py:419@3b3ffc97), which puts a CPU primary tier in front of
// zero or more secondary tiers, and the secondary tiers it composes (SecondaryTierManager,
// tiering/base.py:254@3b3ffc97). A chunk stored to the primary tier is cascaded to every secondary tier; a
// chunk a secondary tier holds is promoted into the primary tier before the GPU can load it.
//
// The package decides; it does not move bytes or read a clock. Every transfer between the primary
// tier and a secondary tier is a job whose completion the host reports (the transport, design §7's
// route table: "the bytes ... the oracle treats as transport"), and every asynchronous lookup a tier
// makes resolves when the host says so. The host prices each job as a move (SUB-21) and decides
// when it ends.
package tiering

import (
	"fmt"
	"strings"
)

// Key is an OffloadKey: a block hash with its KV cache group index as 4 big-endian bytes
// (make_offload_key, vllm/v1/kv_offload/base.py:39-41@3b3ffc97).
type Key string

// MakeKey is make_offload_key.
func MakeKey(hash []byte, group int) Key {
	b := append(append(make([]byte, 0, len(hash)+4), hash...), byte(group>>24), byte(group>>16), byte(group>>8), byte(group))
	return Key(b)
}

// Hash is get_offload_block_hash (kv_offload/base.py:44-46@3b3ffc97).
func (k Key) Hash() []byte { return []byte(k[:len(k)-4]) }

// Group is get_offload_group_idx (kv_offload/base.py:49-51@3b3ffc97).
func (k Key) Group() int {
	n := len(k)
	return int(k[n-4])<<24 | int(k[n-3])<<16 | int(k[n-2])<<8 | int(k[n-1])
}

// Lookup is LookupResult (kv_offload/base.py:168-174@3b3ffc97).
type Lookup int

const (
	Miss Lookup = iota
	Hit
	HitPending // found, not yet readable
	Retry      // location not known yet; ask again later
)

func (l Lookup) String() string {
	return [...]string{"MISS", "HIT", "HIT_PENDING", "RETRY"}[l]
}

// Policy is OffloadPolicy (kv_offload/base.py:187-193@3b3ffc97): how a tier wants a request's chunks offloaded.
type Policy int

const (
	ChunkLevel   Policy = iota // each chunk as it is computed (the default)
	RequestLevel               // every chunk of the request, including those already in the primary tier
)

func (p Policy) String() string { return [...]string{"CHUNK_LEVEL", "REQUEST_LEVEL"}[p] }

// Medium is Medium (kv_offload/base.py:57-61@3b3ffc97); None is a tier that states no medium.
type Medium string

const (
	MediumNone    Medium = ""
	MediumCPU     Medium = "CPU"
	MediumStorage Medium = "STORAGE"
)

// Locality is Locality (kv_offload/base.py:64-68@3b3ffc97); None is a tier that states none.
type Locality string

const (
	LocalityNone   Locality = ""
	LocalityLocal  Locality = "LOCAL"
	LocalityRemote Locality = "REMOTE"
)

// ParseLocality is Locality(value) for a tier's "locality" key (fs/manager.py:125@3b3ffc97). An
// Enum is looked up by its exact value, so only "LOCAL" and "REMOTE" are accepted (kv_offload/base.py:64-68@3b3ffc97).
func ParseLocality(s string) (Locality, error) {
	switch Locality(s) {
	case LocalityNone, LocalityLocal, LocalityRemote:
		return Locality(s), nil
	}
	return "", fmt.Errorf("tiering: %q is not a valid Locality (LOCAL, REMOTE)", s)
}

// Matcher is TierMatcher (kv_offload/base.py:71-80@3b3ffc97). A field left empty matches anything, and so does a
// tier that states no medium or no locality.
type Matcher struct {
	Medium   Medium
	Locality Locality
}

func (m Matcher) matches(med Medium, loc Locality) bool {
	return (m.Medium == "" || med == "" || m.Medium == med) && (m.Locality == "" || loc == "" || m.Locality == loc)
}

// Filter is TierFilter (kv_offload/base.py:83-94@3b3ffc97): which tiers a request may load from. All is TierFilter.ALL,
// which allows every tier; otherwise a tier is allowed when any matcher matches it, so an empty
// list allows none.
type Filter struct {
	All      bool
	Matchers []Matcher
}

// AllTiers is TierFilter.ALL.
var AllTiers = Filter{All: true}

func (f Filter) allows(med Medium, loc Locality) bool {
	if f.All {
		return true
	}
	for _, m := range f.Matchers {
		if m.matches(med, loc) {
			return true
		}
	}
	return false
}

// KVLoadTiersKey is the kv_transfer_params key that carries a request's load-tier filter
// (KV_LOAD_TIERS_KEY, offloading/scheduler.py:81@3b3ffc97).
const KVLoadTiersKey = "kv_load_tiers"

// ParseTierFilter is _parse_tier_filter (offloading/scheduler.py:86-127@3b3ffc97) on the JSON value of
// kv_load_tiers: a list of {"medium", "locality"} matchers. A value that is not a list allows every
// tier; an entry that is not an object, or names a medium or locality that is not one (matched
// upper-cased), is skipped; a list with no entry left allows every tier unless it was empty, which
// allows none.
func ParseTierFilter(raw any) Filter {
	list, ok := raw.([]any)
	if !ok {
		return AllTiers
	}
	var ms []Matcher
	for _, e := range list {
		entry, ok := e.(map[string]any)
		if !ok {
			continue
		}
		var m Matcher
		valid := true
		if v, stated := entry["medium"]; stated && v != nil {
			s, isStr := v.(string)
			switch med := Medium(strings.ToUpper(s)); {
			case isStr && (med == MediumCPU || med == MediumStorage):
				m.Medium = med
			default:
				valid = false
			}
		}
		if v, stated := entry["locality"]; valid && stated && v != nil {
			s, isStr := v.(string)
			switch loc := Locality(strings.ToUpper(s)); {
			case isStr && (loc == LocalityLocal || loc == LocalityRemote):
				m.Locality = loc
			default:
				valid = false
			}
		}
		if valid {
			ms = append(ms, m)
		}
	}
	if len(ms) == 0 {
		if len(list) == 0 {
			return Filter{}
		}
		return AllTiers
	}
	return Filter{Matchers: ms}
}

// ReqContext is ReqContext (kv_offload/base.py:100-165@3b3ffc97) as the tiers see it: one per request, the same value
// for every call about that request.
type ReqContext struct {
	ReqID  string
	Filter Filter
	// Params is kv_transfer_params (kv_offload/base.py:109@3b3ffc97): the request's KV-transfer parameters as the
	// proxy set them; nil is none. A tier parses what it needs from it in OnNewRequest.
	Params map[string]any
	// Primary is the primary tier's own per-request state.
	Primary any
}

// NewReqContext is a request's context with the default load filter (TierFilter.ALL).
func NewReqContext(id string) *ReqContext { return &ReqContext{ReqID: id, Filter: AllTiers} }

// ScheduleEnd is ScheduleEndContext (vllm/v1/kv_offload/base.py@3b3ffc97): the requests the step
// scheduled for the first time, those it preempted, and those whose committed plan stays live
// (live_plan_req_ids, 025fef082a #71363).
type ScheduleEnd struct {
	NewReqIDs, PreemptedReqIDs, LivePlanReqIDs []string
}

// Event is OffloadingEvent (kv_offload/base.py:232-245@3b3ffc97): keys stored to (or removed from) a medium.
type Event struct {
	Keys     []Key
	Medium   Medium
	Removed  bool
	Locality Locality
}

// TransferJob is TieringTransferJob (vllm/v1/kv_offload/tiering/manager.py:147-229@3b3ffc97), the
// manager's TransferJob (tiering/base.py:85-117@3b3ffc97): a transfer between the primary tier's
// chunks and a secondary tier. A promotion moves secondary → primary; otherwise primary → secondary
// (a cascade). A cascade's keys and chunks are fixed when it is made; a promotion's are claimed in
// the primary tier when the tier first materializes it (c0e35334b8 #60128), and until then Keys and
// ChunkIDs are nil and only RequestedKeys are known.
type TransferJob struct {
	ID          int
	IsPromotion bool
	Req         *ReqContext
	// RequestedKeys are the keys the job was made for (requested_keys).
	RequestedKeys []Key
	// Keys and ChunkIDs are the materialized keys and their primary chunks (keys, chunk_ids); nil
	// until materialized.
	Keys     []Key
	ChunkIDs []int
	// SubmitTime is the virtual time the job was created (submit_time, time.monotonic()), from the
	// manager's clock.
	SubmitTime float64

	materialized, allocFailed, cancelled bool
	alloc                                func(keys []Key, c *ReqContext) ([]Key, []int, bool)
}

// IsMaterialized is is_materialized.
func (j *TransferJob) IsMaterialized() bool { return j.materialized }

// Cancelled is is_cancelled.
func (j *TransferJob) Cancelled() bool { return j.cancelled }

// maybeCancel is maybe_cancel: a job not yet materialized is cancelled and never will be.
func (j *TransferJob) maybeCancel() bool {
	if j.cancelled || j.materialized {
		return false
	}
	j.cancelled = true
	return true
}

// Materialize is materialize: a promotion claims its primary chunks (prepare_write); false when it
// is cancelled or the primary tier has no room, and then Keys and ChunkIDs stay nil. A cascade is
// materialized when made. It may be called once.
func (j *TransferJob) Materialize() bool {
	if !j.IsPromotion {
		return true
	}
	if j.cancelled {
		return false
	}
	if j.materialized || j.allocFailed {
		panic(fmt.Sprintf("tiering: TransferJob %d materialized more than once", j.ID))
	}
	keys, ids, ok := j.alloc(j.RequestedKeys, j.Req)
	if !ok {
		j.allocFailed = true
		return false
	}
	j.Keys, j.ChunkIDs, j.materialized = keys, ids, true
	return true
}

// Release is a JobResult's deferred_release event (threading.Event): the tier sets it once its I/O
// can no longer write the failed keys' primary chunks.
type Release struct{ set bool }

// Set is Event.set.
func (r *Release) Set() { r.set = true }

// IsSet is Event.is_set.
func (r *Release) IsSet() bool { return r.set }

// JobResult is JobResult (tiering/base.py:152-171@3b3ffc97).
type JobResult struct {
	ID      int
	Success bool
	// SuccessfulKeys, for a promotion that partly failed, are the keys that loaded; nil means every
	// key shares Success.
	SuccessfulKeys []Key
	// TransferBytes is transfer_bytes when HasTransferBytes (unset is None).
	TransferBytes    int64
	HasTransferBytes bool
	// TransferTime is transfer_time in seconds, when HasTransferTime (unset is None, a tier that does
	// not time its jobs). The fs tier times its jobs; the port's is zero, as the host's pool is not
	// the simulator's (inference-sim/inference-sim#2437).
	TransferTime    float64
	HasTransferTime bool
	// DeferredRelease, for a failed promotion, defers returning the failed keys' chunks to the free
	// pool until the tier sets it (deferred_release); nil releases them at once.
	DeferredRelease *Release
}

// Detector is the part of BackpressureDetector (tiering/backpressure.py) the manager calls.
type Detector interface {
	ShouldStore(numBlocks int) bool
	Update(submitTime float64, numBytes int64)
	OnStoreFailed()
	IsUnderPressure() bool
	Reset()
}

// ClaimResult is ClaimResult (tiering/base.py:127-149@3b3ffc97): the job pinning the claimed keys (nil
// if none was pinned), and the keys reported pending, missing and rejected.
type ClaimResult struct {
	Job                        *TransferJob
	Pending, Missing, Rejected []Key
}

// Parent is ParentManager (tiering/base.py:185-251@3b3ffc97): what a tier serving a remote request
// may call on the manager. The tier calling it is excluded from the fan-out.
type Parent interface {
	OnNewRequest(c *ReqContext) Policy
	Lookup(k Key, c *ReqContext) Lookup
	// ClaimHits is claim_hits (3fabb1fa52 #70760).
	ClaimHits(keys []Key, c *ReqContext, promote bool) ClaimResult
	OnRequestFinished(c *ReqContext)
	// OnDemand is on_demand: a consumer demanded the keys.
	OnDemand(keys []Key)
}

// TierRequest is SecondaryTierRequestContext (tiering/base.py:45-50@3b3ffc97): a tier's offload
// policy for a request, and whether the request's newly stored chunks cascade to it.
type TierRequest struct {
	Policy         Policy
	ReceivesStores bool
}

// Tier is SecondaryTierManager (tiering/base.py:254-571@3b3ffc97): one non-primary tier.
type Tier interface {
	// Type is tier_type, the name the tier was registered under.
	Type() string
	Medium() Medium
	Locality() Locality
	// HitSource is cache_hit_source: HOST for a CPU medium, DISK for STORAGE, EXTERNAL_UNSPECIFIED
	// otherwise.
	HitSource() string
	// BlockBytes is block_size_bytes, one primary chunk's bytes (primary_kv_view.strides[0]).
	BlockBytes() int64
	// Backpressure is bp_detector; nil is none.
	Backpressure() Detector
	// OffThreadPolling is tolerates_off_thread_polling.
	OffThreadPolling() bool

	Lookup(k Key, c *ReqContext) Lookup
	SubmitStore(j *TransferJob)
	// SubmitLoad is submit_load: the tier materializes the promotion when it first needs its chunks.
	SubmitLoad(j *TransferJob)
	FinishedJobs() []JobResult
	HasPendingWork() bool
	TakeEvents() []Event
	OnNewRequest(c *ReqContext) TierRequest
	OnRequestFinished(c *ReqContext)
	// ReportDemand is report_demand: demand seen outside ServeExternal, reported to the parent.
	ReportDemand(p Parent)
	ServeExternal(p Parent)
	OnScheduleEnd(e ScheduleEnd)
	// DrainJobs is drain_jobs: every submitted job ends before it returns, its result is queued for
	// FinishedJobs, and every deferred release is set.
	DrainJobs()
}

// hitSourceOf is cache_hit_source's derivation from medium (tiering/base.py:288-294@3b3ffc97).
func hitSourceOf(m Medium) string {
	switch m {
	case MediumCPU:
		return "HOST"
	case MediumStorage:
		return "DISK"
	}
	return "EXTERNAL_UNSPECIFIED"
}
