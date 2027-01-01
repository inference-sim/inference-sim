// Original to blis-sglang.

package sched

import (
	"fmt"

	"github.com/inference-sim/inference-sim/engines/sglang/core/cache"
	"github.com/inference-sim/inference-sim/engines/sglang/core/disagg"
)

// Prefill/decode disaggregation: one Scheduler is one node, built with a disaggregation mode and a
// transfer backend. The queues and loops are SGLang's disaggregation/prefill.py and decode.py
// (disagg_prefill.go, disagg_decode.go); this file holds what the two share: the configuration,
// what is refused, the request lists, and the entry points that run one iteration of a node's loop.

// P/D refusals cite the issue that ports the feature (X28): #2805 for the prefill node and what both
// nodes share (the default path was delivered by #2351, v0.22.0), #2352 for the decode node.
const (
	PrefillRefusal = "inference-sim/inference-sim#2805"
	DecodeRefusal  = "inference-sim/inference-sim#2352"
)

// PDConfig is what the P/D nodes read of SGLang's resolved disaggregation settings: the "pd" block of
// the oracle's recorded configuration (oracle/run_pd.py, pd_config_of). T1 (config/) resolves them
// from ServerArgs; the replay takes them from the oracle's own resolution.
type PDConfig struct {
	DisaggregationMode string `json:"disaggregation_mode"`
	// NumReservedDecodeTokens is num_reserved_decode_tokens: the decode steps' worth of KV each
	// running or incoming request keeps reserved (disagg.py:@c4af57ff).
	NumReservedDecodeTokens int `json:"num_reserved_decode_tokens"`
	// DecodePollingInterval is disaggregation_decode_polling_interval: the decode loop polls its
	// queues every this many iterations.
	DecodePollingInterval int `json:"disaggregation_decode_polling_interval"`
	// MetadataBufferSize is the size of the ReqToMetadataIdxAllocator; 0 means the rule of
	// Scheduler.init_disaggregation (scheduler.py:1722-1727, 1768-1771@c4af57ff).
	MetadataBufferSize int `json:"metadata_buffer_size"`
	// ReqPoolSize is the request table's size.
	ReqPoolSize     int    `json:"req_pool_size"`
	TransferBackend string `json:"transfer_backend"`
	// AllocationPolicy is disaggregation_decode_allocation_policy; empty is "early".
	AllocationPolicy          string `json:"allocation_policy"`
	OptimisticPrefillAttempts int    `json:"optimistic_prefill_attempts"`
	// MaxBootstrapInputLen is the prefill node's max_input_len; 0 means the rule of
	// max_bootstrap_input_len (prefill.py:213-220@c4af57ff).
	MaxBootstrapInputLen int `json:"max_bootstrap_input_len"`
	// ExtraSlots is disaggregation_decode_extra_slots: the request rows beyond the running set.
	ExtraSlots int `json:"extra_slots"`

	// The settings below are not in the oracle's block: its scenarios refuse them. A deployment
	// that sets one is refused by name (validatePD).
	KVChecksum           bool     `json:"kv_checksum,omitempty"`
	StagingBuffer        bool     `json:"staging_buffer,omitempty"`
	DecodeRadixCache     bool     `json:"decode_radix_cache,omitempty"`
	DecodeOffload        bool     `json:"decode_offload,omitempty"`
	HiSparse             bool     `json:"hisparse,omitempty"`
	HostReceiveThreshold *float64 `json:"host_receive_threshold,omitempty"`
}

func (c Config) pdMode() string {
	if c.DisaggregationMode == "prefill" || c.DisaggregationMode == "decode" {
		return c.DisaggregationMode
	}
	return ""
}

// refusalFor is the issue a P/D feature cites: the node's own.
func refusalFor(mode string) string {
	if mode == "decode" {
		return DecodeRefusal
	}
	return PrefillRefusal
}

// validatePD refuses, by name and with the issue that ports it, every P/D setting the first port does
// not model (CONTRACT.md, "Scope of the first port").
func validatePD(cfg Config) error {
	mode := cfg.pdMode()
	pd := cfg.PD
	refuse := func(what, issue string) error {
		return fmt.Errorf("%w: sched: %s is not modelled (%s)", ErrRefused, what, issue)
	}
	switch {
	case pd == nil:
		return fmt.Errorf("sched: disaggregation mode %q needs the pd settings of the recorded configuration", mode)
	case pd.DisaggregationMode != "" && pd.DisaggregationMode != mode:
		return fmt.Errorf("sched: disaggregation mode %q with pd settings of mode %q", mode, pd.DisaggregationMode)
	case pd.AllocationPolicy != "" && pd.AllocationPolicy != "early":
		return refuse("the P/D allocation policy "+pd.AllocationPolicy, PrefillRefusal)
	case pd.OptimisticPrefillAttempts != 0:
		return refuse("optimistic prefill", PrefillRefusal)
	case pd.KVChecksum:
		return refuse("the P/D KV checksum", PrefillRefusal)
	case pd.StagingBuffer:
		return refuse("the P/D staging buffer", PrefillRefusal)
	case pd.DecodeRadixCache:
		return refuse("the decode radix cache", DecodeRefusal)
	case pd.DecodeOffload:
		return refuse("decode KV offload", DecodeRefusal)
	case pd.HiSparse:
		return refuse("HiSparse", DecodeRefusal)
	case pd.HostReceiveThreshold != nil && *pd.HostReceiveThreshold < 1:
		return refuse("a decode host receive threshold below 1", DecodeRefusal)
	case cfg.Mamba != nil:
		return refuse("a hybrid recurrent model on a P/D node", refusalFor(mode))
	case cfg.EnablePriorityScheduling:
		return refuse("priority scheduling on a P/D node", refusalFor(mode))
	case cfg.HiCache:
		return refuse("HiCache on a P/D node", refusalFor(mode))
	case mode == "decode" && !cfg.Disable:
		return refuse("a radix cache on the decode node", DecodeRefusal)
	case mode == "decode" && pd.DecodePollingInterval < 1:
		return fmt.Errorf("sched: disaggregation_decode_polling_interval %d is not positive", pd.DecodePollingInterval)
	}
	return nil
}

// Option adjusts New.
type Option func(*options)

type options struct{ backend disagg.Backend }

// WithBackend gives a P/D node its transfer backend; a node of mode prefill or decode needs one.
func WithBackend(be disagg.Backend) Option { return func(o *options) { o.backend = be } }

// pdWhere says which of a node's lists a request is in, so that a backend event can mark the right
// one.
type pdWhere int

const (
	whereNone pdWhere = iota
	whereBootstrap
	whereWaiting
	whereTransfer
)

// pdSlot is a prefill request's place in the P/D machinery: the list it is in, its sequence number
// there (its order in the list), its sender, and the last poll it was given.
type pdSlot struct {
	where  pdWhere
	seq    int
	sender disagg.Sender
	poll   disagg.KVPoll
	// prefillPasses counts launched chunks whose results can still touch the request's KV.
	prefillPasses int
	// dec is the decode node's record of the request, so that an abort finds its receiver.
	dec *decodeReq
}

// SendRecord, MetadataRecord and PollRecord are the calls the backend saw in one iteration, in call
// order (CONTRACT.md, "Trace file").
type SendRecord struct {
	Side      string `json:"side"`
	RID       string `json:"rid"`
	Room      int64  `json:"room"`
	StartIdx  int    `json:"start_idx"`
	EndIdx    int    `json:"end_idx"`
	LastChunk bool   `json:"last_chunk"`
	NumPages  int    `json:"num_pages"`
	Tokens    int    `json:"tokens"`
}

type MetadataRecord struct {
	Side     string `json:"side"`
	RID      string `json:"rid"`
	Room     int64  `json:"room"`
	DstPages int    `json:"dst_pages"`
	// PrefixLen is decode_prefix_len; AuxIndex is the metadata row of the first output token.
	PrefixLen int `json:"prefix_len"`
	AuxIndex  int `json:"aux_index"`
}

type PollRecord struct {
	Side  string `json:"side"`
	Queue string `json:"queue"`
	RID   string `json:"rid"`
	Poll  int    `json:"poll"`
}

// PDState is the P/D state a node holds between two loop iterations, as the oracle records it
// beside the state of the scheduler (oracle/run_pd.py, pd_state). A prefill node fills the first
// group, a decode node the second.
type PDState struct {
	BootstrapQueue   []string        `json:"bootstrap_queue,omitempty"`
	TransferQueue    []string        `json:"transfer_queue"`
	MetadataFree     int             `json:"metadata_free"`
	PendingBootstrap map[string]bool `json:"pending_bootstrap,omitempty"`

	PreallocQueue      []string `json:"prealloc_queue,omitempty"`
	RetractedQueue     []string `json:"retracted_queue,omitempty"`
	PreallocTokens     int      `json:"prealloc_tokens,omitempty"`
	PreAllocatedTokens int      `json:"pre_allocated_tokens,omitempty"`
}

// pdState is a P/D node's machinery.
type pdState struct {
	mode string
	be   disagg.Backend
	// now is the round the node is in; record says whether the iteration keeps the calls the
	// backend saw (a replay does, an engine that only advances does not).
	now    int
	record bool
	meta   *disagg.ReqToMetadataIdxAllocator
	bufs   *disagg.MetadataBuffers
	seq    int

	sends    []SendRecord
	metadata []MetadataRecord
	polls    []PollRecord
	forwards []Forward

	pf *pdPrefill
	dc *pdDecode
}

func (p *pdState) nextSeq() int {
	p.seq++
	return p.seq
}

func (p *pdState) recordPoll(queue, rid string, v disagg.KVPoll) {
	if p.record {
		p.polls = append(p.polls, PollRecord{p.mode, queue, rid, int(v)})
	}
}

// fifo is an IndexedReqList (scheduler_components/request_list.py:139-226@c4af57ff): items in the order they
// joined, a leave marking the slot and the next read compacting the list in one pass.
type fifo[T comparable] struct {
	items []T
	index map[T]int
	dead  int
}

func newFifo[T comparable]() *fifo[T] { return &fifo[T]{index: map[T]int{}} }

func (q *fifo[T]) Push(x T) {
	q.index[x] = len(q.items)
	q.items = append(q.items, x)
}

func (q *fifo[T]) Remove(x T) bool {
	i, ok := q.index[x]
	if !ok {
		return false
	}
	var zero T
	q.items[i] = zero
	delete(q.index, x)
	q.dead++
	if q.dead > 32 && q.dead*2 > len(q.items) {
		q.compact()
	}
	return true
}

func (q *fifo[T]) Len() int { return len(q.index) }

func (q *fifo[T]) Contains(x T) bool { _, ok := q.index[x]; return ok }

func (q *fifo[T]) compact() {
	var zero T
	out := q.items[:0]
	for _, x := range q.items {
		if x != zero {
			q.index[x] = len(out)
			out = append(out, x)
		}
	}
	clear(q.items[len(out):])
	q.items = out
	q.dead = 0
}

// Slice is the items in order. The list is compacted first; the slice is the list's own, valid until
// the next push or remove.
func (q *fifo[T]) Slice() []T {
	if q.dead > 0 {
		q.compact()
	}
	return q.items
}

// pdWake is what a backend event calls: it marks the request's place in its queue for the next poll.
func (s *Scheduler) pdWake(r *Req) {
	p := s.pd.pf
	switch r.pd.where {
	case whereBootstrap:
		p.bsWatch.Dirty(r.pd.seq)
	case whereWaiting:
		p.waitWatch.Dirty(r.pd.seq)
	case whereTransfer:
		p.trWatch.Dirty(r.pd.seq)
	}
}

// initPD builds the P/D machinery of the node (Scheduler.init_disaggregation, scheduler.py:1657-1800@c4af57ff).
func (s *Scheduler) initPD(be disagg.Backend) error {
	if be == nil {
		return fmt.Errorf("sched: a %s node needs a transfer backend (WithBackend)", s.cfg.DisaggregationMode)
	}
	mode := s.cfg.pdMode()
	s.pd = &pdState{mode: mode, be: be}
	size := s.cfg.PD.MetadataBufferSize
	switch mode {
	case "decode":
		if _, ok := s.pool.(*disagg.DecodeRequestPool); !ok {
			return fmt.Errorf("sched: a decode node's request pool is the DecodeRequestPool (decode.py:222-330@c4af57ff), not %T", s.pool)
		}
		if size == 0 {
			// *2 for the headroom (scheduler.py:1722-1727).
			size = s.pool.Size() * 2
		}
	default:
		if size == 0 {
			// *2 for the headroom (scheduler.py:1768-1771).
			size = s.cfg.MaxRunningRequests * 2
		}
	}
	s.pd.meta = disagg.NewReqToMetadataIdxAllocator(size)
	s.pd.bufs = disagg.NewMetadataBuffers(size)
	be.AttachMetadata(s.pd.bufs)
	if mode == "prefill" {
		s.initPrefill()
	} else {
		s.initDecode()
	}
	return nil
}

// isAborted is is_aborted (disaggregation/utils.py:2043-2048@c4af57ff).
func isAborted(r *Req) bool { return r.ToFinish == "abort" || r.FinishedReason == "abort" }

// isUnadmittedReject is is_unadmitted_reject (utils.py:2017-2040@c4af57ff): a request rejected at
// intake, before it acquired anything.
func isUnadmittedReject(r *Req) bool {
	return isAborted(r) && !r.IsRetracted && r.C.KV.ReqPoolIdx == nil && !r.C.KV.Mamba.HoldsMamba() && r.MetadataBufferIndex < 0
}

// retireUnadmitted is RequestRetirer.retire_unadmitted (request_retirer.py:80-96@c4af57ff): the request
// finishes with the abort it carries, holds nothing to release, and its output is streamed.
func (s *Scheduler) retireUnadmitted(r *Req) {
	r.UpdateFinishState(s.cfg.EOSTokenIDs)
	s.noteFinished(r)
}

// prepareAbort is prepare_abort (utils.py:2000-2014@c4af57ff): the request finishes now, outside any step.
func prepareAbort(r *Req) {
	r.FinishedReason = "abort"
	r.C.Finished = true
}

// kvToPageNum is kv_to_page_num (mem_cache/common.py:79-80@c4af57ff).
func kvToPageNum(numKVIndices, pageSize int) int { return (numKVIndices + pageSize - 1) / pageSize }

// kvToPageIndices is kv_to_page_indices (mem_cache/common.py:59-60@c4af57ff): one page id per page, the
// first slot of each page over the page size.
func kvToPageIndices(kvIndices []int64, pageSize int) []int64 {
	out := make([]int64, 0, kvToPageNum(len(kvIndices), pageSize))
	for i := 0; i < len(kvIndices); i += pageSize {
		out = append(out, kvIndices[i]/int64(pageSize))
	}
	return out
}

// preAllocFillLen is pre_alloc_fill_len (disaggregation/utils.py:342-344@c4af57ff): the last output id is
// the pending decode input, so its KV is not written.
func preAllocFillLen(r *Req) int {
	return len(r.C.OriginInputIDs) + max(len(r.C.OutputIDs)-1, 0)
}

// pdFullyIdle is is_fully_idle (scheduler.py:6211-6290@c4af57ff) of a P/D node: no batch, and none of the
// lists that hold live requests has one.
func (s *Scheduler) pdFullyIdle() bool {
	if !s.running.IsEmpty() || (s.last != nil && !s.last.IsEmpty()) || len(s.waiting) != 0 || s.chunkedReq != nil {
		return false
	}
	if p := s.pd.pf; p != nil {
		return p.bootstrap.Len() == 0 && p.transfer.Len() == 0
	}
	d := s.pd.dc
	return d.prealloc.Len() == 0 && d.transfer.Len() == 0
}

// runPD runs one iteration of a P/D node: it tells the backend the round, runs iterate, and
// returns the record. A feature the port refuses surfaces as an error wrapping ErrRefused.
func (s *Scheduler) runPD(mode string, arrivals []Arrival, now int, record bool, iterate func([]Arrival)) (rec StepRecord, err error) {
	if s.pd == nil || s.pd.mode != mode {
		return rec, fmt.Errorf("sched: not a %s node", mode)
	}
	defer func() {
		if p := recover(); p != nil {
			if rf, ok := p.(refusal); ok {
				err = fmt.Errorf("%w: %s", ErrRefused, rf.Error())
				return
			}
			panic(p)
		}
	}()
	s.pd.now = now
	s.pd.be.SetNow(now)
	s.pd.record = record
	s.pd.sends, s.pd.metadata, s.pd.polls, s.pd.forwards = nil, nil, nil, nil
	s.finishedThisStep, s.pdFinished = nil, nil
	s.reports = nil
	iterate(arrivals)
	s.step++
	if !record {
		return rec, nil
	}
	rec.Forwards = s.pd.forwards
	rec.Finished = s.finishedThisStep
	rec.Reports = s.reports
	rec.After = s.State()
	rec.Sends, rec.Metadata, rec.Polls = s.pd.sends, s.pd.metadata, s.pd.polls
	return rec, nil
}

// StepPrefill runs one iteration of event_loop_normal_disagg_prefill (prefill.py:868-908@c4af57ff), or of
// event_loop_overlap_disagg_prefill (:977-1133) when overlap scheduling is on, in
// round now with the given arrivals, and returns what it did: the forward launched, the requests
// that finished, the state it left, and the calls the backend saw.
func (s *Scheduler) StepPrefill(arrivals []Arrival, now int) (StepRecord, error) {
	return s.runPD("prefill", arrivals, now, true, s.prefillLoop())
}

// AdvancePrefill is StepPrefill without the record: the iteration an engine runs, doing no work
// beyond SGLang's decisions and the requests whose backend state can have changed.
func (s *Scheduler) AdvancePrefill(arrivals []Arrival, now int) error {
	_, err := s.runPD("prefill", arrivals, now, false, s.prefillLoop())
	return err
}

// StepDecode runs one iteration of event_loop_normal_disagg_decode (decode.py:4063-4106@c4af57ff).
func (s *Scheduler) StepDecode(arrivals []Arrival, now int) (StepRecord, error) {
	return s.runPD("decode", arrivals, now, true, s.decodeLoop())
}

// AdvanceDecode is StepDecode without the record.
func (s *Scheduler) AdvanceDecode(arrivals []Arrival, now int) error {
	_, err := s.runPD("decode", arrivals, now, false, s.decodeLoop())
	return err
}

// pdStateOf is the P/D part of the state the node holds now.
func (s *Scheduler) pdStateOf() *PDState {
	if s.pd == nil {
		return nil
	}
	st := &PDState{MetadataFree: s.pd.meta.AvailableSize(), TransferQueue: []string{}}
	rids := func(rs []*Req) []string {
		out := make([]string, 0, len(rs))
		for _, r := range rs {
			out = append(out, r.RID())
		}
		return out
	}
	if p := s.pd.pf; p != nil {
		st.BootstrapQueue = rids(p.bootstrap.Slice())
		st.TransferQueue = rids(p.transfer.Slice())
		st.PendingBootstrap = map[string]bool{}
		for _, q := range [][]*Req{p.bootstrap.Slice(), s.waiting, p.transfer.Slice()} {
			for _, r := range q {
				st.PendingBootstrap[r.RID()] = r.PendingBootstrap
			}
		}
		return st
	}
	d := s.pd.dc
	st.PreallocQueue = []string{}
	for _, dr := range d.prealloc.Slice() {
		st.PreallocQueue = append(st.PreallocQueue, dr.req.RID())
	}
	st.TransferQueue = []string{}
	for _, dr := range d.transfer.Slice() {
		st.TransferQueue = append(st.TransferQueue, dr.req.RID())
	}
	st.RetractedQueue = []string{}
	st.PreallocTokens, st.PreAllocatedTokens = d.preallocTokens, d.preAllocatedTokens
	return st
}

var _ cache.ReqToTokenPool = (*disagg.DecodeRequestPool)(nil)

// prefillLoop is the iteration of the loop the node runs: the normal one, or the overlap one.
func (s *Scheduler) prefillLoop() func([]Arrival) {
	if s.cfg.EnableOverlap {
		return s.iteratePrefillOverlap
	}
	return s.iteratePrefill
}

// decodeLoop is the iteration of the loop the node runs: the normal one, or the overlap one.
func (s *Scheduler) decodeLoop() func([]Arrival) {
	if s.cfg.EnableOverlap {
		return s.iterateDecodeOverlap
	}
	return s.iterateDecode
}
