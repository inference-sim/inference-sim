// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/v1/kv_offload/tiering/fs/manager.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/v1/kv_offload/file_mapper.py (FileMapper), tiering/fs/io.py (the existence and
// short-file rules of batch_store_block and batch_load_block) and tiering/fs/thread_pool.py
// (DualQueueThreadPool's queues, whose timing is the host's).

package tiering

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sort"
	"strconv"
	"strings"
)

// FileStore is the file system a tier's root_dir names: the set of block files present. Two
// instances whose fs tiers name the same root_dir on a shared file system share one FileStore,
// which is how vLLM shares KV between them (FileSystemTierManager, tiering/fs/manager.py:72-80@3b3ffc97).
type FileStore interface {
	Exists(path string) bool
	// Publish puts a block file in place (os.replace of the written temp file, fs/io.py:134-143@3b3ffc97).
	Publish(path string)
}

// MemFiles is a FileStore held in memory.
type MemFiles map[string]bool

func (f MemFiles) Exists(p string) bool { return f[p] }
func (f MemFiles) Publish(p string)     { f[p] = true }

// Remove deletes a file, as another process on the shared file system may.
func (f MemFiles) Remove(p string) { delete(f, p) }

// KVGroupName is one KV cache group in FileMapper's fields (file_mapper.py:86-92@3b3ffc97).
type KVGroupName struct {
	TokensPerBlock int
	LayerNames     []string
}

// Namespace is what FileMapper.from_offloading_spec reads from the offloading config
// (file_mapper.py:76-116@3b3ffc97), already resolved: whether the layout is parallelism-agnostic or
// replicated is decided from the engine's KV layout and canonical_layout (offloading/config.py:
// 187-272@3b3ffc97).
type Namespace struct {
	ModelName     string
	TokensPerHash int
	// BlocksPerFile is blocks_per_chunk (tiering/fs/manager.py:163@3b3ffc97).
	BlocksPerFile                    int
	TPSize, PPSize, PCPSize, DCPSize int
	Rank                             int
	// DType is the cache dtype without its "torch." prefix (offloading/config.py:275-279, 291@3b3ffc97).
	DType  string
	Groups []KVGroupName
	// ParallelAgnostic is is_parallelism_agnostic; Replicated is replicated_layout.
	ParallelAgnostic, Replicated bool
}

// fileMapper is FileMapper (file_mapper.py:21-144@3b3ffc97) as the fs tier builds it (parallel_agnostic
// True, tiering/fs/manager.py:160-165@3b3ffc97), without a canonical format.
type fileMapper struct {
	base string
	rank int
}

func newFileMapper(root string, n Namespace) fileMapper {
	f, rank := n.runConfig()
	// _compute_base_path (:134-144): json.dumps(sort_keys=True, separators=(",", ":")).
	sum := sha256.Sum256([]byte(f.encode()))
	digest := hex.EncodeToString(sum[:])[:12]
	return fileMapper{base: root + "/" + strings.ReplaceAll(n.ModelName, "/", "_") + "_" + digest, rank: rank}
}

// RunConfig is FileMapper.get_run_config for the namespace as the p2p tier builds it
// (vllm/v1/kv_offload/tiering/p2p/manager.py:375-380@3b3ffc97: from_offloading_spec with
// parallel_agnostic=True), encoded as json.dumps(sort_keys=True, separators=(",", ":")). The tiers
// compare it as the config fingerprint when two peers connect: when the layout is parallelism
// agnostic (is_parallelism_agnostic or replicated_layout) the parallel sizes and the rank are not
// in it, so peers of different tensor parallelism agree.
func (n Namespace) RunConfig() string {
	f, _ := n.runConfig()
	return f.encode()
}

// runConfig is the run config's fields and the rank the files are named by.
func (n Namespace) runConfig() (pyObject, int) {
	// from_offloading_spec: parallel_agnostic = True and (is_parallelism_agnostic or
	// replicated_layout); replicated_layout = True and replicated_layout (:110-114).
	agnostic := n.ParallelAgnostic || n.Replicated
	tp, pp, pcp, dcp, rank := n.TPSize, n.PPSize, n.PCPSize, n.DCPSize, n.Rank
	if agnostic {
		tp, pp, pcp, dcp, rank = 1, 1, 1, 1, 0
	}
	f := pyObject{
		{"blocks_per_file", pyInt(n.BlocksPerFile)},
		{"dcp_size", pyInt(dcp)},
		{"dtype", pyStr(n.DType)},
		{"inference_engine", pyStr("vllm")},
		{"kv_cache_groups", groupsJSON(n.Groups)},
		{"model_name", pyStr(n.ModelName)},
		{"pcp_size", pyInt(pcp)},
		{"pp_size", pyInt(pp)},
		{"tokens_per_hash", pyInt(n.TokensPerHash)},
		{"tp_size", pyInt(tp)},
	}
	if !agnostic {
		f = append(f, pyField{"parallel_agnostic", "false"})
	}
	if n.Replicated {
		f = append(f, pyField{"replicated_layout", "true"})
	}
	return f, rank
}

// name is get_file_name (:118-126).
func (m fileMapper) name(k Key) string {
	h := hex.EncodeToString(k.Hash())
	return fmt.Sprintf("%s_r%d/%s/%s_g%d/%s.bin", m.base, m.rank, h[:3], h[3:5], k.Group(), h)
}

func groupsJSON(gs []KVGroupName) string {
	var b strings.Builder
	b.WriteByte('[')
	for i, g := range gs {
		if i > 0 {
			b.WriteByte(',')
		}
		names := make([]string, len(g.LayerNames))
		for j, n := range g.LayerNames {
			names[j] = pyStr(n)
		}
		b.WriteString(pyObject{{"layer_names", "[" + strings.Join(names, ",") + "]"},
			{"tokens_per_block", pyInt(g.TokensPerBlock)}}.encode())
	}
	b.WriteByte(']')
	return b.String()
}

// pyObject is a JSON object written as Python's json.dumps writes it with sort_keys and compact
// separators; each value is already encoded.
type pyField struct{ k, v string }
type pyObject []pyField

func (o pyObject) encode() string {
	s := append(pyObject(nil), o...)
	sort.Slice(s, func(i, j int) bool { return s[i].k < s[j].k })
	var b strings.Builder
	b.WriteByte('{')
	for i, f := range s {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(pyStr(f.k))
		b.WriteByte(':')
		b.WriteString(f.v)
	}
	b.WriteByte('}')
	return b.String()
}

func pyInt(n int) string { return strconv.Itoa(n) }

// pyStr is json.dumps of a str with ensure_ascii (the default): ", \ and control characters
// escaped, and every non-ASCII code point as \uXXXX (UTF-16 surrogates above the BMP).
func pyStr(s string) string {
	var b bytes.Buffer
	b.WriteByte('"')
	for _, r := range s {
		switch {
		case r == '"':
			b.WriteString(`\"`)
		case r == '\\':
			b.WriteString(`\\`)
		case r == '\n':
			b.WriteString(`\n`)
		case r == '\r':
			b.WriteString(`\r`)
		case r == '\t':
			b.WriteString(`\t`)
		case r == '\b':
			b.WriteString(`\b`)
		case r == '\f':
			b.WriteString(`\f`)
		case r < 0x20 || r > 0x7e:
			if r > 0xffff {
				r -= 0x10000
				fmt.Fprintf(&b, `\u%04x\u%04x`, 0xd800+(r>>10), 0xdc00+(r&0x3ff))
			} else {
				fmt.Fprintf(&b, `\u%04x`, r)
			}
		default:
			b.WriteRune(r)
		}
	}
	b.WriteByte('"')
	return b.String()
}

// FSConfig is a secondary tier of type "fs": its keys in secondary_tiers (tiering/fs/manager.py:86-97@3b3ffc97)
// and what the spec hands it.
type FSConfig struct {
	RootDir string
	// Locality is the tier's "locality" key; "" is none.
	Locality Locality
	// Events is enable_kv_events and the global enable_kv_cache_events together (tiering/fs/manager.py:127-137@3b3ffc97).
	Events bool
	// BlockBytes is the primary tier's bytes per chunk (block_size_bytes, tiering/fs/manager.py:157@3b3ffc97, which is
	// primary_kv_view.strides[0], tiering/base.py:335@3b3ffc97).
	BlockBytes int64
	Namespace  Namespace
	// Backpressure is the tier's backpressure_detector (tiering/fs/manager.py:96@3b3ffc97); nil is none.
	Backpressure Detector
}

type fsJob struct {
	id    int
	paths []string
	keys  []Key
	store bool
	// req is the request the job serves (TransferJob.req_context).
	req string
	// job is a load's promotion, materialized when the job runs (c0e35334b8 #60128).
	job *TransferJob
	// loaded is how many blocks a load read before the first missing file; len(paths) on success.
	loaded int
	// blocks is _job_block_counts' entry: the blocks a store wrote (a file already present is not
	// written, b575d74ff9 #63524) or a load's materialized keys.
	blocks int
}

// FSTier is FileSystemTierManager (tiering/fs/manager.py:62-396@3b3ffc97). Its block files are in Files. Its
// DualQueueThreadPool is the host's: a submitted job runs when the host calls Run, and DrainJobs
// runs the rest (Drain, if set, chooses their order; otherwise loads, then stores, each in
// submission order, as one load-priority thread runs them).
type FSTier struct {
	cfg    FSConfig
	files  FileStore
	mapper fileMapper
	lookup *asyncLookup
	events []Event
	// queued are the submitted jobs not yet run, in submission order; ran are the ones that ran, in
	// the order they ran, until FinishedJobs collects them.
	queued []*fsJob
	ran    []*fsJob
	// Drain, if set, runs every queued job when the manager drains the tier (reset_cache).
	Drain func(t *FSTier)
	// draining is _draining: set while drain_jobs waits on the pool, when a load that has not
	// materialized gives up (_materialize_under_lock).
	draining bool
}

var _ Tier = (*FSTier)(nil)

// NewFSTier builds an fs tier over files.
func NewFSTier(cfg FSConfig, files FileStore) *FSTier {
	t := &FSTier{cfg: cfg, files: files, mapper: newFileMapper(cfg.RootDir, cfg.Namespace)}
	// FsAsyncLookupManager.batch_lookup (fs/lookup.py:27-34@3b3ffc97): whether each block file exists.
	t.lookup = newAsyncLookup(func(keys []Key, _ *ReqContext) []bool {
		out := make([]bool, len(keys))
		for i, k := range keys {
			out[i] = t.files.Exists(t.mapper.name(k))
		}
		return out
	})
	return t
}

// EnableEvents starts recording this tier's BlockStored events (its enable_kv_events combined with
// the global enable_kv_cache_events). The engine calls it when both are on; before it, the tier
// records none, so a run that publishes no KV events records none (INV-6).
func (t *FSTier) EnableEvents() { t.cfg.Events = true }

func (t *FSTier) Type() string           { return "fs" }
func (t *FSTier) Medium() Medium         { return MediumStorage }
func (t *FSTier) Locality() Locality     { return t.cfg.Locality }
func (t *FSTier) HitSource() string      { return hitSourceOf(MediumStorage) }
func (t *FSTier) BlockBytes() int64      { return t.cfg.BlockBytes }
func (t *FSTier) Backpressure() Detector { return t.cfg.Backpressure }
func (t *FSTier) OffThreadPolling() bool { return false }
func (t *FSTier) HasPendingWork() bool   { return false }
func (t *FSTier) ServeExternal(Parent)   {}
func (t *FSTier) ReportDemand(Parent)    {}

// OnNewRequest is SecondaryTierManager.on_new_request's default: chunk level, receiving stores.
func (t *FSTier) OnNewRequest(*ReqContext) TierRequest {
	return TierRequest{Policy: ChunkLevel, ReceivesStores: true}
}

// FileName is the block file a key is stored in.
func (t *FSTier) FileName(k Key) string { return t.mapper.name(k) }

// Lookup is lookup (tiering/fs/manager.py:204-209@3b3ffc97): RETRY until the key's batch has resolved.
func (t *FSTier) Lookup(k Key, c *ReqContext) Lookup {
	r := t.lookup.lookup(k, c)
	switch {
	case r == nil:
		return Retry
	case *r:
		return Hit
	}
	return Miss
}

// SubmitStore is submit_store (tiering/fs/manager.py:211-228@3b3ffc97).
func (t *FSTier) SubmitStore(j *TransferJob) {
	t.queued = append(t.queued, &fsJob{id: j.ID, paths: t.paths(j.Keys), keys: append([]Key(nil), j.Keys...), store: true,
		req: reqOf(j)})
}

// SubmitLoad is submit_load (tiering/fs/manager.py:230-284@3b3ffc97): the load materializes its promotion
// when it runs, on the pool thread.
func (t *FSTier) SubmitLoad(j *TransferJob) {
	t.queued = append(t.queued, &fsJob{id: j.ID, req: reqOf(j), job: j})
}

func reqOf(j *TransferJob) string {
	if j.Req == nil {
		return ""
	}
	return j.Req.ReqID
}

// FSJob is a job the tier holds queued: what a host needs to time it.
type FSJob struct {
	ID int
	// Store is a store (primary → tier); otherwise a load (a promotion, tier → primary).
	Store bool
	// Chunks is the job's chunk count, each a block file of BlockBytes.
	Chunks int
	// Req is the request the job serves.
	Req string
}

// Jobs are the queued jobs, in submission order.
func (t *FSTier) Jobs() []FSJob {
	out := make([]FSJob, 0, len(t.queued))
	for _, j := range t.queued {
		n := len(j.keys)
		if j.job != nil {
			n = len(j.job.RequestedKeys)
		}
		out = append(out, FSJob{ID: j.id, Store: j.store, Chunks: n, Req: j.req})
	}
	return out
}

func (t *FSTier) paths(keys []Key) []string {
	out := make([]string, len(keys))
	for i, k := range keys {
		out[i] = t.mapper.name(k)
	}
	return out
}

// Queued are the ids of the jobs submitted and not yet run, in submission order, and whether each
// is a store.
func (t *FSTier) Queued() (ids []int, stores []bool) {
	for _, j := range t.queued {
		ids, stores = append(ids, j.id), append(stores, j.store)
	}
	return ids, stores
}

// Run runs one queued job, as a pool thread does: a store publishes each block file not already
// present (_store_block skips an existing file, fs/io.py:103-105@3b3ffc97); a load reads each file in order and
// stops at the first that is missing (batch_load_block, fs/io.py:216-244@3b3ffc97). What the job's result
// means for the tier (events, misses) is decided when the manager collects it, in FinishedJobs.
func (t *FSTier) Run(id int) {
	idx := -1
	for i, j := range t.queued {
		if j.id == id {
			idx = i
			break
		}
	}
	if idx < 0 {
		panic(fmt.Sprintf("tiering: fs job %d is not queued", id))
	}
	j := t.queued[idx]
	t.queued = append(t.queued[:idx], t.queued[idx+1:]...)
	if j.job != nil {
		// load_task: a load that cannot materialize (draining, or no primary room) reads nothing and
		// succeeds.
		if !t.draining && j.job.Materialize() {
			j.keys = append([]Key(nil), j.job.Keys...)
			j.paths = t.paths(j.keys)
		}
		j.blocks = len(j.keys)
	}
	j.loaded = len(j.paths)
	if j.store {
		for _, p := range j.paths {
			if !t.files.Exists(p) {
				t.files.Publish(p)
				j.blocks++
			}
		}
	} else {
		for i, p := range j.paths {
			if !t.files.Exists(p) {
				j.loaded = i
				break
			}
		}
	}
	t.ran = append(t.ran, j)
}

// RunAll runs every queued job: loads, then stores, each in submission order.
func (t *FSTier) RunAll() {
	for _, store := range []bool{false, true} {
		for _, j := range append([]*fsJob(nil), t.queued...) {
			if j.store == store {
				t.Run(j.id)
			}
		}
	}
}

// ResolveLookups runs the lookup batches flushed so far, as the lookup worker thread does.
func (t *FSTier) ResolveLookups() { t.lookup.resolve() }

// PendingLookupBatches is how many flushed lookup batches have not resolved.
func (t *FSTier) PendingLookupBatches() int { return t.lookup.submitted() }

// FinishedJobs is get_finished_jobs (tiering/fs/manager.py:286-341@3b3ffc97): the jobs that ran since the last call, in the
// order they ran. A stored job is reported as a BlockStored event when events are on; a load that
// stopped part-way keeps its first blocks and marks the rest a miss.
func (t *FSTier) FinishedJobs() []JobResult {
	var out []JobResult
	for _, j := range t.ran {
		res := JobResult{ID: j.id, Success: j.loaded == len(j.paths), HasTransferTime: true,
			TransferBytes: int64(j.blocks) * t.cfg.BlockBytes, HasTransferBytes: true}
		if j.store {
			// A successful store makes previously absent keys known present (mark_present).
			t.lookup.markPresent(j.keys)
			if t.cfg.Events && len(j.keys) > 0 {
				t.events = append(t.events, Event{Keys: j.keys, Medium: MediumStorage, Locality: t.cfg.Locality})
			}
		} else if !res.Success {
			if j.loaded > 0 {
				res.SuccessfulKeys = append([]Key(nil), j.keys[:j.loaded]...)
			}
			t.lookup.markMiss(j.keys[j.loaded:])
		}
		out = append(out, res)
	}
	t.ran = nil
	return out
}

// TakeEvents is take_events (tiering/fs/manager.py:343-347@3b3ffc97).
func (t *FSTier) TakeEvents() []Event {
	out := t.events
	t.events = nil
	return out
}

// DrainJobs is drain_jobs (tiering/fs/manager.py:374-378@3b3ffc97).
func (t *FSTier) DrainJobs() {
	t.draining = true
	defer func() { t.draining = false }()
	if t.Drain != nil {
		t.Drain(t)
	} else {
		t.RunAll()
	}
	if len(t.queued) > 0 {
		panic("tiering: fs jobs still queued after the tier drained")
	}
}

// OnRequestFinished is on_request_finished (tiering/fs/manager.py:380-381@3b3ffc97).
func (t *FSTier) OnRequestFinished(c *ReqContext) { t.lookup.cleanup(c.ReqID) }

// OnScheduleEnd is on_schedule_end (tiering/fs/manager.py:383-385@3b3ffc97): the step's lookups go to the worker.
func (t *FSTier) OnScheduleEnd(ScheduleEnd) { t.lookup.flush() }
