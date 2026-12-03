// Original to blis-sglang.

package sched

import (
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/sglang/core/cache"
	"github.com/inference-sim/inference-sim/engines/sglang/core/disagg"
)

// Behavioural tests of the P/D nodes. Each scenario is built by hand over the scenario backend, and
// what it must do follows from SGLang's disaggregation/prefill.py and decode.py at c4af57ff: the
// round a request is bootstrapped, sent, received and decoded in, and what the queues do when memory
// or metadata rows run out.

const testSampled = 7

func pdBase(mode string) Config {
	chunk := 64
	c := Config{PageSize: 1, Policy: "fcfs", MaxTotalNumTokens: 400, MaxPrefillTokens: 16384, ChunkedPrefillSize: &chunk,
		MaxRunningRequests: 8, ReqPoolSize: 8, MaxContextLen: 1000, PPMaxMicroBatchSize: 8, PPSize: 1,
		MaxReqLen: 399, MaxReqInputLen: 390, NewTokenRatio: NewTokenRatioConfig{Init: 0.7, Min: 0.098, Decay: 0.001},
		RetractDecodeSteps: 20, ClipMaxNewTokens: 4096, InBatchPrefixCheckThreshold: 32,
		InBatchPrefixDeprioritizeThreshold: 32, PrefillDecodeIntervalMinBs: 0, Allocator: "TokenToKVPoolAllocator",
		TreeCache: "UnifiedRadixCache", DisaggregationMode: mode, VocabSize: 100000, RadixEvictionPolicy: "lru",
		PD: &PDConfig{DisaggregationMode: mode, NumReservedDecodeTokens: 16, DecodePollingInterval: 1, ReqPoolSize: 8,
			TransferBackend: "mooncake", AllocationPolicy: "early", ExtraSlots: 4}}
	if mode == "decode" {
		c.Disable = true
	}
	return c
}

func newNode(t *testing.T, cfg Config, be disagg.Backend) *Scheduler {
	t.Helper()
	var alloc cache.Allocator
	if cfg.PageSize == 1 {
		alloc = cache.NewTokenAllocator(cfg.MaxTotalNumTokens, nil, cfg.NeedSort)
	} else {
		alloc = cache.NewPagedAllocator(cfg.MaxTotalNumTokens, cfg.PageSize, nil, cfg.NeedSort)
	}
	var pool cache.ReqToTokenPool
	if cfg.DisaggregationMode == "decode" {
		pool = disagg.NewDecodeRequestPool(cfg.ReqPoolSize, cfg.MaxContextLen, cfg.PD.ExtraSlots)
	} else {
		pool = cache.NewRequestPool(cfg.ReqPoolSize, cfg.MaxContextLen)
	}
	tree, err := cache.NewRadixCache(cache.RadixConfig{PageSize: cfg.PageSize, Disable: cfg.Disable, EvictionPolicy: "lru"}, alloc, pool)
	if err != nil {
		t.Fatal(err)
	}
	s, err := New(cfg, tree, alloc, pool, testSampled, WithBackend(be))
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// rig is a prefill node and a decode node over one scenario fabric, run in rounds.
type rig struct {
	t      *testing.T
	p, d   *Scheduler
	round  int
	pr, dr []StepRecord
}

func newRig(t *testing.T, delays map[int64]disagg.Delays, edit func(side string, c *Config)) *rig {
	t.Helper()
	fab := disagg.NewFabric(delays)
	pc, dc := pdBase("prefill"), pdBase("decode")
	if edit != nil {
		edit("prefill", &pc)
		edit("decode", &dc)
	}
	return &rig{t: t, p: newNode(t, pc, fab.Prefill()), d: newNode(t, dc, fab.Decode())}
}

func pdPrompt(seed, n int) []int64 {
	out := make([]int64, n)
	for i := range out {
		out[i] = int64(100*seed + i + 1)
	}
	return out
}

func arrival(rid string, seed, n, maxNew int, room int64) Arrival {
	return Arrival{RID: rid, Prompt: pdPrompt(seed, n), MaxNewTokens: maxNew, IgnoreEOS: true, BootstrapRoom: &room}
}

// step runs round r: the prefill node, then the decode node, each with its arrivals.
func (g *rig) step(pa, da []Arrival) (StepRecord, StepRecord) {
	g.t.Helper()
	pr, err := g.p.StepPrefill(pa, g.round)
	if err != nil {
		g.t.Fatalf("round %d prefill: %v", g.round, err)
	}
	dr, err := g.d.StepDecode(da, g.round)
	if err != nil {
		g.t.Fatalf("round %d decode: %v", g.round, err)
	}
	g.pr, g.dr = append(g.pr, pr), append(g.dr, dr)
	g.round++
	return pr, dr
}

func (g *rig) run(n int, pa, da map[int][]Arrival) {
	for i := 0; i < n; i++ {
		g.step(pa[g.round], da[g.round])
	}
}

func (g *rig) both(a Arrival) map[int][]Arrival { return map[int][]Arrival{0: {a}} }

func finishedAt(recs []StepRecord, rid string) int {
	for i, r := range recs {
		if slices.Contains(r.Finished, rid) {
			return i
		}
	}
	return -1
}

func forwardAt(recs []StepRecord, mode Mode) []int {
	var out []int
	for i, r := range recs {
		for _, f := range r.Forwards {
			if f.Mode == mode {
				out = append(out, i)
			}
		}
	}
	return out
}

// A request's life with every delay 1: the decode receiver connects in round 1 and sends its
// destination there; the prefill sender knows it in round 2 and finishes its bootstrap, prefills and
// sends in round 2; the transfer is done in round 3, where the prefill node finishes the request and
// the decode node takes its first token and decodes.
func TestRequestLifecycleRounds(t *testing.T) {
	g := newRig(t, nil, nil)
	a := arrival("a", 1, 10, 3, 1000)
	g.step(g.both(a)[0], g.both(a)[0])
	pr := g.p.pd.pf.bootstrap.Slice()[0]
	g.run(7, g.both(a), g.both(a))
	if pr.FinishedReason != "length" || !pr.C.Finished {
		t.Errorf("the prefill request ended %q (finished %v), want finished by length: the handoff token is its only one", pr.FinishedReason, pr.C.Finished)
	}

	if got := finishedAt(g.pr, "a"); got != 3 {
		t.Errorf("prefill finished the request in round %d, want 3", got)
	}
	if got := forwardAt(g.pr, Extend); !slices.Equal(got, []int{2}) {
		t.Errorf("prefill forward rounds %v, want [2]", got)
	}
	if len(g.dr[1].Metadata) != 1 || g.dr[1].Metadata[0].DstPages != 10 || g.dr[1].Metadata[0].PrefixLen != 0 {
		t.Errorf("decode metadata in round 1: %+v, want one destination of 10 pages", g.dr[1].Metadata)
	}
	if len(g.pr[2].Sends) != 1 || g.pr[2].Sends[0] != (SendRecord{"prefill", "a", 1000, 0, 10, true, 10, 10}) {
		t.Errorf("prefill sends in round 2: %+v", g.pr[2].Sends)
	}
	if got := forwardAt(g.dr, Decode); len(got) == 0 || got[0] != 3 {
		t.Errorf("decode forward rounds %v, want the first in round 3", got)
	}
	// max_new_tokens 3: the prefill's token, then one decoded in each of rounds 3 and 4.
	if got := finishedAt(g.dr, "a"); got != 4 {
		t.Errorf("decode finished the request in round %d, want 4", got)
	}
	if st := g.p.State(); st.Protected != 0 {
		t.Errorf("prefill holds %d protected tokens at the end: a finished request must unlock its prefix", st.Protected)
	}
	if st := g.p.State(); st.AvailableTokens+st.Evictable != 400 {
		t.Errorf("prefill pool holds %d tokens at the end", st.AvailableTokens+st.Evictable)
	}
	if st := g.d.State(); st.AvailableTokens != 400 || st.ReqPoolAvail != 12 {
		t.Errorf("decode pool tokens %d rows %d at the end, want 400 and 12", st.AvailableTokens, st.ReqPoolAvail)
	}
	if g.p.State().PD.MetadataFree != 16 || g.d.State().PD.MetadataFree != 16 {
		t.Errorf("metadata rows free: prefill %d decode %d, want 16 and 16", g.p.State().PD.MetadataFree, g.d.State().PD.MetadataFree)
	}
}

// The decode node's first token is the prefill node's, carried by the metadata row; with
// max_new_tokens 1 the request finishes when the prebuilt batch is processed, with no decode pass.
func TestFirstTokenComesFromPrefillAndOneTokenFinishesAtPrebuilt(t *testing.T) {
	g := newRig(t, nil, nil)
	a := arrival("a", 1, 10, 1, 1000)
	g.run(6, g.both(a), g.both(a))
	if got := finishedAt(g.dr, "a"); got != 3 {
		t.Fatalf("decode finished the request in round %d, want 3 (the round its KV landed)", got)
	}
	if got := forwardAt(g.dr, Decode); len(got) != 0 {
		t.Errorf("decode forward rounds %v, want none", got)
	}
	if st := g.d.State(); st.AvailableTokens != 400 {
		t.Errorf("decode pool holds %d free tokens, want 400", st.AvailableTokens)
	}
}

// Chunked prefill sends each chunk's KV before the next is admitted: the chunks end on page
// boundaries and the last carries the metadata.
func TestChunkedPrefillSendsEachChunk(t *testing.T) {
	g := newRig(t, nil, nil)
	a := arrival("a", 1, 150, 2, 1000)
	g.run(8, g.both(a), g.both(a))
	var sends []SendRecord
	for _, r := range g.pr {
		sends = append(sends, r.Sends...)
	}
	want := []SendRecord{{"prefill", "a", 1000, 0, 64, false, 64, 64}, {"prefill", "a", 1000, 64, 128, false, 64, 64},
		{"prefill", "a", 1000, 128, 150, true, 22, 22}}
	if !slices.Equal(sends, want) {
		t.Fatalf("sends %+v, want %+v", sends, want)
	}
}

// A send that is not the last ends on a page boundary and stays within the prefix the tree
// protects; the partial page goes with the next send.
func TestNonLastSendEndsOnPageAndWithinProtectedPrefix(t *testing.T) {
	fab := disagg.NewFabric(nil)
	cfg := pdBase("prefill")
	cfg.PageSize = 4
	s := newNode(t, cfg, fab.Prefill())
	room := int64(5)
	r := &Req{BootstrapRoom: &room, MetadataBufferIndex: -1}
	r.C.ID, r.C.OriginInputIDs = "x", pdPrompt(1, 70)
	rows, ok := s.pool.Alloc([]*cache.Req{&r.C})
	if !ok {
		t.Fatal("no row")
	}
	slots := make([]int64, 70)
	for i := range slots {
		slots[i] = int64(i + 1)
	}
	s.pool.Write(rows[0], 0, slots)
	r.pd.sender = fab.Prefill().NewSender(room)
	r.ExtendEnd = 70
	s.pd.record = true
	r.C.KV.CacheProtectedLen = 70
	s.sendKVChunk(r, false, nil)
	if got := s.pd.sends; len(got) != 1 || got[0].EndIdx != 68 || got[0].NumPages != 17 {
		t.Fatalf("a non-last send of 70 tokens at page size 4: %+v, want one ending at 68 with 17 pages", got)
	}
	if r.StartSendIdx != 68 {
		t.Errorf("the next send starts at %d, want 68", r.StartSendIdx)
	}
	r.StartSendIdx, s.pd.sends = 0, nil
	r.C.KV.CacheProtectedLen = 41
	s.sendKVChunk(r, false, nil)
	if got := s.pd.sends; len(got) != 1 || got[0].EndIdx != 40 {
		t.Fatalf("a non-last send with 41 tokens protected: %+v, want one ending at 40", got)
	}
}

// When the metadata rows run out a request that has bootstrapped waits for one, and the waiting
// requests get rows in queue order as rows are freed.
func TestMetadataRowsAreGivenInQueueOrder(t *testing.T) {
	g := newRig(t, nil, func(side string, c *Config) {
		if side == "prefill" {
			c.PD.MetadataBufferSize = 1
		}
	})
	pa := map[int][]Arrival{0: {arrival("a", 1, 8, 1, 1000), arrival("b", 2, 8, 1, 1001), arrival("c", 3, 8, 1, 1002)}}
	g.run(14, pa, pa)
	fa, fb, fc := finishedAt(g.pr, "a"), finishedAt(g.pr, "b"), finishedAt(g.pr, "c")
	if !(fa > 0 && fa < fb && fb < fc) {
		t.Fatalf("prefill finished a,b,c in rounds %d,%d,%d, want ascending: one metadata row serves one at a time", fa, fb, fc)
	}
	for i, r := range g.pr {
		if n := len(r.After.PD.TransferQueue); n > 1 {
			t.Errorf("round %d: %d requests sending with one metadata row", i, n)
		}
	}
}

// A decode node admits a request only while the free tokens cover its prompt and the tokens kept
// reserved for decode steps: with 100 tokens, a reservation of 16 and a prompt of 84 it fits, with
// 85 it waits.
func TestDecodeAdmissionKeepsReservedTokens(t *testing.T) {
	for _, tc := range []struct {
		prompt int
		want   bool
	}{{84, true}, {85, false}} {
		g := newRig(t, nil, func(side string, c *Config) {
			if side == "decode" {
				c.MaxTotalNumTokens, c.MaxReqLen, c.MaxReqInputLen = 100, 99, 95
			}
		})
		a := arrival("a", 1, tc.prompt, 4, 1000)
		g.run(4, g.both(a), g.both(a))
		admitted := len(g.d.State().PD.TransferQueue) > 0 || len(g.dr[1].Metadata) > 0
		if admitted != tc.want {
			t.Errorf("prompt %d: admitted %v, want %v (prealloc queue %v)", tc.prompt, admitted, tc.want, g.d.State().PD.PreallocQueue)
		}
	}
}

// What admission must find free is the larger of the allocation with the reservation and the
// whole sequence with the decode the request may still do, less what the running requests would give
// back (decode.py:632-642).
func TestRequiredAdmissionTokens(t *testing.T) {
	s := newNode(t, pdBase("decode"), disagg.NewFabric(nil).Decode())
	r := &Req{MaxNewTokens: 60}
	r.C.OriginInputIDs = pdPrompt(1, 40)
	r.C.OutputIDs = []int64{1}
	for _, tc := range []struct{ allocated, prefix, retractable, want int }{
		{40, 0, 0, 100},     // 40+60 beats 40+16
		{40, 0, 50, 56},     // 40+60-50 = 50 loses to 40+16
		{40, 0, 30, 70},     // 40+60-30
		{40, 10, 0, 90},     // the prefix is not allocated again
		{100, 0, 1000, 116}, // allocation plus the reservation
	} {
		if got := s.requiredAdmissionTokens(r, tc.allocated, tc.prefix, tc.retractable); got != tc.want {
			t.Errorf("allocated %d prefix %d retractable %d: %d, want %d", tc.allocated, tc.prefix, tc.retractable, got, tc.want)
		}
	}
	r.MaxNewTokens = 1 << 20
	if got := s.requiredAdmissionTokens(r, 40, 0, 0); got != 40+4096 {
		t.Errorf("an unbounded request is priced at the estimate cap: %d, want %d", got, 40+4096)
	}
}

// The allocatable budget is the free tokens less the larger of the tokens reserved for the active
// requests and the room the longest running request still needs (decode.py:2785-2843).
func TestAllocatableTokenBudgets(t *testing.T) {
	s := newNode(t, pdBase("decode"), disagg.NewFabric(nil).Decode())
	if got := s.allocatableTokenBudgets(nil, 0); got != 400 {
		t.Fatalf("idle node: %d, want 400", got)
	}
	if got := s.allocatableTokenBudgets(nil, 3); got != 400-3*16 {
		t.Errorf("three requests being admitted: %d, want %d", got, 400-48)
	}
	run := &Req{MaxNewTokens: 100}
	run.C.OriginInputIDs = pdPrompt(1, 30)
	s.running.Reqs = []*Req{run}
	n := 30
	// active = 1 running: reserved 16; the longest request needs 30+100-30 = 100.
	if got := s.allocatableTokenBudgets(&n, 0); got != 400-100 {
		t.Errorf("one running request: %d, want %d", got, 300)
	}
	n = 120
	if got := s.allocatableTokenBudgets(&n, 0); got != 400-16 {
		t.Errorf("a running request with its room already held: %d, want %d", got, 384)
	}
	s.last = &Batch{Mode: Prebuilt, Reqs: []*Req{run, run}}
	if got := s.allocatableTokenBudgets(&n, 0); got != 400-16-2*16 {
		t.Errorf("after a prebuilt batch of two: %d, want %d", got, 352)
	}
}

// Preallocation is first come, first served: a request that does not fit blocks those behind it.
func TestDecodePreallocationStopsAtTheFirstRefusal(t *testing.T) {
	g := newRig(t, nil, func(side string, c *Config) {
		if side == "decode" {
			c.MaxTotalNumTokens, c.MaxReqLen, c.MaxReqInputLen = 100, 99, 95
		}
	})
	// "big" needs 90+16 tokens: never fits. "small" would.
	both := map[int][]Arrival{0: {arrival("big", 1, 90, 4, 1000), arrival("small", 2, 10, 4, 1001)}}
	g.run(6, both, both)
	for i, r := range g.dr {
		if len(r.Metadata) != 0 {
			t.Fatalf("round %d: the decode node sent a destination for %+v behind a request that does not fit", i, r.Metadata)
		}
	}
	if got := g.d.State().PD.PreallocQueue; !slices.Equal(got, []string{"big", "small"}) {
		t.Errorf("prealloc queue %v, want [big small]", got)
	}
}

// Two requests that both fit are admitted in one pass, each reserving room for the other: with 100
// tokens and 16 reserved per active request, prompts of 30 and 30 fit (30+16, then 30+16+16... ) but
// a third of 6 does not (6+16 against the 8 left).
func TestDecodeAdmissionReservesForEachAdmittedRequest(t *testing.T) {
	g := newRig(t, nil, func(side string, c *Config) {
		if side == "decode" {
			c.MaxTotalNumTokens, c.MaxReqLen, c.MaxReqInputLen = 100, 99, 95
		}
	})
	all := map[int][]Arrival{0: {arrival("a", 1, 30, 1, 1000), arrival("b", 2, 30, 1, 1001), arrival("c", 3, 6, 1, 1002)}}
	g.run(2, all, all)
	var rids []string
	for _, m := range g.dr[1].Metadata {
		rids = append(rids, m.RID)
	}
	// After a (30 tokens) free is 70, minus 16 for one active request = 54: b needs 46 and fits. After b
	// free is 40, minus 32 = 8: c needs 46 and does not.
	if !slices.Equal(rids, []string{"a", "b"}) {
		t.Fatalf("destinations sent for %v, want [a b]", rids)
	}
}

// The decode loop polls its queues every disaggregation_decode_polling_interval iterations.
func TestDecodePollingInterval(t *testing.T) {
	g := newRig(t, nil, func(side string, c *Config) {
		if side == "decode" {
			c.PD.DecodePollingInterval = 3
		}
	})
	a := arrival("a", 1, 10, 1, 1000)
	g.run(9, g.both(a), g.both(a))
	for i, r := range g.dr {
		if len(r.Polls) > 0 && i%3 != 2 {
			t.Errorf("round %d: decode polled with interval 3 (polls %+v)", i, r.Polls)
		}
	}
	if got := finishedAt(g.dr, "a"); got < 0 {
		t.Fatal("the request never finished")
	}
}

// The decode node's request rows come from the front of the free list and go back to the end.
func TestDecodeRequestRowsAreTakenFromTheFront(t *testing.T) {
	g := newRig(t, nil, nil)
	pa := map[int][]Arrival{0: {arrival("a", 1, 10, 4, 1000), arrival("b", 2, 10, 4, 1001)}}
	g.run(5, pa, pa)
	var rows []int
	for _, r := range g.dr {
		for _, f := range r.Forwards {
			if f.Mode == Decode && rows == nil {
				rows = f.ReqPoolIndices
			}
		}
	}
	if !slices.Equal(rows, []int{1, 2}) {
		t.Fatalf("decode rows %v, want [1 2]", rows)
	}
}

// A request that names no bootstrap room, or whose prompt can never fit the prefill pool, is
// rejected at the door: it finishes with an abort and holds nothing.
func TestPrefillRejectsAtTheDoor(t *testing.T) {
	g := newRig(t, nil, func(side string, c *Config) { c.MaxReqInputLen = 399 })
	noRoom := Arrival{RID: "noroom", Prompt: pdPrompt(1, 5), MaxNewTokens: 1, IgnoreEOS: true}
	long := arrival("long", 2, 397, 1, 1001) // max_bootstrap_input_len is 396
	pr, _ := g.step([]Arrival{noRoom, long}, nil)
	if !slices.Equal(pr.Finished, []string{"noroom", "long"}) {
		t.Fatalf("finished %v, want both rejected", pr.Finished)
	}
	if len(pr.After.PD.BootstrapQueue) != 0 {
		t.Errorf("bootstrap queue %v, want empty", pr.After.PD.BootstrapQueue)
	}
	if got := maxBootstrapInputLen(400, 1, 1); got != 396 {
		t.Errorf("max_bootstrap_input_len(400, 1, 1) = %d, want 396", got)
	}
	if got := maxBootstrapInputLen(400, 16, 1); got != 368 {
		t.Errorf("max_bootstrap_input_len(400, 16, 1) = %d, want 368", got)
	}
}

// A prompt exactly at the limit is accepted: the limit is inclusive.
func TestPrefillAcceptsPromptAtTheBootstrapLimit(t *testing.T) {
	g := newRig(t, nil, func(side string, c *Config) { c.MaxReqInputLen = 399 })
	pr, _ := g.step([]Arrival{arrival("edge", 1, 396, 1, 1000)}, nil)
	if len(pr.Finished) != 0 || !slices.Equal(pr.After.PD.BootstrapQueue, []string{"edge"}) {
		t.Fatalf("finished %v queue %v, want the request queued", pr.Finished, pr.After.PD.BootstrapQueue)
	}
}

// A decode node whose next decode step does not fit would retract; the first port refuses by name
// rather than guess the KV backup backend.
func TestDecodeRetractionIsRefused(t *testing.T) {
	g := newRig(t, nil, nil)
	a := arrival("a", 1, 20, 30, 1000)
	g.run(4, g.both(a), g.both(a))
	if len(g.d.State().Running) != 1 {
		t.Fatalf("decode running %v, want the request decoding", g.d.State().Running)
	}
	// Another request takes every free token.
	if _, ok := g.d.alloc.Alloc(g.d.alloc.AvailableSize()); !ok {
		t.Fatal("could not take the free tokens")
	}
	_, err := g.d.StepDecode(nil, g.round)
	if err == nil || !errors.Is(err, ErrRefused) || !strings.Contains(err.Error(), "#2352") {
		t.Fatalf("got %v, want a refusal naming #2352", err)
	}
}

// A backend delay is counted in rounds: with a connect delay of 3 the decode node's destination goes
// out in round 3.
func TestScenarioDelaysAreInRounds(t *testing.T) {
	g := newRig(t, map[int64]disagg.Delays{1000: {Connect: 3, Dest: 2, Transfer: 4}}, nil)
	a := arrival("a", 1, 10, 1, 1000)
	g.run(12, g.both(a), g.both(a))
	if len(g.dr[3].Metadata) != 1 {
		t.Errorf("destination sent in round 3: %+v", g.dr[3].Metadata)
	}
	// destination known to the prefill node at 3+2 = 5; prefill and last send in 5; transfer done at 5+4 = 9.
	if got := forwardAt(g.pr, Extend); !slices.Equal(got, []int{5}) {
		t.Errorf("prefill forward rounds %v, want [5]", got)
	}
	if got := finishedAt(g.pr, "a"); got != 9 {
		t.Errorf("prefill finished in round %d, want 9", got)
	}
	if got := finishedAt(g.dr, "a"); got != 9 {
		t.Errorf("decode finished in round %d, want 9", got)
	}
}

// Gate 7: a queue does no work in a round for requests whose backend state cannot have changed. With
// a hundred requests bootstrapping behind long delays, rounds after the first poll nothing.
func TestIdleBootstrapRequestsAreNotPolled(t *testing.T) {
	delays := map[int64]disagg.Delays{}
	var arr []Arrival
	for i := 0; i < 100; i++ {
		delays[int64(1000+i)] = disagg.Delays{Connect: 50, Dest: 50, Transfer: 5}
		arr = append(arr, arrival("r"+string(rune('a'+i%26))+string(rune('a'+i/26)), i+1, 8, 1, int64(1000+i)))
	}
	fab := disagg.NewFabric(delays)
	p := newNode(t, pdBase("prefill"), fab.Prefill())
	for round := 0; round < 20; round++ {
		var a []Arrival
		if round == 0 {
			a = arr
		}
		rec, err := p.StepPrefill(a, round)
		if err != nil {
			t.Fatal(err)
		}
		if round > 0 && len(rec.Polls) != 0 {
			t.Fatalf("round %d: %d polls of requests nothing happened to", round, len(rec.Polls))
		}
	}
	if len(p.State().PD.BootstrapQueue) != 100 {
		t.Fatalf("bootstrap queue holds %d, want 100", len(p.State().PD.BootstrapQueue))
	}
}

// A sender that reports Failed aborts its request in the bootstrap queue, releasing nothing it did
// not hold.
func TestBootstrapFailureAbortsTheRequest(t *testing.T) {
	fab := disagg.NewFabric(nil)
	p := newNode(t, pdBase("prefill"), fab.Prefill())
	if _, err := p.StepPrefill([]Arrival{arrival("a", 1, 8, 1, 1000)}, 0); err != nil {
		t.Fatal(err)
	}
	p.pd.pf.bootstrap.Slice()[0].pd.sender.Abort()
	rec, err := p.StepPrefill(nil, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(rec.Finished, []string{"a"}) || len(rec.After.PD.BootstrapQueue) != 0 {
		t.Fatalf("finished %v queue %v, want the request aborted and gone", rec.Finished, rec.After.PD.BootstrapQueue)
	}
	if rec.After.PD.MetadataFree != 16 {
		t.Errorf("metadata free %d, want 16", rec.After.PD.MetadataFree)
	}
}

// The refusals, each through the public constructor, with the closest accepted configuration beside it.
func TestPDRefusalsAreNamed(t *testing.T) {
	yes, thr := true, 0.5
	cases := []struct {
		name string
		mode string
		edit func(*Config)
		want string
	}{
		{"prefill_complete", "prefill", func(c *Config) { c.PD.AllocationPolicy = "prefill_complete" }, "#2351"},
		{"optimistic", "prefill", func(c *Config) { c.PD.OptimisticPrefillAttempts = 1 }, "#2351"},
		{"checksum", "prefill", func(c *Config) { c.PD.KVChecksum = yes }, "#2351"},
		{"staging", "prefill", func(c *Config) { c.PD.StagingBuffer = yes }, "#2351"},
		{"decode radix", "decode", func(c *Config) { c.PD.DecodeRadixCache = yes }, "#2352"},
		{"decode radix tree", "decode", func(c *Config) { c.Disable = false }, "#2352"},
		{"offload", "decode", func(c *Config) { c.PD.DecodeOffload = yes }, "#2352"},
		{"hisparse", "decode", func(c *Config) { c.PD.HiSparse = yes }, "#2352"},
		{"host receive", "decode", func(c *Config) { c.PD.HostReceiveThreshold = &thr }, "#2352"},
		{"overlap prefill", "prefill", func(c *Config) { c.EnableOverlap = yes }, "#2351"},
		{"overlap decode", "decode", func(c *Config) { c.EnableOverlap = yes }, "#2352"},
		{"speculative", "decode", func(c *Config) { c.SpecNumSteps, c.SpecNumDraftTokens = 2, 3 }, "#2352"},
		{"hicache", "prefill", func(c *Config) { c.HiCache = yes }, "#2351"},
		{"priority", "prefill", func(c *Config) { c.EnablePriorityScheduling = yes }, "#2351"},
		{"mamba", "prefill", func(c *Config) { c.Mamba = &MambaConfig{} }, "#2351"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := pdBase(tc.mode)
			tc.edit(&cfg)
			var alloc cache.Allocator = cache.NewTokenAllocator(cfg.MaxTotalNumTokens, nil, false)
			var pool cache.ReqToTokenPool = cache.NewRequestPool(8, 1000)
			if tc.mode == "decode" {
				pool = disagg.NewDecodeRequestPool(8, 1000, 4)
			}
			tree, err := cache.NewRadixCache(cache.RadixConfig{PageSize: 1, Disable: cfg.Disable, EvictionPolicy: "lru"}, alloc, pool)
			if err != nil {
				t.Fatal(err)
			}
			_, err = New(cfg, tree, alloc, pool, 1, WithBackend(disagg.NewFabric(nil).Prefill()))
			if err == nil || !strings.Contains(err.Error(), tc.want) || !errors.Is(err, ErrRefused) {
				t.Fatalf("got %v, want a refusal naming %s", err, tc.want)
			}
		})
	}
	// The closest accepted configurations.
	for _, mode := range []string{"prefill", "decode"} {
		cfg := pdBase(mode)
		pool := cache.ReqToTokenPool(cache.NewRequestPool(8, 1000))
		if mode == "decode" {
			pool = disagg.NewDecodeRequestPool(8, 1000, 4)
		}
		alloc := cache.NewTokenAllocator(400, nil, false)
		tree, _ := cache.NewRadixCache(cache.RadixConfig{PageSize: 1, Disable: cfg.Disable, EvictionPolicy: "lru"}, alloc, pool)
		if _, err := New(cfg, tree, alloc, pool, 1, WithBackend(disagg.NewFabric(nil).Prefill())); err != nil {
			t.Errorf("%s node: %v", mode, err)
		}
	}
}

// A sender that fails while its request waits for admission aborts the request, which frees its
// metadata row (resolve_waiting_queue_bootstrap, prefill.py:737-764).
func TestWaitingRequestWhoseSenderFailsIsAborted(t *testing.T) {
	fab := disagg.NewFabric(map[int64]disagg.Delays{1000: {Connect: 1, Dest: 1, Transfer: 9}, 1001: {Connect: 1, Dest: 1, Transfer: 9}})
	cfg := pdBase("prefill")
	cfg.ReqPoolSize, cfg.PPMaxMicroBatchSize = 1, 1
	p := newNode(t, cfg, fab.Prefill())
	d := newNode(t, pdBase("decode"), fab.Decode())
	arr := []Arrival{arrival("a", 1, 8, 1, 1000), arrival("b", 2, 8, 1, 1001)}
	var waiting []string
	for round := 0; round < 4; round++ {
		var pa []Arrival
		if round == 0 {
			pa = arr
		}
		if _, err := p.StepPrefill(pa, round); err != nil {
			t.Fatal(err)
		}
		if _, err := d.StepDecode(pa, round); err != nil {
			t.Fatal(err)
		}
		waiting = p.State().Waiting
	}
	if !slices.Equal(waiting, []string{"b"}) {
		t.Fatalf("waiting %v, want [b] behind the one request row", waiting)
	}
	p.pd.pf.waitBySeqFor(t, "b").pd.sender.Abort()
	rec, err := p.StepPrefill(nil, 4)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Contains(rec.Finished, "b") || len(rec.After.Waiting) != 0 {
		t.Fatalf("finished %v waiting %v, want b aborted and gone", rec.Finished, rec.After.Waiting)
	}
}

func (p *pdPrefill) waitBySeqFor(t *testing.T, rid string) *Req {
	t.Helper()
	for _, r := range p.waitBySeq {
		if r.RID() == rid {
			return r
		}
	}
	t.Fatalf("%s is not waiting", rid)
	return nil
}

// A decode node with one request row and no spare rows admits the next request only when the
// first has left.
func TestDecodePreallocationWaitsForARequestRow(t *testing.T) {
	g := newRig(t, nil, func(side string, c *Config) {
		if side == "decode" {
			c.ReqPoolSize, c.PD.ExtraSlots, c.MaxRunningRequests, c.PPMaxMicroBatchSize = 1, 0, 1, 1
		}
	})
	pa := map[int][]Arrival{0: {arrival("a", 1, 8, 2, 1000), arrival("b", 2, 8, 2, 1001)}}
	g.run(14, pa, pa)
	fa, fb := finishedAt(g.dr, "a"), finishedAt(g.dr, "b")
	if !(fa > 0 && fb > fa) {
		t.Fatalf("decode finished a,b in rounds %d,%d, want a first", fa, fb)
	}
	for i, r := range g.dr {
		if len(r.After.Running) > 1 {
			t.Errorf("round %d: %d running with one row", i, len(r.After.Running))
		}
	}
}

// Requests whose KV has landed run only as far as the running batch has room: three transferred
// requests with room for two leave one waiting.
func TestPrebuiltBatchRespectsTheRunningLimit(t *testing.T) {
	g := newRig(t, nil, func(side string, c *Config) {
		if side == "decode" {
			c.MaxRunningRequests = 2
		}
	})
	pa := map[int][]Arrival{0: {arrival("a", 1, 8, 6, 1000), arrival("b", 2, 8, 6, 1001), arrival("c", 3, 8, 6, 1002)}}
	g.run(5, pa, pa)
	if got := g.dr[4].After.Running; len(got) != 2 {
		t.Fatalf("%d running, want 2", len(got))
	}
	if got := g.dr[4].After.Waiting; !slices.Equal(got, []string{"c"}) {
		t.Fatalf("waiting %v, want [c]", got)
	}
}

// The counters the oracle records: the tokens of the requests waiting to be preallocated, and those
// of the requests being received.
func TestDecodeQueueTokenCounters(t *testing.T) {
	g := newRig(t, nil, nil)
	a := arrival("a", 1, 10, 2, 1000)
	g.run(4, g.both(a), g.both(a))
	if got := g.dr[0].After.PD; got.PreallocTokens != 10 || got.PreAllocatedTokens != 0 {
		t.Errorf("round 0: %+v, want 10 tokens waiting to be preallocated", got)
	}
	if got := g.dr[1].After.PD; got.PreallocTokens != 0 || got.PreAllocatedTokens != 10 {
		t.Errorf("round 1: %+v, want 10 tokens preallocated", got)
	}
	if got := g.dr[3].After.PD; got.PreallocTokens != 0 || got.PreAllocatedTokens != 0 {
		t.Errorf("round 3: %+v, want none once received", got)
	}
}

// A preallocation takes whole pages (decode.py:2928-2938).
func TestRequiredAllocTokensIsWholePages(t *testing.T) {
	cfg := pdBase("decode")
	cfg.PageSize = 4
	s := newNode(t, cfg, disagg.NewFabric(nil).Decode())
	for _, tc := range []struct{ fill, prefix, want int }{{10, 0, 12}, {12, 0, 12}, {13, 0, 16}, {10, 4, 8}} {
		if got := s.requiredAllocTokens(tc.fill, tc.prefix); got != tc.want {
			t.Errorf("fill %d prefix %d: %d, want %d", tc.fill, tc.prefix, got, tc.want)
		}
	}
	s1 := newNode(t, pdBase("decode"), disagg.NewFabric(nil).Decode())
	if got := s1.requiredAllocTokens(10, 3); got != 7 {
		t.Errorf("page size 1: %d, want 7", got)
	}
}

// A request without a room, in a decode node, is rejected at the door as in the prefill node.
func TestDecodeRejectsARequestWithoutARoom(t *testing.T) {
	s := newNode(t, pdBase("decode"), disagg.NewFabric(nil).Decode())
	rec, err := s.StepDecode([]Arrival{{RID: "x", Prompt: pdPrompt(1, 5), MaxNewTokens: 2, IgnoreEOS: true}}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(rec.Finished, []string{"x"}) || len(rec.After.PD.PreallocQueue) != 0 {
		t.Fatalf("finished %v queue %v, want the request rejected", rec.Finished, rec.After.PD.PreallocQueue)
	}
}

// A decode node with one metadata row sends one destination at a time: the next goes out in the
// round after the first request's KV landed and freed the row.
func TestDecodeDestinationsWaitForAMetadataRow(t *testing.T) {
	g := newRig(t, nil, func(side string, c *Config) {
		if side == "decode" {
			c.PD.MetadataBufferSize = 1
		}
	})
	pa := map[int][]Arrival{0: {arrival("a", 1, 8, 1, 1000), arrival("b", 2, 8, 1, 1001)}}
	g.run(10, pa, pa)
	var rounds []int
	for i, r := range g.dr {
		for range r.Metadata {
			rounds = append(rounds, i)
		}
	}
	if !slices.Equal(rounds, []int{1, 4}) {
		t.Fatalf("destinations sent in rounds %v, want [1 4]", rounds)
	}
}

func TestFloorDivRoundsDown(t *testing.T) {
	for _, tc := range [][3]int{{7, 2, 3}, {-7, 2, -4}, {7, -2, -4}, {-7, -2, 3}, {-8, 2, -4}, {8, 2, 4}, {0, 5, 0}} {
		if got := floorDiv(tc[0], tc[1]); got != tc[2] {
			t.Errorf("floorDiv(%d, %d) = %d, want %d", tc[0], tc[1], got, tc[2])
		}
	}
}

// A request that holds metadata row 0 holds a row: ensure_metadata_buffer takes no second one.
func TestEnsureMetadataBufferKeepsTheRowItHolds(t *testing.T) {
	s := newNode(t, pdBase("prefill"), disagg.NewFabric(nil).Prefill())
	r := &Req{MetadataBufferIndex: -1}
	if !s.ensureMetadataBuffer(r) || r.MetadataBufferIndex != 0 {
		t.Fatalf("first call: row %d", r.MetadataBufferIndex)
	}
	free := s.pd.meta.AvailableSize()
	if !s.ensureMetadataBuffer(r) || r.MetadataBufferIndex != 0 || s.pd.meta.AvailableSize() != free {
		t.Fatalf("second call took another row: %d, %d free of %d", r.MetadataBufferIndex, s.pd.meta.AvailableSize(), free)
	}
}

// The room the longest running request still needs, over all running requests, and none when there
// is no running request or no estimate.
func TestNeedSpaceForSingleReq(t *testing.T) {
	s := newNode(t, pdBase("decode"), disagg.NewFabric(nil).Decode())
	n := 10
	if got := s.needSpaceForSingleReq(&n); got != 0 {
		t.Errorf("no running request: %d, want 0", got)
	}
	short := &Req{MaxNewTokens: 5}
	short.C.OriginInputIDs = pdPrompt(1, 5)
	long := &Req{MaxNewTokens: 50}
	long.C.OriginInputIDs = pdPrompt(2, 20)
	mid := &Req{MaxNewTokens: 30}
	mid.C.OriginInputIDs = pdPrompt(3, 10)
	s.running.Reqs = []*Req{short, long, mid}
	if got := s.needSpaceForSingleReq(nil); got != 0 {
		t.Errorf("no estimate: %d, want 0", got)
	}
	if got := s.needSpaceForSingleReq(&n); got != 70-10 {
		t.Errorf("three running: %d, want %d (the longest, 50+20, less the 10 held)", got, 60)
	}
	s.running.Reqs = []*Req{mid, long}
	if got := s.needSpaceForSingleReq(&n); got != 70-10 {
		t.Errorf("longest last: %d, want 60", got)
	}
}

// A request that is chunking is not polled: its sender failing is noticed when it reaches the
// sending queue, as in SGLang, where only the waiting queue is polled before admission.
func TestChunkingRequestIsNotPolled(t *testing.T) {
	g := newRig(t, nil, nil)
	a := arrival("a", 1, 150, 1, 1000)
	g.run(3, g.both(a), g.both(a))
	if got := g.p.State().Chunked; got == nil {
		t.Fatal("the request is not chunking")
	}
	g.p.chunkedReq.pd.sender.Abort()
	pr, _ := g.step(nil, nil)
	if len(pr.Polls) != 0 || slices.Contains(pr.Finished, "a") {
		t.Fatalf("polls %v finished %v, want the chunking request left alone", pr.Polls, pr.Finished)
	}
}

// The prefill node reports its batch to the metrics reporter when metrics are on.
func TestPrefillReportsWhenMetricsAreOn(t *testing.T) {
	g := newRig(t, nil, func(side string, c *Config) {
		if side == "prefill" {
			c.EnableMetrics = true
		}
	})
	a := arrival("a", 1, 10, 1, 1000)
	g.run(4, g.both(a), g.both(a))
	if len(g.pr[2].Reports) != 1 || g.pr[2].Reports[0].Prefill == nil {
		t.Fatalf("reports in the prefill round: %+v", g.pr[2].Reports)
	}
	if len(g.pr[0].Reports) != 0 {
		t.Fatalf("reports in an idle round: %+v", g.pr[0].Reports)
	}
}

// A Success whose metadata row has not landed is held as Transferring, and goes through when the row
// is written, with no further event.
func TestMetadataGateHoldsAnUnwrittenRow(t *testing.T) {
	g := newRig(t, nil, nil)
	a := arrival("a", 1, 10, 1, 1000)
	g.run(3, g.both(a), g.both(a)) // rounds 0..2: the last send is in round 2
	idx := g.d.pd.dc.transfer.Slice()[0].metadataBufferIndex
	row := g.d.pd.bufs.Get(idx)
	g.d.pd.bufs.ClearSlot(idx)
	_, dr := g.step(nil, nil) // round 3: the receiver polls Success
	if slices.Contains(dr.Finished, "a") || !slices.Equal(dr.After.PD.TransferQueue, []string{"a"}) {
		t.Fatalf("round 3: finished %v transfer %v, want the request held", dr.Finished, dr.After.PD.TransferQueue)
	}
	g.step(nil, nil) // round 4: still unwritten
	g.d.pd.bufs.Set(idx, row)
	_, dr = g.step(nil, nil) // round 5
	if !slices.Contains(dr.Finished, "a") || len(dr.After.PD.TransferQueue) != 0 {
		t.Fatalf("round 5: finished %v transfer %v, want the request received", dr.Finished, dr.After.PD.TransferQueue)
	}
}
