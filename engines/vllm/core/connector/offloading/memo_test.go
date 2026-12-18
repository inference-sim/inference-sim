// Original to blis-vllm.

package offloading

import (
	"fmt"
	"math/rand"
	"sort"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
)

// memoWorkload is a seeded workload for a scheduler with a small GPU pool and CPU tier: requests
// share a few prefixes, arrive over time, and each store and load takes its own number of steps,
// so requests wait on stores in flight and on other requests' loads, and the tier evicts.
type memoWorkload struct {
	window            int
	seqs, blocks, cpu int
	arrivals          map[int][]memoReq
	delays            map[string]int
	steps             int
}

type memoReq struct {
	id     string
	prompt []int64
	out    int
}

func newMemoWorkload(seed int64) memoWorkload {
	rng := rand.New(rand.NewSource(seed))
	w := memoWorkload{arrivals: map[int][]memoReq{}, delays: map[string]int{}, steps: 300,
		seqs: 1 + rng.Intn(3), blocks: 24 + rng.Intn(40), cpu: 4 + rng.Intn(24)}
	if rng.Intn(2) == 1 {
		w.window = 2 * protoBlock * (1 + rng.Intn(3))
	}
	prefixes := make([][]int64, 1+rng.Intn(3))
	for i := range prefixes {
		prefixes[i] = prompt(protoBlock*(2+rng.Intn(12)), int64(1000*(i+1)))
	}
	bursts := 2 + rng.Intn(6)
	for i := 0; i < 10+rng.Intn(30); i++ {
		p := append([]int64(nil), prefixes[rng.Intn(len(prefixes))]...)
		p = append(p, prompt(rng.Intn(3*protoBlock), int64(100000+1000*i))...)
		r := memoReq{id: fmt.Sprintf("r%d", i), prompt: p, out: 1 + rng.Intn(20)}
		at := (w.steps / 2 / bursts) * rng.Intn(bursts)
		w.arrivals[at] = append(w.arrivals[at], r)
		w.delays[r.id+"/store"] = rng.Intn(10)
		w.delays[r.id+"/load"] = rng.Intn(6)
	}
	return w
}

// run drives the workload and returns one line per step: what the scheduler scheduled, the
// connector's loads, stores and flushes, and the requests that finished.
func (w memoWorkload) run(t *testing.T) (trace []string, reused int) {
	t.Helper()
	layers := []kv.Group{{Kind: kv.FullAttention}}
	groups := []Group{{BlockSize: protoBlock}}
	if w.window > 0 {
		layers = append(layers, kv.Group{Kind: kv.SlidingWindow, Window: w.window})
		groups = append(groups, Group{BlockSize: protoBlock, Window: w.window})
	}
	s, err := sched.New(sched.Config{MaxNumSeqs: w.seqs, MaxNumBatchedTokens: 4 * protoBlock, BlockSize: protoBlock, NumBlocks: w.blocks,
		MaxModelLen: 1024, EnableChunkedPrefill: true, EnablePrefixCaching: true,
		KVGroups: kv.ResolveGroups(layers, false), MaxConcurrentBatches: 1})
	if err != nil {
		t.Fatal(err)
	}
	conn, err := New(Config{Groups: groups, TokensPerHash: s.KV.HashBlockSize(), NumChunks: w.cpu, PrefixCaching: true, Workers: 1})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.SetConnector(conn, sched.ConnectorConfig{Consumer: true, Producer: true}); err != nil {
		t.Fatal(err)
	}
	wk := newWorker()
	wk.delay = func(id string, store bool) int {
		if store {
			return w.delays[id+"/store"]
		}
		return w.delays[id+"/load"]
	}
	for i := 0; i < w.steps; i++ {
		for _, r := range w.arrivals[i] {
			if err := s.Add(&sched.Request{ID: r.id, Prompt: r.prompt, MaxTokens: r.out, EOS: -1}); err != nil {
				t.Fatal(err)
			}
		}
		out := s.Schedule()
		meta := out.KVConnectorMetadata.(Meta)
		o, _ := wk.execute(meta, i)
		mock := map[string][]int64{}
		for _, id := range out.Order {
			if !s.Request(id).IsPrefillChunk {
				mock[id] = []int64{7}
			}
		}
		finished := s.UpdateWith(out, mock, o)
		var done []string
		for _, f := range finished {
			done = append(done, f.ID)
		}
		sort.Strings(done)
		trace = append(trace, fmt.Sprintf("step %d: order %v scheduled %v preempted %v hit %v external %v loads %+v stores %+v flush %v done %v",
			i, out.Order, sortedMap(out.Scheduled), out.Preempted, sortedMap(out.PrefixHit), sortedMap(out.PrefixExternal),
			meta.Loads, meta.Stores, meta.Flush, done))
	}
	return trace, conn.memoReused
}

func sortedMap(m map[string]int) string {
	ks := make([]string, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	sort.Strings(ks)
	var b strings.Builder
	for _, k := range ks {
		fmt.Fprintf(&b, "%s=%d ", k, m[k])
	}
	return b.String()
}

// Reusing a request's last lookup answer while nothing it depends on has changed is an
// optimisation only: over seeded workloads that make requests wait on stores and loads and make
// the tier evict, every step schedules, loads, stores and finishes exactly what it does when
// every lookup scans the tier afresh.
func TestReusedLookupsScheduleExactlyAsFreshScans(t *testing.T) {
	reusedAny := 0
	for seed := int64(1); seed <= 300; seed++ {
		w := newMemoWorkload(seed)
		reuseLookups = false
		fresh, _ := w.run(t)
		reuseLookups = true
		memo, reused := w.run(t)
		reusedAny += reused
		if len(fresh) != len(memo) {
			t.Fatalf("seed %d: %d steps fresh, %d with reuse", seed, len(fresh), len(memo))
		}
		for i := range fresh {
			if fresh[i] != memo[i] {
				t.Fatalf("seed %d (window %d) diverges at %s\nwith reuse: %s", seed, w.window, fresh[i], memo[i])
			}
		}
	}
	if reusedAny == 0 {
		t.Fatal("no lookup answer was reused, so the workloads did not test reuse")
	}
}

// A reused answer is the answer a fresh scan gives, whatever happened in between: random stores
// (some evicting, some failing), completed stores, loads starting and finishing, cache resets,
// requests growing, and queries at every local hit.
func TestAReusedLookupAnswerIsTheFreshScansAnswer(t *testing.T) {
	reused := 0
	for seed := int64(1); seed <= 200; seed++ {
		rng := rand.New(rand.NewSource(seed))
		window := 0
		if rng.Intn(2) == 1 {
			window = 2 * protoBlock * (1 + rng.Intn(3))
		}
		layers := []kv.Group{{Kind: kv.FullAttention}}
		groups := []Group{{BlockSize: protoBlock}}
		if window > 0 {
			layers = append(layers, kv.Group{Kind: kv.SlidingWindow, Window: window})
			groups = append(groups, Group{BlockSize: protoBlock, Window: window})
		}
		s, err := sched.New(sched.Config{MaxNumSeqs: 4, MaxNumBatchedTokens: 512, BlockSize: protoBlock, NumBlocks: 64,
			MaxModelLen: 1024, EnableChunkedPrefill: true, EnablePrefixCaching: true,
			KVGroups: kv.ResolveGroups(layers, false), MaxConcurrentBatches: 1})
		if err != nil {
			t.Fatal(err)
		}
		conn, err := New(Config{Groups: groups, TokensPerHash: s.KV.HashBlockSize(), NumChunks: 4 + rng.Intn(20),
			PrefixCaching: true, Workers: 1})
		if err != nil {
			t.Fatal(err)
		}
		if err := s.SetConnector(conn, sched.ConnectorConfig{Consumer: true, Producer: true}); err != nil {
			t.Fatal(err)
		}
		base := prompt(protoBlock*(4+rng.Intn(8)), 1000)
		var reqs []*reqState
		var full [][][]Key
		for i := 0; i < 2+rng.Intn(4); i++ {
			extra := rng.Intn(4 * protoBlock)
			if rng.Intn(2) == 0 {
				extra -= extra % protoBlock
			}
			p := append(append([]int64(nil), base[:protoBlock*(1+rng.Intn(len(base)/protoBlock))]...),
				prompt(extra, int64(100000*(i+1)))...)
			r := add(t, s, fmt.Sprintf("r%d", i), p)
			st := conn.reqs[r.ID]
			conn.updateKeys(st)
			// Each group starts with a prefix of its keys and grows towards all of them, as a
			// request's keys grow while it runs.
			var all [][]Key
			for _, gs := range st.groups {
				all = append(all, gs.keys)
				gs.keys = gs.keys[:rng.Intn(len(gs.keys)+1):len(gs.keys)]
			}
			reqs = append(reqs, st)
			full = append(full, all)
		}
		var pending, loading [][]Key
		pick := func() ([]Key, *reqState) {
			st := reqs[rng.Intn(len(reqs))]
			keys := st.groups[rng.Intn(len(st.groups))].keys
			if len(keys) == 0 {
				return nil, st
			}
			i := rng.Intn(len(keys))
			return keys[i : i+1+rng.Intn(len(keys)-i)], st
		}
		for op := 0; op < 300; op++ {
			switch rng.Intn(7) {
			case 0: // a store starts, evicting if it must
				if keys, st := pick(); keys != nil {
					if out, ok := conn.cpu.prepareStore(keys, st.access.a, true); ok && len(out.stored) > 0 {
						pending = append(pending, out.stored)
					}
				}
			case 1: // a store completes, or fails
				if len(pending) > 0 {
					i := rng.Intn(len(pending))
					conn.cpu.completeStore(pending[i], rng.Intn(4) > 0)
					pending = append(pending[:i], pending[i+1:]...)
				}
			case 2: // a load of ready chunks starts
				if keys, st := pick(); keys != nil {
					var ready []Key
					for _, k := range keys {
						if c := conn.cpu.lru.get(k); c != nil && c.ready() {
							ready = append(ready, k)
						}
					}
					if len(ready) > 0 {
						conn.cpu.prepareLoad(ready, st.access.a, true)
						conn.loading.add(ready)
						loading = append(loading, ready)
					}
				}
			case 3: // a load completes
				if len(loading) > 0 {
					i := rng.Intn(len(loading))
					conn.cpu.completeLoad(loading[i])
					conn.loading.del(loading[i])
					loading = append(loading[:i], loading[i+1:]...)
				}
			case 4: // a request emits a token, or its keys grow
				i := rng.Intn(len(reqs))
				st := reqs[i]
				if rng.Intn(2) == 0 {
					st.req.Output = append(st.req.Output, 7)
					break
				}
				for g, gs := range st.groups {
					gs.keys = full[i][g][:min(len(full[i][g]), len(gs.keys)+1+rng.Intn(2))]
				}
			case 5:
				if rng.Intn(20) == 0 && len(loading) == 0 {
					conn.cpu.resetCache()
					pending = nil
				}
			default: // a request's local hit moves
				st := reqs[rng.Intn(len(reqs))]
				st.localHit = protoBlock * rng.Intn(1+st.req.NumTokens()/protoBlock)
			}
			// Every request asks after every change, so a change that moves an answer and is
			// not noticed returns a stale one.
			for _, st := range reqs {
				before := conn.memoReused
				hit, deferred, fa := conn.lookupComplete(st)
				wantHit, wantDeferred, wantFA := conn.scanComplete(st)
				if hit != wantHit || deferred != wantDeferred || fa != wantFA {
					t.Fatalf("seed %d op %d (window %d, local %d): answered (%d, %v, %d), a fresh scan gives (%d, %v, %d)",
						seed, op, window, st.localHit, hit, deferred, fa, wantHit, wantDeferred, wantFA)
				}
				reused += conn.memoReused - before
			}
		}
	}
	if reused == 0 {
		t.Fatal("no answer was reused, so the test did not test reuse")
	}
}

// Ordering a finished request's keys by position gives what a stable sort on each key's position
// gives: equal positions keep their order, and keys some of which have no position are left as
// they are.
func TestSortByPositionIsAStableSortOnPositions(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	for trial := 0; trial < 2000; trial++ {
		n := rng.Intn(40)
		keys := make([]Key, n)
		positions := map[Key]int{}
		for i := range keys {
			keys[i] = makeKey([]byte{byte(trial), byte(trial >> 8), byte(i)}, rng.Intn(3))
			if rng.Intn(30) > 0 || trial%2 == 0 {
				positions[keys[i]] = protoBlock * rng.Intn(1+n/2)
			}
		}
		if trial%3 == 0 {
			sort.SliceStable(keys, func(i, j int) bool { return positions[keys[i]] < positions[keys[j]] })
		}
		want := append([]Key(nil), keys...)
		all := true
		for _, k := range want {
			if _, ok := positions[k]; !ok {
				all = false
			}
		}
		if all {
			sort.SliceStable(want, func(i, j int) bool { return positions[want[i]] < positions[want[j]] })
		}
		got := append([]Key(nil), keys...)
		sortByPosition(got, positions)
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("trial %d: position %d holds %x, the stable sort puts %x there", trial, i, []byte(got[i]), []byte(want[i]))
			}
		}
	}
}
