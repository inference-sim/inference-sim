package vllm

import (
	"encoding/json"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"

	"github.com/inference-sim/inference-sim/engines/vllm/internal/testgz"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/upstream"
)

// tieringFamilyTotals flattens the engine's published tiering families to family name -> the sum of
// its samples' values, for assertions that do not depend on the label split.
func tieringFamilyTotals(fams []engine.Family) map[string]float64 {
	out := map[string]float64{}
	for _, f := range fams {
		var sum float64
		for _, s := range f.Samples {
			sum += s.Value
		}
		out[f.Name] = sum
	}
	return out
}

// TestFSTierSurfacesTieringMetrics drives the fs tier through the engine (a writer that cascades a
// prompt's chunks to the shared fs tier, then a reader that promotes them) and checks that the
// TieringOffloadingManager's own series, discarded before #2621, now reach the engine's published
// metrics (OffloadTieringMetrics) with non-trivial values: the reader's promotion shows
// chunk_queries, chunk_hits and read_bytes, and a promotion records one observation of the
// promotion-latency histogram (its _count). Only the 18 target families surface — no CPU-primary
// family (#2290) leaks in — and the clock counters read_time and write_time carry no honest value on
// virtual time, so they are published by neither (PublishedSamples drops them).
func TestFSTierSurfacesTieringMetrics(t *testing.T) {
	files := sharedFiles{}

	w := mustEngine(t, fsTier)
	w.ShareTierStorage(files.storage)
	a := req("a", 96, 2)
	if err := w.Add(a, 0); err != nil {
		t.Fatal(err)
	}
	runOne(t, w, 5)
	// Every family the writer publishes is one of the 18 this workstream surfaces: a CPU-primary
	// family (vllm:kv_offload_cpu_*) or an out-of-scope tiering family (keys_queried, sync_time,
	// backpressure) leaking through would be a scope error.
	for _, f := range w.OffloadTieringMetrics() {
		if !strings.HasPrefix(f.Name, "vllm:kv_offload_tiering_") {
			t.Errorf("published non-tiering family %q", f.Name)
		}
		switch strings.TrimPrefix(f.Name, "vllm:kv_offload_tiering_") {
		case "lookup_keys_queried", "lookup_sync_time", "backpressure_store_latency_ema",
			"backpressure_stores_dropped", "backpressure_blocks_dropped", "read_time", "write_time":
			t.Errorf("published out-of-scope tiering family %q", f.Name)
		}
	}

	r := mustEngine(t, fsTier)
	r.ShareTierStorage(files.storage)
	b := req("b", 0, 2)
	b.Prompt = append(append([]int32(nil), a.Prompt...), 7, 8, 9, 10)
	if err := r.Add(b, 0); err != nil {
		t.Fatal(err)
	}
	runTiers(t, r, nil)

	fams := r.OffloadTieringMetrics()
	reader := tieringFamilyTotals(fams)
	for _, name := range []string{
		"vllm:kv_offload_tiering_chunk_queries",
		"vllm:kv_offload_tiering_chunk_hits",
		"vllm:kv_offload_tiering_read_bytes",
	} {
		if v, ok := reader[name]; !ok || v <= 0 {
			t.Errorf("reader %s = %v (present %v); promoting the shared prefix should have made it non-trivial", name, v, ok)
		}
	}
	// A promotion records one observation of the latency histogram, surfaced as its observation
	// count (a histogram family with a _count sample), never an elapsed-time value.
	var latency *engine.Family
	for i := range fams {
		if fams[i].Name == "vllm:kv_offload_tiering_promotion_latency_seconds" {
			latency = &fams[i]
		}
	}
	if latency == nil {
		t.Errorf("reader published no promotion_latency_seconds family")
	} else {
		if latency.Kind != engine.Histogram {
			t.Errorf("promotion_latency_seconds kind %q, want histogram", latency.Kind)
		}
		for _, s := range latency.Samples {
			if !strings.HasSuffix(s.Name, "_count") {
				t.Errorf("promotion_latency_seconds sample %q: a clock histogram publishes only its _count on virtual time", s.Name)
			}
			if s.Value <= 0 {
				t.Errorf("promotion_latency_seconds %s = %v, want at least one observation", s.Name, s.Value)
			}
		}
	}
	// The clock counters are refused: no family carries a wall-clock sum the port does not derive.
	for _, f := range fams {
		if f.Name == "vllm:kv_offload_tiering_read_time" || f.Name == "vllm:kv_offload_tiering_write_time" {
			t.Errorf("published %s: a clock counter has no honest value on virtual time and must stay refused", f.Name)
		}
	}
}

// pendingTieringMetrics is testdata/golden-tiering-metrics.pending.json: the derived metrics goldens
// (#2607) wait for an issue, for the release the build models, until the Linux oracle dispatch
// records them (the diff-test can only run where vLLM runs, inference-sim#3121 note: oracle is
// Linux-only). It mirrors the FID-5 quartet's pending bootstrap.
type pendingTieringMetrics struct {
	Release  string `json:"release"`
	WaitsFor string `json:"waits_for"`
	Why      string `json:"why"`
}

// tieringMetricsGolden is one scenario's derived golden, as the Linux oracle's run_offloading.py
// (run_tiered, extended to dump the TieringOffloadingManager's accumulated get_stats) would write
// it: the final published series by sample name, each clock histogram as its observation count (its
// _count), each clock counter (read_time, write_time) omitted, exactly as PublishedSamples records
// the honest part on virtual time.
type tieringMetricsGolden struct {
	Provenance struct {
		VLLMCommit     string `json:"vllm_commit"`
		ScenarioSHA256 string `json:"scenario_sha256"`
	} `json:"provenance"`
	Series map[string]float64 `json:"series"`
}

const tieringMetricsGoldenDir = "testdata/golden-tiering-metrics"

// TestTieringMetricsAgainstVLLM compares, for every tiering scenario the Linux oracle recorded, the
// engine's accumulated tiering published series with vLLM 3b3ffc97's own TieringOffloadingManager
// get_stats for the same steps (testdata/golden-tiering-metrics/<name>.metrics.json). The clock
// histograms are compared as observation counts and the clock counters are compared as absent, the
// honest reproduction on the simulator's virtual time (#2607). Until the oracle dispatch records the
// goldens, the sentinel defers the test (the oracle runs only on Linux); the comparison below runs
// once a golden lands and the sentinel is removed.
func TestTieringMetricsAgainstVLLM(t *testing.T) {
	goldens, err := testgz.Glob(filepath.Join(tieringMetricsGoldenDir, "*.metrics.json"))
	if err != nil {
		t.Fatal(err)
	}
	if raw, rerr := testgz.ReadFile(filepath.Join("testdata", "golden-tiering-metrics.pending.json")); rerr == nil {
		var p pendingTieringMetrics
		if err := json.Unmarshal(raw, &p); err != nil {
			t.Fatalf("golden-tiering-metrics.pending.json: %v", err)
		}
		switch {
		case len(goldens) > 0:
			t.Fatalf("testdata/golden-tiering-metrics holds %d golden(s) and golden-tiering-metrics.pending.json: remove the sentinel", len(goldens))
		case p.Release != upstream.Tag:
			t.Fatalf("golden-tiering-metrics.pending.json defers for %s, and the build models %s: record the goldens (%s)", p.Release, upstream.Tag, p.WaitsFor)
		case !strings.HasPrefix(p.WaitsFor, "https://github.com/inference-sim/"):
			t.Fatalf("golden-tiering-metrics.pending.json waits for %q, not an inference-sim issue", p.WaitsFor)
		}
		t.Skipf("tiering metrics derived diff-test pending for %s until %s: %s", p.Release, p.WaitsFor, p.Why)
	}
	if len(goldens) == 0 {
		t.Fatalf("no tiering metric goldens and no pending sentinel: record them with the Linux oracle (oracle/README.md) or add golden-tiering-metrics.pending.json")
	}
	for _, g := range goldens {
		name := strings.TrimSuffix(filepath.Base(g), ".metrics.json")
		t.Run(name, func(t *testing.T) {
			var sc tierScenario
			readTierJSON(t, filepath.Join("..", "..", "oracle", "scenarios", "offloading-tiering", name+".json"), &sc)
			var want tieringMetricsGolden
			readTierJSON(t, g, &want)
			if want.Provenance.VLLMCommit != upstream.OracleCommit {
				t.Fatalf("golden %s records vllm_commit %q, want %q: regenerate it with the oracle", name, want.Provenance.VLLMCommit, upstream.OracleCommit)
			}
			// Every family the surface ledger marks modelled must appear in the golden, so a family
			// that is modelled but no scenario exercises fails here instead of slipping past the
			// one-way comparison below (which only walks the families the golden names). The 4 refused
			// families are not required (they carry no honest value on virtual time, #2607).
			for _, fam := range modelledTieringFamilies {
				if !seriesHasFamily(want.Series, fam) {
					t.Errorf("golden %s has no sample of modelled family %s: a modelled tiering family must be exercised by the golden set (#2607)", name, fam)
				}
			}
			// The accumulated series matches vLLM's, driven both synchronously and with vLLM's batch
			// queue (async scheduling, max_concurrent_batches 2). The async path settles a trailing
			// cascade through drainEmpty's metrics fold (review B); the tiering manager's get_stats is
			// mode-independent, so both drives assert the same golden.
			check := func(t *testing.T, got map[string]float64) {
				for sample, w := range want.Series {
					g, ok := got[sample]
					if !ok {
						t.Errorf("%s: vLLM %v, the engine publishes no such sample", sample, w)
						continue
					}
					if g != w {
						t.Errorf("%s: vLLM %v, the engine %v", sample, w, g)
					}
				}
				// No read_time or write_time sample is in the golden (the oracle omits the clock
				// counters), and the engine publishes none either.
				for sample := range got {
					if strings.Contains(sample, "_read_time") || strings.Contains(sample, "_write_time") {
						t.Errorf("%s: the engine published a clock counter that must stay refused on virtual time", sample)
					}
				}
			}
			t.Run("sync", func(t *testing.T) { check(t, flattenTieringSamples(driveTieringForMetrics(t, &sc))) })
			t.Run("async", func(t *testing.T) {
				// The batch queue (async scheduling, max_concurrent_batches 2) must settle the
				// cascade-path families review B's drainEmpty fold governs -- the in-flight cascade
				// gauge, its primary-read usage and the cascade write-byte counter, each left stale by
				// the batch-queue path before the fold -- to the same settled values the golden holds
				// (verified below: without the fold these stay non-zero / short). The read-side
				// lookup/promotion families are not asserted here: the tiering oracle runs only
				// synchronously (run_offloading.py run_tiered), so there is no async golden, and
				// driving the batch queue by hand does not reproduce vLLM's exact per-request
				// lookup/promotion count; those families are not what the settlement fold governs.
				got := flattenTieringSamples(driveTieringForMetricsAsync(t, &sc))
				checked := 0
				for sample, w := range want.Series {
					if !sampleInFamilies(sample, asyncSettledTieringFamilies) {
						continue
					}
					checked++
					if g, ok := got[sample]; !ok {
						t.Errorf("%s: vLLM %v, the async engine publishes no such sample (the batch-queue fold must reach it)", sample, w)
					} else if g != w {
						t.Errorf("%s: vLLM %v, the async engine %v: the batch-queue settling fold (review B) must reach the settled value", sample, w, g)
					}
				}
				if checked == 0 {
					t.Fatalf("golden %s names no settlement family to assert under async", name)
				}
				for sample := range got {
					if strings.Contains(sample, "_read_time") || strings.Contains(sample, "_write_time") {
						t.Errorf("%s: the async engine published a clock counter that must stay refused on virtual time", sample)
					}
				}
			})
		})
	}
}

// modelledTieringFamilies are the kv_offload_tiering_* families the surface ledger marks modelled
// (engines/vllm/tools/surface/status.json): the 12 the engine both tracks and surfaces faithfully on
// virtual time, so each must be exercised by the goldens. The 4 refused families
// (cascade_job_failures, promotion_job_failures, promotion_allocation_failures,
// deferred_release_hold_seconds) carry no honest value the port derives on virtual time, are emitted
// as zero and absent from the goldens, so they are not required here (#2607, #2621).
var modelledTieringFamilies = []string{
	"vllm:kv_offload_tiering_active_cascade_jobs",
	"vllm:kv_offload_tiering_active_promotion_jobs",
	"vllm:kv_offload_tiering_chunk_hits",
	"vllm:kv_offload_tiering_chunk_queries",
	"vllm:kv_offload_tiering_deferred_release_chunks",
	"vllm:kv_offload_tiering_lookup_async_delay_seconds",
	"vllm:kv_offload_tiering_lookup_sync_delay_seconds",
	"vllm:kv_offload_tiering_primary_read_usage_perc",
	"vllm:kv_offload_tiering_primary_write_usage_perc",
	"vllm:kv_offload_tiering_promotion_latency_seconds",
	"vllm:kv_offload_tiering_read_bytes",
	"vllm:kv_offload_tiering_write_bytes",
}

// asyncSettledTieringFamilies are the cascade-path families the batch-queue path left stale before
// review B's drainEmpty fold: the in-flight cascade-job gauge, its primary-read usage gauge, and the
// cascade write-byte counter. The async diff-test asserts these settle to the golden -- the point of
// issue B -- and not the read-side lookup/promotion families, which a hand-driven batch queue does
// not reproduce exactly and for which no async oracle golden exists.
var asyncSettledTieringFamilies = []string{
	"vllm:kv_offload_tiering_active_cascade_jobs",
	"vllm:kv_offload_tiering_primary_read_usage_perc",
	"vllm:kv_offload_tiering_write_bytes",
}

// seriesHasFamily reports whether a golden's series holds a sample of the family: its bare name (a
// gauge), or the family with the _total counter or _count histogram suffix, before the label set.
func seriesHasFamily(series map[string]float64, fam string) bool {
	for k := range series {
		if sampleFamily(k) == fam {
			return true
		}
	}
	return false
}

// sampleFamily is a sample key's family: its name without the label set and without the _total
// counter or _count histogram suffix.
func sampleFamily(sample string) string {
	base := sample
	if i := strings.IndexByte(base, '{'); i >= 0 {
		base = base[:i]
	}
	base = strings.TrimSuffix(base, "_total")
	base = strings.TrimSuffix(base, "_count")
	return base
}

// sampleInFamilies reports whether a sample key belongs to one of the families (by base name).
func sampleInFamilies(sample string, families []string) bool {
	base := sampleFamily(sample)
	for _, f := range families {
		if base == f {
			return true
		}
	}
	return false
}

// flattenTieringSamples keys published families by the full Prometheus sample name (family + suffix,
// with its sorted label set), the key an oracle golden records.
func flattenTieringSamples(fams []engine.Family) map[string]float64 {
	out := map[string]float64{}
	for _, f := range fams {
		for _, s := range f.Samples {
			out[sampleKey(s)] = s.Value
		}
	}
	return out
}

func sampleKey(s engine.Sample) string {
	if len(s.Labels) == 0 {
		return s.Name
	}
	keys := make([]string, 0, len(s.Labels))
	for k := range s.Labels {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var b strings.Builder
	b.WriteString(s.Name)
	b.WriteByte('{')
	for i, k := range keys {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(k)
		b.WriteString("=\"")
		b.WriteString(s.Labels[k])
		b.WriteByte('"')
	}
	b.WriteByte('}')
	return b.String()
}

func readTierJSON(t *testing.T, path string, v any) {
	t.Helper()
	raw, err := testgz.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, v); err != nil {
		t.Fatalf("%s: %v", path, err)
	}
}

// driveTieringForMetrics runs sc through the engine to completion, settling the CPU and tier
// transports the oracle's worker mock settles, and returns the accumulated tiering published series.
// It mirrors tierRun's transport rule (a CPU transfer reported before the schedule the oracle's
// worker reports it at, every tier job and lookup settled before the next step) without recording
// the per-step state the step-by-step diff-test reads, since the metrics golden holds the run's
// accumulated series.
func driveTieringForMetrics(t *testing.T, sc *tierScenario) []engine.Family {
	t.Helper()
	eng, err := build(t, tierEngineBlock(t, sc))()
	if err != nil {
		t.Fatal(err)
	}
	e := eng.(*Engine)
	reqs := sc.Requests
	sort.SliceStable(reqs, func(i, j int) bool {
		if reqs[i].ArrivalStep != reqs[j].ArrivalStep {
			return reqs[i].ArrivalStep < reqs[j].ArrivalStep
		}
		return reqs[i].ID < reqs[j].ID
	})
	delay := func(id string, store bool) int {
		for _, r := range reqs {
			if r.ID == id {
				if store && r.StoreDelay != nil {
					return *r.StoreDelay
				}
				if !store && r.LoadDelay != nil {
					return *r.LoadDelay
				}
			}
		}
		d := sc.Config.Transfer.LoadDelay
		if store {
			d = sc.Config.Transfer.StoreDelay
		}
		if d == nil {
			return 1
		}
		return *d
	}
	steps := sc.MaxSteps
	if steps == 0 {
		steps = 64
	}
	due := map[engine.TransferID]int{}
	next, now := 0, engine.Time(0)
	for step := 0; step < steps+3; step++ {
		for ; next < len(reqs) && reqs[next].ArrivalStep <= step; next++ {
			r := reqs[next]
			er := engine.Request{ID: r.ID, Priority: r.Priority, MaxOutputTokens: r.MaxTokens}
			for _, p := range r.Prompt {
				er.Prompt = append(er.Prompt, int32(p))
			}
			for _, o := range r.Output {
				er.Output = append(er.Output, int32(o))
			}
			if r.KVTransferParams != nil {
				raw, err := json.Marshal(r.KVTransferParams)
				if err != nil {
					t.Fatal(err)
				}
				er.Tags = map[string]string{TagKVTransferParams: string(raw)}
			}
			if err := e.Add(er, now); err != nil {
				t.Fatal(err)
			}
		}
		if !e.s.HasRequests() {
			if next == len(reqs) {
				break
			}
			now += 1000
			continue
		}
		var ready []engine.TransferID
		for id, at := range due {
			if at <= step {
				ready = append(ready, id)
			}
		}
		sort.Slice(ready, func(i, j int) bool { return ready[i] < ready[j] })
		for _, id := range ready {
			delete(due, id)
			if err := e.TransferDone(id, true, now); err != nil {
				t.Fatal(err)
			}
		}
		b, err := e.Schedule(now)
		if err != nil {
			t.Fatal(err)
		}
		for _, tr := range b.TransfersStarted {
			if tr.Tier != "cpu" {
				continue
			}
			if tr.Kind == engine.TransferLoad {
				due[tr.ID] = step + delay(tr.Request, false)
			} else {
				due[tr.ID] = step + 1 + delay(tr.Request, true)
			}
		}
		if !b.Empty() {
			now += e.StepTime(b)
			if _, err := e.Complete(b.ID, engine.Outcome{}, now); err != nil {
				t.Fatal(err)
			}
		}
		settleTiers(e)
	}
	return e.OffloadTieringMetrics()
}

// driveTieringForMetricsAsync drives sc to completion with vLLM's batch queue (async_scheduling,
// max_concurrent_batches 2) and returns the accumulated tiering published series. It completes the
// oldest in-flight batch when the engine's loop blocks, as step_with_batch_queue does
// (vllm/v1/engine/core.py:774-901@3b3ffc97; core/vllm's driveBatchQueue), and settles the CPU and fs
// transports each step as driveTieringForMetrics does. Under the batch queue an empty step is applied
// by drainEmpty rather than Complete, where review B's fold folds the step's get_stats; the tiering
// manager's get_stats is mode-independent, so the series must match the synchronous golden -- proving
// the async/PP settling path reaches the same settled values (#2621, review B).
func driveTieringForMetricsAsync(t *testing.T, sc *tierScenario) []engine.Family {
	t.Helper()
	eng, err := build(t, tierEngineBlock(t, sc)+"async_scheduling: true\n")()
	if err != nil {
		t.Fatal(err)
	}
	e := eng.(*Engine)
	reqs := sc.Requests
	sort.SliceStable(reqs, func(i, j int) bool {
		if reqs[i].ArrivalStep != reqs[j].ArrivalStep {
			return reqs[i].ArrivalStep < reqs[j].ArrivalStep
		}
		return reqs[i].ID < reqs[j].ID
	})
	delay := func(id string, store bool) int {
		for _, r := range reqs {
			if r.ID == id {
				if store && r.StoreDelay != nil {
					return *r.StoreDelay
				}
				if !store && r.LoadDelay != nil {
					return *r.LoadDelay
				}
			}
		}
		d := sc.Config.Transfer.LoadDelay
		if store {
			d = sc.Config.Transfer.StoreDelay
		}
		if d == nil {
			return 1
		}
		return *d
	}
	steps := sc.MaxSteps
	if steps == 0 {
		steps = 64
	}
	due := map[engine.TransferID]int{}
	var inFlight []engine.BatchID
	next := 0
	for step := 0; step < (steps+3)*2+8; step++ {
		now := engine.Time(step)
		for ; next < len(reqs) && reqs[next].ArrivalStep <= step; next++ {
			r := reqs[next]
			er := engine.Request{ID: r.ID, Priority: r.Priority, MaxOutputTokens: r.MaxTokens}
			for _, p := range r.Prompt {
				er.Prompt = append(er.Prompt, int32(p))
			}
			for _, o := range r.Output {
				er.Output = append(er.Output, int32(o))
			}
			if r.KVTransferParams != nil {
				raw, err := json.Marshal(r.KVTransferParams)
				if err != nil {
					t.Fatal(err)
				}
				er.Tags = map[string]string{TagKVTransferParams: string(raw)}
			}
			if err := e.Add(er, now); err != nil {
				t.Fatal(err)
			}
		}
		if !e.s.HasRequests() && len(inFlight) == 0 {
			if next == len(reqs) {
				break
			}
			continue
		}
		var ready []engine.TransferID
		for id, at := range due {
			if at <= step {
				ready = append(ready, id)
			}
		}
		sort.Slice(ready, func(i, j int) bool { return ready[i] < ready[j] })
		for _, id := range ready {
			delete(due, id)
			if err := e.TransferDone(id, true, now); err != nil {
				t.Fatal(err)
			}
		}
		b, err := e.Schedule(now)
		if err != nil && err != engine.ErrNoCapacity {
			t.Fatal(err)
		}
		if err == nil {
			for _, tr := range b.TransfersStarted {
				if tr.Tier != "cpu" {
					continue
				}
				if tr.Kind == engine.TransferLoad {
					due[tr.ID] = step + delay(tr.Request, false)
				} else {
					due[tr.ID] = step + 1 + delay(tr.Request, true)
				}
			}
			if !b.Empty() {
				inFlight = append(inFlight, b.ID)
			}
		}
		// Complete the oldest in-flight batch when the loop blocks (the queue is full or nothing more
		// can be scheduled), as step_with_batch_queue pops it; the empty settling steps apply through
		// drainEmpty inside Schedule above.
		if e.blocked && len(inFlight) > 0 {
			if _, err := e.Complete(inFlight[0], engine.Outcome{}, now); err != nil {
				t.Fatal(err)
			}
			inFlight = inFlight[1:]
		}
		settleTiers(e)
	}
	// Drain any batch still in flight, settling the tiers after each, so the last cascade folds.
	for len(inFlight) > 0 {
		if _, err := e.Complete(inFlight[0], engine.Outcome{}, engine.Time((steps+3)*2+8)); err != nil {
			t.Fatal(err)
		}
		inFlight = inFlight[1:]
		settleTiers(e)
	}
	return e.OffloadTieringMetrics()
}
