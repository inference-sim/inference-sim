package metrics

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kv"
	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/testgz"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/upstream"
)

// eosToken is tests/v1/core/utils.py:54@3b3ffc97, which the GPU mock samples last.
const eosToken = 50256

type scenario struct {
	Config struct {
		MaxNumSeqs                int    `json:"max_num_seqs"`
		MaxNumBatchedTokens       int    `json:"max_num_batched_tokens"`
		BlockSize                 int    `json:"block_size"`
		NumBlocks                 int    `json:"num_blocks"`
		MaxModelLen               int    `json:"max_model_len"`
		LongPrefillTokenThreshold int    `json:"long_prefill_token_threshold"`
		EnablePrefixCaching       bool   `json:"enable_prefix_caching"`
		SchedulingPolicy          string `json:"scheduling_policy"`
		MaxLoRAs                  int    `json:"max_loras"`
		Speculative               *struct {
			Method           string `json:"method"`
			K                int    `json:"num_speculative_tokens"`
			Draft            string `json:"draft"`
			ParallelDrafting bool   `json:"parallel_drafting"`
		} `json:"speculative"`
	} `json:"config"`
	Requests []struct {
		ID          string  `json:"id"`
		ArrivalStep int     `json:"arrival_step"`
		Prompt      []int64 `json:"prompt"`
		Output      []int64 `json:"output"`
		MaxTokens   int     `json:"max_tokens"`
		Priority    int     `json:"priority"`
		Accepted    []int   `json:"accepted"`
		// AbortStep is the step before which the request is aborted (0 or absent: never, as
		// step 0 aborts nothing that has not been added); AbortBy is "client" (AsyncLLM.abort:
		// the frontend forgets the request) or "engine" (the engine ends it and sends the abort).
		LoRA      string `json:"lora"`
		AbortStep *int   `json:"abort_step"`
		AbortBy   string `json:"abort_by"`
	} `json:"requests"`
	MaxSteps int `json:"max_steps"`
}

// metricsTrace is oracle/run_metrics.py's output for one scenario.
type metricsTrace struct {
	Provenance struct {
		Tier           int    `json:"tier"`
		VLLMVersion    string `json:"vllm_version"`
		VLLMCommit     string `json:"vllm_commit"`
		ScenarioSHA256 string `json:"scenario_sha256"`
		MockVersion    string `json:"mock_version"`
	} `json:"provenance"`
	Steps   int                  `json:"steps"`
	Series  map[string]float64   `json:"series"`
	PerStep []map[string]float64 `json:"per_step"`
}

// checkProvenance refuses a trace that was not produced from this exact scenario file by
// the pinned vLLM release under the current GPU mock (as core/sched's diff test does).
func checkProvenance(t *testing.T, scenarioPath string, tr metricsTrace) {
	t.Helper()
	raw, err := os.ReadFile(scenarioPath)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(raw)
	var mocks struct {
		Version string `json:"version"`
	}
	readJSON(t, "../../oracle/mocks.json", &mocks)
	p := tr.Provenance
	for _, c := range []struct{ field, got, want string }{
		{"scenario_sha256", p.ScenarioSHA256, hex.EncodeToString(sum[:])},
		{"vllm_version", p.VLLMVersion, upstream.OracleWheelVersion},
		{"vllm_commit", p.VLLMCommit, upstream.OracleCommit},
		{"mock_version", p.MockVersion, mocks.Version},
	} {
		if c.got != c.want {
			t.Fatalf("metrics trace for %s records %s %q, want %q: regenerate it with oracle/run_metrics.py",
				filepath.Base(scenarioPath), c.field, c.got, c.want)
		}
	}
	if p.Tier != 5 {
		t.Fatalf("metrics trace for %s records tier %d, want 5", filepath.Base(scenarioPath), p.Tier)
	}
}

// manifestFamilies returns every family in the manifest by name, with whether it is exact:
// the scheduler decides its value.
func manifestFamilies(t *testing.T) map[string]bool {
	t.Helper()
	var m struct {
		Families []struct{ Name, Class string } `json:"families"`
	}
	readJSON(t, "../../oracle/metrics/manifest.json", &m)
	all := map[string]bool{}
	for _, f := range m.Families {
		all[f.Name] = f.Class == "exact"
	}
	return all
}

// histogramBounds reads the bucket bounds vLLM registered (oracle/metrics/buckets.json),
// for the request-token histograms recomputed for a scenario's max_model_len.
func histogramBounds(t *testing.T, maxModelLen int) []Bucketed {
	t.Helper()
	var b map[string][]float64
	readJSON(t, "../../oracle/metrics/buckets.json", &b)
	var out []Bucketed
	for _, name := range []string{"vllm:iteration_tokens_total", "vllm:request_params_n", "vllm:request_num_preemptions"} {
		out = append(out, Bucketed{Family: name, Bounds: b[name]})
	}
	// request_tokens: a 1-2-5 series capped at max_model_len (vllm/v1/metrics/buckets.py:172-203,
	// 223-228@3b3ffc97).
	tokens := build125(maxModelLen)
	for _, name := range []string{"vllm:request_prompt_tokens", "vllm:request_generation_tokens",
		"vllm:request_max_num_generation_tokens", "vllm:request_params_max_tokens",
		"vllm:request_prefill_kv_computed_tokens"} {
		out = append(out, Bucketed{Family: name, Bounds: tokens})
	}
	return out
}

func build125(max int) []float64 {
	var out []float64
	for scale := 1; ; scale *= 10 {
		for _, m := range []int{1, 2, 5} {
			if m*scale > max {
				return out
			}
			out = append(out, float64(m*scale))
		}
	}
}

// drive runs a scenario through core/sched exactly as oracle/run_metrics.py runs vLLM, and
// feeds every step to the metrics model, calling after (when non-nil) once per step.
func drive(t *testing.T, sc scenario, after func(step int, m *Model)) *Model {
	t.Helper()
	c := sc.Config
	maxLen := c.MaxModelLen
	if maxLen == 0 {
		maxLen = c.MaxNumBatchedTokens
	}
	spec := scenarioSpec(t, sc)
	s, err := sched.New(sched.Config{
		Spec: spec, MaxNumSeqs: c.MaxNumSeqs, MaxNumBatchedTokens: c.MaxNumBatchedTokens, BlockSize: c.BlockSize,
		NumBlocks: c.NumBlocks, MaxModelLen: maxLen, LongPrefillTokenThreshold: c.LongPrefillTokenThreshold,
		EnableChunkedPrefill: true, Policy: sched.Policy(c.SchedulingPolicy), EnablePrefixCaching: c.EnablePrefixCaching,
		ReserveFullSequence: true, MaxLoRAs: c.MaxLoRAs,
	})
	if err != nil {
		t.Fatal(err)
	}
	m := New(histogramBounds(t, maxLen))
	if c.MaxLoRAs > 0 {
		m.WithLoRA(c.MaxLoRAs)
	}
	if c.Speculative != nil {
		m.WithSpeculation(c.Speculative.K)
	}
	reqs := sc.Requests
	accepted := map[string][]int{}
	verifies := map[string]int{}
	sort.SliceStable(reqs, func(i, j int) bool {
		if reqs[i].ArrivalStep != reqs[j].ArrivalStep {
			return reqs[i].ArrivalStep < reqs[j].ArrivalStep
		}
		return reqs[i].ID < reqs[j].ID
	})
	outputs := map[string][]int64{}
	maxTokens := map[string]int{}
	sampled := map[string]int{}
	generated := map[string]int{}
	next := 0
	maxSteps := sc.MaxSteps
	if maxSteps == 0 {
		maxSteps = 10000
	}
	for i := 0; i < maxSteps; i++ {
		for next < len(reqs) && reqs[next].ArrivalStep <= i {
			r := reqs[next]
			mt := r.MaxTokens
			if mt == 0 {
				mt = 1 << 20
			}
			req := &sched.Request{ID: r.ID, Priority: r.Priority, ArrivalTime: float64(r.ArrivalStep),
				Prompt: r.Prompt, MaxTokens: mt, EOS: eosToken}
			if r.LoRA != "" {
				// Adapter ids number from 1 in name order, as the oracle numbers them, and the block
				// key carries the adapter's name and path (kv_cache_utils.py:630-647@3b3ffc97).
				req.LoRA = adapterID(sc, r.LoRA)
				req.LoRAName = r.LoRA
				req.Keys.Extra = []kv.ExtraKey{{"lora", r.LoRA, "/adapters/" + r.LoRA}}
			}
			if err := s.Add(req); err != nil {
				t.Fatal(err)
			}
			outputs[r.ID] = r.Output
			accepted[r.ID] = r.Accepted
			maxTokens[r.ID] = mt
			next++
		}
		// Aborts, before the step runs (oracle/run_metrics.py). A client's abort is forgotten by
		// the frontend and counted nowhere; one the engine sends is a finish with reason abort.
		var forgotten []string
		var abortFins []Finish
		var abortIDs []string
		for _, r := range reqs {
			if r.AbortStep != nil && *r.AbortStep == i && s.Request(r.ID) != nil && !s.Request(r.ID).IsFinished() {
				abortIDs = append(abortIDs, r.ID)
			}
		}
		sort.Strings(abortIDs)
		for _, id := range abortIDs {
			r := s.Request(id)
			by := "client"
			for _, q := range reqs {
				if q.ID == id && q.AbortBy != "" {
					by = q.AbortBy
				}
			}
			if by == "client" {
				forgotten = append(forgotten, id)
			} else {
				abortFins = append(abortFins, Finish{ID: id, Reason: "abort", PromptTokens: len(r.Prompt),
					GenerationTokens: generated[id], Preemptions: r.NumPreemptions, MaxTokens: maxTokens[id]})
			}
		}
		s.Abort(abortIDs)
		if !s.HasUnfinished() && next == len(reqs) {
			if len(forgotten) > 0 || len(abortFins) > 0 {
				m.Step(Step{Forgotten: forgotten, Finished: abortFins, EngineAborts: len(abortFins), Emitted: map[string]int{}})
			}
			break
		}
		out := s.Schedule()
		// Use a positive virtual timestamp even on step zero: run_metrics.py
		// normalizes a wall-clock gauge to 1 only for a positive timestamp.
		step := Step{At: int64(i+1) * 1_000_000, Scheduled: out.Scheduled, Preempted: out.Preempted, Emitted: map[string]int{},
			Forgotten: forgotten, Finished: abortFins, EngineAborts: len(abortFins)}
		for _, id := range out.NewIDs {
			r := s.Request(id)
			hit, looked := out.PrefixHit[id]
			if !looked {
				continue
			}
			step.Admitted = append(step.Admitted, Admission{ID: id, PromptTokens: r.NumTokens(),
				LocalHit: hit, Preempted: r.NumPreemptions > 0, CacheLookup: c.EnablePrefixCaching})
		}
		mock := map[string][]int64{}
		pendingGot := map[string]int{}
		before := map[string]int{}
		for id := range out.Scheduled {
			before[id] = len(s.Request(id).Output)
			if s.Request(id).IsPrefillChunk {
				continue
			}
			// The shared GPU mock, as oracle/run_metrics.py runs it: one token, plus the drafts the
			// scenario accepts at this verify step (at most the real drafts).
			n := 1
			if drafts := out.SpecDecode[id]; len(drafts) > 0 {
				real := 0
				for _, d := range drafts {
					if d >= 0 {
						real++
					}
				}
				plan, v := accepted[id], verifies[id]
				verifies[id] = v + 1
				a := 0
				if v < len(plan) {
					a = plan[v]
				}
				a = min(a, real)
				n = 1 + a
			}
			o := outputs[id]
			got := 0
			for j := 0; j < n && sampled[id] < len(o); j++ {
				k := sampled[id]
				if k == len(o)-1 {
					mock[id] = append(mock[id], eosToken)
				} else {
					mock[id] = append(mock[id], o[k])
				}
				sampled[id] = k + 1
				got++
			}
			if drafts := out.SpecDecode[id]; len(drafts) > 0 {
				// observe_draft counts the accepted drafts: the tokens sampled beyond the one
				// the step always samples, num_sampled_tokens_per_step (scheduler.py:2659-2686@3b3ffc97).
				step.Drafts = append(step.Drafts, Draft{Proposed: len(drafts), Accepted: max(got-1, 0)})
			}
			if generated[id] == 0 {
				step.FirstTokens = append(step.FirstTokens, id)
			}
			// generated[id] and step.Emitted are the tokens the request keeps: a request that
			// stops mid-way discards the rest (_update_request_with_output), which the
			// scheduler does when it applies the step, so they are settled after Update below.
			pendingGot[id] = got
		}
		prompts := map[string]int{}
		preemptions := map[string]int{}
		for id := range out.Scheduled {
			r := s.Request(id)
			prompts[id] = len(r.Prompt)
			preemptions[id] = r.NumPreemptions
		}
		fins := s.Update(out, mock)
		finalLen := map[string]int{}
		for _, f := range fins {
			finalLen[f.ID] = f.Output
		}
		for id, got := range pendingGot {
			kept := got
			if n, done := finalLen[id]; done {
				kept = min(got, n-before[id])
			}
			generated[id] += kept
			step.Emitted[id] = kept
		}
		// vLLM exposes the adapter only when the frontend sees an output, in
		// scheduler order (vllm/v1/core/sched/scheduler.py:2618,2766-2768@3b3ffc97).
		if c.MaxLoRAs > 0 {
			for _, r := range out.Reqs {
				if r.LoRAName != "" && step.Emitted[r.ID] > 0 {
					step.LoRAOutputs = append(step.LoRAOutputs, LoRAOutput{ID: r.ID, Name: r.LoRAName, Finished: !r.Live()})
				}
			}
		}
		if c.Speculative != nil && len(out.Scheduled) > 0 {
			drafts := map[string][]int64{}
			for id := range out.Scheduled {
				drafts[id] = make([]int64, c.Speculative.K)
			}
			s.UpdateDrafts(drafts)
		}
		for _, f := range fins {
			reason := map[sched.Status]string{sched.FinishedStopped: "stop", sched.FinishedLength: "length"}[f.Status]
			step.Finished = append(step.Finished, Finish{ID: f.ID, Reason: reason, PromptTokens: prompts[f.ID],
				GenerationTokens: generated[f.ID], Preemptions: preemptions[f.ID], MaxTokens: maxTokens[f.ID]})
		}
		nr, nw := s.Counts()
		step.Running, step.Waiting, step.KVUsage = nr, nw, s.KV.Pool.Usage()
		step.Deferred = s.Deferred()
		m.Step(step)
		if after != nil {
			after(i, m)
		}
	}
	return m
}

// LoRA is a derived family. Compare every label combination in both directions,
// including old ones retained by Prometheus. The oracle normalizes the logger's
// wall-clock timestamp to 1 when set (oracle/run_metrics.py:29-41).
func loRADiff(want, got map[string]float64) string {
	const prefix = "vllm:lora_requests_info{"
	w, g := map[string]float64{}, map[string]float64{}
	for key, value := range want {
		if strings.HasPrefix(key, prefix) {
			w[key] = value
		}
	}
	for key, value := range got {
		if strings.HasPrefix(key, prefix) {
			if value > 0 {
				value = 1
			}
			g[key] = value
		}
	}
	if !maps.Equal(w, g) {
		return fmt.Sprintf("LoRA samples: vLLM %v, blis-vllm %v", w, g)
	}
	return ""
}

// TestMetricsAgainstVLLM compares, for every tier-2 scenario, the exact families
// and LoRA activity with the same steps from vLLM 3b3ffc97's PrometheusStatLogger
// (testdata/golden/<name>.metrics.json, written by oracle/run_metrics.py).
func TestMetricsAgainstVLLM(t *testing.T) {
	families := manifestFamilies(t)
	goldens, err := testgz.Glob("testdata/golden/*.metrics.json")
	if err != nil || len(goldens) == 0 {
		t.Fatalf("no metric goldens (%v): generate them with oracle/run_metrics.py (oracle/README.md)", err)
	}
	compared := 0
	for _, g := range goldens {
		name := strings.TrimSuffix(filepath.Base(g), ".metrics.json")
		t.Run(name, func(t *testing.T) {
			var sc scenario
			readJSON(t, filepath.Join("../../oracle/scenarios", name+".json"), &sc)
			var want metricsTrace
			readJSON(t, g, &want)
			checkProvenance(t, filepath.Join("../../oracle/scenarios", name+".json"), want)
			if len(want.PerStep) != want.Steps {
				t.Fatalf("the golden has %d per-step records for %d steps", len(want.PerStep), want.Steps)
			}
			// Step by step: every gauge and counter sample of an exact family, after each step,
			// with the earliest divergence reported (inference-sim issue 2021 B8).
			steps := 0
			first := ""
			got := drive(t, sc, func(i int, m *Model) {
				steps++
				if first != "" || i >= len(want.PerStep) {
					return
				}
				now := m.Series()
				if diff := loRADiff(want.PerStep[i], now); diff != "" {
					first = fmt.Sprintf("step %d, %s", i, diff)
					return
				}
				for _, sample := range sortedSamples(want.PerStep[i]) {
					fam, known := familyOf(sample, families)
					if !known || !families[fam] {
						continue
					}
					compared++
					if g := now[sample]; g != want.PerStep[i][sample] {
						first = fmt.Sprintf("step %d, %s: vLLM %v, blis-vllm %v", i, sample, want.PerStep[i][sample], g)
						return
					}
				}
			}).Series()
			if first != "" {
				t.Errorf("earliest divergence from vLLM 3b3ffc97: %s", first)
			}
			if diff := loRADiff(want.Series, got); diff != "" {
				t.Errorf("final %s", diff)
			}
			if steps != want.Steps {
				t.Errorf("blis-vllm ran %d steps, vLLM %d", steps, want.Steps)
			}
			for sample, w := range want.Series {
				fam, known := familyOf(sample, families)
				if !known {
					t.Errorf("%s: vLLM emits a sample of no family in the manifest", sample)
					continue
				}
				if !families[fam] {
					continue
				}
				g, ok := got[sample]
				if !ok {
					t.Errorf("%s: vLLM %v, blis-vllm emits no such sample", sample, w)
					continue
				}
				compared++
				if g != w {
					t.Errorf("%s: vLLM %v, blis-vllm %v", sample, w, g)
				}
			}
		})
	}
	t.Logf("%d exact samples compared across %d scenarios", compared, len(goldens))
}

// TestMetricsFuzzCorpusAgainstVLLM runs the seeded fuzz corpus (#2021 B8) through the
// metrics comparison: BLIS_VLLM_METRICS_FUZZ_DIR names a directory of oracle/gen_fuzz.py
// scenarios with the series vLLM 3b3ffc97's logger recorded for each (<name>.metrics.json,
// oracle/run_metrics.py in directory mode). CI generates both from the tier-2 seeds.
func TestMetricsFuzzCorpusAgainstVLLM(t *testing.T) {
	dir := os.Getenv("BLIS_VLLM_METRICS_FUZZ_DIR")
	if dir == "" {
		t.Skip("BLIS_VLLM_METRICS_FUZZ_DIR is unset: the metrics fuzz corpus was NOT checked (CI's oracle job sets it)")
	}
	families := manifestFamilies(t)
	goldens, err := testgz.Glob(filepath.Join(dir, "*.metrics.json"))
	if err != nil || len(goldens) == 0 {
		t.Fatalf("no metric traces in %s (%v)", dir, err)
	}
	mismatches, compared := 0, 0
	for _, g := range goldens {
		name := strings.TrimSuffix(filepath.Base(g), ".metrics.json")
		var sc scenario
		readJSON(t, filepath.Join(dir, name+".json"), &sc)
		var want metricsTrace
		readJSON(t, g, &want)
		checkProvenance(t, filepath.Join(dir, name+".json"), want)
		steps := 0
		first := ""
		got := drive(t, sc, func(i int, m *Model) {
			steps++
			if first != "" || i >= len(want.PerStep) {
				return
			}
			now := m.Series()
			if diff := loRADiff(want.PerStep[i], now); diff != "" {
				first = fmt.Sprintf("step %d, %s", i, diff)
				return
			}
			for _, sample := range sortedSamples(want.PerStep[i]) {
				if fam, known := familyOf(sample, families); !known || !families[fam] {
					continue
				}
				compared++
				if now[sample] != want.PerStep[i][sample] {
					first = fmt.Sprintf("step %d, %s: vLLM %v, blis-vllm %v", i, sample, want.PerStep[i][sample], now[sample])
					return
				}
			}
		}).Series()
		if first == "" && sc.Config.MaxLoRAs > 0 && steps != len(want.PerStep) {
			first = fmt.Sprintf("LoRA step count: vLLM %d, blis-vllm %d", len(want.PerStep), steps)
		}
		if first == "" {
			first = loRADiff(want.Series, got)
		}
		for _, sample := range sortedSamples(want.Series) {
			if first != "" {
				break
			}
			if fam, known := familyOf(sample, families); !known || !families[fam] {
				continue
			}
			compared++
			if got[sample] != want.Series[sample] {
				first = fmt.Sprintf("final %s: vLLM %v, blis-vllm %v", sample, want.Series[sample], got[sample])
			}
		}
		if first != "" {
			mismatches++
			t.Errorf("%s: earliest divergence from vLLM 3b3ffc97: %s", name, first)
		}
	}
	t.Logf("metrics fuzz corpus: %d scenarios, %d samples compared, %d mismatches", len(goldens), compared, mismatches)
}

// familyOf maps a sample to the family the manifest names: a histogram sample drops its
// _bucket, _count or _sum; a counter's sample carries a _total that the family name has
// only when its definition spelled it (prometheus_client strips one _total and adds one
// back).
func familyOf(sample string, families map[string]bool) (string, bool) {
	name := sample
	if i := strings.IndexByte(name, '{'); i >= 0 {
		name = name[:i]
	}
	for _, suffix := range []string{"_bucket", "_count", "_sum"} {
		if base := strings.TrimSuffix(name, suffix); base != name {
			if _, ok := families[base]; ok {
				return base, true
			}
		}
	}
	if _, ok := families[name]; ok {
		return name, true
	}
	base := strings.TrimSuffix(name, "_total")
	_, ok := families[base]
	return base, ok
}

func sortedSamples(m map[string]float64) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func readJSON(t *testing.T, path string, v any) {
	t.Helper()
	raw, err := testgz.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, v); err != nil {
		t.Fatalf("%s: %v", path, fmt.Errorf("%w", err))
	}
}

// draftNextnLayers reads an MTP drafter's num_nextn_predict_layers from its configuration-only
// checkpoint under oracle/drafts, the file vLLM's SpeculativeConfig reads in the oracle (as
// core/sched's driver reads it): the prefill lookahead of a multi-module MTP drafter turns on it.
func draftNextnLayers(t *testing.T, draft string) int {
	t.Helper()
	if draft == "" {
		return 0
	}
	var c struct {
		Layers int `json:"num_nextn_predict_layers"`
	}
	readJSON(t, filepath.Join("..", "..", "oracle", "drafts", draft, "config.json"), &c)
	return c.Layers
}

// scenarioSpec is the speculative configuration a scenario states, resolved as core/sched's driver
// resolves it (and oracle/run_metrics.py's vLLM): the zero Spec without a drafter.
func scenarioSpec(t *testing.T, sc scenario) sched.Spec {
	t.Helper()
	c := sc.Config.Speculative
	if c == nil {
		return sched.Spec{}
	}
	return sched.ResolveSpec(sched.SpecOptions{Method: c.Method, NumTokens: c.K, ParallelDrafting: c.ParallelDrafting,
		NextnPredictLayers: draftNextnLayers(t, c.Draft), DraftModelType: draftModelType(t, c.Draft)})
}

// draftModelType is a drafter checkpoint's model_type, "" for none (as core/sched's driver reads
// it): a minimax_m3_mtp drafter is one module whatever its num_nextn_predict_layers, so its prefill
// lookahead is 1 (use_multi_module_mtp, vllm/config/speculative.py:2132-2146@3b3ffc97).
func draftModelType(t *testing.T, draft string) string {
	t.Helper()
	if draft == "" {
		return ""
	}
	var c struct {
		ModelType string `json:"model_type"`
	}
	readJSON(t, filepath.Join("..", "..", "oracle", "drafts", draft, "config.json"), &c)
	return c.ModelType
}

// adapterID is the lora_int_id the oracle gives an adapter: numbered from 1 in name order.
func adapterID(sc scenario, name string) int {
	names := map[string]bool{}
	for _, r := range sc.Requests {
		if r.LoRA != "" {
			names[r.LoRA] = true
		}
	}
	sorted := make([]string, 0, len(names))
	for n := range names {
		sorted = append(sorted, n)
	}
	sort.Strings(sorted)
	return sort.SearchStrings(sorted, name) + 1
}

// The metrics driver resolves a drafter as core/sched's driver does. The mtp-4 checkpoint is a
// minimax_m3_mtp drafter with four nextn layers: vLLM runs it as one module, so its prefill
// lookahead is 1, not K (use_multi_module_mtp, vllm/config/speculative.py:2132-2146@3b3ffc97).
// Without the model type the driver reserved K-1 more blocks per prefill and drifted from vLLM's
// kv_cache_usage_perc (fuzz-5004 of oracle/gen_fuzz.py, step 3). A multi-module drafter keeps K.
func TestDriverResolvesTheDrafterAsTheSchedulerDriverDoes(t *testing.T) {
	for _, tc := range []struct {
		draft string
		want  int
	}{{"mtp-4", 1}, {"", 4}} {
		var sc scenario
		sc.Config.Speculative = &struct {
			Method           string `json:"method"`
			K                int    `json:"num_speculative_tokens"`
			Draft            string `json:"draft"`
			ParallelDrafting bool   `json:"parallel_drafting"`
		}{Method: "mtp", K: 4, Draft: tc.draft}
		if tc.draft == "" {
			// A multi-module MTP drafter: four nextn layers and no model type.
			got := sched.ResolveSpec(sched.SpecOptions{Method: "mtp", NumTokens: 4, NextnPredictLayers: 4}).PrefillLookahead
			if got != tc.want {
				t.Errorf("multi-module MTP drafter: prefill lookahead %d, want %d", got, tc.want)
			}
			continue
		}
		if got := scenarioSpec(t, sc).PrefillLookahead; got != tc.want {
			t.Errorf("drafter %s: prefill lookahead %d, want %d", tc.draft, got, tc.want)
		}
	}
}
