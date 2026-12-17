package harness

import (
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	blisschemas "github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"

	"github.com/inference-sim/inference-sim/engines/vllm/core/build"
	"github.com/inference-sim/inference-sim/engines/vllm/core/kernelmodel"
)

// The variant scenario a point runs carries the point's resolved run settings and nothing
// else changed: the kernel and `blis replay` both read the engine from it, so a setting lost
// on the way would be simulated at the committed value while reported as measured.
func TestScenarioVariantCarriesTheResolvedSettings(t *testing.T) {
	const name = "gpt-oss-120b-h200-fp4-vllm-tp4.yaml"
	src := filepath.Join(testScenarios(), name)
	for _, pc := range []PointConfig{
		{MaxNumSeqs: 37, MaxNumBatchedTokens: 4097, BlockSize: 32, PrefixCachingDisabled: true,
			MaxModelLen: 2304, GPUMemoryUtilization: 0.95, EnableExpertParallel: true},
		{MaxNumSeqs: 1024, MaxNumBatchedTokens: 16384, BlockSize: 16, PrefixCachingDisabled: false,
			MaxModelLen: 9472, GPUMemoryUtilization: 0.9, EnableExpertParallel: false},
		{MaxNumSeqs: 1024, MaxNumBatchedTokens: 16384, BlockSize: 16, MaxModelLen: 9472,
			GPUMemoryUtilization: 0.9, MaxCUDAGraphCaptureSize: func() *int { c := 256; return &c }()},
	} {
		dst := filepath.Join(t.TempDir(), name)
		if err := writeScenarioVariant(src, dst, pc, nil); err != nil {
			t.Fatalf("writeScenarioVariant: %v", err)
		}
		wantSc, wantDep, err := blisschemas.LoadBundle(src)
		if err != nil {
			t.Fatal(err)
		}
		gotSc, gotDep, err := blisschemas.LoadBundle(dst)
		if err != nil {
			t.Fatalf("the variant does not load as a scenario: %v", err)
		}
		// The variant states each run setting, read back by its key as the gap report reads it:
		// prefix caching in both directions, and expert parallelism off as unstated (nil).
		wantKeys := map[string]any{
			"max_num_seqs": float64(pc.MaxNumSeqs), "max_num_batched_tokens": float64(pc.MaxNumBatchedTokens),
			"block_size": float64(pc.BlockSize), "enable_prefix_caching": !pc.PrefixCachingDisabled,
			"max_model_len": float64(pc.MaxModelLen), "gpu_memory_utilization": pc.GPUMemoryUtilization,
			"enable_expert_parallel": nil,
		}
		if pc.EnableExpertParallel {
			wantKeys["enable_expert_parallel"] = true
		}
		if pc.MaxCUDAGraphCaptureSize != nil {
			wantKeys["max_cudagraph_capture_size"] = float64(*pc.MaxCUDAGraphCaptureSize)
		}
		for key, want := range wantKeys {
			if got, _ := build.PoolEngineValue(gotDep.Pools[0], nil, key); !reflect.DeepEqual(got, want) {
				t.Errorf("variant states %s = %v, want %v", key, got, want)
			}
		}
		// Everything else is the committed file's: the scenario document unchanged, and the
		// deployment the committed one once the run settings are restated on it.
		if !reflect.DeepEqual(gotSc, wantSc) {
			t.Errorf("the variant changed the scenario document:\n got %+v\nwant %+v", gotSc, wantSc)
		}
		for _, key := range []string{"quantization", "cache_dtype", "cudagraph_mode", "tp", "pp", "dp"} {
			rs := pc.runSettings()
			got, _ := build.PoolEngineValue(gotDep.Pools[0], nil, key)
			want, _ := build.PoolEngineValue(wantDep.Pools[0], &rs, key)
			if !reflect.DeepEqual(got, want) {
				t.Errorf("the variant changed %s: %v, the committed file states %v", key, got, want)
			}
		}
		// And the kernel reads the same settings back, which is what `blis replay` sizes from.
		r := testRepos()
		r.Scenarios = filepath.Dir(dst)
		m, err := kernelmodel.Open(name, r)
		if err != nil {
			t.Fatalf("kernel refuses the variant: %v", err)
		}
		s, err := m.Settings()
		if err != nil {
			t.Fatal(err)
		}
		if s.MaxNumSeqs != pc.MaxNumSeqs || s.MaxNumBatchedTokens != pc.MaxNumBatchedTokens ||
			s.BlockSize != pc.BlockSize || s.PrefixCachingDisabled != pc.PrefixCachingDisabled ||
			s.MaxModelLen != pc.MaxModelLen {
			t.Errorf("kernel settings %+v, want %+v", s, pc)
		}
		if d := m.Deployment(); d.GPUMemUtil != pc.GPUMemoryUtilization || d.ExpertParallel != pc.EnableExpertParallel {
			t.Errorf("kernel deployment memory utilisation %v and expert parallelism %v, want %v and %v",
				d.GPUMemUtil, d.ExpertParallel, pc.GPUMemoryUtilization, pc.EnableExpertParallel)
		}
	}
}

// A point of a recorded run is restated in the KV sizing mode of the release the run ran, read from
// the same logged version block_size is restated by (#2678): a release before v0.34.0, where the
// extensible KV cache became the default, states enable_extensible_kv_cache: false; a point of the
// pin, or with no log, states nothing and takes the pin's default.
func TestScenarioVariantStatesTheRecordedReleasesKVSizingMode(t *testing.T) {
	const name = "gpt-oss-120b-h200-fp4-vllm-tp4.yaml"
	src := filepath.Join(testScenarios(), name)
	for _, c := range []struct {
		version string
		want    any
	}{{"0.25.0", false}, {"0.33.0", false}, {"0.34.0", nil}, {"0.35.0+3b3ffc977c2a", nil}, {"", nil}} {
		pc := PointConfig{MaxNumSeqs: 8, MaxNumBatchedTokens: 4096, BlockSize: 16, MaxModelLen: 2048,
			GPUMemoryUtilization: 0.9, EngineVersion: c.version}
		dst := filepath.Join(t.TempDir(), name)
		if err := writeScenarioVariant(src, dst, pc, nil); err != nil {
			t.Fatalf("writeScenarioVariant: %v", err)
		}
		_, dep, err := blisschemas.LoadBundle(dst)
		if err != nil {
			t.Fatal(err)
		}
		if got, _ := build.PoolEngineValue(dep.Pools[0], nil, "enable_extensible_kv_cache"); !reflect.DeepEqual(got, c.want) {
			t.Errorf("a run of %q: variant states enable_extensible_kv_cache = %v, want %v", c.version, got, c.want)
		}
	}
}

// Every point routes like vLLM's data-parallel balancer: the variant's router block names that
// configuration, which `blis replay` reads from the scenario (#1950), and a committed scenario
// that already states a router block is refused rather than overwritten.
func TestScenarioVariantStatesTheRouterBlock(t *testing.T) {
	const name = "gpt-oss-120b-h200-fp4-vllm-tp4.yaml"
	src := filepath.Join(testScenarios(), name)
	pc := PointConfig{MaxNumSeqs: 8, MaxNumBatchedTokens: 4096, BlockSize: 16, MaxModelLen: 2048, GPUMemoryUtilization: 0.9}
	want := &deployment.Router{EndpointPickerConfig: vllmDPLoadBalancerFile}
	dst := filepath.Join(t.TempDir(), name)
	if err := writeScenarioVariant(src, dst, pc, want); err != nil {
		t.Fatalf("writeScenarioVariant: %v", err)
	}
	_, dep, err := blisschemas.LoadBundle(dst)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(dep.Router, want) {
		t.Errorf("variant router block %+v, want %+v", dep.Router, want)
	}
	if err := writeScenarioVariant(dst, filepath.Join(t.TempDir(), name), pc, want); err == nil ||
		!strings.Contains(err.Error(), "states a router block") {
		t.Errorf("a scenario already stating a router block: got %v, want a refusal", err)
	}
}

// The command line is a user's `blis replay` in pool mode: CONC concurrent one-round sessions,
// every trace record replayed once and in order. It names no data-parallel width (the command
// places dp replicas from the scenario) and no engine setting (the scenario states them).
func TestTheCommandLineIsAUsersBlisReplay(t *testing.T) {
	cfg := Config{Repos: testRepos(), Catalog: "/c", Registry: "/r", Seed: 7}
	args := blisArgs(cfg, "s.yaml", "/d", "/d/t.yaml", "/d/t.csv", 40, 4, false)
	if args[0] != "replay" {
		t.Fatalf("first argument %q, want replay", args[0])
	}
	line := strings.Join(args, " ")
	for _, want := range []string{"--scenario s.yaml", "--scenarios /d", "--trace-header /d/t.yaml",
		"--trace-data /d/t.csv", "--session-mode closed-loop", "--concurrent-sessions 4",
		"--total-sessions 40", "--format json", "--seed 7",
		"--catalog /c", "--registry /r"} {
		if !strings.Contains(line, want) {
			t.Errorf("%q lacks %q", line, want)
		}
	}
	for _, banned := range []string{"--dp", "--num-instances", "--max-num-running-reqs", "--max-num-scheduled-tokens",
		"--total-kv-blocks", "--shuffle-corpus", "--think-time", "--horizon", "--epp-", "--metrics-path", "--results-path"} {
		if strings.Contains(line, banned) {
			t.Errorf("%q passes %s; the scenario and the trace are the only sources of the point", line, banned)
		}
	}
}

// A missing or unusable blis binary is refused with a message saying how to provide one,
// before any point runs.
func TestAMissingBlisBinaryIsRefused(t *testing.T) {
	dir := t.TempDir()
	notExec := filepath.Join(dir, "blis")
	if err := os.WriteFile(notExec, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{"", filepath.Join(dir, "absent"), dir, notExec} {
		err := RequireBlis(path)
		if err == nil {
			t.Errorf("RequireBlis(%q) accepted it", path)
			continue
		}
		if !strings.Contains(err.Error(), "blis") {
			t.Errorf("RequireBlis(%q): %v does not name the blis binary", path, err)
		}
	}
	if _, err := Run(Sweep{Scenario: "x.yaml", Workload: "1:1"}, 1, Config{}); err == nil ||
		!strings.Contains(err.Error(), "-blis") {
		t.Errorf("Run with no binary: %v, want the refusal naming -blis", err)
	}
}

// summarize computes the client's two means over exactly the point's requests: TTFT over all of
// them, TPOT from each request's own time per output token (never e2e, which carries the
// completion overhead after the last token), and it refuses a run that is missing a request, ran
// an extra one, or ran a request at lengths other than the fixture's.
func TestSummarizeIsTheClientsMetricOverTheMainPhase(t *testing.T) {
	pl := PointLengths{ISL: 4, OSL: 4, Concurrency: 1, InputLens: []int{4, 3}, OutputLens: []int{4, 1}}
	i64 := func(v int64) *int64 { return &v }
	f64 := func(v float64) *float64 { return &v }
	done := func(id string, in, out int, ttft int64, tpot *float64, e2e int64) result.RequestRow {
		return result.RequestRow{ID: id, Fate: result.FateCompleted, PromptTokens: in, OutputTokens: out,
			TTFTUs: i64(ttft), TPOTUs: tpot, E2EUs: i64(e2e)}
	}
	rows := []result.RequestRow{
		// Listed out of order; e2e deliberately inconsistent with the time per token so a TPOT
		// taken from e2e would differ.
		done("request_1", 3, 1, 30000, nil, 30000),
		done("request_0", 4, 4, 10000, f64(2000), 99000),
	}
	obs, err := summarize(rows, pl, nil)
	if err != nil {
		t.Fatal(err)
	}
	// TTFT over both requests; TPOT over the one with output > 1.
	if obs.Completed != 2 || obs.MeanTTFTUs != 20000 || obs.TPOTRequests != 1 || obs.MeanTPOTUs != 2000 {
		t.Errorf("got %+v; want 2 completed, TTFT 20000 us, TPOT 2000 us over 1 request", obs)
	}

	for name, bad := range map[string][]result.RequestRow{
		"a missing request":          rows[1:],
		"an unknown request":         append([]result.RequestRow{done("request_7", 4, 4, 1, f64(1), 1)}, rows...),
		"a request at other lengths": {rows[0], done("request_0", 5, 4, 1, f64(1), 1)},
		"an uncompleted request":     {rows[0], {ID: "request_0", Fate: result.FateQueuedAtHorizon, PromptTokens: 4}},
	} {
		if _, err := summarize(bad, pl, nil); err == nil {
			t.Errorf("summarize accepted %s", name)
		}
	}
}

// A phased trace replays with --session-mode fixed and no pool flags: the replay refuses pooled phases.
func TestAPhasedReplayIsNotPooled(t *testing.T) {
	cfg := Config{Repos: testRepos(), Catalog: "/c", Registry: "/r", Seed: 7}
	line := strings.Join(blisArgs(cfg, "s.yaml", "/d", "/d/t.yaml", "/d/t.csv", 40, 4, true), " ")
	if !strings.Contains(line, "--session-mode fixed") || strings.Contains(line, "--concurrent-sessions") ||
		strings.Contains(line, "--total-sessions") {
		t.Errorf("a phased replay is %q", line)
	}
}

// A point of a recorded run is restated with the all-to-all backend the run's release resolved
// for an unstated all2all_backend. Through v0.34.0 the default was allgather_reducescatter
// (vllm/config/parallel.py:229@v0.34.0, :220@v0.33.0). From v0.34.1rc0 (vLLM cf0a516f95) it is
// "auto", which runs flashinfer_nvlink_one_sided on a single HGX B200/B300 node with expert
// parallelism (vllm/config/parallel.py:129-172, :708@3b3ffc97). So an older run's variant states
// allgather_reducescatter, and the pin, a later release and an unknown one state nothing.
func TestScenarioVariantStatesTheRecordedReleasesAll2AllBackend(t *testing.T) {
	const name = "minimax-m2.5-b300-fp4-vllm-tp2-ep4-dp2.yaml"
	src := filepath.Join(testScenarios(), name)
	const ag, oneSided = "allgather_reducescatter", "flashinfer_nvlink_one_sided"
	for _, c := range []struct {
		version  string
		stated   any    // what the variant states for all2all_backend
		dispatch string // the dispatch kernel the plan prices
	}{
		{"0.25.0", ag, ""}, {"0.26.1rc1.dev245+ge2fa28594", ag, ""}, {"0.33.0", ag, ""}, {"0.34.0", ag, ""},
		{"0.34.1rc0", nil, oneSided}, {"0.35.0", nil, oneSided}, {"0.35.0+3b3ffc977c2a", nil, oneSided},
		{"", nil, oneSided}, {"main", nil, oneSided},
	} {
		pc := PointConfig{MaxNumSeqs: 256, MaxNumBatchedTokens: 8192, BlockSize: 16, MaxModelLen: 32768,
			GPUMemoryUtilization: 0.9, EnableExpertParallel: true, EngineVersion: c.version}
		dst := filepath.Join(t.TempDir(), name)
		if err := writeScenarioVariant(src, dst, pc, nil); err != nil {
			t.Fatalf("writeScenarioVariant: %v", err)
		}
		_, dep, err := blisschemas.LoadBundle(dst)
		if err != nil {
			t.Fatal(err)
		}
		if got, _ := build.PoolEngineValue(dep.Pools[0], nil, "all2all_backend"); !reflect.DeepEqual(got, c.stated) {
			t.Errorf("a run of %q: variant states all2all_backend = %v, want %v", c.version, got, c.stated)
		}
		r := testRepos()
		r.Scenarios = filepath.Dir(dst)
		m, err := kernelmodel.Open(name, r)
		if err != nil {
			t.Fatalf("a run of %q: kernel refuses the variant: %v", c.version, err)
		}
		if got := m.Lowered().Plan.MoE.Dispatch.Library; got != c.dispatch {
			t.Errorf("a run of %q: the plan prices dispatch %q, want %q", c.version, got, c.dispatch)
		}
	}
	// A backend the scenario states is kept, as a stated block size is.
	raw, err := os.ReadFile(src)
	if err != nil {
		t.Fatal(err)
	}
	body := strings.Replace(string(raw), "    engine:\n", "    engine:\n      all2all_backend: deepep_high_throughput\n", 1)
	if body == string(raw) {
		t.Fatal("scenario has no engine block at the expected indent")
	}
	stated := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(stated, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	dst := filepath.Join(t.TempDir(), name)
	pc := PointConfig{MaxNumSeqs: 256, MaxNumBatchedTokens: 8192, BlockSize: 16, MaxModelLen: 32768,
		GPUMemoryUtilization: 0.9, EnableExpertParallel: true, EngineVersion: "0.25.0"}
	if err := writeScenarioVariant(stated, dst, pc, nil); err != nil {
		t.Fatalf("writeScenarioVariant: %v", err)
	}
	_, dep, err := blisschemas.LoadBundle(dst)
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := build.PoolEngineValue(dep.Pools[0], nil, "all2all_backend"); got != "deepep_high_throughput" {
		t.Errorf("a stated all2all_backend was replaced: %v", got)
	}
}
