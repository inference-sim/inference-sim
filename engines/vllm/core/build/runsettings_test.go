// Original to blis-vllm.

package build

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"

	blisschemas "github.com/inference-sim/inference-sim/substrate/contracts"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kernelmodel"
)

// The goldens under testdata/scenariovariant are the bytes inference-sim's harness wrote for these
// settings (writeScenarioVariant at inference-sim 01bbf6bf50c4b81bc91b0bfdb9b26f91e3155b60) before
// the variant moved here: ScenarioVariant writes them byte for byte.
func TestScenarioVariantIsTheHarnessesBytes(t *testing.T) {
	src := filepath.Join(kernelmodel.DefaultScenarios(), "gpt-oss-120b-h200-fp4-vllm-tp4.yaml")
	capture := 256
	for _, c := range []struct {
		golden string
		rs     RunSettings
		router *deployment.Router
	}{
		{"single.yaml", RunSettings{MaxNumSeqs: 37, MaxNumBatchedTokens: 4097, BlockSize: 32,
			PrefixCachingDisabled: true, MaxModelLen: 2304, GPUMemoryUtilization: 0.95, EnableExpertParallel: true}, nil},
		{"capture.yaml", RunSettings{MaxNumSeqs: 1024, MaxNumBatchedTokens: 16384, BlockSize: 16, MaxModelLen: 9472,
			GPUMemoryUtilization: 0.9, MaxCUDAGraphCaptureSize: &capture}, nil},
		{"router.yaml", RunSettings{MaxNumSeqs: 8, MaxNumBatchedTokens: 4096, BlockSize: 16, MaxModelLen: 2048,
			GPUMemoryUtilization: 0.9}, &deployment.Router{EndpointPickerConfig: "vllm-dp-lb.epp.yaml"}},
	} {
		got, err := ScenarioVariant(src, c.rs, c.router)
		if err != nil {
			t.Fatalf("%s: %v", c.golden, err)
		}
		want, err := os.ReadFile(filepath.Join("testdata", "scenariovariant", c.golden))
		if err != nil {
			t.Fatal(err)
		}
		if string(got) != string(want) {
			t.Errorf("%s: ScenarioVariant wrote\n%s\nwant the harness's\n%s", c.golden, got, want)
		}
	}
}

// A scenario of more than one pool, and one that already states a router block, are refused with
// the messages the harness gave.
func TestScenarioVariantRefusesWhatTheHarnessRefused(t *testing.T) {
	rs := RunSettings{MaxNumSeqs: 8, MaxNumBatchedTokens: 4096, BlockSize: 16, MaxModelLen: 2048, GPUMemoryUtilization: 0.9}
	pd := filepath.Join("..", "..", "testdata", "scenarios", "minimax-m2.5-gb200-1p1d-dp2.yaml")
	if _, err := ScenarioVariant(pd, rs, nil); err == nil || err.Error() != pd+" states 2 pools; the harness scores one aggregated pool" {
		t.Errorf("a two-pool scenario: got %v, want the harness's refusal", err)
	}
	routed := filepath.Join("testdata", "scenariovariant", "router.yaml")
	router := &deployment.Router{EndpointPickerConfig: "vllm-dp-lb.epp.yaml"}
	if _, err := ScenarioVariant(routed, rs, router); err == nil ||
		err.Error() != routed+" states a router block; the harness routes every point with its own" {
		t.Errorf("a scenario stating a router block: got %v, want the harness's refusal", err)
	}
}

// harnessKeys are the YAML keys inference-sim's harness compares a run's passed settings by: the
// vLLM arguments its measured corpus records (the run's PassedRaw keys), whichever the schema has.
var harnessKeys = []string{
	"max_num_seqs", "max_num_batched_tokens", "block_size", "enable_prefix_caching", "max_model_len",
	"gpu_memory_utilization", "enable_expert_parallel", "max_cudagraph_capture_size", "cudagraph_mode",
	"quantization", "cache_dtype", "kv_cache_dtype", "tp", "pp", "dp", "async_scheduling",
	"cudagraph_capture_sizes", "long_prefill_token_threshold", "scheduling_policy", "speculative",
	"moe_backend", "all2all_backend", "data_parallel_size", "tensor_parallel_size", "model",
	"no_such_key",
}

// harnessSchemaValue is inference-sim's schemaValue as it stood at 01bbf6bf (gaps.go:406-430), the
// reflection PoolEngineValue replaced, kept here to compare against. That reflection read the
// engine block as blis-schemas then typed it, which is engineconfig.Engine's fields verbatim, so it
// reflects over the block decoded.
func harnessSchemaValue(t testing.TB, pool deployment.Pool, key string) (any, bool) {
	t.Helper()
	e, err := kernelmodel.DecodeEngine(pool)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range []reflect.Value{reflect.ValueOf(e), reflect.ValueOf(pool.Parallel)} {
		t := v.Type()
		for i := 0; i < t.NumField(); i++ {
			tag := strings.Split(t.Field(i).Tag.Get("yaml"), ",")[0]
			if tag != key {
				continue
			}
			f := v.Field(i)
			if f.Kind() == reflect.Pointer && f.IsNil() {
				return nil, true
			}
			if f.IsZero() {
				return nil, true
			}
			raw, err := json.Marshal(f.Interface())
			if err != nil {
				return nil, true
			}
			var out any
			if err := json.Unmarshal(raw, &out); err != nil {
				return string(raw), true
			}
			return out, true
		}
	}
	return nil, false
}

// PoolEngineValue answers every key the harness asks for exactly as its reflection did, on the
// variant a point runs (the pool with the run settings written on it), over every vendored
// scenario's pool.
func TestPoolEngineValueIsTheHarnessesLookup(t *testing.T) {
	capture := 512
	rs := RunSettings{MaxNumSeqs: 64, MaxNumBatchedTokens: 8192, BlockSize: 16, PrefixCachingDisabled: true,
		MaxModelLen: 4096, GPUMemoryUtilization: 0.92, EnableExpertParallel: true, MaxCUDAGraphCaptureSize: &capture}
	compared := 0
	for _, dir := range []string{kernelmodel.DefaultScenarios(), filepath.Join("..", "..", "testdata", "scenarios")} {
		files, _ := filepath.Glob(filepath.Join(dir, "*.yaml"))
		for _, path := range files {
			_, dep, err := blisschemas.LoadBundle(path)
			if err != nil {
				continue
			}
			for _, pool := range dep.Pools {
				variant := pool
				if err := applyRunSettings(&variant, rs); err != nil {
					t.Fatal(err)
				}
				for _, key := range harnessKeys {
					wantV, wantOK := harnessSchemaValue(t, variant, key)
					gotV, gotOK := PoolEngineValue(pool, &rs, key)
					if gotOK != wantOK || !reflect.DeepEqual(gotV, wantV) {
						t.Errorf("%s %s: PoolEngineValue = %v, %v; the harness's lookup = %v, %v",
							filepath.Base(path), key, gotV, gotOK, wantV, wantOK)
					}
					compared++
				}
			}
		}
	}
	if compared < 1000 {
		t.Fatalf("non-vacuity: %d lookups compared", compared)
	}
}

// StatedRunSettings is what each pool's scenario states, field for field, which is what
// inference-sim's harness read from Model.Engine and Model.Deployment (resolveAdmission at
// 01bbf6bf): the block's caps, block size, context bound and memory utilization as written, prefix
// caching off only where the block disables it, and the resolved expert parallelism.
func TestStatedRunSettingsAreTheScenarios(t *testing.T) {
	opened := 0
	for _, dir := range []string{kernelmodel.DefaultScenarios(), filepath.Join("..", "..", "testdata", "scenarios")} {
		files, _ := filepath.Glob(filepath.Join(dir, "*.yaml"))
		for _, path := range files {
			_, dep, err := blisschemas.LoadBundle(path)
			if err != nil {
				continue
			}
			r := kernelmodel.DefaultRepos()
			r.Scenarios = dir
			for pool := range dep.Pools {
				m, err := kernelmodel.OpenPool(filepath.Base(path), r, pool)
				if err != nil {
					continue
				}
				got, err := StatedRunSettings(m)
				e, derr := kernelmodel.DecodeEngine(dep.Pools[pool])
				if derr != nil {
					t.Fatalf("%s pool %d: %v", path, pool, derr)
				}
				if e.BlockSize <= 0 || e.MaxNumSeqs <= 0 || e.MaxNumBatchedTokens <= 0 {
					if err == nil {
						t.Errorf("%s pool %d: no refusal for a block missing a required setting", path, pool)
					}
					continue
				}
				if err != nil {
					t.Fatalf("%s pool %d: %v", path, pool, err)
				}
				want := RunSettings{MaxNumSeqs: e.MaxNumSeqs, MaxNumBatchedTokens: e.MaxNumBatchedTokens,
					BlockSize: e.BlockSize, PrefixCachingDisabled: e.EnablePrefixCaching != nil && !*e.EnablePrefixCaching,
					MaxModelLen: int(e.MaxModelLen), GPUMemoryUtilization: e.GPUMemoryUtilization,
					EnableExpertParallel: m.Deployment().ExpertParallel}
				if got.BlockSize > want.BlockSize && got.BlockSize%want.BlockSize == 0 {
					want.BlockSize = got.BlockSize // a hybrid model's block size is raised to a multiple of the stated one
				}
				if !reflect.DeepEqual(got, want) {
					t.Errorf("%s pool %d: StatedRunSettings = %+v, want the scenario's %+v", path, pool, got, want)
				}
				opened++
			}
		}
	}
	if opened < 50 {
		t.Fatalf("non-vacuity: only %d pools compared", opened)
	}
}

// A variant restates a recorded run in its release's KV sizing mode: a release before the
// extensible KV cache became the default (v0.34.0, vLLM 860da3dafd) gets
// enable_extensible_kv_cache: false, so the pool is sized by the profiling estimate and an
// unstated gpu_memory_utilization is that release's 0.92. The pin, a later release, an unknown
// version and a scenario that states the field are left as they are: the pin's default is on,
// and an unstated utilization is then 1.0.
func TestScenarioVariantStatesTheRecordedReleasesKVSizingMode(t *testing.T) {
	src := filepath.Join(kernelmodel.DefaultScenarios(), "gpt-oss-120b-h200-fp4-vllm-tp4.yaml")
	base, err := kernelmodel.Open(filepath.Base(src), kernelmodel.DefaultRepos())
	if err != nil {
		t.Fatal(err)
	}
	rs, err := StatedRunSettings(base)
	if err != nil {
		t.Fatal(err)
	}
	rs.GPUMemoryUtilization = 0 // unstated: the release's default
	open := func(version string, stated *bool) (*bool, float64) {
		t.Helper()
		in := src
		if stated != nil {
			raw, err := os.ReadFile(src)
			if err != nil {
				t.Fatal(err)
			}
			body := strings.Replace(string(raw), "    engine:\n", "    engine:\n      enable_extensible_kv_cache: "+map[bool]string{true: "true", false: "false"}[*stated]+"\n", 1)
			if body == string(raw) {
				t.Fatal("scenario has no engine block at the expected indent")
			}
			in = filepath.Join(t.TempDir(), filepath.Base(src))
			if err := os.WriteFile(in, []byte(body), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		r := rs
		r.EngineVersion = version
		body, err := ScenarioVariant(in, r, nil)
		if err != nil {
			t.Fatal(err)
		}
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "variant.yaml"), body, 0o644); err != nil {
			t.Fatal(err)
		}
		_, dep, err := blisschemas.LoadBundle(filepath.Join(dir, "variant.yaml"))
		if err != nil {
			t.Fatal(err)
		}
		e, err := kernelmodel.DecodeEngine(dep.Pools[0])
		if err != nil {
			t.Fatal(err)
		}
		repos := kernelmodel.DefaultRepos()
		repos.Scenarios = dir
		m, err := kernelmodel.Open("variant.yaml", repos)
		if err != nil {
			t.Fatal(err)
		}
		re, err := m.Engine()
		if err != nil {
			t.Fatal(err)
		}
		return e.EnableExtensibleKVCache, re.GPUMemoryUtilization
	}
	f, tr := false, true
	for _, c := range []struct {
		version  string
		stated   *bool
		wantOff  bool // the variant states false
		wantNil  bool // the variant states nothing
		wantUtil float64
	}{
		{"0.25.0", nil, true, false, 0.92},
		{"0.33.0", nil, true, false, 0.92},
		{"0.23.1rc1.dev231+g8b00f4123", nil, true, false, 0.92},
		{"0.34.0", nil, false, true, 1.0},
		{"0.35.0+3b3ffc977c2a", nil, false, true, 1.0},
		{"", nil, false, true, 1.0},
		{"main", nil, false, true, 1.0},
		{"0.25.0", &tr, false, false, 1.0},
		{"0.35.0", &f, true, false, 0.92},
	} {
		got, util := open(c.version, c.stated)
		switch {
		case c.wantNil && got != nil:
			t.Errorf("%q: variant states enable_extensible_kv_cache %v, want nothing", c.version, *got)
		case c.wantOff && (got == nil || *got):
			t.Errorf("%q: variant states %v, want enable_extensible_kv_cache: false", c.version, got)
		case !c.wantNil && !c.wantOff && (got == nil || !*got):
			t.Errorf("%q: the scenario's true was not kept: %v", c.version, got)
		}
		if util != c.wantUtil {
			t.Errorf("%q (stated %v): an unstated gpu_memory_utilization resolved to %v, want %v", c.version, c.stated, util, c.wantUtil)
		}
	}
}

// PredatesAutoAll2All splits the releases at v0.34.1rc0, the first tag whose unstated
// all2all_backend is "auto" (vLLM cf0a516f95); v0.34.0 still defaulted to allgather_reducescatter
// (vllm/config/parallel.py:229@v0.34.0).
func TestPredatesAutoAll2All(t *testing.T) {
	for v, want := range map[string]bool{
		"0.25.0": true, "0.26.1rc1.dev245+ge2fa28594": true, "0.33.0": true, "0.34": true, "0.34.0": true,
		"0.34.1rc0": false, "0.34.1": false, "0.35.0": false, "0.35.0+3b3ffc977c2a": false,
		"1.0.0": false, "": false, "main": false, "0.34.x": false,
	} {
		if got := PredatesAutoAll2All(v); got != want {
			t.Errorf("PredatesAutoAll2All(%q) = %v, want %v", v, got, want)
		}
	}
}
