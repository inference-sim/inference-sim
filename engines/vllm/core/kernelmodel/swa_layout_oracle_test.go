// Original to blis-vllm.

package kernelmodel

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	latencykernel "github.com/inference-sim/inference-sim/substrate/kernel"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/testgz"
)

// pendingSWAGoldens names the scenarios whose goldens oracle-traces-vllm has not recorded yet; any
// other scenario without a golden fails.
var pendingSWAGoldens = map[string]bool{
	"swa-pcp2-prefix-caching-on":  true,
	"swa-pcp2-prefix-caching-off": true,
}

// The scenarios under oracle/scenarios/swa state swa_bounded_replay (and the model runner) and
// leave vLLM to resolve the DeepSeek-V4.1 sliding-window caches' layout; core/sched/testdata/
// golden-swa/<name>.json records what vLLM's own statements resolved it to. The pool of the same
// statement must lay its sliding-window runs out the same way, so ignoring or reversing the
// engine's field before KVLayers is emitted fails here. The V1 runner is stated to vLLM as
// use_v2_model_runner false and to the pool as dual batch overlap, a feature vLLM's V2 runner does
// not support (config/vllm.py:3094-3095@5df63a72), which ModelRunner resolves to "v1".
func TestSWALayoutFollowsTheStatedFieldAsVLLMResolvesIt(t *testing.T) {
	scenarios, err := filepath.Glob("../../oracle/scenarios/swa/*.json")
	if err != nil || len(scenarios) == 0 {
		t.Fatalf("no swa_bounded_replay scenarios (%v)", err)
	}
	for _, path := range scenarios {
		name := strings.TrimSuffix(filepath.Base(path), ".json")
		t.Run(name, func(t *testing.T) {
			var sc struct {
				Config struct {
					Stated        *bool `json:"swa_bounded_replay"`
					V2            *bool `json:"use_v2_model_runner"`
					PCP           int   `json:"prefill_context_parallel_size"`
					PrefixCaching *bool `json:"enable_prefix_caching"`
				} `json:"config"`
			}
			var golden struct {
				SWALayout struct {
					Resolved bool `json:"resolved_bounded_replay"`
				} `json:"swa_layout"`
			}
			readOracleJSON(t, path, &sc)
			goldenPath := filepath.Join("../../core/sched/testdata/golden-swa", name+".json")
			if pendingSWAGoldens[name] && !testgz.Exists(goldenPath) {
				t.Skipf("%s is not recorded yet (oracle-traces-vllm records it at OracleCommit)", goldenPath)
			}
			readOracleJSON(t, goldenPath, &golden)

			r := repos()
			r.Scenarios = "../../testdata/scenarios"
			in, err := latencykernel.OpenInputs(dspark, r, 0)
			if err != nil {
				t.Fatal(err)
			}
			editPoolEngine(t, &in.Deployment.Pools[0], func(e *engineconfig.Engine) {
				e.Speculative = nil
				e.SWABoundedReplay = sc.Config.Stated
				// run_swa_layout.py builds the CacheConfig with the scenario's enable_prefix_caching
				// (absent: false, run_scheduler.py's default).
				e.EnablePrefixCaching = boolPtr(sc.Config.PrefixCaching != nil && *sc.Config.PrefixCaching)
			})
			m, err := fromInputs(in)
			if err != nil {
				t.Fatal(err)
			}
			if sc.Config.V2 != nil && !*sc.Config.V2 {
				// The pool cannot open with a V1-only feature on this model (the kernel refuses
				// it first), so the opened model is told it is on: ModelRunner then answers "v1".
				m.engine.DBO = &engineconfig.DBO{Enabled: true}
			}
			if sc.Config.PCP > 1 {
				atPCP(m, sc.Config.PCP)
			}
			runs, err := m.KVLayers()
			if err != nil {
				t.Fatal(err)
			}
			windows := 0
			for _, run := range runs {
				if run.Spec != "sliding_window_mla" {
					continue
				}
				windows++
				if run.BoundedReplay != golden.SWALayout.Resolved {
					t.Errorf("sliding-window run %+v: bounded replay %v, vLLM resolved the statement to %v",
						run, run.BoundedReplay, golden.SWALayout.Resolved)
				}
			}
			if windows == 0 {
				t.Fatal("the pool has no sliding_window_mla run")
			}
		})
	}
}

// Under prefill context parallelism vLLM turns the bounded replay off only when prefix caching is
// also off (attention.py:546-551@4ba787ec, the same guard in DeepseekV4Attention.__init__ at
// 0fda86a3): PCP 2 with prefix caching on (unstated, or stated true) keeps the bounded layout.
func TestSWALayoutUnderPCPFollowsPrefixCaching(t *testing.T) {
	for _, tt := range []struct {
		name          string
		prefixCaching *bool
		bounded       bool
	}{
		{"prefix caching unstated", nil, true},
		{"prefix caching on", boolPtr(true), true},
		{"prefix caching off", boolPtr(false), false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r := repos()
			r.Scenarios = "../../testdata/scenarios"
			in, err := latencykernel.OpenInputs(dspark, r, 0)
			if err != nil {
				t.Fatal(err)
			}
			editPoolEngine(t, &in.Deployment.Pools[0], func(e *engineconfig.Engine) {
				e.Speculative = nil
				e.EnablePrefixCaching = tt.prefixCaching
			})
			m, err := fromInputs(in)
			if err != nil {
				t.Fatal(err)
			}
			atPCP(m, 2)
			runs, err := m.KVLayers()
			if err != nil {
				t.Fatal(err)
			}
			windows := 0
			for _, run := range runs {
				if run.Spec != "sliding_window_mla" {
					continue
				}
				windows++
				if run.BoundedReplay != tt.bounded {
					t.Errorf("sliding-window run %+v at PCP 2: bounded replay %v, want %v", run, run.BoundedReplay, tt.bounded)
				}
			}
			if windows == 0 {
				t.Fatal("the pool has no sliding_window_mla run")
			}
		})
	}
}

// atPCP tells the opened model its pool states prefill context parallelism pcp. The pool cannot
// open at a PCP above 1 on DeepSeek V4.1 (lowering refuses it first, as vLLM v0.31.0's sparse
// attention backends did), so, as the V1 runner above, it is stated after the open.
func atPCP(m *Model, pcp int) {
	pool := m.k.Deployment()
	pool.Parallel.PCP = pcp
	m.k = fixedDeployment{Kernel: m.k, pool: pool}
}

func readOracleJSON(t *testing.T, path string, v any) {
	t.Helper()
	raw, err := testgz.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, v); err != nil {
		t.Fatalf("%s: %v", path, err)
	}
}
