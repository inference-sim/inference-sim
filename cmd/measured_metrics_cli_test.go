package cmd

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"runtime/debug"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kernelmodel"
	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/substrate/contracts/metrics"
)

// dsparkScenariosWithoutBoundedReplay is a directory holding dsparkScenario with its pool
// stating engine.swa_bounded_replay: false.
func dsparkScenariosWithoutBoundedReplay(t *testing.T) string {
	t.Helper()
	raw := readFile(t, filepath.Join(pdScenarios, dsparkScenario))
	if !strings.Contains(raw, "    engine:\n") {
		t.Fatal("fixture has no pool engine block to edit")
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, dsparkScenario),
		[]byte(strings.Replace(raw, "    engine:\n", "    engine:\n      swa_bounded_replay: false\n", 1)), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// dsparkScenario drafts K=5 DSpark tokens on DeepSeek-V4.1-Flash.
const dsparkScenario = "deepseek-v4.1-flash-h100-tp8-dspark5.yaml"

// Under DSpark K=5 a verify step advances AL = 1 + alpha*K tokens on average, so aiperf's
// per-token request ITL is the per-step interval divided by AL (#1938 acceptance). The run is
// light enough that step times barely vary, which is what lets the two p90s be compared. The
// 10% band holds for 39 of 40 seeds checked (101-120 on the named random streams and on the
// sequential ones before them); seed 2 is one of them.
// The same run pins that the Result names the two series as blis-schemas does (#1871): its
// tpot_p90_ms is the per-token request ITL, never the per-step interval, which it reports as
// the engine's step_interval_p90_ms; and that the kernel's evidence reaches the report.
func TestResult_DSparkRequestITLIsTheStepIntervalOverTheAcceptedLength(t *testing.T) {
	const alpha, k = 0.502, 5
	acceptedLength := 1 + alpha*k
	stdout, stderr, err := runKernelCLI(t, "run", "--scenarios", pdScenarios, "--scenario", dsparkScenario,
		"--num-requests", "40", "--rate", "0.5", "--seed", "2", "--speculative-acceptance-rate", "0.502")
	if err != nil {
		t.Fatalf("run: %v\n%s", err, lastLines(stderr, 5))
	}
	if def, ok := metrics.Lookup("tpot_p90_ms"); !ok || def.Formula != metrics.FormulaTPOT {
		t.Errorf("tpot_p90_ms is defined as %+v, want the registry's per-request tpot", def)
	}
	if f, ok := parseResult(t, stdout).Metrics["itl_p90_ms"]; !ok || f.Samples <= 0 {
		t.Errorf("the Result reports no itl_p90_ms with samples: %+v", f)
	}
	if got := parseResult(t, stdout).Requests.Completed; got != 40 {
		t.Fatalf("%d of 40 requests completed; the comparison would be vacuous", got)
	}

	itl := metric(t, stdout, "tpot_p90_ms")
	step := resultNum(t, stdout, "engine.cluster.step_interval_p90_ms")
	if want := step / acceptedLength; math.Abs(itl-want)/want > 0.10 {
		t.Errorf("tpot_p90_ms = %.4f, want step_interval_p90_ms/AL = %.4f/%.3f = %.4f within 10%%",
			itl, step, acceptedLength, want)
	}
	if got, want := metric(t, stdout, "interactivity_p90"), 1000/itl; math.Abs(got-want) > 1e-9*want {
		t.Errorf("interactivity_p90 = %v, want 1000/tpot_p90_ms = %v", got, want)
	}

	prov, ok := resultDoc(t, stdout)["reports"].(map[string]any)["kernel"].(map[string]any)["colocated"].(map[string]any)
	if !ok {
		t.Fatalf("reports.kernel has no colocated pool")
	}
	if total := prov["total"].(float64); total <= 0 || prov["evidenced"].(float64) > total {
		t.Errorf("reports.kernel.colocated: evidenced %v of total %v", prov["evidenced"], total)
	}
	if len(prov["assumptions"].([]any)) == 0 {
		t.Error("the V4.1 kernel records assumptions on h100, but none reached the report")
	}
	if len(prov["skipped_rules"].([]any)) == 0 {
		t.Error("no skipped release rules reported, though the kernel applies only the field layer")
	}
}

// The build pins come from the binary's build information: the main module's version with its
// VCS revision, which is also the kernel's and the schemas' version (one module holds all three).
// Nothing is guessed when the information is absent.
func TestVersionsFromBuildInfo(t *testing.T) {
	info := &debug.BuildInfo{
		Main:     debug.Module{Path: "github.com/inference-sim/inference-sim", Version: "(devel)"},
		Settings: []debug.BuildSetting{{Key: "vcs.revision", Value: "abc123"}, {Key: "vcs.modified", Value: "true"}},
	}
	got := versionsFrom(info)
	if got.BLIS != "(devel)+abc123-dirty" || got.Kernel != got.BLIS || got.Schemas != got.BLIS {
		t.Errorf("versionsFrom = %+v", *got)
	}
	if rel := versionsFrom(&debug.BuildInfo{Main: debug.Module{Version: "v1.2.3"}}); rel.BLIS != "v1.2.3" || rel.Kernel != "v1.2.3" {
		t.Errorf("a release build must report its tag for all three, got %+v", *rel)
	}
	// A worktree build carries no VCS settings; the -ldflags revision names the commit, and a
	// stamped revision wins over it.
	saved := buildRevision
	t.Cleanup(func() { buildRevision = saved })
	buildRevision = "def456-dirty"
	if w := versionsFrom(&debug.BuildInfo{Main: debug.Module{Version: "(devel)"}}); w.BLIS != "(devel)+def456-dirty" {
		t.Errorf("an injected revision must be reported, got %q", w.BLIS)
	}
	// A build from a file list (go build main.go) has no main module, though it lists BLIS's
	// module among its dependencies: it is BLIS's own build, not a plugin binary, so the
	// injected revision names it, appended to the unknown version.
	fileList := &debug.BuildInfo{Deps: []*debug.Module{{Path: "github.com/inference-sim/inference-sim", Version: "(devel)"}}}
	buildRevision = "abc"
	if f := versionsFrom(fileList); f.BLIS != "unknown+abc" {
		t.Errorf("a file-list build: got %q, want unknown+abc", f.BLIS)
	}
	buildRevision = "def456-dirty"
	if s := versionsFrom(info); s.BLIS != "(devel)+abc123-dirty" {
		t.Errorf("a stamped revision must win over an injected one, got %q", s.BLIS)
	}
	buildRevision = ""
	// A package build (go build .) since Go 1.24 stamps a pseudo-version that already names the
	// revision and the dirty tree; the revision is not appended a second time.
	pseudo := &debug.BuildInfo{
		Main: debug.Module{Version: "v0.22.1-0.20261205165447-2b7d315c717b+dirty"},
		Settings: []debug.BuildSetting{{Key: "vcs.revision", Value: "2b7d315c717bbbedf73f2bab0679231773878539"},
			{Key: "vcs.modified", Value: "true"}},
	}
	if p := versionsFrom(pseudo); p.BLIS != "v0.22.1-0.20261205165447-2b7d315c717b+dirty" {
		t.Errorf("a pseudo-version naming its revision: got %q, want it unchanged", p.BLIS)
	}
	if none := versionsFrom(nil); none.BLIS != "unknown" || none.Kernel != "unknown" || none.Schemas != "unknown" {
		t.Errorf("versionsFrom(nil) = %+v, want every pin unknown", *none)
	}
}

// In a plugin binary, whose main module is the plugin's, BLIS is a dependency: its version is
// its own module entry's, never the main module's, and the main module's VCS revision and an
// -ldflags revision are not appended to it (#2888 H2). A replacement by another version is that
// version; a local replacement names no directory.
func TestVersionsFromBuildInfo_BLISAsADependency(t *testing.T) {
	saved := buildRevision
	t.Cleanup(func() { buildRevision = saved })
	buildRevision = "def456"
	dep := func(r *debug.Module) *debug.BuildInfo {
		return &debug.BuildInfo{
			Main:     debug.Module{Path: "example.com/scaler", Version: "v1.2.0"},
			Settings: []debug.BuildSetting{{Key: "vcs.revision", Value: "abcdefabcdefabcdef"}, {Key: "vcs.modified", Value: "true"}},
			Deps: []*debug.Module{{Path: "github.com/inference-sim/inference-sim", Version: "v0.26.0", Replace: r},
				{Path: modulePathRouter, Version: "v1.0.0"}},
		}
	}
	for name, c := range map[string]struct {
		info *debug.BuildInfo
		want string
	}{
		"at its version":       {dep(nil), "v0.26.0"},
		"replaced by another":  {dep(&debug.Module{Path: "example.com/blis-fork", Version: "v0.26.1"}), "v0.26.1"},
		"replaced by a folder": {dep(&debug.Module{Path: "/home/me/inference-sim"}), "v0.26.0+replace:local"},
		"replaced by a folder, as build information states it": {dep(&debug.Module{Path: "../inference-sim", Version: "(devel)"}), "v0.26.0+replace:local"},
	} {
		got := versionsFrom(c.info)
		if got.BLIS != c.want || got.Kernel != c.want || got.Schemas != c.want {
			t.Errorf("%s: versionsFrom = %+v, want BLIS %q for all three", name, *got, c.want)
		}
		if r := revisionsFrom(c.info); r.Simulator != c.want || r.EngineModule != c.want || r.Substrate != c.want {
			t.Errorf("%s: revisionsFrom = %+v, want simulator, substrate and engine_module %q", name, r, c.want)
		}
	}
}

// A run no kernel priced still states its provenance as an empty map, so the report's shape
// does not depend on the backend.
func TestKernelProvenance_IsEmptyNotAbsentWithoutAKernel(t *testing.T) {
	got := kernelProvenance(nil, nil)
	if got == nil || len(got) != 0 {
		t.Fatalf("kernelProvenance(nil, nil) = %v, want an empty map", got)
	}
}

// The Result's engine report carries, per pool, a prefix_cache block: each pool's prefix-hit resolution as the engine model
// gives it (build.PrefixHitOf), --swa-bounded-replay included: DeepSeek-V4.1's bounded replay on
// by the pin's default (vllm/config/cache.py:376@3b3ffc97, a replay window), and off by the flag (the window group instead).
func TestResult_PrefixCacheIsTheModelsResolution(t *testing.T) {
	_, catalog, registry := kernelRepos(t)
	m, err := kernelmodel.Open(dsparkScenario, reposOf(pdScenarios, catalog, registry))
	if err != nil {
		t.Fatal(err)
	}
	offDir := dsparkScenariosWithoutBoundedReplay(t)
	mOff, err := kernelmodel.Open(dsparkScenario, reposOf(offDir, catalog, registry))
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		name, dir string
		model     *kernelmodel.Model
		from      string
	}{
		{"the scenario as stated", pdScenarios, m, "the default (vllm/config/cache.py:376@3b3ffc97)"},
		{"swa_bounded_replay: false", offDir, mOff, "engine.swa_bounded_replay"},
	} {
		args := []string{"run", "--scenarios", c.dir, "--scenario", dsparkScenario,
			"--num-requests", "5", "--rate", "2", "--seed", "4", "--speculative-acceptance-length", "3.2"}
		stdout, stderr, err := runKernelCLI(t, args...)
		if err != nil {
			t.Fatalf("run %s: %v\n%s", c.name, err, lastLines(stderr, 5))
		}
		eng, _ := resultDoc(t, stdout)["reports"].(map[string]any)["engine"].(map[string]any)
		pool, _ := eng["colocated"].(map[string]any)
		raw, ok := pool["prefix_cache"]
		if !ok {
			t.Fatalf("%s: no colocated prefix_cache record in the engine report", c.name)
		}
		enc, err := json.Marshal(raw)
		if err != nil {
			t.Fatal(err)
		}
		var got sim.PrefixCacheRecord
		if err := json.Unmarshal(enc, &got); err != nil {
			t.Fatalf("%s: the prefix_cache record: %v", c.name, err)
		}
		want := c.model.PrefixHit(nil)
		if got.Layout != sim.KVPrefixHit(want.Hit) || got.ModelRunner != want.Runner || got.SWABoundedReplayFrom != c.from ||
			got.SWABoundedReplay == nil || want.BoundedReplay == nil || *got.SWABoundedReplay != *want.BoundedReplay {
			t.Errorf("%s: recorded %+v, want the model's %+v from %q", c.name, got, want, c.from)
		}
	}
	off := false
	if mOff.PrefixHit(nil).Hit != m.PrefixHit(&off).Hit {
		t.Error("a pool stating swa_bounded_replay: false must cut prefix hits as the model does with the replay off")
	}
	if def, offR := m.PrefixHit(nil), m.PrefixHit(&off); def.Hit == offR.Hit {
		t.Fatal("non-vacuity: the bounded replay must change DeepSeek-V4.1's layout")
	}
}
