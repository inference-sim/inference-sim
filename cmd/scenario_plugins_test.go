package cmd

import (
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/sim"
	"github.com/inference-sim/inference-sim/substrate/contracts/controlloop/controlloopconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
)

func pluginList(t *testing.T, list string) pluginconfig.List {
	t.Helper()
	l, err := pluginconfig.ParseBundle("s.yaml", []byte("kind: Scenario\n---\nkind: Deployment\ncontrol_loops:\n  plugins:\n"+list))
	if err != nil {
		t.Fatal(err)
	}
	return l
}

// #2888 H7, INV-13: a replay refuses a plugin of a seam that does not state replay parity, even
// when a run hosts the seam; a run refuses a plugin of a seam it does not host; no plugins list
// is no refusal.
func TestPluginRefusal(t *testing.T) {
	l := pluginList(t, "    - name: base\n    - name: hpa\n")
	if why := pluginRefusal("run", false, nil); why != "" {
		t.Errorf("no plugins: refused: %s", why)
	}
	for _, c := range []struct {
		command string
		replay  bool
		want    []string
	}{
		{"replay", true, []string{"blis replay", `seam "control_loops"`, `plugin "base"`, "control_loops.plugins[0] (line 6)", "replay parity (INV-13)", "remove control_loops.plugins"}},
		{"estimate", true, []string{"blis estimate", "replay parity (INV-13)"}},
		{"run", false, []string{"blis run does not host plugins", `seam "control_loops"`, `plugin "base"`, "remove control_loops.plugins"}},
	} {
		why := pluginRefusal(c.command, c.replay, l)
		for _, w := range c.want {
			if !strings.Contains(why, w) {
				t.Errorf("%s: refusal %q does not say %q", c.command, why, w)
			}
		}
	}
	stock := seamHosted
	seamHosted = func(seam string) bool { return seam == "control_loops" }
	defer func() { seamHosted = stock }()
	if why := pluginRefusal("run", false, l); why != "" {
		t.Errorf("a run hosting the seam refused it: %s", why)
	}
	if why := pluginRefusal("replay", true, l); !strings.Contains(why, "INV-13") {
		t.Errorf("a replay of a seam without replay parity was not refused, though a run hosts it: %q", why)
	}
}

// Every block a seam declares has its replay-parity statement read by replay: none states it
// yet, so a replay naming any plugin is refused.
func TestNoSeamStatesReplayParityYet(t *testing.T) {
	for _, b := range pluginconfig.Blocks() {
		if b.ReplayParity {
			t.Errorf("seam %q states replay parity; a seam states it with a run/replay parity test of its own, and this test is updated with it", b.Seam)
		}
	}
}

// The plugins list sits beside the policy bundle's keys: the bundle --policy-config reads is
// the block without it, a block with no list is passed as it is (the no-op default), and a
// block holding only a list still states the policy, an empty bundle, so the block stays the
// one home of the control loops (SIM-19).
func TestScenarioStatements_ThePolicyBundleIsTheBlockWithoutItsPlugins(t *testing.T) {
	policy := func(block map[string]any) (string, bool) {
		var wrote []byte
		var stated bool
		stmts, err := scenarioStatements(&deployment.Deployment{ControlLoops: block}, func(name string, v any) (string, error) {
			b, err := yaml.Marshal(v)
			wrote = b
			return name, err
		})
		if err != nil {
			t.Fatal(err)
		}
		for _, s := range stmts {
			stated = stated || s.flag == "policy-config"
		}
		return string(wrote), stated
	}
	bundle := map[string]any{"priority": map[string]any{"policy": "constant"}, "autoscaler": map[string]any{"interval_us": 0}}
	want, _ := yaml.Marshal(bundle)
	if got, stated := policy(bundle); !stated || got != string(want) {
		t.Errorf("a block with no plugins list: policy %q, want %q", got, want)
	}
	withList := map[string]any{"priority": map[string]any{"policy": "constant"}, "autoscaler": map[string]any{"interval_us": 0},
		"plugins": []any{map[string]any{"name": "hpa"}}}
	if got, stated := policy(withList); !stated || got != string(want) {
		t.Errorf("a block with a plugins list: policy %q, want the block without it, %q", got, want)
	}
	if _, ok := withList["plugins"]; !ok {
		t.Error("the deployment's own block lost its plugins list")
	}
	for _, list := range []any{[]any{map[string]any{"name": "hpa"}}, []any{}, nil} {
		if got, stated := policy(map[string]any{"plugins": list}); !stated || got != "{}\n" {
			t.Errorf("a block holding only the plugins list %v: policy %q (stated %v), want the empty bundle", list, got, stated)
		}
	}
	if b := map[string]any{"priority": 1}; reflect.ValueOf(withoutPlugins(b)).Pointer() != reflect.ValueOf(b).Pointer() {
		t.Error("withoutPlugins copied a block with no plugins list; it is passed as it is")
	}
}

// The policy bundle reserves the plugins key: no bundle setting takes it, and a policy file
// that states it is refused, pointing at the deployment's control_loops.plugins.
func TestPolicyBundleReservesThePluginsKey(t *testing.T) {
	ty := reflect.TypeOf(sim.PolicyBundle{})
	for i := 0; i < ty.NumField(); i++ {
		if tag, _, _ := strings.Cut(ty.Field(i).Tag.Get("yaml"), ","); tag == pluginconfig.Key {
			t.Errorf("sim.PolicyBundle.%s takes the key %q, which the control_loops block keeps for its plugins list", ty.Field(i).Name, tag)
		}
	}
	p := filepath.Join(t.TempDir(), "policy.yaml")
	if err := os.WriteFile(p, []byte("plugins:\n  - name: hpa\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := sim.LoadPolicyBundle(p); err == nil || !strings.Contains(err.Error(), "control_loops."+pluginconfig.Key) {
		t.Errorf("a policy file stating plugins: got %v, want a refusal pointing at control_loops.plugins", err)
	}
}

// testControlLoopsEnv names, for a CLI leg (TestKernelCLILeg), the control loops its binary
// carries, comma-separated.
const testControlLoopsEnv = "BLIS_TEST_CONTROL_LOOPS"

// withPlugins writes the test scenario with a control_loops block naming loop hpa, which
// controls every role of the deployment's pool.
func withPlugins(t *testing.T) (dir, name string) {
	t.Helper()
	return withControlLoop(t, func(d *deployment.Deployment) []any {
		roles := []any{}
		for _, p := range controlloopconfig.Pools(d) {
			for _, r := range p.Roles {
				roles = append(roles, r)
			}
		}
		return []any{map[string]any{"name": d.Name, "roles": roles}}
	})
}

// withControlLoop writes the test scenario with a control_loops block naming loop hpa, with the
// pools value pools returns for the deployment.
func withControlLoop(t *testing.T, pools func(d *deployment.Deployment) []any) (dir, name string) {
	t.Helper()
	return withDeployment(t, func(d *deployment.Deployment) {
		d.ControlLoops = map[string]any{"plugins": []any{map[string]any{"name": "hpa", "pools": pools(d), "settings": map[string]any{"target": 0.8}}}}
	})
}

// A run names its plugins in the deployment; until a seam is hosted, a run refuses one at
// start-up, naming it, rather than run without it. The leg's binary carries the loop hpa, so
// the list is valid (#2826 H5) and the hosting refusal is what refuses it.
func TestRunRefusesAPluginNoSeamHosts(t *testing.T) {
	t.Setenv(testControlLoopsEnv, "hpa")
	dir, name := withPlugins(t)
	_, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name, "--num-requests", "5", "--rate", "5")
	if err == nil || !saysAll(stderr, "blis run does not host plugins of seam", "control_loops", "hpa", "control_loops.plugins[0]") {
		t.Errorf("want a refusal naming the seam and the plugin, got %v\n%s", err, lastLines(stderr, 3))
	}
}

// R10: a malformed plugins list is refused at start-up by run and by replay, naming its place;
// a run never goes ahead without the plugin it names. The list here is a mapping, not a list.
func TestRunAndReplayRefuseAMalformedPluginsList(t *testing.T) {
	dir, name := withDeployment(t, func(d *deployment.Deployment) {
		d.ControlLoops = map[string]any{"plugins": map[string]any{"name": "hpa", "settings": map[string]any{"target": 0.8}}}
	})
	_, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name, "--num-requests", "5", "--rate", "5")
	if err == nil || !saysAll(stderr, "control_loops.plugins is a list", "s.yaml") {
		t.Errorf("run: want the parse refusal naming control_loops.plugins, got %v\n%s", err, lastLines(stderr, 3))
	}
	plain, pname := withDeployment(t, func(*deployment.Deployment) {})
	prefix := filepath.Join(t.TempDir(), "trace")
	if _, stderr, err := runKernelCLI(t, "run", "--scenarios", plain, "--scenario", pname,
		"--num-requests", "5", "--rate", "5", "--trace-output", prefix); err != nil {
		t.Fatalf("run for the trace: %v\n%s", err, lastLines(stderr, 3))
	}
	_, stderr, err = runKernelCLI(t, "replay", "--scenarios", dir, "--scenario", name,
		"--trace-header", prefix+".yaml", "--trace-data", prefix+".csv")
	if err == nil || !saysAll(stderr, "control_loops.plugins is a list", "s.yaml") {
		t.Errorf("replay: want the parse refusal naming control_loops.plugins, got %v\n%s", err, lastLines(stderr, 3))
	}
}

// A scenario file that is not YAML is reported by the loader, which names the document and the
// file, not by the plugins check.
func TestAScenarioSyntaxErrorKeepsTheLoadersMessage(t *testing.T) {
	dir, name := withDeployment(t, func(*deployment.Deployment) {})
	p := filepath.Join(dir, name)
	data, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, append(data, []byte("broken: [\n")...), 0o644); err != nil {
		t.Fatal(err)
	}
	_, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name, "--num-requests", "5", "--rate", "5")
	if err == nil || !strings.Contains(stderr, "decoding the deployment in") {
		t.Errorf("want the loader's message naming the deployment, got %v\n%s", err, lastLines(stderr, 3))
	}
}

// INV-13: blis replay refuses, at start-up, a deployment naming a plugin of a seam that does not
// state replay parity, naming the seam and the plugin; the run's own scenario, without the
// plugins list, replays the same trace.
func TestReplayRefusesAPluginWithoutReplayParity(t *testing.T) {
	plain, pname := withDeployment(t, func(*deployment.Deployment) {})
	prefix := filepath.Join(t.TempDir(), "trace")
	load := []string{"--seed", "7", "--horizon", "600000000"}
	if _, stderr, err := runKernelCLI(t, append([]string{"run", "--scenarios", plain, "--scenario", pname,
		"--num-requests", "5", "--rate", "5", "--trace-output", prefix}, load...)...); err != nil {
		t.Fatalf("run: %v\n%s", err, lastLines(stderr, 3))
	}
	replay := func(dir, name string) (string, error) {
		_, stderr, err := runKernelCLI(t, append([]string{"replay", "--scenarios", dir, "--scenario", name,
			"--trace-header", prefix + ".yaml", "--trace-data", prefix + ".csv"}, load...)...)
		return stderr, err
	}
	dir, name := withPlugins(t)
	stderr, err := replay(dir, name)
	if err == nil || !saysAll(stderr, "blis replay does not support plugins of seam", "control_loops", "hpa", "control_loops.plugins[0]", "INV-13") {
		t.Errorf("want the replay-parity refusal, got %v\n%s", err, lastLines(stderr, 3))
	}
	if stderr, err := replay(plain, pname); err != nil {
		t.Errorf("the same replay without the plugins list: %v\n%s", err, lastLines(stderr, 3))
	}
}

func saysAll(s string, parts ...string) bool {
	for _, p := range parts {
		if !strings.Contains(s, p) {
			return false
		}
	}
	return true
}

// SIM-19: a control_loops block holding only an empty plugins list is still the home of the
// policy bundle, so --policy-config beside it is refused, naming both.
func TestScenarioHomes_APluginsOnlyBlockKeepsThePolicyHome(t *testing.T) {
	dir, name := withDeployment(t, func(d *deployment.Deployment) { d.ControlLoops = map[string]any{"plugins": []any{}} })
	policy := filepath.Join(t.TempDir(), "p.yaml")
	if err := os.WriteFile(policy, []byte("priority:\n  policy: constant\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	_, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name, "--num-requests", "5", "--rate", "5", "--policy-config", policy)
	if err == nil || !strings.Contains(stderr, "--policy-config and the scenario's control_loops") {
		t.Errorf("--policy-config beside control_loops {plugins: []}: want a refusal naming both, got %v\n%s", err, lastLines(stderr, 3))
	}
}

// A run whose control_loops holds a bundle and an empty plugins list is reproduced whole by
// --from-result: the bundle is the deployment's, and input.policy comes back the same.
func TestFromResult_ReproducesABundleBesideAnEmptyPluginsList(t *testing.T) {
	dir, name := withDeployment(t, func(d *deployment.Deployment) {
		d.ControlLoops = map[string]any{"priority": map[string]any{"policy": "constant"}, "plugins": []any{}}
	})
	out, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name, "--num-requests", "10", "--rate", "5", "--seed", "3")
	if err != nil {
		t.Fatalf("run: %v\n%s", err, lastLines(stderr, 3))
	}
	orig := parseResult(t, out)
	if orig.Input.Policy["priority"] == nil || orig.Input.Policy["plugins"] != nil {
		t.Fatalf("input.policy = %v, want the bundle without the plugins list", orig.Input.Policy)
	}
	saved := filepath.Join(t.TempDir(), "result.json")
	if err := os.WriteFile(saved, []byte(out), 0o644); err != nil {
		t.Fatal(err)
	}
	again, stderr, err := runKernelCLI(t, "run", "--from-result", saved)
	if err != nil {
		t.Fatalf("--from-result: %v\n%s", err, lastLines(stderr, 3))
	}
	got := parseResult(t, again)
	if !reflect.DeepEqual(got.Input.Policy, orig.Input.Policy) {
		t.Errorf("input.policy: reproduction %v, original %v", got.Input.Policy, orig.Input.Policy)
	}
	got.RerunOf = nil
	if a, b := withoutRuntime(t, string(mustMarshal(t, orig))), withoutRuntime(t, string(mustMarshal(t, got))); a != b {
		t.Errorf("the reproduction differs from the original:\n%s", firstDiff(a, b))
	}
}

// blis estimate takes the run's start-up and refuses a deployment that names a plugin too.
func TestEstimateRefusesAPluginNoSeamHosts(t *testing.T) {
	t.Setenv(testControlLoopsEnv, "hpa")
	dir, name := withPlugins(t)
	_, stderr, err := runKernelCLI(t, "estimate", "--scenarios", dir, "--scenario", name, "--num-requests", "5", "--rate", "5")
	if err == nil || !saysAll(stderr, "blis estimate does not host plugins of seam", "control_loops", "hpa") {
		t.Errorf("want a refusal naming the seam and the plugin, got %v\n%s", err, lastLines(stderr, 3))
	}
}

// #2826 H5: blis run refuses, at start-up, a control-loop list the binary or the deployment
// cannot honour, naming the entry, before the hosting refusal: stock blis carries no control
// loop; a loop it carries that names a pool or role the deployment does not have; and a list
// whose loop states no pools. A deployment its own validation refuses is not checked against
// the list. A replay refuses any control-loop list for replay parity first (INV-13), whatever the
// list states.
func TestRunRefusesAControlLoopListItCannotHonour(t *testing.T) {
	run := func(dir, name string) (string, error) {
		_, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name, "--num-requests", "5", "--rate", "5")
		return stderr, err
	}
	dir, name := withPlugins(t)
	if stderr, err := run(dir, name); err == nil || !saysAll(stderr, "s.yaml", "control_loops.plugins[0]", "carries no control loop", "hpa", "are none") {
		t.Errorf("stock blis: want the refusal of a loop it does not carry, got %v\n%s", err, lastLines(stderr, 3))
	}
	t.Setenv(testControlLoopsEnv, "hpa,keda")
	for what, c := range map[string]struct {
		pools func(*deployment.Deployment) []any
		want  []string
	}{
		"unknown pool": {func(*deployment.Deployment) []any {
			return []any{map[string]any{"name": "nope", "roles": []any{"prefill-decode"}}}
		},
			[]string{"control_loops.plugins[0].pools[0].name", "has no pool", "nope"}},
		"unknown role": {func(d *deployment.Deployment) []any {
			return []any{map[string]any{"name": d.Name, "roles": []any{"encode"}}}
		},
			[]string{"control_loops.plugins[0].pools[0].roles[0]", "encode", "is not a control-loop role"}},
		"no pools": {nil, []string{"control_loops.plugins[0]", "names the pools it controls"}},
	} {
		var dir, name string
		if c.pools == nil {
			dir, name = withDeployment(t, func(d *deployment.Deployment) {
				d.ControlLoops = map[string]any{"plugins": []any{map[string]any{"name": "hpa"}}}
			})
		} else {
			dir, name = withControlLoop(t, c.pools)
		}
		stderr, err := run(dir, name)
		if err == nil || !saysAll(stderr, c.want...) || strings.Contains(stderr, "does not host") {
			t.Errorf("%s: want the refusal saying %q, got %v\n%s", what, c.want, err, lastLines(stderr, 3))
		}
	}
	// A deployment its own validation refuses (here, no name) is not checked against the list;
	// the hosting refusal still refuses it.
	invalid, iname := withDeployment(t, func(d *deployment.Deployment) {
		d.Name = ""
		d.ControlLoops = map[string]any{"plugins": []any{map[string]any{"name": "hpa", "pools": []any{map[string]any{"name": "nope", "roles": []any{"decode"}}}}}}
	})
	if stderr, err := run(invalid, iname); err == nil || !saysAll(stderr, "blis run does not host plugins of seam") || strings.Contains(stderr, "has no pool") {
		t.Errorf("an invalid deployment: want the hosting refusal and no check of the list, got %v\n%s", err, lastLines(stderr, 3))
	}
	plain, pname := withDeployment(t, func(*deployment.Deployment) {})
	prefix := filepath.Join(t.TempDir(), "trace")
	if _, stderr, err := runKernelCLI(t, "run", "--scenarios", plain, "--scenario", pname, "--num-requests", "5", "--rate", "5", "--trace-output", prefix); err != nil {
		t.Fatalf("run for the trace: %v\n%s", err, lastLines(stderr, 3))
	}
	bad, bname := withControlLoop(t, func(*deployment.Deployment) []any {
		return []any{map[string]any{"name": "nope", "roles": []any{"decode"}}}
	})
	_, stderr, err := runKernelCLI(t, "replay", "--scenarios", bad, "--scenario", bname, "--trace-header", prefix+".yaml", "--trace-data", prefix+".csv")
	if err == nil || !saysAll(stderr, "blis replay does not support plugins of seam", "INV-13") {
		t.Errorf("replay of an invalid list: want the replay-parity refusal first, got %v\n%s", err, lastLines(stderr, 3))
	}
}

type fakeSeam struct {
	name  string
	names []string
}

func (s fakeSeam) Name() string    { return s.name }
func (s fakeSeam) Names() []string { return s.names }

// The control loops a binary carries are the plugins of its control_loops seam; a binary that
// declares no such seam, as stock blis does, carries none.
func TestCarriedLoops(t *testing.T) {
	seams := []plugin.Carried{fakeSeam{"a_seam", []string{"x"}}, fakeSeam{"control_loops", []string{"hpa", "keda"}}}
	if got := carriedLoops(seams); !slices.Equal(got, []string{"hpa", "keda"}) {
		t.Errorf("carriedLoops = %v, want the control_loops seam's [hpa keda]", got)
	}
	if got := carriedLoops(seams[:1]); got != nil {
		t.Errorf("no control_loops seam: carriedLoops = %v, want none", got)
	}
	if got := controlLoopNames(); got != nil {
		t.Errorf("the test binary, like stock blis, carries control loops %v", got)
	}
}

// checkScenarioPlugins keeps nothing of an earlier scenario: a run with no scenario has no plugins
// list, deployment or hosted plugins left from one.
func TestCheckScenarioPluginsKeepsNothingStale(t *testing.T) {
	prevScenario, prevDir := kernelScenario, kernelScenarioDir
	t.Cleanup(func() {
		kernelScenario, kernelScenarioDir = prevScenario, prevDir
		scenarioPlugins, scenarioPluginsDeployment, runPlugins = nil, nil, nil
	})
	scenarioPlugins = pluginList(t, "    - name: hpa\n")
	scenarioPluginsDeployment = &deployment.Deployment{Name: "stale"}
	runPlugins = &scenarioPluginRun{}
	kernelScenario, kernelScenarioDir = "", ""
	checkScenarioPlugins("run", false)
	if scenarioPlugins != nil || scenarioPluginsDeployment != nil || runPlugins != nil {
		t.Errorf("left from an earlier scenario: plugins %v, deployment %v, run %v", scenarioPlugins, scenarioPluginsDeployment, runPlugins)
	}
}
