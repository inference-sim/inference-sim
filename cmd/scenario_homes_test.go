package cmd

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
)

// withDeployment writes a copy of the test scenario whose deployment is changed by edit, and
// returns the directory and file name to pass as --scenarios and --scenario.
func withDeployment(t *testing.T, edit func(*deployment.Deployment)) (dir, name string) {
	t.Helper()
	scenarios, _, _ := kernelRepos(t)
	sc, dep, err := contracts.LoadBundle(filepath.Join(scenarios, kernelTestScenario))
	if err != nil {
		t.Fatal(err)
	}
	edit(dep)
	var b strings.Builder
	for _, v := range []any{sc, dep} {
		d, err := yaml.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		b.WriteString("---\n" + string(d))
	}
	dir = t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "s.yaml"), []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir, "s.yaml"
}

func i64(v int64) *int64 { return &v }

// SIM-19: the scenario is the home of the instance count and of the router's environment. A run
// that states them in the deployment simulates what the same options simulate.
func TestScenarioHomes_ADeploymentRunSimulatesWhatTheOptionsRunSimulates(t *testing.T) {
	two := 2
	dir, name := withDeployment(t, func(d *deployment.Deployment) {
		d.Pools[0].Instances = &two
		d.Router = &deployment.Router{Environment: &deployment.RouterEnvironment{
			GatewayLatencyUs: i64(2000), GatewayLatencyPer1KTokensUs: i64(1850), ScrapeJitterUs: i64(5000), KVEventDelayUs: i64(100)}}
	})
	load := []string{"--num-requests", "30", "--rate", "10", "--seed", "3"}
	a, stderr, err := runKernelCLI(t, append([]string{"run", "--scenarios", dir, "--scenario", name}, load...)...)
	if err != nil {
		t.Fatalf("deployment run: %v\n%s", err, lastLines(stderr, 3))
	}
	b, stderr, err := runKernelCLI(t, append([]string{"run", "--scenario", kernelTestScenario, "--num-instances", "2",
		"--gateway-latency", "2000", "--gateway-latency-per-1k-tokens", "1850", "--epp-scrape-jitter", "5000", "--kv-event-delay", "100"}, load...)...)
	if err != nil {
		t.Fatalf("option run: %v\n%s", err, lastLines(stderr, 3))
	}
	if n := len(instanceFigures(t, a)); n != 2 {
		t.Errorf("the deployment's instances: 2 gave %d instances", n)
	}
	strip := func(out string) map[string]any {
		d := withoutRecordOfSources(resultDoc(t, out))
		delete(d, "name")
		delete(d, "selected_entries")
		if in, ok := d["input"].(map[string]any); ok {
			delete(in, "deployment")
			delete(in, "scenario")
			delete(in, "packaging")
		}
		return d
	}
	if da, db := strip(a), strip(b); !jsonEqual(t, da, db) {
		t.Errorf("the deployment run differs from the option run beyond the records:\n%s", firstDiffPath("", da, db))
	}
}

func TestScenarioHomes_NegativeGatewayRateNamesScenarioField(t *testing.T) {
	dir, name := withDeployment(t, func(d *deployment.Deployment) {
		d.Router = &deployment.Router{Environment: &deployment.RouterEnvironment{GatewayLatencyPer1KTokensUs: i64(-1)}}
	})
	_, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name, "--num-requests", "1", "--rate", "5")
	if err == nil || !strings.Contains(stderr, "router.environment.gateway_latency_per_1k_tokens_us: -1") {
		t.Errorf("want a refusal naming the scenario field and value, got %v\n%s", err, lastLines(stderr, 3))
	}
}

// One home: an option beside the deployment field that states it is refused, naming both.
func TestScenarioHomes_AnOptionBesideTheFieldIsRefused(t *testing.T) {
	two := 2
	dir, name := withDeployment(t, func(d *deployment.Deployment) {
		d.Pools[0].Instances = &two
		d.Router = &deployment.Router{Environment: &deployment.RouterEnvironment{GatewayLatencyUs: i64(2000), GatewayLatencyPer1KTokensUs: i64(0)}}
	})
	for flag, value := range map[string]string{"--num-instances": "3", "--gateway-latency": "1", "--gateway-latency-per-1k-tokens": "0"} {
		_, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name, "--num-requests", "10", "--rate", "5", flag, value)
		if err == nil || !strings.Contains(stderr, flag) || !strings.Contains(stderr, "one home, the scenario") {
			t.Errorf("%s beside the deployment's field: want a refusal naming it, got %v\n%s", flag, err, lastLines(stderr, 3))
		}
	}
}

// A disaggregated deployment states both pools, and a lone pool's count is refused.
func TestScenarioHomes_InstanceCountsByRole(t *testing.T) {
	one := 1
	for name, tc := range map[string]struct {
		pools []deployment.Pool
		want  string
	}{
		"prefill alone":   {[]deployment.Pool{{Role: deployment.RolePrefill, Instances: &one}}, "both its prefill and its decode"},
		"colocated + P/D": {[]deployment.Pool{{Role: deployment.RoleColocated, Instances: &one}, {Role: deployment.RoleDecode, Instances: &one}}, "one or the other"},
		"twice":           {[]deployment.Pool{{Role: deployment.RoleColocated, Instances: &one}, {Role: deployment.RoleColocated, Instances: &one}}, "by role"},
	} {
		_, err := scenarioStatements(&deployment.Deployment{Pools: tc.pools}, nil)
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: want a refusal saying %q, got %v", name, tc.want, err)
		}
	}
	got, err := scenarioStatements(&deployment.Deployment{Pools: []deployment.Pool{
		{Role: deployment.RolePrefill, Instances: &one}, {Role: deployment.RoleDecode, Instances: new(int)}}}, nil)
	_ = got
	if err != nil {
		t.Errorf("both pools stated: %v", err)
	}
}

// Control loops and adapters are the deployment's: a policy bundle in control_loops is the one
// --policy-config reads, and stating both is refused.
func TestScenarioHomes_ControlLoopsAreTheDeploymentsAndOneHome(t *testing.T) {
	bundle := map[string]any{"priority": map[string]any{"policy": "constant"}}
	dir, name := withDeployment(t, func(d *deployment.Deployment) { d.ControlLoops = bundle })
	policy := filepath.Join(t.TempDir(), "p.yaml")
	if err := os.WriteFile(policy, []byte("priority:\n  policy: constant\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	_, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name, "--num-requests", "10", "--rate", "5", "--policy-config", policy)
	if err == nil || !strings.Contains(stderr, "--policy-config and the scenario's control_loops") {
		t.Errorf("--policy-config beside control_loops: want a refusal naming both, got %v\n%s", err, lastLines(stderr, 3))
	}
	out, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name, "--num-requests", "10", "--rate", "5")
	if err != nil {
		t.Fatalf("control_loops alone: %v\n%s", err, lastLines(stderr, 3))
	}
	if r := parseResult(t, out); r.Input.Policy["priority"] == nil || len(r.Input.Deployment.ControlLoops) == 0 {
		t.Errorf("the Result does not record the control loops: policy %v deployment %v", r.Input.Policy, r.Input.Deployment.ControlLoops)
	}
}

// Adapters are the deployment's too: --lora-config beside them is refused, naming both.
func TestScenarioHomes_AdaptersAreTheDeploymentsAndOneHome(t *testing.T) {
	dir, name := withDeployment(t, func(d *deployment.Deployment) { d.Adapters = map[string]any{"adapter_capacity": 1} })
	lora := filepath.Join(t.TempDir(), "lora.yaml")
	if err := os.WriteFile(lora, []byte("lora:\n  adapter_capacity: 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	_, stderr, err := runKernelCLI(t, "run", "--scenarios", dir, "--scenario", name, "--num-requests", "5", "--rate", "5", "--lora-config", lora)
	if err == nil || !strings.Contains(stderr, "--lora-config and the scenario's adapters") {
		t.Errorf("want a refusal naming both, got %v\n%s", err, lastLines(stderr, 3))
	}
}
