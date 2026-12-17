package scripts_test

import (
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

// vllm-race's matrix holds only each leg's name (so the checks list shows "vllm-race (<leg>)"),
// and its step "The leg's packages" derives the leg's packages, test filter and shard from that
// name. The legs together must race exactly the packages of RACE_PKGS, the union the guard step
// checks every package with a concurrency primitive against, and the vllmengine legs must be the
// five shards ci-shard.sh is told about, each once. Every leg's settings are produced here by
// running that step as the runner does.
func TestCIVLLMRaceLegsRaceExactlyTheListedPackages(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile("../.github/workflows/ci.yml")
	if err != nil {
		t.Fatal(err)
	}
	var wf struct {
		Jobs map[string]struct {
			RunsOn   string            `yaml:"runs-on"`
			Env      map[string]string `yaml:"env"`
			Strategy struct {
				Matrix struct {
					Leg []string `yaml:"leg"`
				} `yaml:"matrix"`
			} `yaml:"strategy"`
			Steps []struct {
				Name string `yaml:"name"`
				Run  string `yaml:"run"`
			} `yaml:"steps"`
		} `yaml:"jobs"`
	}
	if err := yaml.Unmarshal(raw, &wf); err != nil {
		t.Fatal(err)
	}
	job := wf.Jobs["vllm-race"]
	legs := job.Strategy.Matrix.Leg
	if len(legs) == 0 {
		t.Fatal("vllm-race's matrix lists no leg")
	}
	var settings, shardRun string
	for _, s := range job.Steps {
		switch s.Name {
		case "The leg's packages":
			settings = s.Run
		case "go test -race, one shard":
			shardRun = s.Run
		}
	}
	if settings == "" || shardRun == "" {
		t.Fatal(`vllm-race has no step "The leg's packages" or "go test -race, one shard"`)
	}

	run := func(leg string) (map[string]string, error) {
		out := filepath.Join(t.TempDir(), "out")
		c := exec.Command("bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", settings)
		c.Env = append(os.Environ(), "LEG="+leg, "GITHUB_OUTPUT="+out)
		if b, err := c.CombinedOutput(); err != nil {
			return nil, &exec.ExitError{ProcessState: c.ProcessState, Stderr: b}
		}
		b, err := os.ReadFile(out)
		if err != nil {
			t.Fatal(err)
		}
		kv := map[string]string{}
		for _, line := range strings.Split(strings.TrimSpace(string(b)), "\n") {
			k, v, _ := strings.Cut(line, "=")
			kv[k] = v
		}
		return kv, nil
	}

	raced := map[string]bool{}
	var shards []string
	for _, leg := range legs {
		kv, err := run(leg)
		if err != nil {
			t.Fatalf("leg %s: the settings step failed: %v", leg, err)
		}
		if kv["pkgs"] == "" {
			t.Errorf("leg %s races no package", leg)
		}
		for _, p := range strings.Fields(kv["pkgs"]) {
			raced[p] = true
		}
		if s := kv["shard"]; s != "" {
			shards = append(shards, s)
			if kv["only"] != "" {
				t.Errorf("leg %s is a shard and filters its tests too", leg)
			}
		}
	}
	listed := map[string]bool{}
	for _, p := range strings.Fields(job.Env["RACE_PKGS"]) {
		listed[p] = true
	}
	for p := range listed {
		if !raced[p] {
			t.Errorf("RACE_PKGS lists %s, which no leg races", p)
		}
	}
	for p := range raced {
		if !listed[p] {
			t.Errorf("a leg races %s, which RACE_PKGS (the guard's list) does not name", p)
		}
	}

	sort.Strings(shards)
	if got := strings.Join(shards, " "); got != "1 2 3 4 5" {
		t.Errorf("the shard legs are shards %q, want each of 1 to 5 once", got)
	}
	if !strings.Contains(shardRun, `"$SHARD" 5 `) {
		t.Errorf("the shard step no longer tells ci-shard.sh there are 5 shards:\n%s", shardRun)
	}
	if _, err := run("no-such-leg"); err == nil {
		t.Error("a leg with no settings passed the settings step")
	}

	// The legs runs-on sends to the large runner are legs of the matrix.
	m := regexp.MustCompile(`fromJSON\('\[([^\]]*)\]'\)`).FindStringSubmatch(job.RunsOn)
	if m == nil {
		t.Fatalf("vllm-race's runs-on names no large legs: %s", job.RunsOn)
	}
	for _, q := range strings.Split(m[1], ",") {
		leg := strings.Trim(strings.TrimSpace(q), `"`)
		found := false
		for _, l := range legs {
			found = found || l == leg
		}
		if !found {
			t.Errorf("runs-on sends leg %q to the large runner, but the matrix has no such leg", leg)
		}
	}
}
