package scripts_test

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

// scripts/ci-runners.sh decides where ci.yml's jobs run. GitHub passes the repository variables
// to no fork's pull request run, so a team member's fork would run hosted; the script names the
// scale sets for the authors it lists (#2793). These tests run it for each kind of run, and check
// that its default labels are the scale sets k8s/ci defines and that ci.yml uses it.

// runnersFor runs ci-runners.sh with env and returns its outputs by name, failing on an error.
func runnersFor(t *testing.T, env map[string]string) map[string]string {
	t.Helper()
	out, stderr, err := runRunners(t, env)
	if err != nil {
		t.Fatalf("ci-runners.sh %v: %v\n%s", env, err, stderr)
	}
	got := map[string]string{}
	for _, line := range strings.Split(strings.TrimSpace(out), "\n") {
		name, val, ok := strings.Cut(line, "=")
		if !ok {
			t.Fatalf("malformed output line %q", line)
		}
		got[name] = val
	}
	for _, name := range []string{"large", "oracle", "small", "large-workers"} {
		if _, ok := got[name]; !ok {
			t.Errorf("output %s missing (%v)", name, got)
		}
	}
	return got
}

func runRunners(t *testing.T, env map[string]string) (string, string, error) {
	t.Helper()
	script, err := filepath.Abs("ci-runners.sh")
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command("bash", script)
	cmd.Env = []string{"PATH=" + os.Getenv("PATH")}
	for k, v := range env {
		cmd.Env = append(cmd.Env, k+"="+v)
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	err = cmd.Run()
	return stdout.String(), stderr.String(), err
}

func TestCIRunnersForEachKindOfRun(t *testing.T) {
	t.Parallel()
	vars := map[string]string{"LARGE": "blis-ci-large", "ORACLE": "blis-ci-oracle", "SMALL": "blis-ci-small"}
	with := func(base map[string]string, kv ...string) map[string]string {
		m := map[string]string{}
		for k, v := range base {
			m[k] = v
		}
		for i := 0; i < len(kv); i += 2 {
			m[kv[i]] = kv[i+1]
		}
		return m
	}
	scaleSets := map[string]string{"large": "blis-ci-large", "oracle": "blis-ci-oracle", "small": "blis-ci-small", "large-workers": "16"}
	hosted := map[string]string{"large": "", "oracle": "", "small": "", "large-workers": ""}
	for _, c := range []struct {
		name string
		env  map[string]string
		want map[string]string
	}{
		{"a branch of this repository, with the variables", with(vars, "EVENT", "pull_request", "FORK", "false", "AUTHOR", "someone"), scaleSets},
		{"a push to main, with the variables", with(vars, "EVENT", "push", "FORK", "false"), scaleSets},
		{"a listed author's fork, without the variables", map[string]string{"EVENT": "pull_request", "FORK": "true", "AUTHOR": "kalantar"}, scaleSets},
		{"another listed author's fork", map[string]string{"EVENT": "pull_request", "FORK": "true", "AUTHOR": "toslali-ibm"}, scaleSets},
		{"an unlisted author's fork stays hosted", map[string]string{"EVENT": "pull_request", "FORK": "true", "AUTHOR": "someone-unlisted"}, hosted},
		{"a listed name must match whole", map[string]string{"EVENT": "pull_request", "FORK": "true", "AUTHOR": "kalantar2"}, hosted},
		{"a listed author's branch of this repository with the variables deleted stays hosted",
			map[string]string{"EVENT": "pull_request", "FORK": "false", "AUTHOR": "kalantar"}, hosted},
		{"a push with the variables deleted stays hosted", map[string]string{"EVENT": "push", "FORK": "false"}, hosted},
		{"a dispatch's runner_small alone", map[string]string{"EVENT": "workflow_dispatch", "SMALL": "blis-ci-small"},
			map[string]string{"large": "", "oracle": "", "small": "blis-ci-small", "large-workers": ""}},
		{"a variable that is set wins over the list", map[string]string{"EVENT": "pull_request", "FORK": "true", "AUTHOR": "kalantar", "SMALL": "other-set"},
			map[string]string{"large": "", "oracle": "", "small": "other-set", "large-workers": ""}},
	} {
		got := runnersFor(t, c.env)
		for k, v := range c.want {
			if got[k] != v {
				t.Errorf("%s: %s=%q, want %q", c.name, k, got[k], v)
			}
		}
	}
	// A value that is not a runner label is refused, as before the script existed.
	if _, _, err := runRunners(t, map[string]string{"EVENT": "push", "LARGE": "a b"}); err == nil {
		t.Error("ci-runners.sh accepted LARGE='a b', which is not a runner label")
	}
}

// The labels the script names for a fork are the scale sets k8s/ci defines, one each, so a renamed
// scale set cannot leave the forks' jobs waiting for a runner that no longer exists.
func TestCIRunnersDefaultsAreTheCIScaleSets(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile("ci-runners.sh")
	if err != nil {
		t.Fatal(err)
	}
	for kind, file := range map[string]string{"LARGE": "values-large.yaml", "ORACLE": "values-oracle.yaml", "SMALL": "values-small.yaml"} {
		m := regexp.MustCompile(`(?m)^FORK_` + kind + `=(\S+)$`).FindStringSubmatch(string(raw))
		if m == nil {
			t.Errorf("ci-runners.sh sets no FORK_%s", kind)
			continue
		}
		body, err := os.ReadFile(filepath.Join("..", "k8s", "ci", file))
		if err != nil {
			t.Fatal(err)
		}
		var v scaleSetValues
		if err := yaml.Unmarshal(body, &v); err != nil {
			t.Fatalf("parsing k8s/ci/%s: %v", file, err)
		}
		if m[1] != v.RunnerScaleSetName {
			t.Errorf("FORK_%s is %q, but k8s/ci/%s defines the scale set %q", kind, m[1], file, v.RunnerScaleSetName)
		}
	}
}

// ci.yml's changes job decides the runners with the script, and no workflow reads a CI_RUNS_ON_*
// variable anywhere else: the oracle workflows take the decision as their runner input, so a
// second reader would route a fork's jobs differently from the rest of its run.
func TestCIRunnersAreDecidedOnce(t *testing.T) {
	t.Parallel()
	ci, err := os.ReadFile("../.github/workflows/ci.yml")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(ci), "run: scripts/ci-runners.sh >> \"$GITHUB_OUTPUT\"") {
		t.Error("ci.yml's runners step does not run scripts/ci-runners.sh")
	}
	for _, field := range []string{"github.event.pull_request.user.login", "github.event.pull_request.head.repo.full_name"} {
		if !strings.Contains(string(ci), field) {
			t.Errorf("ci.yml's runners step does not pass %s", field)
		}
	}
	files, err := filepath.Glob("../.github/workflows/*.yml")
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range files {
		body, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		n := strings.Count(string(body), "vars.CI_RUNS_ON_")
		if filepath.Base(f) == "ci.yml" {
			if n != 3 {
				t.Errorf("ci.yml reads vars.CI_RUNS_ON_* %d times, want 3 (the runners step)", n)
			}
		} else if n != 0 {
			t.Errorf("%s reads vars.CI_RUNS_ON_* (%d times); take the changes job's decision as an input instead", filepath.Base(f), n)
		}
	}
}
