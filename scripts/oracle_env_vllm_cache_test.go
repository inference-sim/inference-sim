package scripts_test

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

// oracle-env-vllm caches each vLLM checkout under the commit it is at, and the cache saves the
// directory as the job leaves it. A job that changed a file there would save that tree under a
// key that is never replaced, so the check after each restore must fail on any change to the
// checkout (as oracle-env-sglang's does), not only on a different HEAD. Both checks are run here,
// as the action runs them, against a throwaway checkout.
func TestOracleEnvVLLMChecksTheCachedCheckoutIsUnchanged(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile("../.github/actions/oracle-env-vllm/action.yml")
	if err != nil {
		t.Fatal(err)
	}
	var action struct {
		Runs struct {
			Steps []struct {
				Name string `yaml:"name"`
				Run  string `yaml:"run"`
			} `yaml:"steps"`
		} `yaml:"runs"`
	}
	if err := yaml.Unmarshal(raw, &action); err != nil {
		t.Fatal(err)
	}
	stepRun := func(name string) string {
		for _, s := range action.Runs.Steps {
			if s.Name == name {
				return s.Run
			}
		}
		t.Fatalf("oracle-env-vllm has no step %q", name)
		return ""
	}

	for _, c := range []struct{ step, dir, pin string }{
		{"the checked-out vLLM is the pinned commit", "vllm-source", "${{ steps.pin.outputs.commit }}"},
		{"the engine-commit checkout is that commit", "vllm-engine-source", "${{ steps.pin.outputs.engine-commit }}"},
	} {
		script := stepRun(c.step)
		if !strings.Contains(script, c.pin) {
			t.Fatalf("step %q no longer compares with %s", c.step, c.pin)
		}
		// check runs the step in a fresh checkout at one commit, after prepare, with the pin
		// set to pin (the checkout's own commit unless the case says otherwise).
		check := func(prepare func(work string), pin string) error {
			t.Helper()
			wd := t.TempDir()
			work := filepath.Join(wd, c.dir)
			git := func(args ...string) string {
				t.Helper()
				cmd := exec.Command("git", append([]string{"-C", work}, args...)...)
				cmd.Env = append(os.Environ(), "GIT_AUTHOR_NAME=t", "GIT_AUTHOR_EMAIL=t@example.com",
					"GIT_COMMITTER_NAME=t", "GIT_COMMITTER_EMAIL=t@example.com",
					"GIT_CONFIG_GLOBAL=/dev/null", "GIT_CONFIG_NOSYSTEM=1")
				out, err := cmd.CombinedOutput()
				if err != nil {
					t.Fatalf("git %v: %v\n%s", args, err, out)
				}
				return strings.TrimSpace(string(out))
			}
			if err := os.MkdirAll(work, 0o755); err != nil {
				t.Fatal(err)
			}
			git("init", "-q")
			if err := os.WriteFile(filepath.Join(work, "setup.py"), []byte("x = 1\n"), 0o644); err != nil {
				t.Fatal(err)
			}
			git("add", "setup.py")
			git("commit", "-q", "-m", "pin")
			if pin == "" {
				pin = git("rev-parse", "HEAD")
			}
			if prepare != nil {
				prepare(work)
			}
			cmd := exec.Command("bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", strings.ReplaceAll(script, c.pin, pin))
			cmd.Dir = wd
			cmd.Env = append(os.Environ(), "GIT_CONFIG_GLOBAL=/dev/null", "GIT_CONFIG_NOSYSTEM=1")
			return cmd.Run()
		}
		write := func(name string) func(string) {
			return func(work string) {
				if err := os.WriteFile(filepath.Join(work, name), []byte("changed\n"), 0o644); err != nil {
					t.Fatal(err)
				}
			}
		}
		if err := check(nil, ""); err != nil {
			t.Errorf("%s: a clean checkout at the pin fails: %v", c.dir, err)
		}
		if check(write("setup.py"), "") == nil {
			t.Errorf("%s: a checkout with a changed tracked file passes; a cached tree a job changed would be used", c.dir)
		}
		if check(write("new.py"), "") == nil {
			t.Errorf("%s: a checkout with an untracked file passes; a cached tree a job added to would be used", c.dir)
		}
		if check(nil, strings.Repeat("0", 40)) == nil {
			t.Errorf("%s: a checkout at another commit passes", c.dir)
		}
	}
}
