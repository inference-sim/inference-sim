package scripts_test

import (
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// onboard-regen.sh --dry-run lists every regeneration before any gate, the snapshot first and the
// byte-gate goldens last of the regenerations, and every gate; --gates runs no regeneration. Each Go
// test it names exists, so a renamed test cannot leave the script running nothing.
func TestOnboardRegen_RegeneratesInOrderThenRunsEveryGate(t *testing.T) {
	run := func(args ...string) []string {
		out, err := exec.Command("bash", append([]string{"onboard-regen.sh"}, args...)...).CombinedOutput()
		if err != nil {
			t.Fatalf("onboard-regen.sh %v: %v\n%s", args, err, out)
		}
		var steps []string
		for _, l := range strings.Split(string(out), "\n") {
			if strings.HasPrefix(l, "==> ") {
				steps = append(steps, strings.TrimPrefix(l, "==> "))
			}
		}
		return steps
	}
	names := func(steps []string) []string {
		var out []string
		for _, s := range steps {
			out = append(out, strings.SplitN(s, ":", 2)[0])
		}
		return out
	}
	all := names(run("--dry-run"))
	want := []string{"regen snapshot", "regen attention-domain", "regen agreement-causes", "regen support-matrix",
		"regen bytegate", "gate snapshot", "gate validate-catalog", "gate attention-backends", "gate blocksize",
		"gate engines", "gate agreement", "gate support-matrix", "gate ratchets", "gate bytegate", "gate module-size"}
	if strings.Join(all, ",") != strings.Join(want, ",") {
		t.Errorf("steps %v, want %v", all, want)
	}
	linux := names(run("--linux", "--dry-run"))
	if strings.Join(linux, ",") != strings.Join(append([]string{"regen linux-ready", "regen linux-record"}, want...), ",") {
		t.Errorf("--linux steps %v, want the Linux recording before %v", linux, want)
	}
	for _, s := range names(run("--gates", "--dry-run")) {
		if strings.HasPrefix(s, "regen ") {
			t.Errorf("--gates ran %s", s)
		}
	}
	if err := exec.Command("bash", "onboard-regen.sh", "--bogus").Run(); err == nil {
		t.Error("an unknown argument was accepted")
	}

	// Every -run pattern's alternatives name a test of the package the step tests.
	runPat := regexp.MustCompile(`go test (\./\S+) -run '?([^' ]+)'?`)
	for _, s := range run("--dry-run") {
		m := runPat.FindStringSubmatch(s)
		if m == nil {
			continue
		}
		dir := filepath.Join("..", m[1])
		for _, name := range strings.Split(m[2], "|") {
			if !packageDeclares(t, dir, name) {
				t.Errorf("%q: no test in %s begins with %s", s, m[1], name)
			}
		}
	}
}

func packageDeclares(t *testing.T, dir, prefix string) bool {
	t.Helper()
	files, err := filepath.Glob(filepath.Join(dir, "*_test.go"))
	if err != nil || len(files) == 0 {
		t.Fatalf("%s: no test files (%v)", dir, err)
	}
	for _, f := range files {
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(string(b), "func "+prefix) {
			return true
		}
	}
	return false
}
