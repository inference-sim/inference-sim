package cmd

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

var (
	builtBlisOnce sync.Once
	builtBlisPath string
	builtBlisErr  error

	builtOtherMainOnce sync.Once
	builtOtherMainPath string
	builtOtherMainErr  error
)

// builtBlis is the real blis binary built once per test process from this checkout's main.go.
// The re-exec'd test binary cannot stand in for it here: only blismain.Main installs the
// compiled-in defaults.yaml (cmd.SetBundledDefaults).
func builtBlis(t *testing.T) string {
	t.Helper()
	builtBlisOnce.Do(func() { builtBlisPath, builtBlisErr = buildBinary(".", "blis") })
	if builtBlisErr != nil {
		t.Fatalf("building blis: %v", builtBlisErr)
	}
	return builtBlisPath
}

// builtOtherMain is a binary whose own main package calls blismain.Main, as a binary that adds a
// plugin does (#2888, H3), built once per test process.
func builtOtherMain(t *testing.T) string {
	t.Helper()
	builtOtherMainOnce.Do(func() {
		builtOtherMainPath, builtOtherMainErr = buildBinary("./cmd/blismain/testdata/othermain", "othermain")
	})
	if builtOtherMainErr != nil {
		t.Fatalf("building othermain: %v", builtOtherMainErr)
	}
	return builtOtherMainPath
}

// buildBinary builds the package pkg of this checkout as the binary name. It builds into the
// user cache directory and moves the result into place atomically, as the harness tests build
// theirs, so concurrent test processes never see a half-written binary.
func buildBinary(pkg, name string) (string, error) {
	cache, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	root, err := filepath.Abs("..")
	if err != nil {
		return "", err
	}
	// Keyed by checkout: two checkouts testing at once (a worktree per commit, a parallel
	// suite) must not replace each other's binary with one built from other sources.
	sum := sha256.Sum256([]byte(root))
	dir := filepath.Join(cache, "inference-sim", "cmd-test", hex.EncodeToString(sum[:6]))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	tmp, err := os.CreateTemp(dir, name+"-*")
	if err != nil {
		return "", err
	}
	_ = tmp.Close()
	build := exec.Command("go", "build", "-o", tmp.Name(), pkg)
	build.Dir = root
	if out, err := build.CombinedOutput(); err != nil {
		_ = os.Remove(tmp.Name())
		return "", &buildFailure{err: err, out: string(out)}
	}
	path := filepath.Join(dir, name)
	return path, os.Rename(tmp.Name(), path)
}

type buildFailure struct {
	err error
	out string
}

func (e *buildFailure) Error() string { return e.err.Error() + "\n" + e.out }

// The shipped binary carries its defaults: run from a directory with no defaults.yaml and no
// --defaults-filepath, a run completes on the compiled-in copy (and says so at info); an
// explicit --defaults-filepath naming a missing file is refused naming it, never masked by
// the bundled copy. A binary whose own main calls blismain.Main, as one that adds a plugin
// does (#2888, H3), carries the same defaults.
func TestBlisBinary_UsesItsEmbeddedDefaults(t *testing.T) {
	for _, bin := range []struct {
		name  string
		build func(*testing.T) string
	}{{"stock blis", builtBlis}, {"another main", builtOtherMain}} {
		t.Run(bin.name, func(t *testing.T) { usesItsEmbeddedDefaults(t, bin.build(t)) })
	}
}

func usesItsEmbeddedDefaults(t *testing.T, blis string) {
	scenarios, catalog, registry := kernelRepos(t)
	// The binary is the shipped one, with no seam to read the block-size oracle's table as recorded
	// (this package's TestMain does that for in-process runs), so the scenario states its block_size.
	body, err := os.ReadFile(filepath.Join(scenarios, kernelTestScenario))
	if err != nil {
		t.Fatal(err)
	}
	stated := strings.Replace(string(body), "    engine:\n", "    engine:\n      block_size: 64\n", 1)
	if stated == string(body) {
		t.Fatal("the scenario has no deployment engine block to state block_size in")
	}
	scenarios = t.TempDir()
	if err := os.WriteFile(filepath.Join(scenarios, kernelTestScenario), []byte(stated), 0o644); err != nil {
		t.Fatal(err)
	}
	work := t.TempDir()
	run := func(extra ...string) (string, string, error) {
		args := append([]string{"run", "--scenario", kernelTestScenario, "--scenarios", scenarios,
			"--catalog", catalog, "--registry", registry, "--num-requests", "4", "--rate", "2", "--log", "info"}, extra...)
		c := exec.Command(blis, args...)
		c.Dir = work
		var out, errBuf bytes.Buffer
		c.Stdout, c.Stderr = &out, &errBuf
		err := c.Run()
		return out.String(), errBuf.String(), err
	}
	if _, err := os.Stat(filepath.Join(work, "defaults.yaml")); err == nil {
		t.Fatal("the working directory has a defaults.yaml; the case would not exercise the bundled copy")
	}
	out, stderr, err := run()
	if err != nil || !completedIs(out, 4) {
		t.Fatalf("a run with no defaults file did not complete: %v\n%s", err, lastLines(stderr, 3))
	}
	if !strings.Contains(stderr, "using the defaults compiled into blis") {
		t.Errorf("the run did not report using the compiled-in defaults:\n%s", lastLines(stderr, 5))
	}

	missing := filepath.Join(work, "no-such-defaults.yaml")
	if _, stderr, err := run("--defaults-filepath", missing); err == nil || !strings.Contains(stderr, missing) {
		t.Errorf("an explicit missing --defaults-filepath was not refused naming it: %v\n%s", err, lastLines(stderr, 3))
	}
}
