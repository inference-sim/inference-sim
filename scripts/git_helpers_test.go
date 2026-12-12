// Package scripts_test drives the repository's CI shell scripts against throwaway git
// repositories. The scripts run inside a GitHub Actions workflow where nothing else can
// exercise them, so their behaviour is pinned here instead.
package scripts_test

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// scriptPath returns the absolute path of a script in this directory. Go runs tests with
// the package directory as the working directory.
func scriptPath(t *testing.T, name string) string {
	t.Helper()
	abs, err := filepath.Abs(name)
	if err != nil {
		t.Fatalf("resolving %s: %v", name, err)
	}
	return abs
}

func requireGit(t *testing.T) {
	t.Helper()
	if _, err := exec.LookPath("git"); err != nil {
		t.Skip("git is not on PATH")
	}
}

// gitCmd runs git with an identity and signing config of its own, so neither a missing nor
// a signing-enabled global config changes the result.
func gitCmd(t *testing.T, dir string, args ...string) string {
	t.Helper()
	full := append([]string{
		"-c", "user.name=blis-test",
		"-c", "user.email=blis-test@example.invalid",
		"-c", "commit.gpgsign=false",
	}, args...)
	cmd := exec.Command("git", full...)
	cmd.Dir = dir
	// Output, not CombinedOutput: a git warning on stderr would otherwise be returned as
	// part of a commit SHA.
	var stderr strings.Builder
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("git %s: %v\n%s", strings.Join(args, " "), err, stderr.String())
	}
	return strings.TrimSpace(string(out))
}

// newRepo creates a repository with a single seed commit. Callers build every further
// commit explicitly, so no returned SHA can go stale.
func newRepo(t *testing.T) string {
	t.Helper()
	requireGit(t)
	dir := t.TempDir()
	gitCmd(t, dir, "init", "-b", "main")
	if err := os.WriteFile(filepath.Join(dir, "seed.txt"), []byte("seed\n"), 0o644); err != nil {
		t.Fatalf("writing seed: %v", err)
	}
	gitCmd(t, dir, "add", "seed.txt")
	gitCmd(t, dir, "commit", "-m", "seed")
	return dir
}

func commitAll(t *testing.T, dir, message string) string {
	t.Helper()
	gitCmd(t, dir, "add", "-A")
	gitCmd(t, dir, "commit", "-m", message)
	return gitCmd(t, dir, "rev-parse", "HEAD")
}

func writeInRepo(t *testing.T, dir, path string, content []byte) {
	t.Helper()
	full := filepath.Join(dir, path)
	if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
		t.Fatalf("mkdir for %s: %v", path, err)
	}
	if err := os.WriteFile(full, content, 0o644); err != nil {
		t.Fatalf("writing %s: %v", path, err)
	}
}

// commitFileAt commits a regular file at path and returns the new commit SHA.
func commitFileAt(t *testing.T, dir, path, content string) string {
	t.Helper()
	writeInRepo(t, dir, path, []byte(content))
	return commitAll(t, dir, "add "+path)
}

func commitRemovalAt(t *testing.T, dir, path string) string {
	t.Helper()
	gitCmd(t, dir, "rm", "-q", path)
	return commitAll(t, dir, "remove "+path)
}
