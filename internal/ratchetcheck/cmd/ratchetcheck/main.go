// Command ratchetcheck fails when a pull request loosens a ratchet (see package ratchetcheck).
//
//	go run ./internal/ratchetcheck/cmd/ratchetcheck -base org/main
//
// -base is a revision; the base versions are those at its merge-base with HEAD, and the head
// versions are the working tree. CI passes the pull request's base commit. A space re-drawn at
// the pin recounts the base's code over every case of the base's space, in a worktree of the
// merge-base, and holds the head's code to those counts; any new baseline (that, or a pin move)
// also checks every count the head commits against the head's code over its own space (go test
// ./cmd up to three times per engine, a few minutes each).
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"github.com/inference-sim/inference-sim/internal/ratchetcheck"
)

func main() {
	rev := flag.String("base", "org/main", "revision of the base branch; the merge-base with HEAD is compared")
	flag.Parse()
	mb, err := exec.Command("git", "merge-base", *rev, "HEAD").Output()
	if err != nil {
		fmt.Fprintf(os.Stderr, "ratchetcheck: no merge-base of %s and HEAD (fetch it): %v\n", *rev, err)
		os.Exit(2)
	}
	sha := strings.TrimSpace(string(mb))
	base := func(p string) ([]byte, bool, error) {
		if err := exec.Command("git", "cat-file", "-e", sha+":"+p).Run(); err != nil {
			return nil, false, nil // not in the base: new in this change
		}
		b, err := exec.Command("git", "show", sha+":"+p).Output()
		return b, err == nil, err
	}
	head := func(p string) ([]byte, bool, error) {
		b, err := os.ReadFile(filepath.FromSlash(p))
		if os.IsNotExist(err) {
			return nil, false, nil
		}
		return b, err == nil, err
	}
	ratchetcheck.HoldToBase = func(engine string, space map[string][]byte) error { return holdToBase(sha, engine, space) }
	ratchetcheck.HeadCounts = headCounts
	ratchetcheck.CaseClasses = func(engine string) (map[string]ratchetcheck.CaseClass, map[string]ratchetcheck.CaseClass, error) {
		return caseClasses(sha, engine)
	}
	bad, notes, err := ratchetcheck.Check(base, head)
	if err != nil {
		fmt.Fprintln(os.Stderr, "ratchetcheck:", err)
		os.Exit(2)
	}
	for _, f := range append(append([]string{}, ratchetcheck.CauseFiles...), ratchetcheck.ListFiles...) {
		if _, ok, _ := base(f); !ok {
			fmt.Printf("ratchetcheck: %s is not at the base: new file, it becomes the baseline\n", f)
		}
	}
	for _, n := range notes {
		fmt.Println("ratchetcheck: " + n)
	}
	if len(bad) > 0 {
		for _, m := range bad {
			fmt.Println("::error::ratchet loosened: " + m)
		}
		os.Exit(1)
	}
	fmt.Printf("ratchetcheck: no ratchet loosened against %s (merge-base %s)\n", *rev, sha[:12])
}

// run runs a command with its output on stderr; tests replace it.
var run = func(c *exec.Cmd) error {
	c.Stdout, c.Stderr = os.Stderr, os.Stderr
	return c.Run()
}

// agreementTest is go test of one engine's agreement test in dir ("" for this tree), every case.
func agreementTest(dir, engine string, env []string, args ...string) *exec.Cmd {
	c := exec.Command("go", append([]string{"test", "-count=1", "-timeout", "0", "-run", "^TestEngineAgreement$/^" + engine + "$", "./cmd"}, args...)...)
	c.Dir = dir
	c.Env = append(append(os.Environ(), "BLIS_AGREEMENT_FULL=1"), env...)
	return c
}

// headCounts runs the head's agreement test over every case of the head's own space, which fails
// unless every count its known_causes.json commits is the code's.
func headCounts(engine string) error {
	fmt.Fprintf(os.Stderr, "ratchetcheck: %s: a new baseline: checking its counts against the head's code over every case\n", engine)
	if err := run(agreementTest("", engine, nil)); err != nil {
		return fmt.Errorf("go test ./cmd -run TestEngineAgreement/%s over every case: %w (its output is above)", engine, err)
	}
	return nil
}

// agreementTestFile is the agreement test, which writes each case's class (BLIS_AGREEMENT_CLASSES).
const agreementTestFile = "cmd/contract_engine_agreement_test.go"

// caseClasses runs the base's code and the head's over every case of engine's space and returns
// each case's class on each side. The base runs in a worktree of the merge-base sha with the head's
// agreement test in place of its own, so both sides are classified by the same rules and the base
// can write its classes; a base that does not build with it gives no classes, and the move fails.
// A side's test may fail on its committed counts: only the classes it writes are read here, and
// HeadCounts holds the head's counts to its code.
func caseClasses(sha, engine string) (map[string]ratchetcheck.CaseClass, map[string]ratchetcheck.CaseClass, error) {
	dir, err := os.MkdirTemp("", "ratchetcheck-")
	if err != nil {
		return nil, nil, err
	}
	defer func() { _ = os.RemoveAll(dir) }()
	_ = run(exec.Command("git", "worktree", "prune"))
	wt := filepath.Join(dir, "base")
	if err := run(exec.Command("git", "worktree", "add", "--detach", wt, sha)); err != nil {
		return nil, nil, fmt.Errorf("git worktree add %s: %w", sha, err)
	}
	defer func() { _ = run(exec.Command("git", "worktree", "remove", "--force", wt)) }()
	test, err := os.ReadFile(filepath.FromSlash(agreementTestFile))
	if err != nil {
		return nil, nil, err
	}
	if err := os.WriteFile(filepath.Join(wt, filepath.FromSlash(agreementTestFile)), test, 0o644); err != nil {
		return nil, nil, err
	}
	side := func(name, at string) (map[string]ratchetcheck.CaseClass, error) {
		out := filepath.Join(dir, name+".json")
		fmt.Fprintf(os.Stderr, "ratchetcheck: %s: causes moved over an unchanged space: classifying every case with the %s's code\n", engine, name)
		_ = run(agreementTest(at, engine, []string{"BLIS_AGREEMENT_CLASSES=" + out}))
		b, err := os.ReadFile(out)
		if err != nil {
			return nil, fmt.Errorf("the %s's agreement test wrote no classes (its output is above): %w", name, err)
		}
		var m map[string]ratchetcheck.CaseClass
		if err := json.Unmarshal(b, &m); err != nil {
			return nil, fmt.Errorf("the %s's classes: %w", name, err)
		}
		return m, nil
	}
	base, err := side("base", wt)
	if err != nil {
		return nil, nil, err
	}
	head, err := side("head", "")
	if err != nil {
		return nil, nil, err
	}
	return base, head, nil
}

// holdToBase holds the head's code to the base's over the base's space for engine: it recounts
// the base's code over every case of that space (-update-agreement-gaps in a worktree of the
// merge-base sha, since the base's committed counts come from a full run that later commits may
// not have repeated), writes the space with those counts where the agreement test reads another
// space (BLIS_AGREEMENT_SPACE=<dir>/<engine>/...), and runs the head's test over every case of it.
func holdToBase(sha, engine string, space map[string][]byte) error {
	dir, err := os.MkdirTemp("", "ratchetcheck-")
	if err != nil {
		return err
	}
	defer func() { _ = os.RemoveAll(dir) }()
	_ = run(exec.Command("git", "worktree", "prune")) // an interrupted run leaves its worktree registered
	wt := filepath.Join(dir, "base")
	if err := run(exec.Command("git", "worktree", "add", "--detach", wt, sha)); err != nil {
		return fmt.Errorf("git worktree add %s: %w", sha, err)
	}
	defer func() { _ = run(exec.Command("git", "worktree", "remove", "--force", wt)) }()
	fmt.Fprintf(os.Stderr, "ratchetcheck: %s space re-drawn: recounting the base's code over every case of the base's space\n", engine)
	if err := run(agreementTest(wt, engine, nil, "-update-agreement-gaps")); err != nil {
		// The base's own file may be stale, so without a recount there is nothing to hold to.
		return fmt.Errorf("recounting the base's code over its space: %w (its output is above)", err)
	}
	counted, err := os.ReadFile(filepath.Join(wt, "engines", engine, "oracle", "agreement", "known_causes.json"))
	if err != nil {
		return err
	}
	space["known_causes.json"] = counted
	if err := os.Mkdir(filepath.Join(dir, engine), 0o755); err != nil {
		return err
	}
	for name, b := range space {
		if err := os.WriteFile(filepath.Join(dir, engine, name), b, 0o644); err != nil {
			return err
		}
	}
	fmt.Fprintf(os.Stderr, "ratchetcheck: %s: running the head's agreement test over every case of the base's space\n", engine)
	// Every case: a rise outside the PR subset would otherwise pass here and be counted into the
	// head's new baseline, where no later run could see it.
	if err := run(agreementTest("", engine, []string{"BLIS_AGREEMENT_SPACE=" + dir})); err != nil {
		return fmt.Errorf("go test ./cmd -run TestEngineAgreement/%s over the base's space: %w (its output is above)", engine, err)
	}
	return nil
}
