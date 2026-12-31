// Command ratchetcheck fails when a pull request loosens a ratchet (see package ratchetcheck).
//
//	go run ./internal/ratchetcheck/cmd/ratchetcheck -base org/main
//
// -base is a revision; the base versions are those at its merge-base with HEAD, and the head
// versions are the working tree. CI passes the pull request's base commit. A space re-drawn at
// the pin classifies every case of the base's space with the base's code, in a worktree of the
// merge-base, and with the head's, and compares them case by case; any new baseline (that, or a
// pin move) also checks every count the head commits against the head's code over its own space
// (go test ./cmd up to three times per engine, a few minutes each).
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
	ratchetcheck.HoldToBase = func(engine string, space map[string][]byte) (map[string]ratchetcheck.CaseClass, map[string]ratchetcheck.CaseClass, error) {
		return holdToBase(sha, engine, space)
	}
	ratchetcheck.HeadCounts = headCounts
	ratchetcheck.CaseClasses = func(engine string) (map[string]ratchetcheck.CaseClass, map[string]ratchetcheck.CaseClass, error) {
		return caseClasses(sha, engine, "causes moved over an unchanged space", nil)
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

// agreementTest is go test of one engine's agreement test in this tree, every case.
func agreementTest(engine string) *exec.Cmd {
	c := exec.Command("go", "test", "-count=1", "-timeout", "0", "-run", "^TestEngineAgreement$/^"+engine+"$", "./cmd")
	c.Env = append(os.Environ(), "BLIS_AGREEMENT_FULL=1")
	return c
}

// headCounts runs the head's agreement test over every case of the head's own space, which fails
// unless every count its known_causes.json commits is the code's.
func headCounts(engine string) error {
	fmt.Fprintf(os.Stderr, "ratchetcheck: %s: a new baseline: checking its counts against the head's code over every case\n", engine)
	if err := run(agreementTest(engine)); err != nil {
		return fmt.Errorf("go test ./cmd -run TestEngineAgreement/%s over every case: %w (its output is above)", engine, err)
	}
	return nil
}

// classesTestFile writes each agreement case's class (TestEngineAgreementClasses). It only reads
// what the agreement test computes, and holds none of its rules.
const classesTestFile = "cmd/agreement_classes_test.go"

// classesTest is go test of TestEngineAgreementClasses for one engine in dir ("" for this tree),
// every case, writing to out, with env added.
func classesTest(dir, engine, out string, env []string) *exec.Cmd {
	c := exec.Command("go", "test", "-count=1", "-timeout", "0", "-run", "^TestEngineAgreementClasses$/^"+engine+"$", "./cmd")
	c.Dir = dir
	c.Env = append(append(os.Environ(), "BLIS_AGREEMENT_FULL=1", "BLIS_AGREEMENT_CLASSES="+out), env...)
	return c
}

// caseClasses runs the base's code and the head's over every case of engine's space and returns
// each case's class on each side. Each side runs and classifies the cases with its own agreement
// test, so a change to how cases are run or classified shows as cases that move. The base runs in
// a worktree of the merge-base sha, over its own space; a base without classesTestFile gets the
// head's copy, which reads only what the base's own test computes, and a base that does not build
// with it gives no classes, so the move fails. The head runs with headEnv (BLIS_AGREEMENT_SPACE
// makes it read the base's space); why says why both sides run, for the log.
func caseClasses(sha, engine, why string, headEnv []string) (map[string]ratchetcheck.CaseClass, map[string]ratchetcheck.CaseClass, error) {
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
	inBase := filepath.Join(wt, filepath.FromSlash(classesTestFile))
	if _, err := os.Stat(inBase); os.IsNotExist(err) {
		test, err := os.ReadFile(filepath.FromSlash(classesTestFile))
		if err != nil {
			return nil, nil, err
		}
		if err := os.WriteFile(inBase, test, 0o644); err != nil {
			return nil, nil, err
		}
	}
	side := func(name, at string, env []string) (map[string]ratchetcheck.CaseClass, error) {
		out := filepath.Join(dir, name+".json")
		fmt.Fprintf(os.Stderr, "ratchetcheck: %s: %s: classifying every case with the %s's code\n", engine, why, name)
		_ = run(classesTest(at, engine, out, env))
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
	base, err := side("base", wt, nil)
	if err != nil {
		return nil, nil, err
	}
	head, err := side("head", "", headEnv)
	if err != nil {
		return nil, nil, err
	}
	return base, head, nil
}

// holdToBase classifies every case of the base's space for engine with the base's code and with
// the head's: it writes the space where the agreement test reads another one
// (BLIS_AGREEMENT_SPACE=<dir>/<engine>/...) for the head, while the base reads its own, which is
// the same space. Every case on each side: a move outside the PR subset would otherwise pass here
// and be counted into the head's new baseline, where no later run could see it.
func holdToBase(sha, engine string, space map[string][]byte) (map[string]ratchetcheck.CaseClass, map[string]ratchetcheck.CaseClass, error) {
	dir, err := os.MkdirTemp("", "ratchetcheck-space-")
	if err != nil {
		return nil, nil, err
	}
	defer func() { _ = os.RemoveAll(dir) }()
	if err := os.Mkdir(filepath.Join(dir, engine), 0o755); err != nil {
		return nil, nil, err
	}
	for name, b := range space {
		if err := os.WriteFile(filepath.Join(dir, engine, name), b, 0o644); err != nil {
			return nil, nil, err
		}
	}
	return caseClasses(sha, engine, "space re-drawn, over the base's cases", []string{"BLIS_AGREEMENT_SPACE=" + dir})
}
