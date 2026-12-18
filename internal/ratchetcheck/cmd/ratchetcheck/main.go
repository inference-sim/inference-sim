// Command ratchetcheck fails when a pull request loosens a ratchet (see package ratchetcheck).
//
//	go run ./internal/ratchetcheck/cmd/ratchetcheck -base org/main
//
// -base is a revision; the base versions are those at its merge-base with HEAD, and the head
// versions are the working tree. CI passes the pull request's base commit. A space re-drawn at
// the pin recounts the base's code over every case of the base's space, in a worktree of the
// merge-base, and holds the head's code to those counts (go test ./cmd twice per engine, a few
// minutes each).
package main

import (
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
	wt := filepath.Join(dir, "base")
	if out, err := exec.Command("git", "worktree", "add", "--detach", wt, sha).CombinedOutput(); err != nil {
		return fmt.Errorf("git worktree add %s: %v: %s", sha, err, out)
	}
	defer func() { _ = exec.Command("git", "worktree", "remove", "--force", wt).Run() }()
	fmt.Fprintf(os.Stderr, "ratchetcheck: %s space re-drawn: recounting the base's code over every case of the base's space\n", engine)
	recount := exec.Command("go", "test", "-count=1", "-timeout", "0", "-run", "^TestEngineAgreement$/^"+engine+"$", "./cmd", "-update-agreement-gaps")
	recount.Dir, recount.Stdout, recount.Stderr = wt, os.Stderr, os.Stderr
	if err := recount.Run(); err != nil {
		// The update writes the counts before it reports what else it found (an enrolment check
		// the base's own code fails, say); those counts are still the base's.
		fmt.Fprintf(os.Stderr, "ratchetcheck: the base's recount exited %v; its counts are the ones it wrote\n", err)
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
	cmd := exec.Command("go", "test", "-count=1", "-timeout", "0", "-run", "^TestEngineAgreement$/^"+engine+"$", "./cmd")
	// Every case: a rise outside the PR subset would otherwise pass here and be counted into the
	// head's new baseline, where no later run could see it.
	cmd.Env = append(os.Environ(), "BLIS_AGREEMENT_SPACE="+dir, "BLIS_AGREEMENT_FULL=1")
	cmd.Stdout, cmd.Stderr = os.Stderr, os.Stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("go test ./cmd -run TestEngineAgreement/%s over the base's space: %w (its output is above)", engine, err)
	}
	return nil
}
