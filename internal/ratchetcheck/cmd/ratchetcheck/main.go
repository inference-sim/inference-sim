// Command ratchetcheck fails when a pull request loosens a ratchet (see package ratchetcheck).
//
//	go run ./internal/ratchetcheck/cmd/ratchetcheck -base org/main
//
// -base is a revision; the base versions are those at its merge-base with HEAD, and the head
// versions are the working tree. CI passes the pull request's base commit. A space re-drawn at
// the pin runs the head's agreement test over the base's space (go test ./cmd, a few minutes).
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
	ratchetcheck.HoldToBase = holdToBase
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

// holdToBase writes the base's space for engine where the agreement test reads another space
// (BLIS_AGREEMENT_SPACE=<dir>/<engine>/...) and runs the head's test over it.
func holdToBase(engine string, space map[string][]byte) error {
	dir, err := os.MkdirTemp("", "ratchetcheck-")
	if err != nil {
		return err
	}
	defer func() { _ = os.RemoveAll(dir) }()
	if err := os.Mkdir(filepath.Join(dir, engine), 0o755); err != nil {
		return err
	}
	for name, b := range space {
		if err := os.WriteFile(filepath.Join(dir, engine, name), b, 0o644); err != nil {
			return err
		}
	}
	fmt.Fprintf(os.Stderr, "ratchetcheck: %s space re-drawn: running the head's agreement test over the base's space\n", engine)
	cmd := exec.Command("go", "test", "-count=1", "-timeout", "0", "-run", "^TestEngineAgreement$/^"+engine+"$", "./cmd")
	cmd.Env = append(os.Environ(), "BLIS_AGREEMENT_SPACE="+dir)
	cmd.Stdout, cmd.Stderr = os.Stderr, os.Stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("go test ./cmd -run TestEngineAgreement/%s over the base's space: %w (its output is above)", engine, err)
	}
	return nil
}
