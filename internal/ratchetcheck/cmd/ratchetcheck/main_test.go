package main

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// fake stands in for git and go test: a worktree add makes a worktree whose recount writes
// "recounted"; the hold's go test sees the space BLIS_AGREEMENT_SPACE names.
type fake struct {
	recountFails bool
	held         map[string]string // the space the hold's go test read, by file name
	full         bool              // the hold ran every case
	ran          []string
}

func (f *fake) run(c *exec.Cmd) error {
	line := strings.Join(c.Args, " ")
	f.ran = append(f.ran, line)
	switch {
	case strings.HasPrefix(line, "git worktree add"):
		return os.MkdirAll(filepath.Join(c.Args[4], "engines", "sglang", "oracle", "agreement"), 0o755)
	case strings.Contains(line, "-update-agreement-gaps"):
		if f.recountFails {
			return errors.New("exit status 1")
		}
		return os.WriteFile(filepath.Join(c.Dir, "engines", "sglang", "oracle", "agreement", "known_causes.json"), []byte("recounted"), 0o644)
	case strings.HasPrefix(line, "go test"):
		f.held = map[string]string{}
		for _, e := range c.Env {
			if d, ok := strings.CutPrefix(e, "BLIS_AGREEMENT_SPACE="); ok {
				for _, n := range []string{"cases.json.gz", "verdicts.json.gz", "known_causes.json"} {
					b, _ := os.ReadFile(filepath.Join(d, "sglang", n))
					f.held[n] = string(b)
				}
			}
			f.full = f.full || e == "BLIS_AGREEMENT_FULL=1"
		}
	}
	return nil
}

// The hold runs the head's test over every case of the base's space with the counts the base's
// code gives (never the base's committed ones), and fails when that recount fails.
func TestHoldToBaseHoldsTheHeadToTheBasesRecount(t *testing.T) {
	space := func() map[string][]byte {
		return map[string][]byte{"cases.json.gz": []byte("c"), "verdicts.json.gz": []byte("v"), "known_causes.json": []byte("committed")}
	}
	defer func(r func(*exec.Cmd) error) { run = r }(run)

	f := &fake{}
	run = f.run
	if err := holdToBase("abc", "sglang", space()); err != nil {
		t.Fatal(err)
	}
	if want := map[string]string{"cases.json.gz": "c", "verdicts.json.gz": "v", "known_causes.json": "recounted"}; len(f.held) != 3 || f.held["cases.json.gz"] != want["cases.json.gz"] || f.held["verdicts.json.gz"] != want["verdicts.json.gz"] || f.held["known_causes.json"] != want["known_causes.json"] {
		t.Errorf("the hold read %v, want %v", f.held, want)
	}
	if !f.full {
		t.Error("the hold ran without BLIS_AGREEMENT_FULL=1")
	}

	f = &fake{recountFails: true}
	run = f.run
	err := holdToBase("abc", "sglang", space())
	if err == nil || !strings.Contains(err.Error(), "recounting the base's code") {
		t.Errorf("a failed recount: %v, want an error", err)
	}
	if f.held != nil {
		t.Error("the hold ran after a failed recount")
	}
}
