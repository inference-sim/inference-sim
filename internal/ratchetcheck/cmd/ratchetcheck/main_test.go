package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/internal/ratchetcheck"
)

// fake stands in for git and go test: a worktree add makes a worktree, and each classes run writes
// the class its side gives c1, recording the space the head's run read (BLIS_AGREEMENT_SPACE).
type fake struct {
	headFails bool              // the head's classes run writes nothing
	held      map[string]string // the space the head's run read, by file name
	baseSpace bool              // the base's run was given another space
	partial   bool              // a classes run ran without every case
}

func (f *fake) run(c *exec.Cmd) error {
	line := strings.Join(c.Args, " ")
	switch {
	case strings.HasPrefix(line, "git worktree add"):
		// A base that holds the classes test already, so the head's copy is not needed.
		if err := os.MkdirAll(filepath.Join(c.Args[4], "cmd"), 0o755); err != nil {
			return err
		}
		return os.WriteFile(filepath.Join(c.Args[4], filepath.FromSlash(classesTestFile)), nil, 0o644)
	case strings.HasPrefix(line, "go test"):
		out, space, full := "", "", false
		for _, e := range c.Env {
			if v, ok := strings.CutPrefix(e, "BLIS_AGREEMENT_CLASSES="); ok {
				out = v
			}
			if v, ok := strings.CutPrefix(e, "BLIS_AGREEMENT_SPACE="); ok {
				space = v
			}
			full = full || e == "BLIS_AGREEMENT_FULL=1"
		}
		f.partial = f.partial || !full
		class := `{"c1":{"class":"coverage_gap","cause":"head"}}`
		if c.Dir != "" {
			f.baseSpace = f.baseSpace || space != ""
			class = `{"c1":{"class":"coverage_gap","cause":"base"}}`
		} else {
			f.held = map[string]string{}
			for _, n := range []string{"cases.json.gz", "verdicts.json.gz", "known_causes.json"} {
				b, _ := os.ReadFile(filepath.Join(space, "sglang", n))
				f.held[n] = string(b)
			}
			if f.headFails {
				return nil
			}
		}
		return os.WriteFile(out, []byte(class), 0o644)
	}
	return nil
}

// The hold classifies every case of the base's space on each side: the base's code over its own
// space, in its worktree, and the head's code over the base's files; a side that writes no classes
// gives no comparison.
func TestHoldToBaseClassifiesTheBasesCasesOnEachSide(t *testing.T) {
	space := func() map[string][]byte {
		return map[string][]byte{"cases.json.gz": []byte("c"), "verdicts.json.gz": []byte("v"), "known_causes.json": []byte("k")}
	}
	defer func(r func(*exec.Cmd) error) { run = r }(run)

	f := &fake{}
	run = f.run
	base, head, err := holdToBase("abc", "sglang", space())
	if err != nil {
		t.Fatal(err)
	}
	if want := (ratchetcheck.CaseClass{Class: "coverage_gap", Cause: "base"}); base["c1"] != want {
		t.Errorf("base classes %v, want c1 %v", base, want)
	}
	if want := (ratchetcheck.CaseClass{Class: "coverage_gap", Cause: "head"}); head["c1"] != want {
		t.Errorf("head classes %v, want c1 %v", head, want)
	}
	if f.held["cases.json.gz"] != "c" || f.held["verdicts.json.gz"] != "v" || f.held["known_causes.json"] != "k" {
		t.Errorf("the head's run read %v, want the base's space", f.held)
	}
	if f.baseSpace {
		t.Error("the base's run was given another space than its own")
	}
	if f.partial {
		t.Error("a classes run ran without BLIS_AGREEMENT_FULL=1")
	}

	f = &fake{headFails: true}
	run = f.run
	if _, _, err := holdToBase("abc", "sglang", space()); err == nil || !strings.Contains(err.Error(), "the head's agreement test wrote no classes") {
		t.Errorf("a head that writes no classes: %v, want an error", err)
	}
}
