package ratchetcheck

import (
	"fmt"
	"sort"
)

// CaseClass is one agreement case's class and, for a disagreement, its cause key, as the agreement
// test writes them under BLIS_AGREEMENT_CLASSES.
type CaseClass struct {
	Class string `json:"class"`
	Cause string `json:"cause,omitempty"`
}

// The agreement test's classes that are not a gap a case may move between.
const (
	agreeClass     = "agrees"
	noVerdictClass = "no_recorded_verdict"
)

// CaseClasses runs the base's code (in a worktree of the merge-base) and the head's code over every
// case of the engine's space, which neither side changed, and returns each case's class by name on
// each side. nil refuses every move between causes.
var CaseClasses func(engine string) (base, head map[string]CaseClass, err error)

// caseMoves compares the base's code and the head's code case by case over one space. A case may
// move from one gap to another (a new cause, or a count that rises), since it was a gap in the base
// already; it may not leave agreement, start what the engine refuses, or change whether a verdict
// is recorded. It returns how many cases moved and one problem per case that may not.
func caseMoves(base, head map[string]CaseClass) (int, []string) {
	var problems []string
	moved := 0
	for name, b := range base {
		h, ok := head[name]
		if !ok {
			problems = append(problems, fmt.Sprintf("%s: the base's code ran it and the head's did not", name))
			continue
		}
		if h == b {
			continue
		}
		switch {
		case b.Class == agreeClass:
			problems = append(problems, fmt.Sprintf("%s: agreed at the base, and is %s %q at the head", name, h.Class, h.Cause))
		case h.Class == defectClass:
			problems = append(problems, fmt.Sprintf("%s: BLIS starts what the engine refuses at the head (%s at the base)", name, b.Class))
		case b.Class == noVerdictClass || h.Class == noVerdictClass:
			problems = append(problems, fmt.Sprintf("%s: %s at the base and %s at the head, over the same verdicts", name, b.Class, h.Class))
		default:
			moved++
		}
	}
	for name := range head {
		if _, ok := base[name]; !ok {
			problems = append(problems, fmt.Sprintf("%s: the head's code ran it and the base's did not", name))
		}
	}
	sort.Strings(problems)
	return moved, problems
}

// sameSpace reports whether cause file p's space is the same at the base and the head: the same
// cases, with verdicts recorded over them at the same commit, which is the pin the head states.
func sameSpace(p string, base, head Reader) (bool, error) {
	sp, ok := Spaces[p]
	if !ok {
		return false, nil
	}
	var got [2][2]string
	for i, r := range []Reader{base, head} {
		v, vok, err := r(sp.Verdicts)
		if err != nil {
			return false, err
		}
		pv, err := spaceOf(v, vok)
		if err != nil {
			return false, fmt.Errorf("%s: %w", sp.Verdicts, err)
		}
		c, cok, err := r(sp.Cases)
		if err != nil {
			return false, err
		}
		d, err := casesDigest(c, cok)
		if err != nil {
			return false, fmt.Errorf("%s: %w", sp.Cases, err)
		}
		if pv.Commit == "" || d == "" || pv.CasesSHA256 != d {
			return false, nil
		}
		got[i] = [2]string{pv.Commit, d}
	}
	pb, pok, err := head(sp.Pin)
	if err != nil {
		return false, err
	}
	return got[0] == got[1] && sp.pinCommit(pb, pok) == got[1][0], nil
}

// moves decides the loosened counts of cause file p, whose space neither side changed: when every
// case that moved was a gap at the base already (caseMoves), and the head's counts are its code's
// (HeadCounts), the head's counts are the new baseline and the note says so; otherwise problem says
// why not.
func moves(p string) (note, problem string, err error) {
	engine := Spaces[p].Engine
	if CaseClasses == nil {
		return "", fmt.Sprintf("%s: causes moved over an unchanged space, and nothing compares the base's code with the head's case by case", p), nil
	}
	base, head, err := CaseClasses(engine)
	if err != nil {
		return "", fmt.Sprintf("%s: causes moved over an unchanged space, and the base's and the head's code could not be compared case by case: %v", p, err), nil
	}
	moved, problems := caseMoves(base, head)
	if len(problems) > 0 {
		const shown = 20
		more := ""
		if len(problems) > shown {
			more = fmt.Sprintf("; and %d more", len(problems)-shown)
			problems = problems[:shown]
		}
		return "", fmt.Sprintf("%s: causes moved over an unchanged space, and not only between gaps: %v%s", p, problems, more), nil
	}
	if HeadCounts == nil {
		return "", fmt.Sprintf("%s: causes moved over an unchanged space, and nothing checks the head's counts against its code", p), nil
	}
	if err := HeadCounts(engine); err != nil {
		return "", fmt.Sprintf("%s: causes moved over an unchanged space, and the head's counts are not its code's: %v", p, err), nil
	}
	return fmt.Sprintf("%s: %d of %d cases moved between gaps over an unchanged space, and none left agreement or started what the engine refuses: the head's counts are the new baseline", p, moved, len(base)), "", nil
}
