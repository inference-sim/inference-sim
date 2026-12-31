package ratchetcheck

import (
	"fmt"
	"strings"
	"testing"
)

func TestCaseMovesAdmitsOnlyMovesBetweenGaps(t *testing.T) {
	gap := func(class, cause string) CaseClass { return CaseClass{Class: class, Cause: cause} }
	agrees, none := CaseClass{Class: agreeClass}, CaseClass{Class: noVerdictClass}
	base := map[string]CaseClass{"a": agrees, "g": gap("coverage_gap", "x"), "n": none}
	for _, c := range []struct {
		name  string
		head  map[string]CaseClass
		moved int
		want  string // substring of a problem; "" admits
	}{
		{"unchanged", map[string]CaseClass{"a": agrees, "g": gap("coverage_gap", "x"), "n": none}, 0, ""},
		{"a gap names a new cause", map[string]CaseClass{"a": agrees, "g": gap("coverage_gap", "y"), "n": none}, 1, ""},
		{"a gap moves class", map[string]CaseClass{"a": agrees, "g": gap("beyond_oracle_depth", "z"), "n": none}, 1, ""},
		{"a gap closes", map[string]CaseClass{"a": agrees, "g": agrees, "n": none}, 1, ""},
		{"agreement is lost", map[string]CaseClass{"a": gap("coverage_gap", "x"), "g": gap("coverage_gap", "x"), "n": none}, 0, "a: agreed at the base"},
		{"a gap starts what the engine refuses", map[string]CaseClass{"a": agrees, "g": gap(defectClass, "x"), "n": none}, 0, "g: BLIS starts what the engine refuses"},
		{"a verdict appears", map[string]CaseClass{"a": agrees, "g": gap("coverage_gap", "x"), "n": agrees}, 0, "n: no_recorded_verdict at the base"},
		{"a case is missing", map[string]CaseClass{"a": agrees, "g": gap("coverage_gap", "x")}, 0, "n: the base's code ran it"},
		{"a case is extra", map[string]CaseClass{"a": agrees, "g": gap("coverage_gap", "x"), "n": none, "e": agrees}, 0, "e: the head's code ran it"},
	} {
		t.Run(c.name, func(t *testing.T) {
			moved, problems := caseMoves(base, c.head)
			got := strings.Join(problems, "\n")
			if c.want == "" && got != "" || c.want != "" && !strings.Contains(got, c.want) {
				t.Errorf("problems %q, want %q", got, c.want)
			}
			if c.want == "" && moved != c.moved {
				t.Errorf("moved %d, want %d", moved, c.moved)
			}
		})
	}
}

// Over an unchanged space, a new cause passes only when every case that moved was a gap at the
// base, the head's counts are its code's, and something compares the two sides case by case.
func TestCausesMayMoveBetweenGapsOverAnUnchangedSpace(t *testing.T) {
	const cases = "engines/vllm/oracle/agreement/cases.json.gz"
	space := gz(t, `{"cases":[]}`)
	sha := digest(`{"cases":[]}`)
	at := func(rows string, v string) tree {
		return tree{vllm: withClasses(rows, `"accepts_refused":0`), cases: space, verdicts: v, pin: pinFile(oldPin)}
	}
	base := at(row("coverage_gap", "generic", 3, 1), recorded(t, oldPin, sha))
	moved := row("coverage_gap", "specific", 2, 1) + "," + row("beyond_oracle_depth", "does not fit", 1, 0)
	gapMoves := func(string) (map[string]CaseClass, map[string]CaseClass, error) {
		return map[string]CaseClass{"c1": {"coverage_gap", "generic"}, "c2": {"agrees", ""}, "c3": {"coverage_gap", "generic"}, "c4": {"coverage_gap", "generic"}},
			map[string]CaseClass{"c1": {"beyond_oracle_depth", "does not fit"}, "c2": {"agrees", ""}, "c3": {"coverage_gap", "specific"}, "c4": {"coverage_gap", "specific"}}, nil
	}
	// The head's classes are the base's: only a change to how cases are classified (applied to both
	// sides) could have raised the counts, which a review of #3196 probed.
	noneMoved := func(string) (map[string]CaseClass, map[string]CaseClass, error) {
		same := map[string]CaseClass{"c1": {"coverage_gap", "specific"}, "c2": {"agrees", ""}, "c3": {"coverage_gap", "specific"}, "c4": {"beyond_oracle_depth", "does not fit"}}
		return same, same, nil
	}
	// The head's classes are not the ones its committed counts were taken from.
	offCounts := func(string) (map[string]CaseClass, map[string]CaseClass, error) {
		b, _, _ := gapMoves("")
		return b, map[string]CaseClass{"c1": {"beyond_oracle_depth", "does not fit"}, "c2": {"agrees", ""}, "c3": {"coverage_gap", "specific"}, "c4": {"coverage_gap", "other"}}, nil
	}
	lostAgreement := func(string) (map[string]CaseClass, map[string]CaseClass, error) {
		return map[string]CaseClass{"c2": {"agrees", ""}}, map[string]CaseClass{"c2": {"coverage_gap", "specific"}}, nil
	}
	defer func(c func(string) (map[string]CaseClass, map[string]CaseClass, error), h func(string) error) {
		CaseClasses, HeadCounts = c, h
	}(CaseClasses, HeadCounts)
	for _, c := range []struct {
		name    string
		head    tree
		classes func(string) (map[string]CaseClass, map[string]CaseClass, error)
		counts  func(string) error
		want    string // substring of the failure; "" passes
	}{
		{"cases moved between gaps", at(moved, recorded(t, oldPin, sha)), gapMoves, nil, ""},
		{"a case left agreement", at(moved, recorded(t, oldPin, sha)), lostAgreement, nil, "c2: agreed at the base"},
		{"counts rose and no case moved", at(moved, recorded(t, oldPin, sha)), noneMoved, nil, "no case moved"},
		{"the head's classes are not its committed counts", at(moved, recorded(t, oldPin, sha)), offCounts, nil, "puts 1 cases under [coverage_gap] \"specific\", and known_causes.json commits 2"},
		{"the head's counts are not its code's", at(moved, recorded(t, oldPin, sha)), gapMoves, func(string) error { return fmt.Errorf("off") }, "not its code's: off"},
		{"nothing compares the sides", at(moved, recorded(t, oldPin, sha)), nil, nil, "nothing compares"},
		{"the sides could not be classified", at(moved, recorded(t, oldPin, sha)), func(string) (map[string]CaseClass, map[string]CaseClass, error) {
			return nil, nil, fmt.Errorf("no build")
		}, nil, "could not be compared case by case: no build"},
		{"the verdicts were re-recorded", at(moved, recorded(t, newPin, sha)), gapMoves, nil, "new cause"},
	} {
		t.Run(c.name, func(t *testing.T) {
			CaseClasses, HeadCounts = c.classes, func(string) error { return nil }
			if c.counts != nil {
				HeadCounts = c.counts
			}
			bad, notes, err := Check(base.read, c.head.read)
			if err != nil {
				t.Fatal(err)
			}
			got := strings.Join(bad, "\n")
			if c.want == "" && (got != "" || len(notes) != 1 || !strings.Contains(notes[0], "3 of 4 cases moved between gaps")) {
				t.Errorf("want pass with a note, got %q, notes %v", got, notes)
			}
			if c.want != "" && !strings.Contains(got, c.want) {
				t.Errorf("want failure containing %q, got %q", c.want, got)
			}
		})
	}
}
