package ratchetcheck

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"fmt"
	"os"
	"strings"
	"testing"
)

const vllm = "engines/vllm/oracle/agreement/known_causes.json"
const list = "substrate/kernel/testdata/nodes_without_a_launch.list"

type tree map[string]string

func (t tree) read(p string) ([]byte, bool, error) {
	s, ok := t[p]
	return []byte(s), ok, nil
}

func causes(rows string, unenrolled string) string {
	return fmt.Sprintf(`{"causes":[%s],"unenrolled":[%s]}`, rows, unenrolled)
}

func row(class, cause string, cases, pr int) string {
	return fmt.Sprintf(`{"class":%q,"cause":%q,"cases":%d,"pr_cases":%d}`, class, cause, cases, pr)
}

func run(t *testing.T, base, head tree) []string {
	t.Helper()
	got, _, err := Check(base.read, head.read)
	if err != nil {
		t.Fatal(err)
	}
	return got
}

func TestRatchetsMayOnlyFall(t *testing.T) {
	baseJSON := causes(row("a", "x", 10, 2)+","+row("b", "y", 5, 0), `"m1"`)
	baseList := "# header\nm1 swa rope # why\nm2 swa rope # why\n"
	base := tree{vllm: baseJSON, list: baseList}
	for _, c := range []struct {
		name string
		head tree
		want string // substring of the failure; "" passes
	}{
		{"unchanged", base, ""},
		{"cases fall", tree{vllm: causes(row("a", "x", 9, 2)+","+row("b", "y", 5, 0), `"m1"`), list: baseList}, ""},
		{"cause removed", tree{vllm: causes(row("a", "x", 10, 2), `"m1"`), list: baseList}, ""},
		{"cases rise", tree{vllm: causes(row("a", "x", 60, 2)+","+row("b", "y", 5, 0), `"m1"`), list: baseList}, "cases rose 10 -> 60"},
		{"pr_cases rise", tree{vllm: causes(row("a", "x", 10, 52)+","+row("b", "y", 5, 0), `"m1"`), list: baseList}, "pr_cases rose 2 -> 52"},
		{"new cause in an old class", tree{vllm: causes(row("a", "x", 10, 2)+","+row("b", "y", 5, 0)+","+row("a", "z", 1, 0), `"m1"`), list: baseList}, "new cause"},
		{"new class", tree{vllm: causes(row("a", "x", 10, 2)+","+row("b", "y", 5, 0)+","+row("c", "x", 0, 0), `"m1"`), list: baseList}, "new cause"},
		{"unenrolled grows", tree{vllm: causes(row("a", "x", 10, 2)+","+row("b", "y", 5, 0), `"m1","m2"`), list: baseList}, "newly unenrolled"},
		{"unenrolled shrinks", tree{vllm: causes(row("a", "x", 10, 2)+","+row("b", "y", 5, 0), ``), list: baseList}, ""},
		{"list line added", tree{vllm: baseJSON, list: baseList + "m3 swa rope # why\n"}, "new entry"},
		{"list line removed", tree{vllm: baseJSON, list: "m1 swa rope # why\n"}, ""},
		{"list note reworded", tree{vllm: baseJSON, list: "m1 swa rope # other words\nm2 swa rope\n"}, ""},
		{"file removed", tree{list: baseList}, ""},
	} {
		t.Run(c.name, func(t *testing.T) {
			got := strings.Join(run(t, base, c.head), "\n")
			if c.want == "" && got != "" {
				t.Errorf("want pass, got %s", got)
			}
			if c.want != "" && !strings.Contains(got, c.want) {
				t.Errorf("want failure containing %q, got %q", c.want, got)
			}
		})
	}
}

// A file the base lacks is new in the change: it passes and is the baseline for the next one.
func TestNewFilePasses(t *testing.T) {
	head := tree{vllm: causes(row("a", "x", 99, 9), `"m1"`), list: "m1 a b\n"}
	if got := run(t, tree{}, head); len(got) != 0 {
		t.Errorf("new files must pass, got %v", got)
	}
}

// Duplicate keys in a file add up, so splitting a cause across two rows cannot hide a rise.
func TestDuplicateRowsAdd(t *testing.T) {
	base := tree{vllm: causes(row("a", "x", 10, 0), ``)}
	head := tree{vllm: causes(row("a", "x", 10, 0)+","+row("a", "x", 5, 0), ``)}
	if got := run(t, base, head); len(got) != 1 {
		t.Errorf("got %v", got)
	}
}

const (
	verdicts = "engines/vllm/oracle/agreement/verdicts.json.gz"
	pin      = "engines/vllm/internal/upstream/upstream.go"
	oldPin   = "0fda86a35419c9c70dbfada224c838c10fbb62ad"
	newPin   = "3b3ffc977c2acdaebfd3b02ac61ad88584266408"
)

// recorded is a verdicts file recorded at commit, gzipped as the oracle writes it; sha tells two
// recordings at one commit apart.
func recorded(t *testing.T, commit, sha string) string {
	t.Helper()
	var b bytes.Buffer
	zw := gzip.NewWriter(&b)
	if _, err := fmt.Fprintf(zw, `{"provenance":{"commit":%q,"cases_sha256":%q},"verdicts":{}}`, commit, sha); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return b.String()
}

func pinFile(commit string) string {
	return fmt.Sprintf("package upstream\n\nconst (\n\tCommit = %q\n)\n", commit)
}

func withClasses(rows string, classes string) string {
	return fmt.Sprintf(`{"causes":[%s],"unenrolled":[],"classes":{%s}}`, rows, classes)
}

// TestMain lets every re-baseline's counts be the head's code's unless a test says otherwise.
func TestMain(m *testing.M) {
	HeadCounts = func(string) error { return nil }
	os.Exit(m.Run())
}

// A new baseline (a pin move or a re-drawn space) takes the head's counts only when they are the
// ones the head's code gives over the head's space, and is refused when nothing checks that.
func TestANewBaselineNeedsTheHeadsCountsToBeItsCodes(t *testing.T) {
	base := tree{vllm: causes(row("cause_differs", "x", 10, 2), ``), verdicts: recorded(t, oldPin, "a"), pin: pinFile(oldPin)}
	moved := tree{vllm: withClasses(row("cause_differs", "x", 60, 2), `"agrees":90,"accepts_refused":0,"cause_differs":60`), verdicts: recorded(t, newPin, "b"), pin: pinFile(newPin)}
	defer func(h func(string) error) { HeadCounts = h }(HeadCounts)
	for _, c := range []struct {
		name  string
		check func(string) error
		want  string
	}{
		{"the counts are the code's", func(string) error { return nil }, ""},
		{"they are not", func(string) error { return fmt.Errorf("pr_cases off") }, "not the ones the head's code gives over the head's space: pr_cases off"},
		{"nothing checks them", nil, "nothing checks its counts"},
	} {
		t.Run(c.name, func(t *testing.T) {
			ran := ""
			HeadCounts = c.check
			if c.check != nil {
				HeadCounts = func(e string) error { ran = e; return c.check(e) }
			}
			bad, notes, err := Check(base.read, moved.read)
			if err != nil {
				t.Fatal(err)
			}
			got := strings.Join(bad, "\n")
			if c.want == "" && (got != "" || len(notes) == 0) || c.want != "" && (!strings.Contains(got, c.want) || len(notes) > 0) {
				t.Errorf("failures %q, notes %v, want %q", got, notes, c.want)
			}
			if c.check != nil && ran != "vllm" {
				t.Errorf("checked engine %q, want vllm", ran)
			}
		})
	}
}

// A pin move re-baselines the space only with no defect, at the pin the head states; any other
// re-record is held to the counts.
func TestAPinMoveRebaselinesTheSpaceOnlyWithNoDefect(t *testing.T) {
	base := tree{vllm: causes(row("cause_differs", "x", 10, 2), ``), verdicts: recorded(t, oldPin, "a"), pin: pinFile(oldPin)}
	risen := row("cause_differs", "x", 60, 2) + "," + row("coverage_gap", "new", 7, 1)
	for _, c := range []struct {
		name  string
		head  tree
		want  string // substring of the failure; "" passes
		noted bool
	}{
		{"pin moved, 0 defects", tree{vllm: withClasses(risen, `"agrees":90,"accepts_refused":0,"cause_differs":60,"coverage_gap":7`), verdicts: recorded(t, newPin, "b"), pin: pinFile(newPin)}, "", true},
		{"pin moved, 1 defect", tree{vllm: withClasses(risen, `"agrees":90,"accepts_refused":1,"cause_differs":60,"coverage_gap":7`), verdicts: recorded(t, newPin, "b"), pin: pinFile(newPin)}, "1 accepts_refused cases", false},
		{"pin moved, no classes stated", tree{vllm: causes(risen, ``), verdicts: recorded(t, newPin, "b"), pin: pinFile(newPin)}, "cases rose 10 -> 60", false},
		{"space re-recorded, pin unchanged", tree{vllm: withClasses(risen, `"accepts_refused":0`), verdicts: recorded(t, oldPin, "b"), pin: pinFile(oldPin)}, "cases rose 10 -> 60", false},
		{"space at a commit other than the pin", tree{vllm: withClasses(risen, `"accepts_refused":0`), verdicts: recorded(t, newPin, "b"), pin: pinFile("1111111111111111111111111111111111111111")}, "new cause", false},
		{"a defect fails without a re-record too", tree{vllm: withClasses(row("cause_differs", "x", 10, 2), `"accepts_refused":2`), verdicts: recorded(t, oldPin, "a"), pin: pinFile(oldPin)}, "2 accepts_refused cases", false},
	} {
		t.Run(c.name, func(t *testing.T) {
			bad, notes, err := Check(base.read, c.head.read)
			if err != nil {
				t.Fatal(err)
			}
			got := strings.Join(bad, "\n")
			if c.want == "" && got != "" {
				t.Errorf("want pass, got %s", got)
			}
			if c.want != "" && !strings.Contains(got, c.want) {
				t.Errorf("want failure containing %q, got %q", c.want, got)
			}
			if noted := len(notes) > 0; noted != c.noted {
				t.Errorf("re-baseline note %v, want %v: %v", noted, c.noted, notes)
			}
			if c.noted && !strings.Contains(notes[0], oldPin+" -> "+newPin) || c.noted && !strings.Contains(notes[0], "head accepts_refused=0 agrees=90") {
				t.Errorf("the note must name both commits and the cases by class: %s", notes[0])
			}
		})
	}
}

func gz(t *testing.T, s string) string {
	t.Helper()
	var b bytes.Buffer
	zw := gzip.NewWriter(&b)
	if _, err := zw.Write([]byte(s)); err != nil {
		t.Fatal(err)
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	return b.String()
}

func digest(s string) string { return fmt.Sprintf("%x", sha256.Sum256([]byte(s))) }

func stackFile(sglang string) string {
	return fmt.Sprintf(`{"engines":[{"kind":"vllm","commit":%q},{"kind":"sglang","commit":%q}]}`, oldPin, sglang)
}

// A space re-drawn at the pin re-baselines only with no defect, with verdicts recorded over exactly
// the head's cases; the same cases, or verdicts over other cases, are held to the counts. Both
// engines' spaces are covered: SGLang's pin is stated in stack.json.
func TestARedrawnSpaceRebaselinesOnlyOverItsOwnCases(t *testing.T) {
	const (
		sglang  = "engines/sglang/oracle/agreement/known_causes.json"
		sgCases = "engines/sglang/oracle/agreement/cases.json.gz"
		sgVerd  = "engines/sglang/oracle/agreement/verdicts.json.gz"
		vlCases = "engines/vllm/oracle/agreement/cases.json.gz"
		sgPin   = "c4af57ff93f301846fa1da4c31f8523c08c7510d"
	)
	was, is := `{"cases":[1,2]}`, `{"cases":[3,4,5]}`
	risen := row("cause_differs", "x", 60, 2) + "," + row("coverage_gap", "new", 7, 1)
	ok := withClasses(risen, `"agrees":90,"accepts_refused":0,"cause_differs":60,"coverage_gap":7`)
	base := tree{
		vllm: causes(row("cause_differs", "x", 10, 2), ``), verdicts: recorded(t, oldPin, digest(was)), pin: pinFile(oldPin), vlCases: gz(t, was),
		sglang: causes(row("cause_differs", "x", 10, 2), ``), sgVerd: recorded(t, sgPin, digest(was)), "stack.json": stackFile(sgPin), sgCases: gz(t, was),
	}
	head := func(f string, edit func(tree)) tree {
		h := tree{}
		for k, v := range base {
			h[k] = v
		}
		h[f] = ok
		edit(h)
		return h
	}
	// What the hold gives over the base's cases: c1 moves between gaps (its cause text, say), c2
	// leaves agreement, c3 starts what the engine refuses.
	gapMove := [2]map[string]CaseClass{
		{"c1": {"coverage_gap", "a"}, "c2": {"agrees", ""}},
		{"c1": {"coverage_gap", "b"}, "c2": {"agrees", ""}},
	}
	leaves := [2]map[string]CaseClass{{"c2": {"agrees", ""}}, {"c2": {"coverage_gap", "a"}}}
	defect := [2]map[string]CaseClass{{"c3": {"coverage_gap", "a"}}, {"c3": {"accepts_refused", ""}}}
	for _, c := range []struct {
		name    string
		head    tree
		want    string // substring of the failure; "" passes
		note    string // substring of the note; "" for none
		held    [2]map[string]CaseClass
		holdErr error
		none    bool // no hold runs
	}{
		{"vllm re-drawn at the pin", head(vllm, func(h tree) { h[vlCases] = gz(t, is); h[verdicts] = recorded(t, oldPin, digest(is)) }), "", digest(was) + " -> " + digest(is), gapMove, nil, false},
		{"sglang re-drawn at the pin", head(sglang, func(h tree) { h[sgCases] = gz(t, is); h[sgVerd] = recorded(t, sgPin, digest(is)) }), "", "moved 1 between gaps", gapMove, nil, false},
		{"re-drawn, a base case leaves agreement", head(vllm, func(h tree) { h[vlCases] = gz(t, is); h[verdicts] = recorded(t, oldPin, digest(is)) }), "c2: agreed at the base", "", leaves, nil, false},
		{"re-drawn, a base case starts what the engine refuses", head(vllm, func(h tree) { h[vlCases] = gz(t, is); h[verdicts] = recorded(t, oldPin, digest(is)) }), "c3: BLIS starts what the engine refuses", "", defect, nil, false},
		{"re-drawn, the sides could not be compared", head(vllm, func(h tree) { h[vlCases] = gz(t, is); h[verdicts] = recorded(t, oldPin, digest(is)) }), "could not be compared over the base's cases: no build", "", gapMove, fmt.Errorf("no build"), false},
		{"re-drawn, nothing holds the head", head(sglang, func(h tree) { h[sgCases] = gz(t, is); h[sgVerd] = recorded(t, sgPin, digest(is)) }), "nothing holds the head", "", gapMove, nil, true},
		{"re-drawn, 1 defect", head(vllm, func(h tree) {
			h[vllm] = withClasses(risen, `"accepts_refused":1`)
			h[vlCases] = gz(t, is)
			h[verdicts] = recorded(t, oldPin, digest(is))
		}), "1 accepts_refused cases", "", gapMove, nil, false},
		{"same cases re-recorded", head(vllm, func(h tree) { h[verdicts] = recorded(t, oldPin, digest(was)) }), "cases rose 10 -> 60", "", gapMove, nil, false},
		{"verdicts over other cases", head(vllm, func(h tree) { h[vlCases] = gz(t, is); h[verdicts] = recorded(t, oldPin, digest(was)) }), "cases rose 10 -> 60", "", gapMove, nil, false},
		{"re-drawn off the pin", head(sglang, func(h tree) {
			h[sgCases] = gz(t, is)
			h[sgVerd] = recorded(t, sgPin, digest(is))
			h["stack.json"] = stackFile(newPin)
		}), "cases rose 10 -> 60", "", gapMove, nil, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			ran := ""
			HoldToBase = func(engine string, space map[string][]byte) (map[string]CaseClass, map[string]CaseClass, error) {
				ran = engine
				for _, f := range []string{"cases.json.gz", "verdicts.json.gz", "known_causes.json"} {
					if want := base["engines/"+engine+"/oracle/agreement/"+f]; string(space[f]) != want {
						t.Errorf("the hold got %s %q, not the base's", f, space[f])
					}
				}
				return c.held[0], c.held[1], c.holdErr
			}
			if c.none {
				HoldToBase = nil
			}
			defer func() { HoldToBase = nil }()
			bad, notes, err := Check(base.read, c.head.read)
			if c.note != "" && ran == "" {
				t.Error("a re-drawn space re-baselined without holding the head to the base")
			}
			if err != nil {
				t.Fatal(err)
			}
			got := strings.Join(bad, "\n")
			if c.want == "" && got != "" {
				t.Errorf("want pass, got %s", got)
			}
			if c.want != "" && !strings.Contains(got, c.want) {
				t.Errorf("want failure containing %q, got %q", c.want, got)
			}
			note := strings.Join(notes, "\n")
			if c.note == "" && note != "" || c.note != "" && (!strings.Contains(note, c.note) || !strings.Contains(note, "head accepts_refused=0 agrees=90")) {
				t.Errorf("note %q, want one containing %q and the cases by class", note, c.note)
			}
		})
	}
}

// A newly unenrolled model passes only when it is new to the catalog and its cause is stated.
func TestANewlyUnenrolledModelNeedsAStatedCauseAndANewEntry(t *testing.T) {
	base := tree{vllm: causes(row("a", "x", 1, 0), ``)}
	stated := `{"causes":[` + row("a", "x", 1, 0) + `],"unenrolled":["m"],"unenrolled_causes":{"m":"the engine has no configuration for it (file.py:1)"}}`
	for _, c := range []struct {
		name string
		base tree
		head tree
		want string
	}{
		{"new model, cause stated", base, tree{vllm: stated}, ""},
		{"new model, no cause", base, tree{vllm: causes(row("a", "x", 1, 0), `"m"`)}, "does not state why"},
		{"model in the base catalog", tree{vllm: base[vllm], "substrate/catalog/models/m/model.yaml": "name: m\n"}, tree{vllm: stated}, "the base's catalog holds it"},
	} {
		t.Run(c.name, func(t *testing.T) {
			got := strings.Join(run(t, c.base, c.head), "\n")
			if c.want == "" && got != "" {
				t.Errorf("want pass, got %s", got)
			}
			if c.want != "" && !strings.Contains(got, c.want) {
				t.Errorf("want failure containing %q, got %q", c.want, got)
			}
		})
	}
}
