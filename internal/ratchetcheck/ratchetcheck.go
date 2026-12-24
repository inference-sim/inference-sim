// Package ratchetcheck holds a pull request to the ratchets it claims. A ratchet is a committed
// file that records how many known gaps are open and may only fall: each engine's
// oracle/agreement/known_causes.json (open disagreement cases by class and cause, and the
// unenrolled models) and the two substrate lists nodes_without_a_launch.list and
// host_entries_scoped_to_a_model.list. The tests that read these files compare the code with the
// file, and a pull request can edit both, so only a comparison with the base branch can tell a
// ratchet that held from one that was loosened.
//
// Rules, against the version of each file at the merge-base:
//   - a known_causes.json count (cases or pr_cases) that rises fails;
//   - a (class, cause) key the base does not have fails, whatever its counts;
//   - a model newly listed as unenrolled fails;
//   - a list entry the base does not have fails (an entry is the text before " # ");
//   - anything that falls, or is removed, passes;
//   - a file the base does not have is new: it passes and becomes the baseline for later pull requests;
//   - a file the head no longer has passes (every gap in it closed);
//   - a known_causes.json whose classes count an accepts_refused case fails (BLIS starts what the
//     engine refuses), whatever the base holds;
//   - a pin move re-baselines a space (see Spaces): when the engine's verdicts were recorded at a
//     commit other than the base's, that commit is the pin the head's tree states, and the head's
//     classes count 0 accepts_refused cases, the head's counts are the new baseline and are not
//     compared with the base's, which counted another space; the check says so with both commits
//     and the cases by class;
//   - a re-drawn space (a catalog change re-draws it) re-baselines too: when the head's cases differ
//     from the base's, the head's verdicts were recorded at the pin over exactly those cases (their
//     cases_sha256), the head's classes count 0 accepts_refused cases, and over the base's own cases
//     (whose verdicts the unchanged pin keeps true) the base's and the head's code differ only in
//     cases that move between gaps, as over an unchanged space (HoldToBase classifies every case on
//     each side), the head's counts are the new baseline;
//     the check says so with both cases digests and the cases by class. Either new baseline also
//     needs every count the head commits (cases, pr_cases, classes, started) to be the head's code's
//     over its own space (HeadCounts). Any other re-record is held to the counts;
//   - over an unchanged space (the same cases, with verdicts recorded over them at the pin), a new
//     cause or a count that rises passes when the base's and the head's code, each run and
//     classified by its own agreement test over every case (CaseClasses), differ only in cases
//     that were a gap at the base and are a gap at the head: no case leaves agreement, starts what
//     the engine refuses, or changes whether it has a verdict; at least one case moved; the head's
//     classes sum to its committed counts; and those counts are its code's (HeadCounts). The check
//     says how many moved;
//   - a newly unenrolled model passes only when the base's catalog lacks it and unenrolled_causes
//     states why the engine gives it no verdict.
package ratchetcheck

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"regexp"
	"sort"
	"strings"
)

// Files are the ratchet files, relative to the repository root.
var (
	CauseFiles = []string{
		"engines/vllm/oracle/agreement/known_causes.json",
		"engines/sglang/oracle/agreement/known_causes.json",
	}
	ListFiles = []string{
		"substrate/kernel/testdata/nodes_without_a_launch.list",
		"substrate/kernel/testdata/host_entries_scoped_to_a_model.list",
		"cmd/testdata/layout-unnamed-refusals.list",
	}
)

// Space is what an engine's known_causes.json was counted on: the cases, the verdicts recorded
// over them (whose provenance names the engine commit and the cases' sha256), the file that states
// the pin (a Go file's Commit constant, or stack.json's entry for the engine), and the engine.
type Space struct{ Cases, Verdicts, Pin, Engine string }

// Spaces are the cause files a pin move or a re-drawn space may re-baseline, by path.
var Spaces = map[string]Space{
	"engines/vllm/oracle/agreement/known_causes.json": {
		Cases:    "engines/vllm/oracle/agreement/cases.json.gz",
		Verdicts: "engines/vllm/oracle/agreement/verdicts.json.gz",
		Pin:      "engines/vllm/internal/upstream/upstream.go",
		Engine:   "vllm",
	},
	"engines/sglang/oracle/agreement/known_causes.json": {
		Cases:    "engines/sglang/oracle/agreement/cases.json.gz",
		Verdicts: "engines/sglang/oracle/agreement/verdicts.json.gz",
		Pin:      "stack.json",
		Engine:   "sglang",
	},
}

// defectClass is the agreement test's class of a case the engine refuses and BLIS starts.
const defectClass = "accepts_refused"

// Reader returns a file's content and whether the tree has it.
type Reader func(path string) ([]byte, bool, error)

type causeFile struct {
	Causes []struct {
		Class   string `json:"class"`
		Cause   string `json:"cause"`
		Cases   int    `json:"cases"`
		PRCases int    `json:"pr_cases"`
	} `json:"causes"`
	Unenrolled       []string          `json:"unenrolled"`
	Classes          map[string]int    `json:"classes"`
	UnenrolledCauses map[string]string `json:"unenrolled_causes"`
}

type counts struct{ cases, pr int }

func parseCauses(b []byte) (map[[2]string]counts, map[string]bool, error) {
	f, err := parseCauseFile(b)
	if err != nil {
		return nil, nil, err
	}
	m := map[[2]string]counts{}
	for _, c := range f.Causes {
		k := [2]string{c.Class, c.Cause}
		v := m[k]
		v.cases += c.Cases
		v.pr += c.PRCases
		m[k] = v
	}
	u := map[string]bool{}
	for _, s := range f.Unenrolled {
		u[s] = true
	}
	return m, u, nil
}

func parseCauseFile(b []byte) (causeFile, error) {
	var f causeFile
	err := json.Unmarshal(b, &f)
	return f, err
}

// classesOfRows are a cause file's cases by class, summed over its rows (which leave out the
// classes the test never lists: agreement, no verdict, defects).
func classesOfRows(f causeFile) map[string]int {
	m := map[string]int{}
	for _, c := range f.Causes {
		m[c.Class] += c.Cases
	}
	return m
}

type provenance struct {
	Commit      string `json:"commit"`
	CasesSHA256 string `json:"cases_sha256"`
}

// gunzip is a gzipped file's content, or nil when the tree lacks it.
func gunzip(b []byte, ok bool) ([]byte, error) {
	if !ok {
		return nil, nil
	}
	zr, err := gzip.NewReader(bytes.NewReader(b))
	if err != nil {
		return nil, err
	}
	return io.ReadAll(zr)
}

// spaceOf is the provenance of a gzipped verdicts file (the engine commit it was recorded at and
// the sha256 of the cases it was recorded over), or zero when the tree lacks it.
func spaceOf(b []byte, ok bool) (provenance, error) {
	raw, err := gunzip(b, ok)
	if err != nil || raw == nil {
		return provenance{}, err
	}
	var v struct {
		Provenance provenance `json:"provenance"`
	}
	if err := json.Unmarshal(raw, &v); err != nil {
		return provenance{}, err
	}
	return v.Provenance, nil
}

// casesDigest is the sha256 of a gzipped cases file's content, or "" when the tree lacks it.
func casesDigest(b []byte, ok bool) (string, error) {
	raw, err := gunzip(b, ok)
	if err != nil || raw == nil {
		return "", err
	}
	return fmt.Sprintf("%x", sha256.Sum256(raw)), nil
}

var pinLine = regexp.MustCompile(`(?m)^\s*Commit\s*=\s*"([0-9a-f]{40})"`)

// pinCommit is the commit a pin file states, or "": a Go file's Commit constant, or stack.json's
// commit for the engine.
func (sp Space) pinCommit(b []byte, ok bool) string {
	if !ok {
		return ""
	}
	if strings.HasSuffix(sp.Pin, ".go") {
		if m := pinLine.FindSubmatch(b); m != nil {
			return string(m[1])
		}
		return ""
	}
	var st struct {
		Engines []struct{ Kind, Commit string } `json:"engines"`
	}
	if json.Unmarshal(b, &st) != nil {
		return ""
	}
	for _, e := range st.Engines {
		if e.Kind == sp.Engine && len(e.Commit) == 40 {
			return e.Commit
		}
	}
	return ""
}

// HoldToBase runs the base's code and the head's code for an engine over every case of the base's
// space, its files by name (cases.json.gz, verdicts.json.gz, known_causes.json), and returns each
// case's class by name on each side, as CaseClasses does over an unchanged space. nil refuses every
// re-drawn space.
var HoldToBase func(engine string, space map[string][]byte) (base, head map[string]CaseClass, err error)

// HeadCounts runs the head's agreement test for an engine over every case of the head's own
// space, and fails unless every count the head's known_causes.json commits (cases, pr_cases,
// classes, started) is the one the head's code gives. A re-baseline takes those counts without
// comparing them with the base's, so it needs them to be the code's. nil refuses every re-baseline.
var HeadCounts func(engine string) error

// rebaseline is rebaselineOf, with the head's counts checked against the head's code (HeadCounts)
// whenever they become the new baseline.
func rebaseline(p string, base, head Reader, hf, bf causeFile) (bool, string, string, error) {
	fresh, note, problem, err := rebaselineOf(p, base, head, hf, bf)
	if err != nil || !fresh || problem != "" {
		return fresh, note, problem, err
	}
	if HeadCounts == nil {
		return true, "", fmt.Sprintf("%s: a new baseline, and nothing checks its counts against the head's code", p), nil
	}
	if err := HeadCounts(Spaces[p].Engine); err != nil {
		return true, "", fmt.Sprintf("%s: a new baseline, and its counts are not the ones the head's code gives over the head's space: %v", p, err), nil
	}
	return true, note, "", nil
}

// rebaselineOf reports whether the head's counts of cause file p are a new baseline (a pin move,
// or a space re-drawn at the pin, with no defect), and the note that says so; or why a re-drawn
// space is not one.
func rebaselineOf(p string, base, head Reader, hf, bf causeFile) (bool, string, string, error) {
	sp, ok := Spaces[p]
	if !ok || hf.Classes == nil || hf.Classes[defectClass] != 0 {
		return false, "", "", nil
	}
	read := func(r Reader, path string) ([]byte, bool, error) {
		if path == "" {
			return nil, false, nil
		}
		return r(path)
	}
	bv, bok, err := read(base, sp.Verdicts)
	if err != nil {
		return false, "", "", err
	}
	hv, hok, err := read(head, sp.Verdicts)
	if err != nil {
		return false, "", "", err
	}
	old, err := spaceOf(bv, bok)
	if err != nil {
		return false, "", "", fmt.Errorf("%s at the base: %w", sp.Verdicts, err)
	}
	now, err := spaceOf(hv, hok)
	if err != nil {
		return false, "", "", fmt.Errorf("%s: %w", sp.Verdicts, err)
	}
	pb, pok, err := read(head, sp.Pin)
	if err != nil {
		return false, "", "", err
	}
	pin := sp.pinCommit(pb, pok)
	if old.Commit == "" || now.Commit == "" || now.Commit != pin {
		return false, "", "", nil
	}
	counts := fmt.Sprintf("cases by class, base %s, head %s", classString(classesOfRows(bf)), classString(hf.Classes))
	if old.Commit != now.Commit {
		return true, fmt.Sprintf("%s: the space was re-recorded at the pin, %s -> %s, with 0 %s cases: its counts are the new baseline (%s)",
			p, old.Commit, now.Commit, defectClass, counts), "", nil
	}
	bc, bcok, err := read(base, sp.Cases)
	if err != nil {
		return false, "", "", err
	}
	hc, hcok, err := read(head, sp.Cases)
	if err != nil {
		return false, "", "", err
	}
	was, err := casesDigest(bc, bcok)
	if err != nil {
		return false, "", "", fmt.Errorf("%s at the base: %w", sp.Cases, err)
	}
	is, err := casesDigest(hc, hcok)
	if err != nil {
		return false, "", "", fmt.Errorf("%s: %w", sp.Cases, err)
	}
	if was == "" || is == "" || was == is || now.CasesSHA256 != is {
		return false, "", "", nil
	}
	bk, bkok, err := base(p)
	if err != nil || !bkok {
		return false, "", "", err
	}
	if HoldToBase == nil {
		return true, "", fmt.Sprintf("%s: the space was re-drawn at the pin, and nothing holds the head to the base's code over the base's cases", p), nil
	}
	bcl, hcl, err := HoldToBase(sp.Engine, map[string][]byte{"cases.json.gz": bc, "verdicts.json.gz": bv, "known_causes.json": bk})
	if err != nil {
		return true, "", fmt.Sprintf("%s: the space was re-drawn at the pin, and the base's and the head's code could not be compared over the base's cases: %v", p, err), nil
	}
	moved, problems := caseMoves(bcl, hcl)
	if len(problems) > 0 {
		return true, "", fmt.Sprintf("%s: the space was re-drawn at the pin, and over the base's cases the head's code moved cases not only between gaps: %s", p, listed(problems)), nil
	}
	return true, fmt.Sprintf("%s: the space was re-drawn and re-recorded at the pin %s, cases %s -> %s, with 0 %s cases: over the base's %d cases the head's code moved %d between gaps and no other, and its counts are the new baseline (%s)",
		p, pin, was, is, defectClass, len(bcl), moved, counts), "", nil
}

func classString(m map[string]int) string {
	var ks []string
	for k := range m {
		ks = append(ks, k)
	}
	sort.Strings(ks)
	var out []string
	for _, k := range ks {
		out = append(out, fmt.Sprintf("%s=%d", k, m[k]))
	}
	return strings.Join(out, " ")
}

// catalogEntry is the file whose presence says a catalog holds model m.
func catalogEntry(m string) string { return "substrate/catalog/models/" + m + "/model.yaml" }

// entries returns a list file's entries: each non-blank, non-comment line up to its " # " note.
func entries(b []byte) map[string]bool {
	m := map[string]bool{}
	for _, line := range strings.Split(string(b), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		if i := strings.Index(line, " #"); i >= 0 {
			line = strings.TrimSpace(line[:i])
		}
		m[line] = true
	}
	return m
}

// Check compares head with base and returns one message per loosened ratchet, sorted, and one
// note per re-baselined space. An error is a file that cannot be read or parsed.
func Check(base, head Reader) (bad, notes []string, err error) {
	for _, p := range append(append([]string{}, CauseFiles...), ListFiles...) {
		hb, hok, err := head(p)
		if err != nil {
			return nil, nil, err
		}
		bb, bok, err := base(p)
		if err != nil {
			return nil, nil, err
		}
		if !hok || !bok {
			continue // removed, or new: the baseline
		}
		if strings.HasSuffix(p, ".json") {
			bf, err := parseCauseFile(bb)
			if err != nil {
				return nil, nil, fmt.Errorf("%s at the base: %w", p, err)
			}
			hf, err := parseCauseFile(hb)
			if err != nil {
				return nil, nil, fmt.Errorf("%s: %w", p, err)
			}
			bm, bu, _ := parseCauses(bb)
			hm, hu, _ := parseCauses(hb)
			if n := hf.Classes[defectClass]; n > 0 {
				bad = append(bad, fmt.Sprintf("%s: %d %s cases (BLIS starts what the engine refuses): a ratchet admits no defect", p, n, defectClass))
			}
			fresh, note, problem, err := rebaseline(p, base, head, hf, bf)
			if err != nil {
				return nil, nil, err
			}
			if problem != "" {
				bad = append(bad, problem)
			}
			if note != "" {
				notes = append(notes, note)
			}
			if fresh {
				hm = nil // counted on another space: nothing to compare
			}
			var loose []string
			for k, h := range hm {
				b, known := bm[k]
				if !known {
					loose = append(loose, fmt.Sprintf("%s: new cause [%s] %q (%d cases): a ratchet admits no new gap", p, k[0], k[1], h.cases))
					continue
				}
				if h.cases > b.cases {
					loose = append(loose, fmt.Sprintf("%s: [%s] %q cases rose %d -> %d", p, k[0], k[1], b.cases, h.cases))
				}
				if h.pr > b.pr {
					loose = append(loose, fmt.Sprintf("%s: [%s] %q pr_cases rose %d -> %d", p, k[0], k[1], b.pr, h.pr))
				}
			}
			// Over an unchanged space, counts rise only because cases moved between causes; they
			// pass when every case that moved was a gap already (moves).
			if same, err := sameSpace(p, base, head); err != nil {
				return nil, nil, err
			} else if len(loose) > 0 && same && hf.Classes[defectClass] == 0 {
				note, problem, err := moves(p, hf)
				if err != nil {
					return nil, nil, err
				}
				if problem == "" {
					notes = append(notes, note)
					loose = nil
				} else {
					loose = append(loose, problem)
				}
			}
			bad = append(bad, loose...)
			for s := range hu {
				if bu[s] {
					continue
				}
				_, inBase, err := base(catalogEntry(s))
				if err != nil {
					return nil, nil, err
				}
				switch {
				case inBase:
					bad = append(bad, fmt.Sprintf("%s: %q newly unenrolled, and the base's catalog holds it", p, s))
				case strings.TrimSpace(hf.UnenrolledCauses[s]) == "":
					bad = append(bad, fmt.Sprintf("%s: %q newly unenrolled, and unenrolled_causes does not state why", p, s))
				default:
					notes = append(notes, fmt.Sprintf("%s: %q is new to the catalog and unenrolled: %s", p, s, hf.UnenrolledCauses[s]))
				}
			}
			continue
		}
		be := entries(bb)
		for e := range entries(hb) {
			if !be[e] {
				bad = append(bad, fmt.Sprintf("%s: new entry %q: the list may only shrink", p, e))
			}
		}
	}
	sort.Strings(bad)
	sort.Strings(notes)
	return bad, notes, nil
}
