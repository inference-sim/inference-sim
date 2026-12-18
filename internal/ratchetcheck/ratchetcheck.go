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
//     and the cases by class. Any other re-record is held to the counts;
//   - a newly unenrolled model passes only when the base's catalog lacks it and unenrolled_causes
//     states why the engine gives it no verdict.
package ratchetcheck

import (
	"bytes"
	"compress/gzip"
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
		"cmd/testdata/estimate-out-of-bounds.list",
	}
)

// Space is what an engine's known_causes.json was counted on: the recorded verdicts (whose
// provenance names the engine commit they were recorded at) and the file that states the pin.
type Space struct{ Verdicts, Pin string }

// Spaces are the cause files a pin move may re-baseline, by path.
var Spaces = map[string]Space{
	"engines/vllm/oracle/agreement/known_causes.json": {
		Verdicts: "engines/vllm/oracle/agreement/verdicts.json.gz",
		Pin:      "engines/vllm/internal/upstream/upstream.go",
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

// spaceCommit is the engine commit a gzipped verdicts file was recorded at, or "".
func spaceCommit(b []byte, ok bool) (string, error) {
	if !ok {
		return "", nil
	}
	zr, err := gzip.NewReader(bytes.NewReader(b))
	if err != nil {
		return "", err
	}
	raw, err := io.ReadAll(zr)
	if err != nil {
		return "", err
	}
	var v struct {
		Provenance struct {
			Commit string `json:"commit"`
		} `json:"provenance"`
	}
	if err := json.Unmarshal(raw, &v); err != nil {
		return "", err
	}
	return v.Provenance.Commit, nil
}

var pinLine = regexp.MustCompile(`(?m)^\s*Commit\s*=\s*"([0-9a-f]{40})"`)

// pinCommit is the Commit constant a pin file states, or "".
func pinCommit(b []byte, ok bool) string {
	if m := pinLine.FindSubmatch(b); ok && m != nil {
		return string(m[1])
	}
	return ""
}

// rebaseline reports whether the head's counts of cause file p are a new baseline (a pin move,
// with no defect), and the note that says so.
func rebaseline(p string, base, head Reader, hf, bf causeFile) (bool, string, error) {
	sp, ok := Spaces[p]
	if !ok || hf.Classes == nil || hf.Classes[defectClass] != 0 {
		return false, "", nil
	}
	bv, bok, err := base(sp.Verdicts)
	if err != nil {
		return false, "", err
	}
	hv, hok, err := head(sp.Verdicts)
	if err != nil {
		return false, "", err
	}
	old, err := spaceCommit(bv, bok)
	if err != nil {
		return false, "", fmt.Errorf("%s at the base: %w", sp.Verdicts, err)
	}
	now, err := spaceCommit(hv, hok)
	if err != nil {
		return false, "", fmt.Errorf("%s: %w", sp.Verdicts, err)
	}
	pb, pok, err := head(sp.Pin)
	if err != nil {
		return false, "", err
	}
	pin := pinCommit(pb, pok)
	if old == "" || now == "" || old == now || now != pin {
		return false, "", nil
	}
	return true, fmt.Sprintf("%s: the space was re-recorded at the pin, %s -> %s, with 0 %s cases: its counts are the new baseline (cases by class, base %s, head %s)",
		p, old, now, defectClass, classString(classesOfRows(bf)), classString(hf.Classes)), nil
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
			fresh, note, err := rebaseline(p, base, head, hf, bf)
			if err != nil {
				return nil, nil, err
			}
			if fresh {
				notes = append(notes, note)
			}
			if fresh {
				hm = nil // counted on another space: nothing to compare
			}
			for k, h := range hm {
				b, known := bm[k]
				if !known {
					bad = append(bad, fmt.Sprintf("%s: new cause [%s] %q (%d cases): a ratchet admits no new gap", p, k[0], k[1], h.cases))
					continue
				}
				if h.cases > b.cases {
					bad = append(bad, fmt.Sprintf("%s: [%s] %q cases rose %d -> %d", p, k[0], k[1], b.cases, h.cases))
				}
				if h.pr > b.pr {
					bad = append(bad, fmt.Sprintf("%s: [%s] %q pr_cases rose %d -> %d", p, k[0], k[1], b.pr, h.pr))
				}
			}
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
