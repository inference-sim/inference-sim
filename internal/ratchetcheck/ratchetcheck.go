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
//   - a file the head no longer has passes (every gap in it closed).
package ratchetcheck

import (
	"encoding/json"
	"fmt"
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

// Reader returns a file's content and whether the tree has it.
type Reader func(path string) ([]byte, bool, error)

type causeFile struct {
	Causes []struct {
		Class   string `json:"class"`
		Cause   string `json:"cause"`
		Cases   int    `json:"cases"`
		PRCases int    `json:"pr_cases"`
	} `json:"causes"`
	Unenrolled []string `json:"unenrolled"`
}

type counts struct{ cases, pr int }

func parseCauses(b []byte) (map[[2]string]counts, map[string]bool, error) {
	var f causeFile
	if err := json.Unmarshal(b, &f); err != nil {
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

// Check compares head with base and returns one message per loosened ratchet, sorted. An error is
// a file that cannot be read or parsed.
func Check(base, head Reader) ([]string, error) {
	var out []string
	for _, p := range append(append([]string{}, CauseFiles...), ListFiles...) {
		hb, hok, err := head(p)
		if err != nil {
			return nil, err
		}
		bb, bok, err := base(p)
		if err != nil {
			return nil, err
		}
		if !hok || !bok {
			continue // removed, or new: the baseline
		}
		if strings.HasSuffix(p, ".json") {
			bm, bu, err := parseCauses(bb)
			if err != nil {
				return nil, fmt.Errorf("%s at the base: %w", p, err)
			}
			hm, hu, err := parseCauses(hb)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", p, err)
			}
			for k, h := range hm {
				b, known := bm[k]
				if !known {
					out = append(out, fmt.Sprintf("%s: new cause [%s] %q (%d cases): a ratchet admits no new gap", p, k[0], k[1], h.cases))
					continue
				}
				if h.cases > b.cases {
					out = append(out, fmt.Sprintf("%s: [%s] %q cases rose %d -> %d", p, k[0], k[1], b.cases, h.cases))
				}
				if h.pr > b.pr {
					out = append(out, fmt.Sprintf("%s: [%s] %q pr_cases rose %d -> %d", p, k[0], k[1], b.pr, h.pr))
				}
			}
			for s := range hu {
				if !bu[s] {
					out = append(out, fmt.Sprintf("%s: %q newly unenrolled", p, s))
				}
			}
			continue
		}
		be := entries(bb)
		for e := range entries(hb) {
			if !be[e] {
				out = append(out, fmt.Sprintf("%s: new entry %q: the list may only shrink", p, e))
			}
		}
	}
	sort.Strings(out)
	return out, nil
}
