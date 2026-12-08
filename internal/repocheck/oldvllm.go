package repocheck

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

// The vLLM commits BLIS modelled before the pin, and the old releases' names in code. Every part of
// BLIS that models vLLM models the pin (internal/upstream Commit), so a line that names one of these
// is either stale or a comparison the allow-list states with its reason (#2808).
var (
	// OldVLLMCommits are the earlier pins' and oracle recordings' commits: v0.30.0 ced6857a, v0.31.0
	// db9527a4, v0.32.0 5df63a72, v0.33.0 4ba787ec, the previous pin 0fda86a3 and 0f6b2619. Each is
	// matched by its 7-character prefix, the shortest form git prints and a citation uses.
	OldVLLMCommits = regexp.MustCompile(`ced6857|db9527a|5df63a7|4ba787e|0fda86a|0f6b261`)
	// OldVLLMNames are an old release's number or package name in Go code, and the shared
	// behaviour-version constant that moved into the vLLM engine.
	OldVLLMNames = regexp.MustCompile(`(?i)v0_3[0-4]|0\.3[0-4]\.[0-9]|EngineBehaviourVersion`)
)

// OldVLLMDirs are the directories the scan reads, relative to the repository root.
var OldVLLMDirs = []string{"engines", "substrate", "sim", "cmd", "internal", "tools", ".github/agent-prompts"}

// oldVLLMGateFiles are the gate's own files, which name the old commits by design: the patterns,
// the allow-list and the scan's fixtures. The scan skips them.
var oldVLLMGateFiles = map[string]bool{
	"internal/repocheck/oldvllm.go":        true,
	"internal/repocheck/oldvllm_test.go":   true,
	"internal/repocheck/oldvllm_allow.tsv": true,
}

// OldVLLMAllow is one allow-list line: a line of path that contains Substring may name an old
// release, for Reason.
type OldVLLMAllow struct {
	Path, Substring, Reason string
}

// OldVLLMFinding is a line that names an old release and no allow-list entry covers.
type OldVLLMFinding struct {
	Path string
	Line int
	Text string
}

func (f OldVLLMFinding) String() string {
	return fmt.Sprintf("%s:%d: %s", f.Path, f.Line, strings.TrimSpace(f.Text))
}

// ParseOldVLLMAllow reads the allow-list: one entry a line, path, substring and reason separated by
// tabs; blank lines and lines starting with # are skipped. An entry with no reason is an error.
func ParseOldVLLMAllow(text string) ([]OldVLLMAllow, error) {
	var out []OldVLLMAllow
	for i, l := range strings.Split(text, "\n") {
		if strings.TrimSpace(l) == "" || strings.HasPrefix(l, "#") {
			continue
		}
		p := strings.Split(l, "\t")
		if len(p) != 3 || p[0] == "" || p[1] == "" || strings.TrimSpace(p[2]) == "" {
			return nil, fmt.Errorf("allow-list line %d: want path<TAB>substring<TAB>reason, got %q", i+1, l)
		}
		out = append(out, OldVLLMAllow{Path: p[0], Substring: p[1], Reason: p[2]})
	}
	return out, nil
}

// ScanOldVLLM reads every text file under root's OldVLLMDirs, testdata and JSON included (a .gz file
// is read decompressed), and returns the lines that match OldVLLMCommits (any file) or OldVLLMNames
// (Go files) and no allow-list entry covers, and the allow-list entries that cover no line (stale).
// A recording that names an old commit is a stale recording: oracle/list_recordings.py lists them.
// A .gz file that is not a gzip stream is an error, since its text cannot be read. A file with a
// NUL byte (after decompression) is binary, such as the embedded snapshot gob: it is generated, not
// written, so it is skipped unread.
func ScanOldVLLM(root string, allow []OldVLLMAllow) (findings []OldVLLMFinding, stale []OldVLLMAllow, err error) {
	used := make([]bool, len(allow))
	for _, top := range OldVLLMDirs {
		if _, serr := os.Stat(filepath.Join(root, top)); os.IsNotExist(serr) {
			continue
		}
		err = filepath.WalkDir(filepath.Join(root, top), func(path string, d fs.DirEntry, werr error) error {
			if werr != nil {
				return werr
			}
			if d.IsDir() {
				if strings.HasPrefix(d.Name(), ".") || d.Name() == "vllm-source" || d.Name() == "__pycache__" {
					return filepath.SkipDir
				}
				return nil
			}
			body, rerr := os.ReadFile(path)
			if rerr != nil {
				return rerr
			}
			if strings.HasSuffix(path, ".gz") {
				zr, zerr := gzip.NewReader(bytes.NewReader(body))
				if zerr != nil {
					return fmt.Errorf("%s: not a gzip stream: %w", path, zerr)
				}
				body, rerr = io.ReadAll(zr)
				if rerr != nil {
					return fmt.Errorf("%s: %w", path, rerr)
				}
			}
			if bytes.IndexByte(body, 0) >= 0 {
				return nil // a binary file (an embedded snapshot) is regenerated, not read
			}
			rel, _ := filepath.Rel(root, path)
			rel = filepath.ToSlash(rel)
			if oldVLLMGateFiles[rel] {
				return nil
			}
			isGo := strings.HasSuffix(rel, ".go")
			sc := bufio.NewScanner(bytes.NewReader(body))
			sc.Buffer(make([]byte, 1<<20), 1<<24)
			for n := 1; sc.Scan(); n++ {
				line := sc.Text()
				if !OldVLLMCommits.MatchString(line) && (!isGo || !OldVLLMNames.MatchString(line)) {
					continue
				}
				covered := false
				for i, a := range allow {
					if a.Path == rel && strings.Contains(line, a.Substring) {
						used[i], covered = true, true
					}
				}
				if !covered {
					findings = append(findings, OldVLLMFinding{Path: rel, Line: n, Text: line})
				}
			}
			return sc.Err()
		})
		if err != nil {
			return nil, nil, err
		}
	}
	for i, a := range allow {
		if !used[i] {
			stale = append(stale, a)
		}
	}
	sort.Slice(findings, func(i, j int) bool {
		if findings[i].Path != findings[j].Path {
			return findings[i].Path < findings[j].Path
		}
		return findings[i].Line < findings[j].Line
	})
	return findings, stale, nil
}
