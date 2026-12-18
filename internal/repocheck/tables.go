package repocheck

import (
	"bytes"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
)

// PlainTableLimit is the size at which a committed JSON or TSV file is stored gzip-compressed, as
// <name>.gz, so that onboarding stays clear of ModuleZipLimit (SUB-13, #3139). It is picked from
// the data (#3139): the bytegate goldens, which stay plain for review, reach 124 KB; no tracked
// JSON or TSV file lies between 140 KB and 196 KB, so the limit sits in that gap; and a JSON table
// of this size gzips to about a tenth.
const PlainTableLimit = 160_000

// PlainTablesFile is the allow-list of tables at or above PlainTableLimit that stay plain.
const PlainTablesFile = "internal/repocheck/plain_tables.tsv"

// PlainTable is one allow-list line: Path stays plain, for Reason.
type PlainTable struct{ Path, Reason string }

// TrackedFile is a file of the module and its size in bytes.
type TrackedFile struct {
	Path string
	Size int64
}

// ParsePlainTables reads the allow-list: one entry a line, path and reason separated by a tab;
// blank lines and lines starting with # are skipped. An entry with no reason is an error.
func ParsePlainTables(text string) ([]PlainTable, error) {
	var out []PlainTable
	for i, l := range strings.Split(text, "\n") {
		if strings.TrimSpace(l) == "" || strings.HasPrefix(l, "#") {
			continue
		}
		p := strings.Split(l, "\t")
		if len(p) != 2 || p[0] == "" || strings.TrimSpace(p[1]) == "" {
			return nil, fmt.Errorf("%s line %d: want path<TAB>reason, got %q", PlainTablesFile, i+1, l)
		}
		out = append(out, PlainTable{Path: p[0], Reason: p[1]})
	}
	return out, nil
}

// CheckPlainTables returns a finding for each .json or .tsv file of files at or above limit bytes
// that no allow-list entry names, and for each entry that names no such file (stale: the file is
// gone, gzipped or under the limit).
func CheckPlainTables(files []TrackedFile, allow []PlainTable, limit int64) []string {
	listed := map[string]bool{}
	for _, a := range allow {
		listed[a.Path] = true
	}
	var out []string
	large := map[string]bool{}
	for _, f := range files {
		if f.Size < limit || !strings.HasSuffix(f.Path, ".json") && !strings.HasSuffix(f.Path, ".tsv") {
			continue
		}
		large[f.Path] = true
		if !listed[f.Path] {
			out = append(out, fmt.Sprintf("%s is %d bytes, at or above %d: commit it gzipped as %s.gz and read it "+
				"through the .gz (engines/*/internal/testgz, oracle/goldengz.py), or list it in %s with the "+
				"reason it stays plain", f.Path, f.Size, limit, f.Path, PlainTablesFile))
		}
	}
	for _, a := range allow {
		if !large[a.Path] {
			out = append(out, fmt.Sprintf("%s lists %s, which is not a tracked .json or .tsv of %d bytes or more: remove the entry",
				PlainTablesFile, a.Path, limit))
		}
	}
	sort.Strings(out)
	return out
}

// TrackedFiles lists the files of the module at repo with their sizes. In a Git checkout these
// are the tracked files as the working tree holds them (as ModuleZipSize measures); an exported
// tree is walked whole.
func TrackedFiles(repo string) ([]TrackedFile, error) {
	var out []TrackedFile
	if _, err := os.Lstat(filepath.Join(repo, ".git")); os.IsNotExist(err) {
		err := filepath.WalkDir(repo, func(path string, d fs.DirEntry, err error) error {
			if err != nil || d.IsDir() {
				return err
			}
			info, err := d.Info()
			if err != nil {
				return err
			}
			rel, _ := filepath.Rel(repo, path)
			out = append(out, TrackedFile{filepath.ToSlash(rel), info.Size()})
			return nil
		})
		return out, err
	} else if err != nil {
		return nil, err
	}
	names, err := exec.Command("git", "-C", repo, "ls-files", "-z").Output()
	if err != nil {
		return nil, fmt.Errorf("git ls-files: %w", err)
	}
	for name := range bytes.SplitSeq(names, []byte{0}) {
		if len(name) == 0 {
			continue
		}
		info, err := os.Lstat(filepath.Join(repo, filepath.FromSlash(string(name))))
		if os.IsNotExist(err) {
			continue // deleted in the working tree
		} else if err != nil {
			return nil, err
		}
		out = append(out, TrackedFile{string(name), info.Size()})
	}
	return out, nil
}
