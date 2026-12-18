package repocheck

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// SUB-13, #3139: every tracked JSON or TSV file of PlainTableLimit bytes or more is committed
// gzipped, or plain_tables.tsv lists it with the reason it stays plain.
func TestLargeTablesAreGzipped(t *testing.T) {
	root := repoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, PlainTablesFile))
	if err != nil {
		t.Fatal(err)
	}
	allow, err := ParsePlainTables(string(raw))
	if err != nil {
		t.Fatal(err)
	}
	files, err := TrackedFiles(root)
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range CheckPlainTables(files, allow, PlainTableLimit) {
		t.Error(f)
	}
}

// The rule bites: a large table nobody lists is a finding, a listed or gzipped or small one is
// not, other extensions are outside it, and an entry that covers no large table is stale.
func TestCheckPlainTables(t *testing.T) {
	files := []TrackedFile{
		{"a/big.json", 200}, {"a/big.tsv", 100}, {"a/listed.json", 300},
		{"a/big.json.gz", 900}, {"a/small.json", 99}, {"a/big.yaml", 900},
	}
	allow := []PlainTable{{"a/listed.json", "reviewed"}, {"a/small.json", "stale"}, {"a/gone.json", "stale"}}
	got := strings.Join(CheckPlainTables(files, allow, 100), "\n")
	for _, want := range []string{
		"a/big.json is 200 bytes", "a/big.tsv is 100 bytes",
		"lists a/small.json, which is not", "lists a/gone.json, which is not",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("want %q in:\n%s", want, got)
		}
	}
	for _, not := range []string{"a/listed.json is", "a/big.json.gz is", "a/big.yaml"} {
		if strings.Contains(got, not) {
			t.Errorf("did not want %q in:\n%s", not, got)
		}
	}
	if n := len(strings.Split(got, "\n")); n != 4 {
		t.Errorf("want 4 findings, got %d:\n%s", n, got)
	}
}

func TestParsePlainTablesNeedsAReason(t *testing.T) {
	if _, err := ParsePlainTables("# c\n\na.json\t \n"); err == nil {
		t.Error("an entry with a blank reason was accepted")
	}
	if got, err := ParsePlainTables("# c\n\na.json\tr\n"); err != nil || len(got) != 1 || got[0] != (PlainTable{"a.json", "r"}) {
		t.Errorf("got %v, %v", got, err)
	}
}
