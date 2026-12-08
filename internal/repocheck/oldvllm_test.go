package repocheck

import (
	"bytes"
	"compress/gzip"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

func writeTree(t *testing.T, files map[string]string) string {
	t.Helper()
	root := t.TempDir()
	for rel, body := range files {
		p := filepath.Join(root, rel)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return root
}

// gz is s gzip-compressed, as a committed .json.gz recording is.
func gz(s string) string {
	var b bytes.Buffer
	w := gzip.NewWriter(&b)
	_, _ = w.Write([]byte(s))
	_ = w.Close()
	return b.String()
}

func TestScanOldVLLMFindsOldCommitsAnywhereAndOldNamesInGo(t *testing.T) {
	root := writeTree(t, map[string]string{
		"engines/vllm/a.go":             "// x.py:1@5df63a72\n// x.py:1@3b3ffc97\n",
		"engines/vllm/b.py":             "# y.py:2@4ba787ec\n# vLLM 0.33.0 here is prose in Python\n",
		"engines/vllm/c.go":             "package v0_33\nconst v = \"0.34.0\"\n",
		"sim/d.md":                      "see 0fda86a3\n",
		"cmd/e.yaml":                    "commit: 0f6b2619\n",
		"engines/vllm/f.json":           "\"0fda86a3\"\n",
		"engines/vllm/testdata/g.go":    "// 0fda86a3\n",
		"engines/vllm/k.json.gz":        gz("{\"commit\": \"4ba787ec\"}\n"),
		"docs/h.go":                     "// 0fda86a3 outside the scanned directories\n",
		"substrate/load/snapshot/i.gob": "0fda86a3\x00binary",
		"engines/vllm/j.go":             "// EngineBehaviourVersion moved\n",
		"engines/vllm/l.go":             "// x.py:1@0fda86a\n// 5df63a7\n// 4ba787e\n// 0f6b261\n",
	})
	got, stale, err := ScanOldVLLM(root, nil)
	if err != nil {
		t.Fatal(err)
	}
	var where []string
	for _, f := range got {
		where = append(where, f.Path+":"+strconv.Itoa(f.Line))
	}
	want := "cmd/e.yaml:1 engines/vllm/a.go:1 engines/vllm/b.py:1 engines/vllm/c.go:1 engines/vllm/c.go:2 engines/vllm/f.json:1 engines/vllm/j.go:1 engines/vllm/k.json.gz:1 engines/vllm/l.go:1 engines/vllm/l.go:2 engines/vllm/l.go:3 engines/vllm/l.go:4 engines/vllm/testdata/g.go:1 sim/d.md:1"
	if strings.Join(where, " ") != want {
		t.Fatalf("findings %q, want %q", strings.Join(where, " "), want)
	}
	if len(stale) != 0 {
		t.Fatalf("stale %v with no allow-list", stale)
	}
}

// A .gz file that is not a gzip stream cannot be read, so the scan fails naming it rather than pass
// it unread.
func TestScanOldVLLMRefusesAGzThatIsNotGzip(t *testing.T) {
	root := writeTree(t, map[string]string{"engines/vllm/testdata/golden/a.json.gz": "{\"commit\": \"0fda86a3\"}\n"})
	if _, _, err := ScanOldVLLM(root, nil); err == nil || !strings.Contains(err.Error(), "a.json.gz: not a gzip stream") {
		t.Fatalf("err %v, want one naming a.json.gz as not gzip", err)
	}
}

func TestScanOldVLLMAllowListCoversALineAndReportsStaleEntries(t *testing.T) {
	root := writeTree(t, map[string]string{"engines/vllm/a.go": "// compared with v0.33.0 (4ba787ec) runs\n// x.py:1@5df63a72\n"})
	allow := []OldVLLMAllow{
		{Path: "engines/vllm/a.go", Substring: "compared with v0.33.0", Reason: "a comparison with recorded runs"},
		{Path: "engines/vllm/a.go", Substring: "no such line", Reason: "stale"},
	}
	got, stale, err := ScanOldVLLM(root, allow)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Line != 2 {
		t.Fatalf("findings %v, want only line 2", got)
	}
	if len(stale) != 1 || stale[0].Substring != "no such line" {
		t.Fatalf("stale %v, want the entry that covers nothing", stale)
	}
}

func TestParseOldVLLMAllowNeedsAReason(t *testing.T) {
	if _, err := ParseOldVLLMAllow("a.go\tsub\t \n"); err == nil {
		t.Fatal("an entry without a reason parsed")
	}
	got, err := ParseOldVLLMAllow("# comment\n\na.go\tsub\tbecause\n")
	if err != nil || len(got) != 1 || got[0].Reason != "because" {
		t.Fatalf("got %v, %v", got, err)
	}
}

// Every part of BLIS that models vLLM models the pin: no line under engines, substrate, sim and cmd
// names an earlier pin's commit, and no Go code names an old release, apart from the allow-list's
// comparisons, each with its reason (#2808).
func TestNoOldVLLMModellingIsLeft(t *testing.T) {
	text, err := os.ReadFile("oldvllm_allow.tsv")
	if err != nil {
		t.Fatal(err)
	}
	allow, err := ParseOldVLLMAllow(string(text))
	if err != nil {
		t.Fatal(err)
	}
	got, stale, err := ScanOldVLLM(filepath.Join("..", ".."), allow)
	if err != nil {
		t.Fatal(err)
	}
	for _, a := range stale {
		t.Errorf("oldvllm_allow.tsv: %s %q covers no line; remove it", a.Path, a.Substring)
	}
	const show = 40
	for i, f := range got {
		if i == show {
			t.Errorf("... and %d more", len(got)-show)
			break
		}
		t.Errorf("%s", f)
	}
}
