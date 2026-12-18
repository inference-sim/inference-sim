package scripts_test

import (
	"bytes"
	"compress/gzip"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

func gz(t *testing.T, raw []byte, gnu bool) []byte {
	t.Helper()
	if gnu {
		cmd := exec.Command("gzip", "-n", "-9")
		cmd.Stdin = bytes.NewReader(raw)
		out, err := cmd.Output()
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	var b bytes.Buffer
	w, _ := gzip.NewWriterLevel(&b, 9)
	w.OS = 0xff
	if _, err := w.Write(raw); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

func gunzip(t *testing.T, b []byte) []byte {
	t.Helper()
	r, err := gzip.NewReader(bytes.NewReader(b))
	if err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if _, err := out.ReadFrom(r); err != nil {
		t.Fatal(err)
	}
	return out.Bytes()
}

// oracle_regen_store.py leaves a table whose content is unchanged untouched and unlisted, writes a
// changed one in the committed file's gzip form (Python's, OS byte 255, or gzip -n's, OS byte 3), a
// new one with gzip -n, and lists each written path relative to the repository.
func TestOracleRegenStore_WritesOnlyWhatChangedInTheCommittedForm(t *testing.T) {
	if _, err := exec.LookPath("python3"); err != nil {
		t.Fatal("python3 is required")
	}
	store, err := filepath.Abs("oracle_regen_store.py")
	if err != nil {
		t.Fatal(err)
	}
	repo := t.TempDir()
	if out, err := exec.Command("git", "-C", repo, "init", "-q").CombinedOutput(); err != nil {
		t.Fatalf("git init: %v\n%s", err, out)
	}
	changed := filepath.Join(repo, "changed")
	write := func(name string, b []byte) string {
		p := filepath.Join(repo, name)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, b, 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	run := func(plain, target string) {
		t.Helper()
		cmd := exec.Command("python3", "-I", store, plain, target, changed)
		cmd.Dir = repo
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("store %s: %v\n%s", target, err, out)
		}
	}
	old := []byte(`{"a": 1}` + "\n")
	fresh := []byte(`{"a": 2}` + "\n")

	same := write("t/same.json.gz", gz(t, old, true))
	before, _ := os.ReadFile(same)
	run(write("p/same.json", old), same)
	if after, _ := os.ReadFile(same); !bytes.Equal(before, after) {
		t.Error("an unchanged table was rewritten")
	}

	py := write("t/py.json.gz", gz(t, old, false))
	run(write("p/py.json", fresh), py)
	gnu := write("t/gnu.tsv.gz", gz(t, old, true))
	run(write("p/gnu.tsv", fresh), gnu)
	fresh2 := filepath.Join(repo, "t", "new.json.gz")
	run(write("p/new.json", fresh), fresh2)
	for p, os9 := range map[string]byte{py: 0xff, gnu: 3, fresh2: 3} {
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(gunzip(t, b), fresh) {
			t.Errorf("%s does not hold the regenerated table", p)
		}
		if b[9] != os9 {
			t.Errorf("%s has OS byte %d, want %d (the committed file's form)", p, b[9], os9)
		}
	}
	list, err := os.ReadFile(changed)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := strings.Fields(string(list)), []string{"t/py.json.gz", "t/gnu.tsv.gz", "t/new.json.gz"}; strings.Join(got, ",") != strings.Join(want, ",") {
		t.Errorf("changed list %v, want %v", got, want)
	}
}

// Every oracle the regen workflow writes with is one a check job runs, with the same engine source, so
// what it records is what the check holds the branch to; every table it stores is a committed file; and
// the tables it accepts are the ones onboard-regen.sh asks for.
func TestOracleRegenWorkflow_WritesWhatTheChecksCheck(t *testing.T) {
	read := func(p string) string {
		b, err := os.ReadFile(filepath.Join("..", p))
		if err != nil {
			t.Fatal(err)
		}
		return string(b)
	}
	regen := read(".github/workflows/oracle-regen.yml")
	checks := read(".github/workflows/oracle-vllm.yml") + read(".github/workflows/engine-agreement.yml")

	sources := map[string]string{"vllm": "vllm-engine-source", "sglang": "sglang-source"}
	expand := func(s, engine string) string {
		s = strings.ReplaceAll(s, "${{ matrix.source }}", sources[engine])
		return strings.ReplaceAll(s, "${{ matrix.engine }}", engine)
	}
	oracle := regexp.MustCompile(`python -I (oracle/\S+\.py) (\S+)`)
	stored := regexp.MustCompile(`oracle_regen_store\.py" "\S+" (\S+) `)
	n := 0
	for _, line := range strings.Split(regen, "\n") {
		engines := []string{"vllm"}
		if strings.Contains(line, "matrix.") {
			engines = []string{"vllm", "sglang"}
		}
		for _, e := range engines {
			l := expand(line, e)
			if m := oracle.FindStringSubmatch(l); m != nil {
				n++
				if !strings.Contains(checks, "python -I "+m[1]+" "+m[2]) {
					t.Errorf("the regen workflow runs %s %s, which no check job runs", m[1], m[2])
				}
			}
			if m := stored.FindStringSubmatch(l); m != nil {
				if _, err := os.Stat(filepath.Join("..", "engines", e, m[1])); err != nil {
					t.Errorf("the regen workflow stores %s, which is not a committed file of engines/%s", m[1], e)
				}
			}
		}
	}
	if n < 6 {
		t.Fatalf("found %d oracle commands in oracle-regen.yml, want the attention, blocksize and agreement ones", n)
	}

	want := "attention-backends,blocksize,agreement-vllm,agreement-sglang"
	if !strings.Contains(regen, `default: "`+want+`"`) {
		t.Errorf("oracle-regen.yml's default tables are not %s", want)
	}
	if !strings.Contains(regen, strings.ReplaceAll(want, ",", "|")+") ;;") {
		t.Errorf("oracle-regen.yml's plan job does not accept exactly %s", want)
	}
	if !strings.Contains(read("scripts/onboard-regen.sh"), "ORACLE_TABLES:-"+want+"}") {
		t.Errorf("onboard-regen.sh --linux does not ask for %s by default", want)
	}
	if strings.Contains(regen, "contents: write") || strings.Contains(regen, "persist-credentials: true") {
		t.Error("the regen workflow must not be able to push")
	}
}
