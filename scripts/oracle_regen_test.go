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

	"gopkg.in/yaml.v3"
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

	// Each check job's oracle commands, by the directory they run in (the job's, else the workflow's).
	checks := map[string]string{}
	for _, f := range []string{".github/workflows/oracle-vllm.yml", ".github/workflows/engine-agreement.yml"} {
		w := parseWorkflow(t, read(f))
		for _, j := range w.Jobs {
			checks[j.dir(w)] += j.runs()
		}
	}
	w := parseWorkflow(t, regen)
	// record.py --reuse writes what a full recording writes (the check job records in full and compares),
	// so its two paths are skipped and the command is held to the check job's.
	oracle := regexp.MustCompile(`python -I (oracle/\S+\.py)(?: --reuse \S+ \S+)? (\S+)`)
	stored := regexp.MustCompile(`oracle_regen_store\.py" "\S+" (\S+) `)
	n := 0
	engines := map[string]bool{}
	// Writes no check job mirrors, each with the test that holds what it records instead. A listed
	// write the workflow no longer makes is itself a finding.
	unchecked := map[string]string{
		"engines/vllm oracle/blocksize/oracle.py vllm-recorded-source": "the as-recorded table, held by " +
			"engines/vllm/core/vllm TestPinAndRecordedTablesDifferOnlyByTheDefault, which the job runs",
	}
	used := map[string]bool{}
	for name, j := range w.Jobs {
		// One binding per matrix entry, read from the workflow itself, so the source each entry
		// states is the one held to its engine's check job.
		bindings := j.Strategy.Matrix.Include
		if len(bindings) == 0 {
			bindings = []map[string]string{{}}
		}
		for _, b := range bindings {
			expand := func(s string) string {
				for k, v := range b {
					s = strings.ReplaceAll(s, "${{ matrix."+k+" }}", v)
				}
				return s
			}
			dir := expand(j.dir(w))
			if strings.HasPrefix(dir, "engines/") {
				engines[strings.TrimPrefix(dir, "engines/")] = true
			}
			for _, line := range strings.Split(expand(j.runs()), "\n") {
				if m := oracle.FindStringSubmatch(line); m != nil {
					n++
					if k := dir + " " + m[1] + " " + m[2]; unchecked[k] != "" {
						used[k] = true
						continue
					}
					if !strings.Contains(checks[dir], "python -I "+m[1]+" "+m[2]+" ") {
						t.Errorf("%s runs %s %s in %s, which no check job running in %s runs", name, m[1], m[2], dir, dir)
					}
				}
				if m := stored.FindStringSubmatch(line); m != nil {
					if _, err := os.Stat(filepath.Join("..", dir, m[1])); err != nil {
						t.Errorf("%s stores %s, which is not a committed file of %s", name, m[1], dir)
					}
				}
			}
		}
	}
	for k := range unchecked {
		if !used[k] {
			t.Errorf("the exception %q names a write the regen workflow does not make", k)
		}
	}
	if !strings.Contains(regen, "go test ./engines/vllm/core/vllm -count=1") {
		t.Error("the regen workflow records the as-recorded block-size table without running the tests that hold it")
	}
	if !engines["vllm"] || !engines["sglang"] {
		t.Errorf("the regen workflow records for the engines %v, want vllm and sglang", engines)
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

type workflowDoc struct {
	Defaults struct {
		Run struct {
			WorkingDirectory string `yaml:"working-directory"`
		} `yaml:"run"`
	} `yaml:"defaults"`
	Jobs map[string]workflowJob `yaml:"jobs"`
}

type workflowJob struct {
	Defaults struct {
		Run struct {
			WorkingDirectory string `yaml:"working-directory"`
		} `yaml:"run"`
	} `yaml:"defaults"`
	Strategy struct {
		Matrix struct {
			Include []map[string]string `yaml:"include"`
		} `yaml:"matrix"`
	} `yaml:"strategy"`
	Steps []struct {
		Run string `yaml:"run"`
	} `yaml:"steps"`
}

func (j workflowJob) dir(w workflowDoc) string {
	if d := j.Defaults.Run.WorkingDirectory; d != "" {
		return d
	}
	return w.Defaults.Run.WorkingDirectory
}

func (j workflowJob) runs() string {
	var b strings.Builder
	for _, s := range j.Steps {
		b.WriteString(s.Run)
		b.WriteString("\n")
	}
	return b.String()
}

func parseWorkflow(t *testing.T, src string) workflowDoc {
	t.Helper()
	var w workflowDoc
	if err := yaml.Unmarshal([]byte(src), &w); err != nil {
		t.Fatal(err)
	}
	return w
}
