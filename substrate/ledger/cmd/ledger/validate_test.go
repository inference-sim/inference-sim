package main

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// H8a and H8b, differential: on every shared fixture, records, spaces, grids and submitted
// attempts, `ledger validate` (the steward's offline check) and validate-catalog (the CI check)
// accept and refuse alike, with the same lines.
func TestValidateAgreesWithTheCICheck(t *testing.T) {
	ci := filepath.Join(t.TempDir(), "validate-catalog")
	if out, err := exec.Command("go", "build", "-o", ci, "../../../validate/cmd/validate-catalog").CombinedOutput(); err != nil {
		t.Fatalf("building validate-catalog: %v\n%s", err, out)
	}
	casesDir := filepath.Join("..", "..", "..", "validate", "steward", "testdata", "cases")
	entries, err := os.ReadDir(casesDir)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		t.Run(e.Name(), func(t *testing.T) {
			root := catalogWith(t, filepath.Join(casesDir, e.Name(), "stewardship"))
			var flags []string
			for _, in := range []struct{ flag, file string }{{"-require", "require.yaml"}, {"-members", "members.yaml"}} {
				if p := filepath.Join(casesDir, e.Name(), in.file); exists(p) {
					flags = append(flags, in.flag, p)
				}
			}
			cmd := exec.Command(ci, append(flags, root)...)
			var ciErr bytes.Buffer
			cmd.Stderr = &ciErr
			ciFailed := cmd.Run() != nil

			var out, errb bytes.Buffer
			localFailed := run(append(append([]string{"validate"}, flags...), root), &out, &errb) != 0

			if ciFailed != localFailed {
				t.Errorf("CI failed %v, ledger validate failed %v\nCI:\n%s\nlocal:\n%s%s", ciFailed, localFailed, ciErr.String(), out.String(), errb.String())
			}
			if got, want := stewardLines(out.String()), stewardLines(ciErr.String()); got != want {
				t.Errorf("the refusals differ\nCI:\n%s\nledger validate:\n%s", want, got)
			}
			if e.Name() != "ok" && e.Name() != "attempts" && stewardLines(ciErr.String()) == "" {
				t.Error("the fixture is refused by neither command")
			}
		})
	}
}

// stewardLines keeps the lines that report a stewardship file.
func stewardLines(s string) string {
	var out []string
	for _, l := range strings.Split(s, "\n") {
		if strings.HasPrefix(l, "stewardship/") {
			out = append(out, l)
		}
	}
	return strings.Join(out, "\n")
}

// catalogWith copies validate-catalog's fixture catalog, adds the fictional chip example-npu,
// and puts stewardship under it.
func catalogWith(t *testing.T, stewardship string) string {
	t.Helper()
	root := t.TempDir()
	if err := copyTree(filepath.Join("..", "..", "..", "validate", "cmd", "validate-catalog", "testdata", "catalog-ok"), root); err != nil {
		t.Fatal(err)
	}
	if err := copyTree(stewardship, filepath.Join(root, "stewardship")); err != nil {
		t.Fatal(err)
	}
	chip, err := os.ReadFile(filepath.Join(root, "hardware", "h100.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "hardware", "example-npu.yaml"), chip, 0o644); err != nil {
		t.Fatal(err)
	}
	return root
}

func exists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}

// With FILEs, only their lines print; a FILE that is no stewardship file is refused.
func TestValidateNamedFiles(t *testing.T) {
	root := catalogWith(t, filepath.Join("..", "..", "..", "validate", "steward", "testdata", "cases", "two-records", "stewardship"))
	var out, errb bytes.Buffer
	if code := run([]string{"validate", root, filepath.Join(root, "stewardship", "records", "a.yaml")}, &out, &errb); code != 0 {
		t.Errorf("a.yaml alone: exit %d\n%s%s", code, out.String(), errb.String())
	}
	out.Reset()
	errb.Reset()
	if code := run([]string{"validate", root, filepath.Join(root, "stewardship", "records", "b.yaml")}, &out, &errb); code != 1 ||
		!strings.Contains(out.String(), `stewardship/records/b.yaml: error: chips[0]: "example-npu" is also in stewardship/records/a.yaml`) {
		t.Errorf("b.yaml: exit %d\n%s%s", code, out.String(), errb.String())
	}
	errb.Reset()
	if code := run([]string{"validate", root, filepath.Join(root, "hardware", "h100.yaml")}, &out, &errb); code != 1 ||
		!strings.Contains(errb.String(), "hardware/h100.yaml is not a stewardship file of") {
		t.Errorf("a chip file: exit %d, %s", code, errb.String())
	}
	if code := run([]string{"validate"}, &out, &errb); code != 2 {
		t.Errorf("no catalog: exit %d, want 2", code)
	}
}
