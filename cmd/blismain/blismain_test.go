package blismain

import (
	"bytes"
	"encoding/json"
	"flag"
	"os"
	"os/exec"
	"path/filepath"
	"testing"

	"github.com/inference-sim/inference-sim/internal/stack"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/version"
)

var updateBundle = flag.Bool("update-bundle", false, "rewrite this package's defaults.yaml and stack.json from the repository root's")

// bundled are the files Main compiles in, each by the name it shares with the root file it copies.
var bundled = []struct {
	name     string
	embedded *[]byte
}{
	{"defaults.yaml", &defaultsYAML},
	{"stack.json", &stackJSON},
}

// Every binary built through Main carries the root's defaults.yaml and stack.json byte for
// byte, so a binary built in another module cannot run with defaults or a stack record that
// differ from stock blis at the same revision (#2888, H3).
func TestBundledCopiesMatchTheRoot(t *testing.T) {
	for _, f := range bundled {
		root, err := os.ReadFile(filepath.Join("..", "..", f.name))
		if err != nil {
			t.Fatal(err)
		}
		if *updateBundle {
			if err := os.WriteFile(f.name, root, 0o644); err != nil {
				t.Fatal(err)
			}
			continue
		}
		if !bytes.Equal(*f.embedded, root) {
			t.Errorf("cmd/blismain/%s differs from the root %s; run go test ./cmd/blismain -run TestBundledCopiesMatchTheRoot -update-bundle", f.name, f.name)
		}
	}
}

// The copies are not empty: an empty embed would pass the comparison against an empty root
// file but leave blis with no defaults and no stack record.
func TestBundledCopiesAreNotEmpty(t *testing.T) {
	for _, f := range bundled {
		if len(*f.embedded) == 0 {
			t.Errorf("cmd/blismain/%s is empty", f.name)
		}
	}
}

// A binary whose own main package calls Main, as a binary that adds a plugin does, carries the
// root stack.json's record: `version --json` names the root file's llm-d release and commit. It
// is built from a directory with no stack.json, so only the compiled-in copy can supply them.
// (That such a binary also carries the bundled defaults.yaml is checked in the cmd package,
// TestBlisBinary_UsesItsEmbeddedDefaults.)
func TestAnotherMainCarriesTheRootStackRecord(t *testing.T) {
	if testing.Short() {
		t.Skip("builds a binary")
	}
	root, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	want, err := stack.Read(filepath.Join(root, "stack.json"))
	if err != nil {
		t.Fatal(err)
	}
	if want.Router.Version == "" || want.Router.Commit == "" {
		t.Fatalf("the root stack.json names no llm-d release and commit; the comparison would be vacuous")
	}
	bin := filepath.Join(t.TempDir(), "othermain")
	build := exec.Command("go", "build", "-o", bin, "./cmd/blismain/testdata/othermain")
	build.Dir = root
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("go build: %v\n%s", err, out)
	}
	run := exec.Command(bin, "version", "--json")
	run.Dir = t.TempDir()
	out, err := run.Output()
	if err != nil {
		t.Fatalf("version --json: %v", err)
	}
	var doc version.Document
	if err := json.Unmarshal(out, &doc); err != nil {
		t.Fatalf("version --json is not a version document: %v\n%s", err, out)
	}
	if doc.LLMD == nil {
		t.Fatalf("a binary built through Main reports no llm_d block, so it carries no stack record:\n%s", out)
	}
	if doc.LLMD.Version != want.Router.Version || doc.LLMD.Commit != want.Router.Commit {
		t.Errorf("a binary built through Main reports llm-d %s at %s; the root stack.json names %s at %s",
			doc.LLMD.Version, doc.LLMD.Commit, want.Router.Version, want.Router.Commit)
	}
}
