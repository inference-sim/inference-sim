package scripts_test

import (
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

// cache-warm saves the Go build cache under a key that ends in the commit, and a restore by prefix
// reads only the newest entry, so every merge left an entry of about 1 GB that no job reads again
// and the repository's 10 GB quota filled (#2934). Its last step deletes all but the newest two of
// its ref and runner type. It is the one job of ci.yml with a write permission (actions: write),
// and a failed clean-up must not fail it.

const pruneStepName = "Delete the superseded Go build caches"

type pruneStepDef struct {
	Name string            `yaml:"name"`
	Uses string            `yaml:"uses"`
	Run  string            `yaml:"run"`
	Env  map[string]string `yaml:"env"`
	With map[string]string `yaml:"with"`
}

func ciWorkflowText(t *testing.T) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("..", ".github", "workflows", "ci.yml"))
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// writes lists the permissions of a permissions block that are not read or none: write-all, or
// each scope granted write.
func writes(t *testing.T, n yaml.Node) []string {
	t.Helper()
	switch n.Kind {
	case 0:
		return nil
	case yaml.ScalarNode:
		if n.Value == "write-all" {
			return []string{"write-all"}
		}
		return nil
	}
	var m map[string]string
	if err := n.Decode(&m); err != nil {
		t.Fatal(err)
	}
	var w []string
	for k, v := range m {
		if v != "read" && v != "none" {
			w = append(w, k+": "+v)
		}
	}
	slices.Sort(w)
	return w
}

func cachePruneFindings(t *testing.T, text string) []string {
	t.Helper()
	var wf struct {
		Permissions yaml.Node `yaml:"permissions"`
		Jobs        map[string]struct {
			Permissions yaml.Node `yaml:"permissions"`
		} `yaml:"jobs"`
	}
	if err := yaml.Unmarshal([]byte(text), &wf); err != nil {
		t.Fatal(err)
	}
	var bad []string
	if w := writes(t, wf.Permissions); len(w) > 0 || wf.Permissions.Kind == 0 {
		bad = append(bad, "the workflow's default permissions are not read-only: "+strings.Join(w, ", "))
	}
	for id, j := range wf.Jobs {
		w := writes(t, j.Permissions)
		if id == "cache-warm" {
			if !slices.Equal(w, []string{"actions: write"}) {
				bad = append(bad, "cache-warm's write permissions are ["+strings.Join(w, ", ")+"], want [actions: write]")
			}
			continue
		}
		if len(w) > 0 {
			bad = append(bad, "job "+id+" has a write permission: "+strings.Join(w, ", "))
		}
	}

	var cw struct {
		Jobs map[string]struct {
			Steps []pruneStepDef `yaml:"steps"`
		} `yaml:"jobs"`
	}
	if err := yaml.Unmarshal([]byte(text), &cw); err != nil {
		t.Fatal(err)
	}
	steps := cw.Jobs["cache-warm"].Steps
	save, prune := -1, -1
	for i, s := range steps {
		switch {
		case strings.HasPrefix(s.Uses, "actions/cache/save@"):
			save = i
		case s.Name == pruneStepName:
			prune = i
		default:
			for k, v := range s.Env {
				if strings.Contains(v, "github.token") || strings.Contains(v, "secrets.") {
					bad = append(bad, "cache-warm step "+s.Name+" gets the token ("+k+"); only the clean-up needs it")
				}
			}
		}
	}
	switch {
	case save < 0:
		bad = append(bad, "cache-warm saves no Go build cache")
	case prune < 0:
		bad = append(bad, "cache-warm has no step "+pruneStepName)
	case prune < save:
		bad = append(bad, "cache-warm deletes the superseded caches before it saves the new one")
	case !strings.HasPrefix(steps[save].With["key"], steps[prune].Env["PREFIX"]+"${{ hashFiles("):
		bad = append(bad, "the clean-up's PREFIX "+steps[prune].Env["PREFIX"]+" is not the saved key's runner-type prefix")
	}
	return bad
}

func TestCacheWarmIsTheOnlyJobThatWritesAndItPrunesAfterSaving(t *testing.T) {
	text := ciWorkflowText(t)
	if bad := cachePruneFindings(t, text); len(bad) > 0 {
		t.Fatalf("findings:\n%s", strings.Join(bad, "\n"))
	}
	mutate := func(old, new string) string {
		if !strings.Contains(text, old) {
			t.Fatalf("%q not found in ci.yml", old)
		}
		return strings.Replace(text, old, new, 1)
	}
	has := func(t *testing.T, m, want string) {
		t.Helper()
		if got := strings.Join(cachePruneFindings(t, m), "\n"); !strings.Contains(got, want) {
			t.Errorf("no finding contains %q; got:\n%s", want, got)
		}
	}
	t.Run("another job gains a write permission", func(t *testing.T) {
		has(t, mutate("    name: \"build\"\n", "    name: \"build\"\n    permissions:\n      actions: write\n"), "job build has a write permission: actions: write")
	})
	t.Run("the workflow default writes", func(t *testing.T) {
		has(t, mutate("permissions:\n  contents: read\n", "permissions:\n  contents: write\n"), "default permissions are not read-only")
	})
	t.Run("cache-warm loses actions: write", func(t *testing.T) {
		has(t, mutate("      contents: read\n      actions: write\n", "      contents: read\n"), "want [actions: write]")
	})
	t.Run("the clean-up step is gone", func(t *testing.T) {
		has(t, mutate("- name: "+pruneStepName, "- name: Something else"), "has no step "+pruneStepName)
	})
	t.Run("the clean-up deletes another runner type's entries", func(t *testing.T) {
		has(t, mutate("PREFIX: go-build-${{ runner.os }}-${{ runner.arch }}-", "PREFIX: go-build-${{ runner.os }}-"), "is not the saved key's runner-type prefix")
	})
	t.Run("another step gets the token", func(t *testing.T) {
		has(t, mutate("      - name: Compile everything the jobs compile\n", "      - name: Compile everything the jobs compile\n        env:\n          GH_TOKEN: ${{ github.token }}\n"), "only the clean-up needs it")
	})
}

// runPrune runs the clean-up step with a fake curl that answers the cache list with list (or
// fails it, listFail) and fails the deletes of the ids in deleteFail. It returns the ids it was
// asked to delete, the step's output, and its exit error.
func runPrune(t *testing.T, list string, listFail bool, deleteFail ...string) ([]string, string, error) {
	t.Helper()
	needJQ(t)
	var w struct {
		Jobs map[string]struct {
			Steps []pruneStepDef `yaml:"steps"`
		} `yaml:"jobs"`
	}
	if err := yaml.Unmarshal([]byte(ciWorkflowText(t)), &w); err != nil {
		t.Fatal(err)
	}
	var step *pruneStepDef
	for i, s := range w.Jobs["cache-warm"].Steps {
		if s.Name == pruneStepName {
			step = &w.Jobs["cache-warm"].Steps[i]
		}
	}
	if step == nil || step.Run == "" {
		t.Fatalf("cache-warm has no run step %q", pruneStepName)
	}
	dir := t.TempDir()
	fake := `#!/bin/bash
echo "$*" >> "$FAKE_DIR/calls"
if [[ " $* " == *" -X DELETE "* ]]; then
  id="${!#}"; id="${id##*/}"
  if [[ " $FAKE_DELETE_FAIL " == *" $id "* ]]; then echo "curl: (22) 403" >&2; exit 22; fi
  echo "$id" >> "$FAKE_DIR/deleted"; exit 0
fi
case "$*" in
  *"--get https://api.example/repos/inference-sim/inference-sim/actions/caches "*"key=go-build-Linux-X64-"*"ref=refs/heads/main"*) ;;
  *) echo "unexpected curl call: $*" >&2; exit 2;;
esac
if [[ -n "$FAKE_LIST_FAIL" ]]; then echo "curl: (22) 502" >&2; exit 22; fi
printf '%s\n' "$FAKE_LIST"
`
	if err := os.WriteFile(filepath.Join(dir, "curl"), []byte(fake), 0o755); err != nil {
		t.Fatal(err)
	}
	listFailEnv := ""
	if listFail {
		listFailEnv = "1"
	}
	cmd := exec.Command("bash", "-c", step.Run)
	cmd.Env = append(os.Environ(), "PATH="+dir+string(os.PathListSeparator)+os.Getenv("PATH"),
		"FAKE_DIR="+dir, "FAKE_LIST="+list, "FAKE_LIST_FAIL="+listFailEnv, "FAKE_DELETE_FAIL="+strings.Join(deleteFail, " "),
		"GH_TOKEN=x", "GITHUB_API_URL=https://api.example", "GITHUB_REPOSITORY=inference-sim/inference-sim",
		"PREFIX=go-build-Linux-X64-", "REF=refs/heads/main", "KEEP="+step.Env["KEEP"])
	out, err := cmd.CombinedOutput()
	deleted, _ := os.ReadFile(filepath.Join(dir, "deleted"))
	return strings.Fields(string(deleted)), string(out), err
}

func TestCacheWarmKeepsTheNewestTwoGoBuildCaches(t *testing.T) {
	entry := func(id, key, created string) string {
		return `{"id": ` + id + `, "key": "` + key + `", "ref": "refs/heads/main", "created_at": "` + created + `"}`
	}
	list := func(entries ...string) string {
		return `{"actions_caches": [` + strings.Join(entries, ",") + `]}`
	}
	x64 := func(id, created string) string { return entry(id, "go-build-Linux-X64-h-"+id, created) }
	five := list(
		x64("13", "2026-12-09T15:22:00Z"),
		x64("15", "2026-12-09T18:16:00Z"),
		x64("11", "2026-12-09T14:32:00Z"),
		entry("20", "go-build-Linux-ARM64-h-20", "2026-12-09T10:00:00Z"),
		x64("14", "2026-12-09T15:31:00Z"),
		x64("12", "2026-12-09T14:57:00Z"),
	)
	for _, c := range []struct {
		name       string
		list       string
		listFail   bool
		deleteFail []string
		want       []string
		warn       bool
	}{
		{name: "five entries: the three oldest go, another runner type's stays", list: five, want: []string{"11", "12", "13"}},
		{name: "two entries: none go", list: list(x64("14", "2026-12-09T15:31:00Z"), x64("15", "2026-12-09T18:16:00Z"))},
		{name: "no entries", list: list()},
		{name: "the list fails: nothing goes, the step passes", list: five, listFail: true, warn: true},
		{name: "the list is not JSON: nothing goes, the step passes", list: "<html>", warn: true},
		{name: "one delete fails: the others still go, the step passes", list: five, deleteFail: []string{"12"}, want: []string{"11", "13"}, warn: true},
	} {
		t.Run(c.name, func(t *testing.T) {
			got, out, err := runPrune(t, c.list, c.listFail, c.deleteFail...)
			if err != nil {
				t.Fatalf("the step failed: %v\n%s", err, out)
			}
			slices.Sort(got)
			if !slices.Equal(got, c.want) {
				t.Errorf("deleted %v, want %v\n%s", got, c.want, out)
			}
			if warned := strings.Contains(out, "::warning::"); warned != c.warn {
				t.Errorf("warned=%v, want %v\n%s", warned, c.warn, out)
			}
		})
	}
}
