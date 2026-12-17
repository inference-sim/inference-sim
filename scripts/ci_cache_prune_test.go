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
// and the repository's 10 GB quota filled (#2934). cache-prune, which runs after it, deletes all
// but the newest two of the ref and each runner type. It holds a write permission (actions: write),
// so it runs on a hosted runner, never a scale-set pod, and a failed clean-up must not fail it.

const pruneStepName = "Delete the superseded Go build caches"

// prunePrefixes are the key prefixes of cache-warm's legs: the all leg on an X64 runner or pod, the
// bytegate leg on ubuntu-24.04-arm.
var prunePrefixes = []string{"go-build-Linux-X64-", "go-build-Linux-ARM64-"}

type pruneJobDef struct {
	Needs yaml.Node      `yaml:"needs"`
	Steps []pruneStepDef `yaml:"steps"`
}

func pruneJobs(t *testing.T, text string) map[string]pruneJobDef {
	t.Helper()
	var w struct {
		Jobs map[string]pruneJobDef `yaml:"jobs"`
	}
	if err := yaml.Unmarshal([]byte(text), &w); err != nil {
		t.Fatal(err)
	}
	return w.Jobs
}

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

// hostedWriters are the only jobs of ci.yml allowed a write permission, each with its one write
// scope. Each runs on a hosted runner, so no scale-set pod's token can write: cache-prune deletes
// superseded caches, and nightly-report opens or updates the nightly-failure issue.
var hostedWriters = map[string]string{
	"cache-prune":    "actions: write",
	"nightly-report": "issues: write",
}

func cachePruneFindings(t *testing.T, text string) []string {
	t.Helper()
	var wf struct {
		Permissions yaml.Node `yaml:"permissions"`
		Jobs        map[string]struct {
			Permissions yaml.Node `yaml:"permissions"`
			RunsOn      string    `yaml:"runs-on"`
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
		if scope, ok := hostedWriters[id]; ok {
			if !slices.Equal(w, []string{scope}) {
				bad = append(bad, id+"'s write permissions are ["+strings.Join(w, ", ")+"], want ["+scope+"]")
			}
			if j.RunsOn != "ubuntu-latest" {
				bad = append(bad, id+" runs on "+j.RunsOn+", want ubuntu-latest: a scale-set pod's token must stay read-only")
			}
			continue
		}
		if len(w) > 0 {
			bad = append(bad, "job "+id+" has a write permission: "+strings.Join(w, ", "))
		}
	}

	jobs := pruneJobs(t, text)
	saved := false
	for _, s := range jobs["cache-warm"].Steps {
		if strings.HasPrefix(s.Uses, "actions/cache/save@") {
			saved = true
			if !strings.HasPrefix(s.With["key"], "go-build-${{ runner.os }}-${{ runner.arch }}-${{ hashFiles(") {
				bad = append(bad, "cache-warm's saved key "+s.With["key"]+" does not start with the runner-type prefix the clean-up lists")
			}
		}
		for k, v := range s.Env {
			if strings.Contains(v, "github.token") || strings.Contains(v, "secrets.") {
				bad = append(bad, "cache-warm step "+s.Name+" gets the token ("+k+"); only the clean-up needs it")
			}
		}
	}
	if !saved {
		bad = append(bad, "cache-warm saves no Go build cache")
	}

	prune, ok := jobs["cache-prune"]
	if !ok {
		return append(bad, "ci.yml has no job cache-prune")
	}
	var needs []string
	if prune.Needs.Kind == yaml.ScalarNode {
		needs = []string{prune.Needs.Value}
	} else if prune.Needs.Kind != 0 {
		if err := prune.Needs.Decode(&needs); err != nil {
			t.Fatal(err)
		}
	}
	if !slices.Contains(needs, "cache-warm") {
		bad = append(bad, "cache-prune does not wait for cache-warm, so it may delete before the new entry is saved")
	}
	var step *pruneStepDef
	for i, s := range prune.Steps {
		if s.Uses != "" {
			bad = append(bad, "cache-prune step "+s.Name+" uses "+s.Uses+"; it holds a write token, so it runs only its own script")
		}
		if s.Name == pruneStepName {
			step = &prune.Steps[i]
		}
	}
	switch {
	case step == nil:
		bad = append(bad, "cache-prune has no step "+pruneStepName)
	case !slices.Equal(strings.Fields(step.Env["PREFIXES"]), prunePrefixes):
		bad = append(bad, "the clean-up's PREFIXES "+step.Env["PREFIXES"]+" are not cache-warm's runner types "+strings.Join(prunePrefixes, " "))
	}
	return bad
}

func TestCachePruneIsTheOnlyJobThatWritesAndRunsHostedAfterCacheWarm(t *testing.T) {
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
	t.Run("cache-prune loses actions: write", func(t *testing.T) {
		has(t, mutate("    permissions:\n      actions: write\n", "    permissions:\n      contents: read\n"), "want [actions: write]")
	})
	t.Run("cache-warm gains a write permission", func(t *testing.T) {
		has(t, mutate("  cache-warm:\n    needs: changes\n", "  cache-warm:\n    needs: changes\n    permissions:\n      actions: write\n"), "job cache-warm has a write permission: actions: write")
	})
	t.Run("nightly-report gains another write", func(t *testing.T) {
		has(t, mutate("      contents: read\n      issues: write\n", "      contents: write\n      issues: write\n"), "nightly-report's write permissions are [contents: write, issues: write], want [issues: write]")
	})
	t.Run("nightly-report runs on a scale-set pod", func(t *testing.T) {
		has(t, mutate("  nightly-report:\n    needs: [required]\n    if: always() && github.event_name == 'schedule' && needs.required.result == 'failure'\n    runs-on: ubuntu-latest\n", "  nightly-report:\n    needs: [required]\n    if: always() && github.event_name == 'schedule' && needs.required.result == 'failure'\n    runs-on: ${{ needs.changes.outputs.runner-small || 'ubuntu-latest' }}\n"), "nightly-report runs on ${{ needs.changes.outputs.runner-small || 'ubuntu-latest' }}, want ubuntu-latest")
	})
	t.Run("cache-prune does not wait for cache-warm", func(t *testing.T) {
		has(t, mutate("  cache-prune:\n    needs: cache-warm\n", "  cache-prune:\n    needs: changes\n"), "does not wait for cache-warm")
	})
	t.Run("cache-prune runs on a scale-set pod", func(t *testing.T) {
		has(t, mutate("    needs: cache-warm\n    runs-on: ubuntu-latest\n", "    needs: cache-warm\n    runs-on: ${{ needs.changes.outputs.runner-small || 'ubuntu-latest' }}\n"), "want ubuntu-latest")
	})
	t.Run("cache-prune checks out the code", func(t *testing.T) {
		has(t, mutate("      - name: "+pruneStepName+"\n", "      - name: Checkout code\n        uses: actions/checkout@v4\n      - name: "+pruneStepName+"\n"), "it runs only its own script")
	})
	t.Run("the clean-up step is gone", func(t *testing.T) {
		has(t, mutate("- name: "+pruneStepName, "- name: Something else"), "has no step "+pruneStepName)
	})
	t.Run("the clean-up misses a runner type", func(t *testing.T) {
		has(t, mutate("PREFIXES: go-build-Linux-X64- go-build-Linux-ARM64-", "PREFIXES: go-build-Linux-X64-"), "are not cache-warm's runner types")
	})
	t.Run("the saved key loses its runner type", func(t *testing.T) {
		has(t, strings.ReplaceAll(text, "key: go-build-${{ runner.os }}-${{ runner.arch }}-${{ hashFiles(", "key: go-build-${{ runner.os }}-${{ hashFiles("), "does not start with the runner-type prefix")
	})
	t.Run("another step gets the token", func(t *testing.T) {
		has(t, mutate("      - name: Compile everything the jobs compile\n", "      - name: Compile everything the jobs compile\n        env:\n          GH_TOKEN: ${{ github.token }}\n"), "only the clean-up needs it")
	})
}

// runPrune runs the clean-up step with a fake curl that answers each prefix's cache list with list
// (the API filters by prefix, and the step's jq does too) or fails the list for the prefix
// listFail, and fails the deletes of the ids in deleteFail. It returns the ids it was asked to
// delete, the step's output, and its exit error.
func runPrune(t *testing.T, list, listFail string, deleteFail ...string) ([]string, string, error) {
	t.Helper()
	needJQ(t)
	var step *pruneStepDef
	steps := pruneJobs(t, ciWorkflowText(t))["cache-prune"].Steps
	for i, s := range steps {
		if s.Name == pruneStepName {
			step = &steps[i]
		}
	}
	if step == nil || step.Run == "" {
		t.Fatalf("cache-prune has no run step %q", pruneStepName)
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
  *"--get https://api.example/repos/inference-sim/inference-sim/actions/caches "*"key=go-build-Linux-X64- "*"ref=refs/heads/main"*) ;;
  *"--get https://api.example/repos/inference-sim/inference-sim/actions/caches "*"key=go-build-Linux-ARM64- "*"ref=refs/heads/main"*) ;;
  *) echo "unexpected curl call: $*" >&2; exit 2;;
esac
if [[ -n "$FAKE_LIST_FAIL" && " $* " == *" key=$FAKE_LIST_FAIL "* ]]; then echo "curl: (22) 502" >&2; exit 22; fi
printf '%s\n' "$FAKE_LIST"
`
	if err := os.WriteFile(filepath.Join(dir, "curl"), []byte(fake), 0o755); err != nil {
		t.Fatal(err)
	}
	// The runner runs a run step as bash --noprofile --norc -eo pipefail, so an unguarded failure
	// fails the job; run it the same way.
	cmd := exec.Command("bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step.Run)
	cmd.Env = append(os.Environ(), "PATH="+dir+string(os.PathListSeparator)+os.Getenv("PATH"),
		"FAKE_DIR="+dir, "FAKE_LIST="+list, "FAKE_LIST_FAIL="+listFail, "FAKE_DELETE_FAIL="+strings.Join(deleteFail, " "),
		"GH_TOKEN=x", "GITHUB_API_URL=https://api.example", "GITHUB_REPOSITORY=inference-sim/inference-sim",
		"PREFIXES="+step.Env["PREFIXES"], "REF=refs/heads/main", "KEEP="+step.Env["KEEP"])
	out, err := cmd.CombinedOutput()
	deleted, _ := os.ReadFile(filepath.Join(dir, "deleted"))
	return strings.Fields(string(deleted)), string(out), err
}

func TestCachePruneKeepsTheNewestTwoGoBuildCaches(t *testing.T) {
	entry := func(id, key, created string) string {
		return `{"id": ` + id + `, "key": "` + key + `", "ref": "refs/heads/main", "created_at": "` + created + `"}`
	}
	list := func(entries ...string) string {
		return `{"actions_caches": [` + strings.Join(entries, ",") + `]}`
	}
	x64 := func(id, created string) string { return entry(id, "go-build-Linux-X64-h-"+id, created) }
	arm := func(id, created string) string { return entry(id, "go-build-Linux-ARM64-h-"+id, created) }
	five := list(
		x64("13", "2026-12-09T15:22:00Z"),
		x64("15", "2026-12-09T18:16:00Z"),
		x64("11", "2026-12-09T14:32:00Z"),
		arm("20", "2026-12-09T10:00:00Z"),
		x64("14", "2026-12-09T15:31:00Z"),
		x64("12", "2026-12-09T14:57:00Z"),
	)
	both := list(
		x64("11", "2026-12-09T14:32:00Z"),
		x64("12", "2026-12-09T14:57:00Z"),
		x64("13", "2026-12-09T15:22:00Z"),
		arm("22", "2026-12-09T12:00:00Z"),
		arm("21", "2026-12-09T11:00:00Z"),
		arm("23", "2026-12-09T13:00:00Z"),
	)
	for _, c := range []struct {
		name       string
		list       string
		listFail   string
		deleteFail []string
		want       []string
		warn       bool
	}{
		{name: "five entries: the three oldest go, one of another runner type stays", list: five, want: []string{"11", "12", "13"}},
		{name: "three of each runner type: the oldest of each goes", list: both, want: []string{"11", "21"}},
		{name: "two entries: none go", list: list(x64("14", "2026-12-09T15:31:00Z"), x64("15", "2026-12-09T18:16:00Z"))},
		{name: "no entries", list: list()},
		{name: "one runner type's list fails: the other's still go, the step passes", list: both, listFail: "go-build-Linux-X64-", want: []string{"21"}, warn: true},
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
