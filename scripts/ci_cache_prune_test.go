package scripts_test

import (
	"os"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

// #2934: cache-warm saves a new Go build cache entry per merge, keyed on the commit, and jobs
// restore by prefix (newest wins), so every older entry is dead weight the next merge supersedes.
// Left alone they fill the repository's 10 GB Actions cache quota with copies no job reads, and
// GitHub then evicts the rarely-read entries that are dear to rebuild (an oracle environment). The
// fix prunes all but the newest two per runner arch in cache-warm. For a workflow file the declared
// structure IS the behaviour, so these assertions pin the shape the fix relies on: the prune step
// is present and runs after the save, it can never fail the warm, it is scoped to this ref and arch
// and keeps exactly two, and the write permission it needs belongs to cache-warm alone while the
// workflow default stays contents: read.
func TestCacheWarmPrunesSupersededGoBuildCaches(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile("../.github/workflows/ci.yml")
	if err != nil {
		t.Fatal(err)
	}
	type step struct {
		Name            string            `yaml:"name"`
		Run             string            `yaml:"run"`
		ContinueOnError bool              `yaml:"continue-on-error"`
		Env             map[string]string `yaml:"env"`
	}
	var wf struct {
		Permissions map[string]string `yaml:"permissions"`
		Jobs        map[string]struct {
			Permissions map[string]string `yaml:"permissions"`
			Steps       []step            `yaml:"steps"`
		} `yaml:"jobs"`
	}
	if err := yaml.Unmarshal(raw, &wf); err != nil {
		t.Fatal(err)
	}

	// The workflow default stays read-only; the cache write is not granted workflow-wide.
	if got := wf.Permissions["contents"]; got != "read" {
		t.Errorf("workflow default permissions contents = %q, want \"read\"", got)
	}
	if _, ok := wf.Permissions["actions"]; ok {
		t.Error("the workflow default must not grant actions; only cache-warm may")
	}

	// The actions: write this change adds belongs to cache-warm alone (acceptance of #2934).
	// Other pre-existing write grants (e.g. nightly-report's issues: write) are not its concern.
	for name, job := range wf.Jobs {
		if name == "cache-warm" {
			continue
		}
		if job.Permissions["actions"] == "write" {
			t.Errorf("job %q grants actions: write; only cache-warm may (the cache prune is its alone, #2934)", name)
		}
	}

	cw, ok := wf.Jobs["cache-warm"]
	if !ok {
		t.Fatal("job cache-warm missing from ci.yml")
	}
	if got := cw.Permissions["actions"]; got != "write" {
		t.Errorf("cache-warm permissions actions = %q, want \"write\" (to delete superseded caches)", got)
	}
	if got := cw.Permissions["contents"]; got != "read" {
		t.Errorf("cache-warm permissions contents = %q, want \"read\" (it still checks out code)", got)
	}

	// The prune step exists, runs after the save, and can never fail the warm.
	save, prune := -1, -1
	var p step
	for i, s := range cw.Steps {
		switch s.Name {
		case "Save the cache":
			save = i
		case "Prune superseded Go build caches":
			prune = i
			p = s
		}
	}
	if save == -1 {
		t.Fatal(`cache-warm has no "Save the cache" step`)
	}
	if prune == -1 {
		t.Fatal(`cache-warm has no "Prune superseded Go build caches" step (#2934)`)
	}
	if prune < save {
		t.Error("the prune step runs before the save; it must prune the entries the save supersedes")
	}
	if !p.ContinueOnError {
		t.Error("the prune step must set continue-on-error: true so a prune failure never fails the warm")
	}

	// Scoped to this ref and this runner arch, so a run prunes only the entries it owns.
	if got := p.Env["PREFIX"]; got != "go-build-${{ runner.os }}-${{ runner.arch }}-" {
		t.Errorf("prune PREFIX = %q, want the per-arch go-build key prefix", got)
	}
	if got := p.Env["REF"]; got != "${{ github.ref }}" {
		t.Errorf("prune REF = %q, want \"${{ github.ref }}\" so it prunes only this ref's caches", got)
	}

	// The script keeps the newest two, deletes the rest by id, surfaces a failure through
	// best_effort (a visible warning, not a silent echo), and exits 0 on a handled failure.
	for _, want := range []string{
		"sort_by(.created_at) | reverse | .[2:]", // newest first, keep two, the rest are pruned
		"actions/caches/$id",                     // the DELETE-by-id endpoint
		"-X DELETE",                              // a delete, not a read
		"source scripts/lib-best-effort.sh",      // the repo's tolerated-failure helper
		"best_effort ",                           // a persistent prune failure is surfaced, not silent
		"exit 0",                                 // a handled failure leaves entries for the next merge
	} {
		if !strings.Contains(p.Run, want) {
			t.Errorf("the prune step's script does not contain %q", want)
		}
	}
}
