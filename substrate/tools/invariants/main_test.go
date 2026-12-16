package main

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/invariants"
)

func runIn(t *testing.T, args ...string) (string, string, error) {
	t.Helper()
	var out, errb bytes.Buffer
	err := run(args, &out, &errb)
	return out.String(), errb.String(), err
}

func writeFile(t *testing.T, dir, name, content string) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

// designCheckout writes a stand-in blis-design checkout holding version 9.0.0, whose page
// defines every rule the registry holds, each under a section named after it.
func designCheckout(t *testing.T) string {
	t.Helper()
	reg, err := invariants.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	var page strings.Builder
	for _, inv := range reg.Invariants {
		fmt.Fprintf(&page, "<h3 id=\"s-%s\">x</h3>\n<li><span class=\"inv\">%s</span> <b>Rule.</b></li>\n", inv.ID, inv.ID)
	}
	dir := t.TempDir()
	writeFile(t, dir, "v9.0.0/"+designPage, page.String())
	return dir
}

// repoRoot writes a repository root with design.lock, an AGENTS.md and a pull-request
// template, each with an empty generated block.
func repoRoot(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	writeFile(t, root, designLock, "9.0.0\n")
	writeFile(t, root, "AGENTS.md", "# Rules\n\n"+beginMarker("inference-sim")+"\n"+endMarker+"\n")
	writeFile(t, root, ".github/pull_request_template.md", beginMarker("inference-sim")+"\n"+endMarker+"\n")
	return root
}

// render writes a block that links the design version and each listed rule to its section,
// and its own output passes -check. Known-bad input (X18): a hand-edited copy fails -check.
func TestRenderCheckFailsOnAHandEditedCopy(t *testing.T) {
	root, des := repoRoot(t), designCheckout(t)
	if _, stderr, err := runIn(t, "render", "-root", root, "-design", des); err != nil {
		t.Fatalf("%v\n%s", err, stderr)
	}
	if _, stderr, err := runIn(t, "render", "-check", "-root", root, "-design", des); err != nil {
		t.Fatalf("a fresh render does not pass its own check: %v\n%s", err, stderr)
	}
	agents, _ := os.ReadFile(filepath.Join(root, "AGENTS.md"))
	page := designSite + "v9.0.0/" + designPage
	for _, want := range []string{"[BLIS design v9.0.0](" + page + ")", "[X24](" + page + "#s-X24)"} {
		if !strings.Contains(string(agents), want) {
			t.Errorf("AGENTS.md lacks %q:\n%s", want, agents)
		}
	}
	tpl := filepath.Join(root, ".github/pull_request_template.md")
	raw, _ := os.ReadFile(tpl)
	if !bytes.Contains(raw, []byte("- [ ] [X13]("+page+"#s-X13)")) {
		t.Fatalf("the template's checklist does not link X13:\n%s", raw)
	}
	if err := os.WriteFile(tpl, bytes.Replace(raw, []byte("- [ ] [X13]"), []byte("- [ ] X13 (optional)"), 1), 0o644); err != nil {
		t.Fatal(err)
	}
	_, stderr, err := runIn(t, "render", "-check", "-root", root, "-design", des)
	if !errors.Is(err, errCheck) || !strings.Contains(stderr, "pull_request_template.md does not match") {
		t.Fatalf("a hand-edited template passed: err=%v stderr=%s", err, stderr)
	}
}

// render refuses a design.lock that is not one version, a version the checkout does not hold,
// a missing -design, and a rule the version does not define.
func TestRenderRefusesABadDesign(t *testing.T) {
	des := designCheckout(t)
	for name, lock := range map[string]string{"v prefix": "v9.0.0\n", "two lines": "9.0.0\n9.0.1\n", "unpublished": "9.9.9\n"} {
		root := repoRoot(t)
		writeFile(t, root, designLock, lock)
		if _, _, err := runIn(t, "render", "-root", root, "-design", des); err == nil || errors.Is(err, errCheck) {
			t.Errorf("%s: render accepted design.lock %q: %v", name, lock, err)
		}
	}
	if _, _, err := runIn(t, "render", "-root", repoRoot(t)); err == nil {
		t.Error("render ran without -design")
	}
	defer func(n int) { minRules = n }(minRules)
	minRules = 1
	d, err := parseDesign("9.0.0", `<h3 id="s1">1</h3><span class="inv">X1</span> <b>A.</b>`)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := d.link("X2"); err == nil {
		t.Error("a link to a rule the version does not define was made")
	}
	if _, err := parseDesign("9.0.0", "<p>nothing</p>"); err == nil {
		t.Error("a page with no rule was accepted")
	}
}

// A rule's section is the heading before its first definition; a later mention is ignored.
func TestParseDesignFindsEachRulesSection(t *testing.T) {
	defer func(n int) { minRules = n }(minRules)
	minRules = 2
	page := `<h2 id="s4">4</h2><h3 id="s4-1">4.1</h3>
<li><span class="inv">X1</span> <b>Title.</b></li>
<li><span class="inv">SUB-6</span> <span class="stmt">Text.</span></li>
<h3 id="appA">A</h3><td><span class="inv">X1</span> Again</td>`
	d, err := parseDesign("9.0.0", page)
	if err != nil {
		t.Fatal(err)
	}
	if d.sections["X1"] != "s4-1" || d.sections["SUB-6"] != "s4-1" || len(d.sections) != 2 {
		t.Fatalf("sections %v", d.sections)
	}
	// Known-bad input: a page with fewer rules than the floor, such as a truncated one.
	minRules = 3
	if _, err := parseDesign("9.0.0", page); err == nil {
		t.Error("a page with fewer than minRules rules was accepted")
	}
}

// render keeps the hand-written part of AGENTS.md and replaces only the generated block.
func TestRenderKeepsHandWrittenText(t *testing.T) {
	root, des := repoRoot(t), designCheckout(t)
	writeFile(t, root, "AGENTS.md", "# Rules\n\nKeep this.\n\n"+beginMarker("inference-sim")+"\nold\n"+endMarker+"\n\nAnd this.\n")
	if _, stderr, err := runIn(t, "render", "-root", root, "-design", des); err != nil {
		t.Fatalf("%v\n%s", err, stderr)
	}
	raw, _ := os.ReadFile(filepath.Join(root, "AGENTS.md"))
	s := string(raw)
	if !strings.HasPrefix(s, "# Rules\n\nKeep this.\n\n"+beginMarker("inference-sim")) || !strings.HasSuffix(s, endMarker+"\n\nAnd this.\n") || strings.Contains(s, "\nold\n") {
		t.Fatalf("render did not replace only the block:\n%s", s)
	}
	for name, body := range map[string]string{
		"repeated markers": beginMarker("inference-sim") + "\n" + beginMarker("inference-sim") + "\n" + endMarker + "\n",
		"no end marker":    beginMarker("inference-sim") + "\n",
		"unknown repo":     beginMarker("no-such-repo") + "\n" + endMarker + "\n",
		"garbled marker":   beginPrefix + "inference-sim (stale) -->\n" + endMarker + "\n",
		"no block":         "# Rules, block deleted\n",
		"old marker":       "<!-- BEGIN GENERATED: invariants (go run ./tools/invariants render; do not edit) -->\nX1 text\n<!-- END GENERATED: invariants -->\n",
	} {
		writeFile(t, root, "AGENTS.md", body)
		if _, _, err := runIn(t, "render", "-root", root, "-design", des); err == nil {
			t.Errorf("render accepted %s", name)
		}
	}
	// A root with no generated block at all is refused: there is nothing to check (X16).
	empty := t.TempDir()
	writeFile(t, empty, designLock, "9.0.0\n")
	writeFile(t, empty, "AGENTS.md", "# No block\n")
	if _, _, err := runIn(t, "render", "-check", "-root", empty, "-design", des); err == nil {
		t.Error("render -check passed with no generated block to check")
	}
}

// render reads no file under a directory whose name starts with a dot, other than .github: a
// checkout of blis-design inside the root is not rendered.
func TestRenderSkipsDotDirectories(t *testing.T) {
	root, des := repoRoot(t), designCheckout(t)
	hidden := writeFile(t, root, ".blis-design/AGENTS.md", beginMarker("inference-sim")+"\nold\n"+endMarker+"\n")
	if _, stderr, err := runIn(t, "render", "-root", root, "-design", des); err != nil {
		t.Fatalf("%v\n%s", err, stderr)
	}
	if raw, _ := os.ReadFile(hidden); !strings.Contains(string(raw), "\nold\n") {
		t.Errorf("render rewrote a file under .blis-design:\n%s", raw)
	}
}

// X14: every invariant a pull request cites exists. Known-bad inputs: a body citing an
// identifier the registry does not hold, a body with no Invariants section, and one whose
// section cites nothing.
func TestCitedRefusesUnknownIdentifiers(t *testing.T) {
	dir := t.TempDir()
	good := writeFile(t, dir, "good.md", "## Summary\n\nX99 is not cited here.\n\n## Invariants\n\n<!-- e.g. SUB-99 -->\n- X14\n- SUB-6, LIF-2\n- T-A1\n\n## Tests\n")
	out, stderr, err := runIn(t, "cited", "-body", good)
	if err != nil {
		t.Fatalf("%v\n%s", err, stderr)
	}
	for _, want := range []string{"X14\tnew", "SUB-6\tnew", "LIF-2\tpartial", "T-A1\tnew"} {
		if !strings.Contains(out, want) {
			t.Errorf("output lacks %q:\n%s", want, out)
		}
	}
	for name, body := range map[string]string{
		"unknown":    "## Invariants\n\n- SUB-99\n",
		"no section": "## Summary\n\n- SUB-6\n",
		"empty":      "## Invariants\n\n<!-- SUB-6 -->\n\n## Tests\n",
	} {
		p := writeFile(t, dir, name+".md", body)
		if _, _, err := runIn(t, "cited", "-body", p); !errors.Is(err, errCheck) {
			t.Errorf("%s: cited passed, err=%v", name, err)
		}
	}
}

// The review-question automation: a change to a path a question lists adds the question;
// an excluded path or another repository's path does not.
func TestQuestionsMatchChangedPaths(t *testing.T) {
	dir := t.TempDir()
	changed := writeFile(t, dir, "changed.txt", "kernel/new.go\nkernel/new_test.go\nREADME.md\n")
	out, _, err := runIn(t, "questions", "-repo", "blis-substrate", "-changed", changed)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, "**X2**") || !strings.Contains(out, "`kernel/new.go`") || strings.Contains(out, "new_test.go") {
		t.Fatalf("the X2 question was not added for kernel/new.go alone:\n%s", out)
	}
	if strings.Count(out, "- [ ]") != 1 {
		t.Errorf("expected one question, got:\n%s", out)
	}
	none := writeFile(t, dir, "none.txt", "kernel/new_test.go\n")
	if out, _, _ := runIn(t, "questions", "-repo", "blis-substrate", "-changed", none); out != "" {
		t.Errorf("a test-only change added questions:\n%s", out)
	}
	vllm := writeFile(t, dir, "vllm.txt", "oracle/mocks.json\n")
	if out, _, _ := runIn(t, "questions", "-repo", "blis-vllm", "-changed", vllm); !strings.Contains(out, "**X5**") {
		t.Errorf("a manifest change in blis-vllm did not add X5's question:\n%s", out)
	}
	// X3's section asks two questions; the second is the one with paths in inference-sim.
	sim := writeFile(t, dir, "sim.txt", "sim/request.go\n")
	if out, _, _ := runIn(t, "questions", "-repo", "inference-sim", "-changed", sim); !strings.Contains(out, "**X3** X3's review question 2 in the design") {
		t.Errorf("a simulator change did not add X3's second question:\n%s", out)
	}
}

// A practice appears in the maintainer checklist, and a repository with no practice has no
// maintainer section.
func TestAPracticeIsListedInTheMaintainerChecklist(t *testing.T) {
	reg := &invariants.Registry{Invariants: []invariants.Invariant{{
		ID: "T-1", Scope: []string{"blis-substrate"}, Status: "new",
		Checks: []invariants.Check{{Repo: "blis-substrate", Check: "Tags are protected", Runs: invariants.RunsPractice, Status: "ci"}},
	}}}
	d := design{version: "9.0.0", sections: map[string]string{"T-1": "s4-2"}}
	s, err := renderAgents(reg, d, "blis-substrate")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(s, "### Maintainer practices") || !strings.Contains(s, "- [ ] [T-1]("+d.pageURL()+"#s4-2)\n") {
		t.Errorf("practice not in the checklist:\n%s", s)
	}
	reg.Invariants[0].Checks = nil
	if s, _ := renderAgents(reg, d, "blis-substrate"); strings.Contains(s, "Maintainer practices") {
		t.Errorf("empty checklist rendered:\n%s", s)
	}
}
