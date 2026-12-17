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
// defines every rule the registry holds, each under a section named after it and with as many
// review questions as its record has.
func designCheckout(t *testing.T) string {
	t.Helper()
	reg, err := invariants.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	var page strings.Builder
	for _, inv := range reg.Invariants {
		fmt.Fprintf(&page, "<h3 id=\"s-%s\">x</h3>\n<li><span class=\"inv\">%s</span> <b>Rule.</b>%s</li>\n", inv.ID, inv.ID,
			strings.Repeat(" <b>Review question.</b> Yes?", len(inv.Review)))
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
	if err := os.MkdirAll(filepath.Join(root, registryDir), 0o755); err != nil {
		t.Fatal(err)
	}
	writeFile(t, root, designLock, "9.0.0\n")
	writeFile(t, root, "AGENTS.md", "# Rules\n\n"+beginMarker("inference-sim", true)+"\n"+endMarker+"\n")
	writeFile(t, root, ".github/pull_request_template.md", beginMarker("inference-sim", true)+"\n"+endMarker+"\n")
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
	if _, _, err := runIn(t, "render", "-root", repoRoot(t)); err == nil || !strings.Contains(err.Error(), "needs -design") {
		t.Errorf("render without -design gave %v, want a refusal naming -design", err)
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

// render refuses a registry that is not one record per rule of the design version: a rule the
// version defines with no record, and a record of a rule the version does not define, are each
// named (§13.1).
func TestRenderRefusesARegistryThatDiffersFromTheDesign(t *testing.T) {
	des := designCheckout(t)
	page := filepath.Join(des, "v9.0.0", designPage)
	full, err := os.ReadFile(page)
	if err != nil {
		t.Fatal(err)
	}
	if _, stderr, err := runIn(t, "render", "-check", "-root", repoRoot(t), "-design", des); !errors.Is(err, errCheck) {
		t.Fatalf("the stand-in design does not match the registry: %v\n%s", err, stderr)
	}
	for name, c := range map[string]struct{ page, want string }{
		"a rule with no record": {string(full) + "<h3 id=\"s-new\">x</h3>\n<li><span class=\"inv\">X999</span> <b>New.</b></li>\n", "with no registry record: X999"},
		"a record of no rule":   {strings.Replace(string(full), `<span class="inv">X24</span>`, `<span>X24</span>`, 1), "not defined in design version 9.0.0: X24"},
	} {
		writeFile(t, des, "v9.0.0/"+designPage, c.page)
		_, _, err := runIn(t, "render", "-root", repoRoot(t), "-design", des)
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: render gave %v, want an error naming %q", name, err, c.want)
		}
	}
}

// The review-questions section lists each question of a rule in the repository, with its paths
// and exclusions, or the manual label; a question for another repository is not listed.
func TestReviewQuestionsListTheirTriggers(t *testing.T) {
	reg := &invariants.Registry{Invariants: []invariants.Invariant{
		{ID: "X1", Scope: []string{"inference-sim"}, Review: []invariants.Review{
			{AppliesWhen: invariants.Trigger{Repos: []string{"inference-sim"}, Paths: []string{"sim/**"}, Exclude: []string{"sim/**/*_test.go"}}},
			{AppliesWhen: invariants.Trigger{Manual: true}},
		}},
		{ID: "X2", Scope: []string{"blis-vllm"}, Review: []invariants.Review{
			{AppliesWhen: invariants.Trigger{Repos: []string{"blis-vllm"}, Paths: []string{"engines/**"}}},
		}},
	}}
	d := design{version: "9.0.0", sections: map[string]string{"X1": "s4", "X2": "s4", "X31": "s4-1"}}
	s, err := renderAgents(reg, d, "inference-sim", true)
	if err != nil {
		t.Fatal(err)
	}
	x1 := "[X1](" + d.pageURL() + "#s4)"
	for _, want := range []string{
		"### Review questions",
		"- " + x1 + " question 1. Paths: `sim/**`, except `sim/**/*_test.go`.\n",
		"- " + x1 + " question 2. The review agent decides whether it applies, and may mark it with the label `review:X1`.\n",
	} {
		if !strings.Contains(s, want) {
			t.Errorf("block lacks %q:\n%s", want, s)
		}
	}
	if strings.Contains(s, "[X2]") {
		t.Errorf("another repository's question is listed:\n%s", s)
	}
}

// Each review question on the design page belongs to the rule defined last before it, and render
// refuses a registry whose review entries for a rule differ in number from the design's questions.
func TestReviewQuestionsAreCountedPerRule(t *testing.T) {
	defer func(n int) { minRules = n }(minRules)
	minRules = 2
	q := "<b>Review question.</b> Does it?"
	d, err := parseDesign("9.0.0", `<h3 id="s4">4</h3><li><span class="inv">X1</span> <b>A.</b> `+q+` <span class="inv">X2</span> mentioned `+q+`</li>
<li><span class="inv">X2</span> <b>B.</b></li>`)
	if err != nil {
		t.Fatal(err)
	}
	if d.questions["X1"] != 2 || d.questions["X2"] != 0 {
		t.Fatalf("questions %v, want X1:2 (a mention is not a definition)", d.questions)
	}
	if _, err := parseDesign("9.0.0", q+`<h3 id="s4">4</h3><span class="inv">X1</span> <b>A.</b><span class="inv">X2</span> <b>B.</b>`); err == nil {
		t.Error("a question before every rule was accepted")
	}
	reg := &invariants.Registry{Invariants: []invariants.Invariant{{ID: "X1", Review: make([]invariants.Review, 1)}, {ID: "X2"}}}
	if err := sameRules(reg, d); err == nil || !strings.Contains(err.Error(), "X1 (1 in the registry, 2 in the design)") {
		t.Errorf("sameRules gave %v, want the question count of X1 named", err)
	}
	reg.Invariants[0].Review = make([]invariants.Review, 2)
	if err := sameRules(reg, d); err != nil {
		t.Errorf("matching counts refused: %v", err)
	}
}

// render generates the rule links of every page for agents from design.lock (X31): a link at
// another version is rewritten, -check fails until it is, a link to a rule the version does not
// define is refused, and only .claude/skills is read under .claude.
func TestRenderGeneratesTheRuleLinksOfAgentPages(t *testing.T) {
	root, des := repoRoot(t), designCheckout(t)
	stale := "See [X13](" + designSite + "v8.0.0/" + designPage + "#s4-old).\n"
	fresh := "See [X13](" + designSite + "v9.0.0/" + designPage + "#s-X13).\n"
	for _, f := range []string{"CLAUDE.md", ".claude/skills/a/SKILL.md", ".github/agent-prompts/b.md", ".claude/worktrees/w/AGENTS.md", "docs/c.md"} {
		writeFile(t, root, f, stale)
	}
	if _, stderr, err := runIn(t, "render", "-check", "-root", root, "-design", des); !errors.Is(err, errCheck) || !strings.Contains(stderr, "CLAUDE.md does not match") {
		t.Fatalf("a stale link passed -check: %v\n%s", err, stderr)
	}
	if _, stderr, err := runIn(t, "render", "-root", root, "-design", des); err != nil {
		t.Fatalf("%v\n%s", err, stderr)
	}
	for f, want := range map[string]string{"CLAUDE.md": fresh, ".claude/skills/a/SKILL.md": fresh, ".github/agent-prompts/b.md": fresh, ".claude/worktrees/w/AGENTS.md": stale, "docs/c.md": stale} {
		if got, _ := os.ReadFile(filepath.Join(root, f)); string(got) != want {
			t.Errorf("%s = %q, want %q", f, got, want)
		}
	}
	writeFile(t, root, "CLAUDE.md", "See [X999]("+designSite+"v9.0.0/"+designPage+"#s4).\n")
	if _, _, err := runIn(t, "render", "-root", root, "-design", des); err == nil || !strings.Contains(err.Error(), "X999 is not defined") {
		t.Errorf("a link to an undefined rule gave %v", err)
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
	writeFile(t, root, "AGENTS.md", "# Rules\n\nKeep this.\n\n"+beginMarker("inference-sim", true)+"\nold\n"+endMarker+"\n\nAnd this.\n")
	if _, stderr, err := runIn(t, "render", "-root", root, "-design", des); err != nil {
		t.Fatalf("%v\n%s", err, stderr)
	}
	raw, _ := os.ReadFile(filepath.Join(root, "AGENTS.md"))
	s := string(raw)
	if !strings.HasPrefix(s, "# Rules\n\nKeep this.\n\n"+beginMarker("inference-sim", true)) || !strings.HasSuffix(s, endMarker+"\n\nAnd this.\n") || strings.Contains(s, "\nold\n") {
		t.Fatalf("render did not replace only the block:\n%s", s)
	}
	for name, body := range map[string]string{
		"repeated markers": beginMarker("inference-sim", true) + "\n" + beginMarker("inference-sim", true) + "\n" + endMarker + "\n",
		"no end marker":    beginMarker("inference-sim", true) + "\n",
		"unknown repo":     beginMarker("no-such-repo", true) + "\n" + endMarker + "\n",
		"garbled marker":   beginPrefix + "inference-sim (stale) -->\n" + endMarker + "\n",
		"no block":         "# Rules, block deleted\n",
		"old marker":       "<!-- BEGIN GENERATED: invariants (go run ./tools/invariants render; do not edit) -->\nX1 text\n<!-- END GENERATED: invariants -->\n",
	} {
		writeFile(t, root, "AGENTS.md", body)
		if _, _, err := runIn(t, "render", "-root", root, "-design", des); err == nil {
			t.Errorf("render accepted %s", name)
		}
	}
	// A root with no AGENTS.md or template at all, such as a wrong -root, is refused: there is
	// nothing to check (X16).
	empty := t.TempDir()
	writeFile(t, empty, designLock, "9.0.0\n")
	if _, _, err := runIn(t, "render", "-check", "-root", empty, "-design", des); err == nil || !strings.Contains(err.Error(), "has a generated block") {
		t.Errorf("render -check on a root with nothing to check gave %v", err)
	}
}

// render reads no file under a directory whose name starts with a dot, other than .github: a
// checkout of blis-design inside the root is not rendered.
func TestRenderSkipsDotDirectories(t *testing.T) {
	root, des := repoRoot(t), designCheckout(t)
	hidden := writeFile(t, root, ".blis-design/AGENTS.md", beginMarker("inference-sim", true)+"\nold\n"+endMarker+"\n")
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
	d := design{version: "9.0.0", sections: map[string]string{"T-1": "s4-2", "X31": "s4-1"}}
	s, err := renderAgents(reg, d, "blis-substrate", true)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(s, "### Maintainer practices") || !strings.Contains(s, "- [ ] [T-1]("+d.pageURL()+"#s4-2)\n") {
		t.Errorf("practice not in the checklist:\n%s", s)
	}
	reg.Invariants[0].Checks = nil
	if s, _ := renderAgents(reg, d, "blis-substrate", true); strings.Contains(s, "Maintainer practices") {
		t.Errorf("empty checklist rendered:\n%s", s)
	}
}

// Another repository runs this tool from inference-sim at the version it pins, so its block
// names no path of inference-sim's tree as its own and says where the tool and the registry are.
// Known-bad input (X18): a block naming inference-sim's own paths for another repository.
func TestRenderForAnotherRepositoryNamesInferenceSimsTool(t *testing.T) {
	root, des := t.TempDir(), designCheckout(t)
	writeFile(t, root, designLock, "9.0.0\n")
	writeFile(t, root, "AGENTS.md", "# Rules\n\n"+beginMarker("blis-config-search", false)+"\n"+endMarker+"\n")
	writeFile(t, root, ".github/pull_request_template.md", beginMarker("blis-config-search", false)+"\n"+endMarker+"\n")
	if _, stderr, err := runIn(t, "render", "-root", root, "-design", des); err != nil {
		t.Fatalf("%v\n%s", err, stderr)
	}
	if _, stderr, err := runIn(t, "render", "-check", "-root", root, "-design", des); err != nil {
		t.Fatalf("a fresh render does not pass its own check: %v\n%s", err, stderr)
	}
	agents, _ := os.ReadFile(filepath.Join(root, "AGENTS.md"))
	s := string(agents)
	for _, bad := range []string{"go run ./substrate/", "`substrate/"} {
		if strings.Contains(s, bad) {
			t.Errorf("blis-config-search's AGENTS.md names inference-sim's own path %q:\n%s", bad, s)
		}
	}
	for _, want := range []string{"BEGIN GENERATED: design, blis-config-search (", "inference-sim's invariant registry"} {
		if !strings.Contains(s, want) {
			t.Errorf("blis-config-search's AGENTS.md lacks %q:\n%s", want, s)
		}
	}
	// A stale block's message tells that repository how to regenerate it.
	writeFile(t, root, "AGENTS.md", strings.Replace(s, "## The design", "## Edited", 1))
	_, stderr, err := runIn(t, "render", "-check", "-root", root, "-design", des)
	if err == nil || !strings.Contains(stderr, "does not match") || strings.Contains(stderr, "go run ./substrate/") {
		t.Errorf("render -check on a stale block of another repository gave %v:\n%s", err, stderr)
	}
}
