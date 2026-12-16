package main

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/invariants"
)

// Markers delimit the generated part of a file that people also edit by hand. The begin marker
// names the repository (invariants.Repositories) whose rules the block lists. The text between
// the markers is rendered from the registry and the design; everything outside them is left
// alone.
const (
	beginPrefix = "<!-- BEGIN GENERATED: design, "
	beginSuffix = " (go run ./substrate/tools/invariants render -design <blis-design checkout>; do not edit) -->"
	endMarker   = "<!-- END GENERATED: design -->"
)

func beginMarker(repo string) string { return beginPrefix + repo + beginSuffix }

// The files render looks in for a generated block: every AGENTS.md, and every pull-request
// template.
const (
	agentsName   = "AGENTS.md"
	templateName = "pull_request_template.md"
)

// The published design (X31).
const (
	designSite = "https://inference-sim.github.io/blis-design/"
	designPage = "blis-target-design.html"
	// designLock is the file, at the repository root, that names the design version followed.
	designLock = "design.lock"
)

// minRules is the fewest rules a design page must define, as the shared X31 check requires; a
// truncated or wrong page defines fewer.
var minRules = 100

// design is one published version of the design: its version and the section that defines
// each rule.
type design struct {
	version  string
	sections map[string]string // rule id -> section anchor
}

var (
	versionRE    = regexp.MustCompile(`^\d+\.\d+\.\d+$`)
	headingRE    = regexp.MustCompile(`<h[234]\b[^>]*\bid="([^"]+)"`)
	definitionRE = regexp.MustCompile(`<span class="inv">([A-Z]+(?:-[A-Z]+)?-?\d+)</span>\s*(?:<b>|<span class="stmt">| [A-Z])`)
)

// readDesign reads the version design.lock names under root, and that version's page from a
// checkout of blis-design. A rule's section is the last heading before its first definition,
// as the shared X31 links check reads it.
func readDesign(root, checkout string) (design, error) {
	raw, err := os.ReadFile(filepath.Join(root, designLock))
	if err != nil {
		return design{}, err
	}
	v := strings.TrimSuffix(string(raw), "\n")
	if !versionRE.MatchString(v) {
		return design{}, fmt.Errorf("%s: expected one version such as 9.0.0, found %q", designLock, string(raw))
	}
	page, err := os.ReadFile(filepath.Join(checkout, "v"+v, designPage))
	if err != nil {
		return design{}, fmt.Errorf("design version %s: %w", v, err)
	}
	return parseDesign(v, string(page))
}

func parseDesign(version, page string) (design, error) {
	heads := headingRE.FindAllStringSubmatchIndex(page, -1)
	d := design{version: version, sections: map[string]string{}}
	for _, m := range definitionRE.FindAllStringSubmatchIndex(page, -1) {
		id := page[m[2]:m[3]]
		if _, seen := d.sections[id]; seen {
			continue
		}
		i := sort.Search(len(heads), func(k int) bool { return heads[k][0] > m[0] }) - 1
		if i < 0 {
			continue
		}
		d.sections[id] = page[heads[i][2]:heads[i][3]]
	}
	if len(d.sections) < minRules {
		return design{}, fmt.Errorf("design version %s: %d rules read, fewer than %d; the page is not the design", version, len(d.sections), minRules)
	}
	return d, nil
}

// pageURL is the design page of this version.
func (d design) pageURL() string { return designSite + "v" + d.version + "/" + designPage }

// link is a Markdown link from a rule's identifier to its section. A rule the version does not
// define is an error: the registry must hold only the design's rules.
func (d design) link(id string) (string, error) {
	s, ok := d.sections[id]
	if !ok {
		return "", fmt.Errorf("%s is not defined in design version %s", id, d.version)
	}
	return fmt.Sprintf("[%s](%s#%s)", id, d.pageURL(), s), nil
}

// applies reports whether an invariant concerns the repository.
func applies(inv invariants.Invariant, repo string) bool {
	for _, r := range inv.Scope {
		if r == repo {
			return true
		}
	}
	return false
}

// practices returns the maintainer-practice checks an invariant has in the repository.
func practices(inv invariants.Invariant, repo string) []invariants.Check {
	var out []invariants.Check
	for _, c := range inv.Checks {
		if c.Repo == repo && c.Runs == invariants.RunsPractice {
			out = append(out, c)
		}
	}
	return out
}

// renderAgents writes the AGENTS.md block for one repository (design §13.2): a link to the
// design version followed, and the rules no check decides there, by identifier with a link to
// each rule's section. Those are the rules an agent follows on every change (guidance), the
// maintainer practices, and the review questions.
func renderAgents(reg *invariants.Registry, d design, repo string) (string, error) {
	var b strings.Builder
	var errs []string
	link := func(id string) string {
		l, err := d.link(id)
		if err != nil {
			errs = append(errs, err.Error())
		}
		return l
	}
	b.WriteString(beginMarker(repo) + "\n")
	b.WriteString("## The design\n\n")
	fmt.Fprintf(&b, "This repository follows [BLIS design v%s](%s), the version `%s` names (X31).\n", d.version, d.pageURL(), designLock)
	b.WriteString("Each rule below applies to a change here and is not decided by a check; each links to its\n")
	b.WriteString("section of that version. The checks this repository runs for every rule are in the invariant\n")
	b.WriteString("registry, `substrate/contracts/invariants/`.\n")

	var guidance, items []string
	for _, inv := range reg.Invariants {
		if inv.Guidance && applies(inv, repo) {
			guidance = append(guidance, "- "+link(inv.ID)+"\n")
		}
		if len(practices(inv, repo)) > 0 {
			items = append(items, "- [ ] "+link(inv.ID)+"\n")
		}
	}
	if len(guidance) > 0 {
		b.WriteString("\n### Agent guidance\n\n")
		b.WriteString("Follow these on every change you write or review.\n\n")
		b.WriteString(strings.Join(guidance, ""))
	}
	if len(items) > 0 {
		b.WriteString("\n### Maintainer practices\n\n")
		b.WriteString("A maintainer with write access keeps each one for this repository as a whole and confirms\n")
		b.WriteString("it when the repository's settings change.\n\n")
		b.WriteString(strings.Join(items, ""))
	}
	if qs := reg.Questions(repo); len(qs) > 0 {
		b.WriteString("\n### Review questions\n\n")
		b.WriteString("The registry gives each rule below a review question (`go run ./substrate/tools/invariants\n")
		b.WriteString("questions`). When a pull request changes one of the paths listed, the review agent answers it\n")
		b.WriteString("yes or no in a review comment, with the files and lines that support the answer. No check\n")
		b.WriteString("waits on a question.\n\n")
		for _, q := range qs {
			fmt.Fprintf(&b, "- %s %s\n", link(q.ID), triggerText(q.ID, q.AppliesWhen))
		}
	}
	b.WriteString(endMarker + "\n")
	if len(errs) > 0 {
		return "", fmt.Errorf("%s: %s", repo, strings.Join(dedupe(errs), "; "))
	}
	return b.String(), nil
}

func dedupe(s []string) []string {
	seen := map[string]bool{}
	var out []string
	for _, x := range s {
		if !seen[x] {
			seen[x] = true
			out = append(out, x)
		}
	}
	return out
}

func triggerText(id string, t invariants.Trigger) string {
	if t.Manual {
		return "The review agent decides whether it applies, and may mark it with the label `review:" + id + "`."
	}
	s := "Paths: `" + strings.Join(t.Paths, "`, `") + "`"
	if len(t.Exclude) > 0 {
		s += ", except `" + strings.Join(t.Exclude, "`, `") + "`"
	}
	return s + "."
}

// renderTemplate writes the pull-request template for one repository. The checklist names
// the process rules a contributor keeps by hand, by identifier with a link to each.
func renderTemplate(reg *invariants.Registry, d design, repo string) (string, error) {
	var errs []string
	link := func(id string) string {
		l, err := d.link(id)
		if err != nil {
			errs = append(errs, err.Error())
		}
		return l
	}
	var b strings.Builder
	b.WriteString(beginMarker(repo) + "\n")
	fmt.Fprintf(&b, `## Summary

<!-- One to three sentences: what this pull request does and why. -->

## Change class

<!-- Exactly one (%s). A change that is both is split. -->

- [ ] Verification
- [ ] Validation

## Invariants

<!-- The identifiers this change keeps or introduces, one per line, such as "- SUB-6". CI fails
if an identifier does not exist (X14). -->

## Closes

<!-- One "Closes <owner>/<repo>#<n>" line per issue. -->

## Tests

<!-- Commands run and their results. For each behaviour change, the test that fails without
it (%s). -->

## Evidence

<!-- What %s and %s require for this change, or "Not needed: no published number moves." -->

## Depends on

<!-- Other pull requests, by URL and commit. "None" if none. -->

## Not in this pull request

<!-- What remains, and why. -->

## Checklist

`, link("DEV-12"), link("X13"), link("X13"), link("VAL-6"))
	for _, id := range checklist {
		if inv, ok := reg.Get(id); ok && applies(inv, repo) {
			b.WriteString("- [ ] " + link(id) + "\n")
		}
	}
	b.WriteString(endMarker + "\n")
	if len(errs) > 0 {
		return "", fmt.Errorf("%s template: %s", repo, strings.Join(dedupe(errs), "; "))
	}
	return b.String(), nil
}

// checklist is the process rules every pull request confirms by hand, where they apply.
var checklist = []string{"X12", "X13", "X14", "X20", "X24", "X26"}

// blockRepo returns the repository a file's generated block names, and whether the file has
// a begin marker.
func blockRepo(s string) (string, bool) {
	i := strings.Index(s, beginPrefix)
	if i < 0 {
		return "", false
	}
	rest := s[i+len(beginPrefix):]
	j := strings.Index(rest, beginSuffix)
	if j < 0 {
		return "", true
	}
	return rest[:j], true
}

// splice replaces the generated block in an existing file. It refuses a file with no block or
// with unbalanced markers.
func splice(existing, block string) (string, error) {
	b := strings.Index(existing, beginPrefix)
	e := strings.Index(existing, endMarker)
	if b < 0 || e < b || strings.Count(existing, beginPrefix) != 1 || strings.Count(existing, endMarker) != 1 ||
		!strings.HasPrefix(existing[e+len(endMarker):], "\n") {
		return "", fmt.Errorf("the generated block's markers are missing, repeated or out of order")
	}
	return existing[:b] + block + existing[e+len(endMarker)+1:], nil
}
