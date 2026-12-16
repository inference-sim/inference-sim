package scripts_test

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

// An edit of a pull request's title or body starts no CI run. The ruleset reads the newest CI run
// on the head commit, so a run that skips every job leaves the required checks "expected" and
// blocks the merge (#2261). A retarget is also an edit: ci-retarget.yml dispatches CI for it on a
// same-repository head; a fork's pull request needs a push, or a close and reopen.
// No check reads the text of a pull request or runs on a schedule (design §4.2): blis.yml,
// private-names.yml and golden-change.yml do not run on an edit either, and none of the four
// reads the title or the body.

// headRepo is the head repository of the pull request (empty: this repository); baseChanged
// says whether an edit changed the base.
type ghEvent struct {
	action      string
	headRepo    string
	baseChanged bool
	// names overrides the value of a name for an event other than a pull request's (a merge group).
	names map[string]string
}

var (
	eventPush = ghEvent{action: "synchronize"}
	eventEdit = ghEvent{action: "edited"}
)

type wfJob struct {
	Name    string            `yaml:"name"`
	If      string            `yaml:"if"`
	Outputs map[string]string `yaml:"outputs"`
}

type wfFile struct {
	On   map[string]any   `yaml:"on"`
	Jobs map[string]wfJob `yaml:"jobs"`
}

func readWf(t *testing.T, text string) wfFile {
	t.Helper()
	var w wfFile
	if err := yaml.Unmarshal([]byte(text), &w); err != nil {
		t.Fatal(err)
	}
	return w
}

// evalExpr evaluates the ${{ }} expressions of s for the event, over the few names the workflows
// use here: github.event.action, github.event.pull_request.number, github.repository,
// github.event.pull_request.head.repo.full_name, github.event.changes.base,
// github.ref, always(), strings, ==, !=, &&, ||, ! and parentheses.
func evalExpr(t *testing.T, s string, ev ghEvent) string {
	t.Helper()
	re := regexp.MustCompile(`\$\{\{(.*?)\}\}`)
	return re.ReplaceAllStringFunc(s, func(m string) string {
		p := &editExprParser{t: t, ev: ev, src: strings.TrimSpace(m[3 : len(m)-2])}
		v := p.or()
		p.skip()
		if p.i != len(p.src) {
			t.Fatalf("cannot evaluate %q (stopped at %d)", m, p.i)
		}
		return v
	})
}

type editExprParser struct {
	t   *testing.T
	ev  ghEvent
	src string
	i   int
}

func editTruthy(v string) bool { return v != "" && v != "false" && v != "0" }
func (p *editExprParser) skip() {
	for p.i < len(p.src) && p.src[p.i] == ' ' {
		p.i++
	}
}
func (p *editExprParser) eat(tok string) bool {
	p.skip()
	if strings.HasPrefix(p.src[p.i:], tok) {
		p.i += len(tok)
		return true
	}
	return false
}
func (p *editExprParser) or() string {
	v := p.and()
	for p.eat("||") {
		r := p.and()
		if !editTruthy(v) {
			v = r
		}
	}
	return v
}
func (p *editExprParser) and() string {
	v := p.cmp()
	for p.eat("&&") {
		r := p.cmp()
		if editTruthy(v) {
			v = r
		}
	}
	return v
}
func (p *editExprParser) cmp() string {
	v := p.unary()
	for {
		switch {
		case p.eat("!="):
			v = fmt.Sprint(v != p.unary())
		case p.eat("=="):
			v = fmt.Sprint(v == p.unary())
		default:
			return v
		}
	}
}
func (p *editExprParser) unary() string {
	p.skip()
	if p.i < len(p.src) && p.src[p.i] == '!' && !strings.HasPrefix(p.src[p.i:], "!=") {
		p.i++
		return fmt.Sprint(!editTruthy(p.unary()))
	}
	if p.eat("(") {
		v := p.or()
		if !p.eat(")") {
			p.t.Fatalf("missing ) in %q", p.src)
		}
		return v
	}
	if p.i < len(p.src) && p.src[p.i] == '\'' {
		j := strings.IndexByte(p.src[p.i+1:], '\'')
		v := p.src[p.i+1 : p.i+1+j]
		p.i += j + 2
		return v
	}
	rest := p.src[p.i:]
	n := 0
	for n < len(rest) && (rest[n] == '.' || rest[n] == '_' || rest[n] == '(' || rest[n] == ')' || rest[n] >= 'a' && rest[n] <= 'z' || rest[n] >= 'A' && rest[n] <= 'Z' || rest[n] >= '0' && rest[n] <= '9') {
		if rest[n] == ')' && !strings.HasSuffix(rest[:n], "(") {
			break
		}
		n++
	}
	name := rest[:n]
	p.i += n
	if v, ok := p.ev.names[name]; ok {
		return v
	}
	switch name {
	case "github.event.action":
		return p.ev.action
	case "github.event.pull_request.number":
		return "7"
	case "github.repository":
		return "inference-sim/inference-sim"
	case "github.event.pull_request.head.repo.full_name":
		if p.ev.headRepo != "" {
			return p.ev.headRepo
		}
		return "inference-sim/inference-sim"
	case "github.event.changes.base":
		if p.ev.baseChanged {
			return "{ref: {from: main}}"
		}
		return ""
	case "github.ref":
		return "refs/pull/7/merge"
	case "github.event_name":
		return "pull_request"
	case "always()":
		return "true"
	case "cancelled()":
		return "false"
	case "github.run_id":
		return "100"
	case "inputs.save_cache", "github.event.inputs.save_cache":
		return ""
	}
	if strings.HasPrefix(name, "needs.") && strings.Contains(name, ".outputs.") {
		return "true" // a selection output of a job that ran: every group on
	}
	p.t.Fatalf("unknown name %q in %q", name, p.src)
	return ""
}

// The jobs branch protection reads. Each reports one fixed name on every event.
var requiredNamed = map[string][]string{
	"ci.yml": {"build", "lint", "test-workload-cmd"},
}

func editCIFindings(t *testing.T, files map[string]string) []string {
	t.Helper()
	var bad []string
	add := func(f, s string) { bad = append(bad, f+": "+s) }
	for _, f := range []string{"ci.yml", "blis.yml", "private-names.yml", "golden-change.yml"} {
		w := readWf(t, files[f])
		if _, ok := w.On["schedule"]; ok && f == "blis.yml" {
			add(f, "runs on a schedule; no BLIS check does (design §4.2)")
		}
		for _, line := range strings.Split(files[f], "\n") {
			if strings.HasPrefix(strings.TrimSpace(line), "#") {
				continue
			}
			if strings.Contains(line, "github.event.pull_request.body") || strings.Contains(line, "github.event.pull_request.title") {
				add(f, "reads the title or body of the pull request: "+strings.TrimSpace(line))
			}
		}
		pr, _ := w.On["pull_request"].(map[string]any)
		types, _ := pr["types"].([]any)
		if slices.Contains(types, any("edited")) {
			add(f, "runs for an edited pull request; that run is the newest on the head commit and reports no required check (#2261)")
		}
		for _, id := range requiredNamed[f] {
			j, ok := w.Jobs[id]
			if !ok {
				add(f, "has no job "+id)
				continue
			}
			name := j.Name
			if name == "" {
				name = id
			}
			if evalExpr(t, name, eventEdit) != evalExpr(t, name, eventPush) {
				add(f, "job "+id+" has a name that depends on the event, so the ruleset may not find the required name")
			}
		}
	}
	return bad
}

func editCIFiles(t *testing.T) map[string]string {
	t.Helper()
	m := map[string]string{}
	for _, f := range []string{"ci.yml", "blis.yml", "private-names.yml", "golden-change.yml"} {
		b, err := os.ReadFile(filepath.Join("..", ".github", "workflows", f))
		if err != nil {
			t.Fatal(err)
		}
		m[f] = string(b)
	}
	return m
}

func TestAnEditOfThePullRequestTextStartsNoCIRun(t *testing.T) {
	t.Parallel()
	files := editCIFiles(t)
	if bad := editCIFindings(t, files); len(bad) > 0 {
		t.Fatalf("findings:\n%s", strings.Join(bad, "\n"))
	}
	mutate := func(file, old, new string) map[string]string {
		m := map[string]string{}
		for k, v := range files {
			m[k] = v
		}
		if !strings.Contains(m[file], old) {
			t.Fatalf("%s: %q not found", file, old)
		}
		m[file] = strings.Replace(m[file], old, new, 1)
		return m
	}
	has := func(t *testing.T, m map[string]string, want string) {
		t.Helper()
		if got := strings.Join(editCIFindings(t, m), "\n"); !strings.Contains(got, want) {
			t.Errorf("no finding contains %q; got:\n%s", want, got)
		}
	}
	t.Run("ci.yml runs on an edit", func(t *testing.T) {
		t.Parallel()
		has(t, mutate("ci.yml", "types: [opened, synchronize, reopened, ready_for_review]", "types: [opened, edited, synchronize, reopened, ready_for_review]"), "runs for an edited pull request")
	})
	t.Run("a required check changes its name on an edit", func(t *testing.T) {
		t.Parallel()
		has(t, mutate("ci.yml", `name: "lint"`, `name: "lint${{ github.event.action == 'edited' && ' (edit)' || '' }}"`), "job lint has a name that depends on the event")
	})
	t.Run("a text check runs on an edit", func(t *testing.T) {
		t.Parallel()
		has(t, mutate("private-names.yml", "[opened, synchronize, reopened]", "[opened, edited, synchronize, reopened]"), "private-names.yml: runs for an edited pull request")
		has(t, mutate("golden-change.yml", "[opened, synchronize, reopened]", "[opened, edited, synchronize, reopened]"), "golden-change.yml: runs for an edited pull request")
		has(t, mutate("blis.yml", "[opened, synchronize, reopened, ready_for_review]", "[opened, edited, synchronize, reopened, ready_for_review]"), "blis.yml: runs for an edited pull request")
	})
	t.Run("a check reads the body or the title", func(t *testing.T) {
		t.Parallel()
		has(t, mutate("golden-change.yml", "          BASE:", "          BODY: ${{ github.event.pull_request.body }}\n          BASE:"), "golden-change.yml: reads the title or body")
		has(t, mutate("private-names.yml", "          BASE:", "          TITLE: ${{ github.event.pull_request.title }}\n          BASE:"), "private-names.yml: reads the title or body")
	})
	t.Run("blis.yml runs on a schedule", func(t *testing.T) {
		t.Parallel()
		has(t, mutate("blis.yml", "  pull_request:\n", "  schedule:\n    - cron: \"17 5 * * *\"\n  pull_request:\n"), "blis.yml: runs on a schedule")
	})
}

// A draft defers its heavy CI and leaves `required` RED so it cannot be merged (full rationale in
// ci.yml's concurrency comment). These assert the triggers that make that work: ci.yml runs on
// ready_for_review (so marking a draft ready first runs the full suite on its head), and
// ci-retarget.yml does NOT (or the head would get two runs); ci-retarget still dispatches ci.yml
// for a retarget (an edited event that changed the base) on a same-repository head.

func onTypes(t *testing.T, text, event string) []any {
	t.Helper()
	var w struct {
		On map[string]any `yaml:"on"`
	}
	if err := yaml.Unmarshal([]byte(text), &w); err != nil {
		t.Fatal(err)
	}
	ev, _ := w.On[event].(map[string]any)
	types, _ := ev["types"].([]any)
	return types
}

func readyFiles(t *testing.T) map[string]string {
	t.Helper()
	m := map[string]string{}
	for _, f := range []string{"ci.yml", "ci-retarget.yml"} {
		b, err := os.ReadFile(filepath.Join("..", ".github", "workflows", f))
		if err != nil {
			t.Fatal(err)
		}
		m[f] = string(b)
	}
	return m
}

func readyFindings(t *testing.T, files map[string]string) []string {
	t.Helper()
	var bad []string
	// ci.yml runs on ready_for_review (that is what first runs the full suite once a draft is made
	// ready); ci-retarget.yml must not, or the head gets two runs.
	if !slices.Contains(onTypes(t, files["ci.yml"], "pull_request"), any("ready_for_review")) {
		bad = append(bad, "ci.yml: does not run on ready_for_review, so marking a draft ready runs no full CI on its head")
	}
	if slices.Contains(onTypes(t, files["ci-retarget.yml"], "pull_request"), any("ready_for_review")) {
		bad = append(bad, "ci-retarget.yml: runs on ready_for_review, which double-runs a head ci.yml already covers")
	}
	// A draft must leave `required` red: the changes job defers it (no groups) and the required job
	// fails on a draft. Without either, a draft's required checks would be green with nothing run and
	// the PR mergeable the moment it is made ready (#2261). Both decisions read the PR's LIVE draft
	// (the changes job queries it; the required job reads needs.changes.outputs.draft), not the frozen
	// event payload, so a draft-era run that is re-run or reordered after the PR is readied paints the
	// head green via the real matrix instead of repainting it red with nothing to clear it (#3005).
	// The draft branch of the changes step is the one that must emit no groups: other branches
	// (a queue or push run that reuses a green run, #3030) also call ci-changes.sh --none.
	draft := ""
	if i := strings.Index(files["ci.yml"], `elif [ "$live_draft" = "true" ]; then`); i >= 0 {
		draft = files["ci.yml"][i:]
		if j := strings.Index(draft, "\n            else\n"); j >= 0 {
			draft = draft[:j]
		}
	}
	if !strings.Contains(draft, "ci-changes.sh --none") {
		bad = append(bad, "ci.yml: the changes job does not defer a draft (no `ci-changes.sh --none` in its draft branch)")
	}
	if !strings.Contains(files["ci.yml"], `needs.changes.outputs.draft == 'true'`) {
		bad = append(bad, "ci.yml: the required job's draft guard is not keyed on the live draft (needs.changes.outputs.draft), so a stale draft-era run can repaint a readied head red (#3005)")
	}
	if !strings.Contains(files["ci.yml"], `pulls/$PR_NUMBER" --jq '.draft'`) {
		bad = append(bad, "ci.yml: the changes job does not read the PR's live draft state (no `gh api .../pulls/$PR_NUMBER --jq .draft`), so the defer and red decisions trust the frozen event payload (#3005)")
	}
	// The live value must actually flow from the groups step to the required job: the step writes it
	// to $GITHUB_OUTPUT and the changes job exports it. Break either link and needs.changes.outputs.draft
	// is empty, so the required guard never fires while the changes job still defers the matrix — a
	// draft's `required` then goes green with nothing run (#2261). The string checks above do not catch
	// this, so assert both links (jgchn/claude review of #3053).
	if got := readWf(t, files["ci.yml"]).Jobs["changes"].Outputs["draft"]; got != "${{ steps.groups.outputs.draft }}" {
		bad = append(bad, fmt.Sprintf("ci.yml: the changes job does not export the live draft as `draft` (got %q), so needs.changes.outputs.draft is empty and the required guard never fires (#2261)", got))
	}
	if !strings.Contains(files["ci.yml"], `echo "draft=$live_draft" >> "$GITHUB_OUTPUT"`) {
		bad = append(bad, "ci.yml: the changes groups step does not write the live draft to $GITHUB_OUTPUT, so needs.changes.outputs.draft is empty and the required guard never fires (#2261)")
	}
	job := readWf(t, files["ci-retarget.yml"]).Jobs["dispatch-ci"]
	for _, c := range []struct {
		ev   ghEvent
		want bool
		what string
	}{
		{ghEvent{action: "edited", baseChanged: true}, true, "a retarget"},
		{ghEvent{action: "edited"}, false, "an edit of the title or body"},
		{ghEvent{action: "edited", baseChanged: true, headRepo: "someone/fork"}, false, "a fork's retarget"},
	} {
		if got := editTruthy(evalExpr(t, job.If, c.ev)); got != c.want {
			bad = append(bad, fmt.Sprintf("ci-retarget.yml: dispatch-ci runs=%v for %s, want %v", got, c.what, c.want))
		}
	}
	return bad
}

func TestADraftDefersCIUntilReady(t *testing.T) {
	t.Parallel()
	files := readyFiles(t)
	if bad := readyFindings(t, files); len(bad) > 0 {
		t.Fatalf("findings:\n%s", strings.Join(bad, "\n"))
	}
	mutate := func(file, old, new string) map[string]string {
		m := map[string]string{}
		for k, v := range files {
			m[k] = v
		}
		if !strings.Contains(m[file], old) {
			t.Fatalf("%s: %q not found", file, old)
		}
		m[file] = strings.Replace(m[file], old, new, 1)
		return m
	}
	has := func(t *testing.T, m map[string]string, want string) {
		t.Helper()
		if got := strings.Join(readyFindings(t, m), "\n"); !strings.Contains(got, want) {
			t.Errorf("no finding contains %q; got:\n%s", want, got)
		}
	}
	t.Run("ci.yml stops running on ready", func(t *testing.T) {
		t.Parallel()
		has(t, mutate("ci.yml", "types: [opened, synchronize, reopened, ready_for_review]", "types: [opened, synchronize, reopened]"), "ci.yml: does not run on ready_for_review")
	})
	t.Run("ci-retarget.yml also runs on ready", func(t *testing.T) {
		t.Parallel()
		has(t, mutate("ci-retarget.yml", "types: [edited]", "types: [edited, ready_for_review]"), "ci-retarget.yml: runs on ready_for_review")
	})
	t.Run("the changes job stops deferring a draft", func(t *testing.T) {
		t.Parallel()
		has(t, mutate("ci.yml", "ci-changes.sh --none", "ci-changes.sh"), "the changes job does not defer a draft")
	})
	t.Run("the required job drops its draft guard", func(t *testing.T) {
		t.Parallel()
		has(t, mutate("ci.yml", `needs.changes.outputs.draft == 'true'`, "false"), "draft guard is not keyed on the live draft")
	})
	t.Run("the required guard reverts to the frozen event payload", func(t *testing.T) {
		t.Parallel()
		has(t, mutate("ci.yml", `needs.changes.outputs.draft == 'true'`, "github.event.pull_request.draft == true"), "draft guard is not keyed on the live draft")
	})
	t.Run("the changes job stops reading the live draft", func(t *testing.T) {
		t.Parallel()
		has(t, mutate("ci.yml", `pulls/$PR_NUMBER" --jq '.draft'`, `pulls/$PR_NUMBER" --jq '.number'`), "does not read the PR's live draft state")
	})
	t.Run("the changes defer branch reverts to the frozen payload", func(t *testing.T) {
		t.Parallel()
		has(t, mutate("ci.yml", `elif [ "$live_draft" = "true" ]; then`, `elif [ "${DRAFT:-}" = "true" ]; then`), "does not defer a draft")
	})
	t.Run("the changes job stops exporting the live draft output", func(t *testing.T) {
		t.Parallel()
		has(t, mutate("ci.yml", "draft: ${{ steps.groups.outputs.draft }}", "draft: ${{ steps.groups.outputs.vllm }}"), "does not export the live draft")
	})
	t.Run("the groups step stops writing the draft output", func(t *testing.T) {
		t.Parallel()
		has(t, mutate("ci.yml", `echo "draft=$live_draft" >> "$GITHUB_OUTPUT"`, `echo "ignored=$live_draft" >> "$GITHUB_OUTPUT"`), "does not write the live draft")
	})
	t.Run("the dispatch runs for a fork retarget", func(t *testing.T) {
		t.Parallel()
		has(t, mutate("ci-retarget.yml", " && github.event.pull_request.head.repo.full_name == github.repository", ""), "a fork's retarget, want false")
	})
}

// dispatchScript runs the dispatch step of ci-retarget.yml with a fake gh that answers the pull
// request's current head, and reports whether it dispatched ci.yml. The step must succeed.
func dispatchScript(t *testing.T, tip string) (bool, string) {
	t.Helper()
	got, out, err := runDispatch(t, fakeGH{tip: tip})
	if err != nil {
		t.Fatalf("the dispatch step failed: %v\n%s", err, out)
	}
	return got, out
}

// fakeGH sets what the fake gh answers. fail makes the head query exit non-zero, as on a rate limit
// or a 5xx.
type fakeGH struct {
	tip  string
	fail bool
}

// runDispatch runs the dispatch step with the fake gh and returns whether it dispatched ci.yml, its
// output and its exit error.
func runDispatch(t *testing.T, f fakeGH) (bool, string, error) {
	t.Helper()
	needJQ(t)
	var w struct {
		Jobs map[string]struct {
			Steps []struct {
				Name string `yaml:"name"`
				Run  string `yaml:"run"`
			} `yaml:"steps"`
		} `yaml:"jobs"`
	}
	b, err := os.ReadFile(filepath.Join("..", ".github", "workflows", "ci-retarget.yml"))
	if err != nil {
		t.Fatal(err)
	}
	if err := yaml.Unmarshal(b, &w); err != nil {
		t.Fatal(err)
	}
	steps := w.Jobs["dispatch-ci"].Steps
	if len(steps) != 1 || steps[0].Run == "" {
		t.Fatalf("dispatch-ci has %d steps, want one run step", len(steps))
	}
	dir := t.TempDir()
	fake := `#!/bin/bash
echo "$*" >> "$FAKE_DIR/calls"
case "$*" in
  "api "*"/pulls/$PR")
    if [[ -n "$FAKE_FAIL" ]]; then echo "gh: HTTP 502" >&2; exit 1; fi
    echo "{\"head\": {\"sha\": \"$FAKE_TIP\"}}";;
  "workflow run ci.yml --repo inference-sim/inference-sim --ref feat/x") echo;;
  *) echo "unexpected gh call: $*" >&2; exit 1;;
esac
`
	if err := os.WriteFile(filepath.Join(dir, "gh"), []byte(fake), 0o755); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command("bash", "-c", steps[0].Run)
	fail := ""
	if f.fail {
		fail = "1"
	}
	cmd.Env = append(os.Environ(), "PATH="+dir+string(os.PathListSeparator)+os.Getenv("PATH"),
		"FAKE_DIR="+dir, "FAKE_FAIL="+fail, "FAKE_TIP="+f.tip, "GH_TOKEN=x",
		"GITHUB_REPOSITORY=inference-sim/inference-sim", "PR=7",
		"HEAD_REF=feat/x", "HEAD_SHA=h1")
	out, err := cmd.CombinedOutput()
	calls, _ := os.ReadFile(filepath.Join(dir, "calls"))
	return strings.Contains(string(calls), "workflow run ci.yml"), string(out), err
}

// ci-retarget.yml dispatches ci.yml for a retarget (an edited event that changed the base) on a
// same-repository head, unless the head has already moved past the event's commit — that push ran
// its own CI. Marking a draft ready is handled by ci.yml's ready_for_review trigger, not here.
func TestRetargetDispatchesCIUnlessTheHeadMoved(t *testing.T) {
	t.Parallel()
	for _, c := range []struct {
		name, tip string
		want      bool
	}{
		{"head unchanged: dispatch", "h1", true},
		{"head moved after the retarget: its push ran CI", "h2", false},
	} {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			got, out := dispatchScript(t, c.tip)
			if got != c.want {
				t.Errorf("dispatched=%v, want %v\n%s", got, c.want, out)
			}
		})
	}
	// A failed head query (rate limit, 5xx) fails the step and dispatches nothing.
	t.Run("gh exits non-zero", func(t *testing.T) {
		t.Parallel()
		got, out, err := runDispatch(t, fakeGH{tip: "h1", fail: true})
		if err == nil || got {
			t.Errorf("err=%v dispatched=%v, want a failed step and no dispatch\n%s", err, got, out)
		}
	})
}
