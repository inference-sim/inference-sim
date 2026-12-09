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
}

var (
	eventPush = ghEvent{action: "synchronize"}
	eventEdit = ghEvent{action: "edited"}
)

type wfJob struct {
	Name string `yaml:"name"`
	If   string `yaml:"if"`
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
		has(t, mutate("ci.yml", "types: [opened, synchronize, reopened]", "types: [opened, edited, synchronize, reopened]"), "runs for an edited pull request")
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

// Marking a draft ready reruns no CI on a head that already has a green run (#2900). ci.yml does
// not run on ready_for_review: its run would be the newest on the head and repeat the draft's.
// ci-retarget.yml dispatches ci.yml on the head branch only when the newest CI run there did not
// pass, so no all-skipped run ever hides a green one (#2261).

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
	if slices.Contains(onTypes(t, files["ci.yml"], "pull_request"), any("ready_for_review")) {
		bad = append(bad, "ci.yml: runs for a draft made ready, which repeats the draft's run on the same head (#2900)")
	}
	if !slices.Contains(onTypes(t, files["ci-retarget.yml"], "pull_request"), any("ready_for_review")) {
		bad = append(bad, "ci-retarget.yml: does not run for a draft made ready, so a head with no green run gets no CI")
	}
	job := readWf(t, files["ci-retarget.yml"]).Jobs["dispatch-ci"]
	for _, c := range []struct {
		ev   ghEvent
		want bool
		what string
	}{
		{ghEvent{action: "ready_for_review"}, true, "a draft made ready"},
		{ghEvent{action: "edited", baseChanged: true}, true, "a retarget"},
		{ghEvent{action: "edited"}, false, "an edit of the title or body"},
		{ghEvent{action: "ready_for_review", headRepo: "someone/fork"}, false, "a fork's draft made ready"},
		{ghEvent{action: "edited", baseChanged: true, headRepo: "someone/fork"}, false, "a fork's retarget"},
	} {
		if got := editTruthy(evalExpr(t, job.If, c.ev)); got != c.want {
			bad = append(bad, fmt.Sprintf("ci-retarget.yml: dispatch-ci runs=%v for %s, want %v", got, c.what, c.want))
		}
	}
	return bad
}

func TestADraftMadeReadyRerunsNoGreenCI(t *testing.T) {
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
	t.Run("ci.yml runs on ready", func(t *testing.T) {
		t.Parallel()
		has(t, mutate("ci.yml", "types: [opened, synchronize, reopened]", "types: [opened, synchronize, reopened, ready_for_review]"), "ci.yml: runs for a draft made ready")
	})
	t.Run("ci-retarget.yml ignores ready", func(t *testing.T) {
		t.Parallel()
		has(t, mutate("ci-retarget.yml", "types: [edited, ready_for_review]", "types: [edited]"), "ci-retarget.yml: does not run for a draft made ready")
	})
	t.Run("the dispatch runs for a fork", func(t *testing.T) {
		t.Parallel()
		has(t, mutate("ci-retarget.yml", " && github.event.pull_request.head.repo.full_name == github.repository", ""), "a fork's draft made ready, want false")
	})
}

// dispatchScript runs the dispatch step of ci-retarget.yml with a fake gh that answers the CI runs
// on the head and the PR's current head, and reports whether it dispatched ci.yml. runs is the
// first page of CI runs; more holds the later pages, which the fake gh prints only for --paginate,
// as the real gh does. The step must succeed.
func dispatchScript(t *testing.T, action, runs, tip string, more ...string) (bool, string) {
	t.Helper()
	got, out, err := runDispatch(t, fakeGH{action: action, runs: runs, tip: tip, more: more})
	if err != nil {
		t.Fatalf("the dispatch step failed: %v\n%s", err, out)
	}
	return got, out
}

// fakeGH sets what the fake gh answers. recheck, when set, is the CI runs from the second query
// on (the first query gets runs); fail makes the runs query exit non-zero, as on a rate limit or
// a 5xx.
type fakeGH struct {
	action, runs, recheck, tip string
	more                       []string
	fail                       bool
}

// runDispatch runs the dispatch step with the fake gh and returns whether it dispatched ci.yml,
// its output and its exit error. The recheck wait is 0 s.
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
  "api "*"/actions/workflows/ci.yml/runs?head_sha=$HEAD_SHA&"*)
    if [[ -n "$FAKE_FAIL" ]]; then echo "gh: HTTP 502" >&2; exit 1; fi
    n=$(( $(cat "$FAKE_DIR/n" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$FAKE_DIR/n"
    runs=$FAKE_RUNS
    if [[ $n -gt 1 && -n "$FAKE_RECHECK" ]]; then runs=$FAKE_RECHECK; fi
    echo "{\"workflow_runs\": $runs}"
    if [[ " $* " == *" --paginate "* && -n "$FAKE_MORE" ]]; then
      while IFS= read -r page; do echo "{\"workflow_runs\": $page}"; done <<< "$FAKE_MORE"
    fi;;
  "api "*"/pulls/$PR") echo "{\"head\": {\"sha\": \"$FAKE_TIP\"}}";;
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
		"FAKE_DIR="+dir, "FAKE_RUNS="+f.runs, "FAKE_RECHECK="+f.recheck, "FAKE_FAIL="+fail,
		"FAKE_MORE="+strings.Join(f.more, "\n"), "FAKE_TIP="+f.tip, "GH_TOKEN=x", "READY_RECHECK_SECONDS=0",
		"GITHUB_REPOSITORY=inference-sim/inference-sim", "ACTION="+f.action, "PR=7",
		"HEAD_REF=feat/x", "HEAD_SHA=h1")
	out, err := cmd.CombinedOutput()
	calls, _ := os.ReadFile(filepath.Join(dir, "calls"))
	return strings.Contains(string(calls), "workflow run ci.yml"), string(out), err
}

func TestReadyDispatchesCIOnlyWithoutAGreenRun(t *testing.T) {
	t.Parallel()
	run := func(id int, status, conclusion, started string) string {
		c := "null"
		if conclusion != "" {
			c = `"` + conclusion + `"`
		}
		return fmt.Sprintf(`{"id": %d, "status": %q, "conclusion": %s, "created_at": "2026-12-01T00:00:00Z", "run_started_at": %q}`,
			id, status, c, started)
	}
	green := run(1, "completed", "success", "2026-12-01T01:00:00Z")
	for _, c := range []struct {
		name, action, runs, tip string
		want                    bool
	}{
		{"green head", "ready_for_review", "[" + green + "]", "h1", false},
		{"no run on the head", "ready_for_review", "[]", "h1", true},
		{"newest run cancelled after a green one", "ready_for_review",
			"[" + green + "," + run(2, "completed", "cancelled", "2026-12-01T02:00:00Z") + "]", "h1", true},
		{"newest run failed", "ready_for_review", "[" + run(2, "completed", "failure", "2026-12-01T02:00:00Z") + "]", "h1", true},
		{"a green re-run of a failed run", "ready_for_review",
			"[" + run(3, "completed", "failure", "2026-12-01T02:00:00Z") + "," + run(2, "completed", "success", "2026-12-01T03:00:00Z") + "]", "h1", false},
		{"run in progress", "ready_for_review", "[" + run(2, "in_progress", "", "2026-12-01T02:00:00Z") + "]", "h1", false},
		{"queued after a failed run", "ready_for_review",
			"[" + run(2, "completed", "failure", "2026-12-01T02:00:00Z") + "," + run(3, "queued", "", "2026-12-01T03:00:00Z") + "]", "h1", false},
		{"head moved after ready", "ready_for_review", "[]", "h2", false},
		{"retarget with a green run", "edited", "[" + green + "]", "h1", true},
		{"retarget after a push", "edited", "[" + green + "]", "h2", false},
	} {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			got, out := dispatchScript(t, c.action, c.runs, c.tip)
			if got != c.want {
				t.Errorf("dispatched=%v, want %v\n%s", got, c.want, out)
			}
		})
	}
	// More than 100 runs: the API lists runs newest-created first, so a green re-run of an old
	// failed run can be on a later page. The newest run is that green re-run: no new run.
	t.Run("newest run on the second page", func(t *testing.T) {
		t.Parallel()
		got, out := dispatchScript(t, "ready_for_review",
			"["+run(5, "completed", "failure", "2026-12-01T02:00:00Z")+"]", "h1",
			"["+run(4, "completed", "success", "2026-12-01T05:00:00Z")+"]")
		if got {
			t.Errorf("dispatched=true, want false\n%s", out)
		}
	})
}

// The failure paths and the recheck of the ready path (#2903).
func TestReadyRecheckAndFailurePaths(t *testing.T) {
	t.Parallel()
	inProgress := `[{"id": 2, "status": "in_progress", "conclusion": null, "created_at": "2026-12-01T00:00:00Z", "run_started_at": "2026-12-01T02:00:00Z"}]`
	// A failed query (rate limit, 5xx) must not be read as "no run": the step fails and
	// dispatches nothing.
	t.Run("gh exits non-zero", func(t *testing.T) {
		t.Parallel()
		got, out, err := runDispatch(t, fakeGH{action: "ready_for_review", runs: "[]", tip: "h1", fail: true})
		if err == nil || got {
			t.Errorf("err=%v dispatched=%v, want a failed step and no dispatch\n%s", err, got, out)
		}
	})
	// No run on the head, on the query and on the recheck, means CI is needed: dispatch.
	t.Run("empty response twice means no run, so CI is needed", func(t *testing.T) {
		t.Parallel()
		got, out, err := runDispatch(t, fakeGH{action: "ready_for_review", runs: "[]", recheck: "[]", tip: "h1"})
		if err != nil || !got {
			t.Errorf("err=%v dispatched=%v, want a dispatch\n%s", err, got, out)
		}
	})
	// The push just before "ready" was not listed on the first query, but its run is on the
	// recheck: that run stands, so no second run on the same head.
	t.Run("empty first response, a run in progress on the recheck", func(t *testing.T) {
		t.Parallel()
		got, out, err := runDispatch(t, fakeGH{action: "ready_for_review", runs: "[]", recheck: inProgress, tip: "h1"})
		if err != nil || got {
			t.Errorf("err=%v dispatched=%v, want no dispatch\n%s", err, got, out)
		}
	})
}
