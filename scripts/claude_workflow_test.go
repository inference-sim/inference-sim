package scripts_test

// Pins the permission split in .github/workflows/claude.yml (#1697): the agent that
// REVIEWS a pull request must not hold a token that can push to it.
//
// These assertions look structural, but for a workflow file the declared structure IS the
// behaviour — GitHub reads nothing else, and the file runs only inside Actions, where no
// other test can reach it. Same reasoning as the shell-script tests in this package.
//
// What they defend against is one specific regression: the split is expressed as two jobs
// with identical steps and different `permissions:` blocks, because `permissions:` accepts
// no expressions and so cannot be varied per trigger inside a single job. A comment asks
// the next editor to keep the steps in sync; that comment is load-bearing and, without
// this test, unenforced.

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

type claudeJob struct {
	If          string            `yaml:"if"`
	Needs       yaml.Node         `yaml:"needs"`
	Permissions map[string]string `yaml:"permissions"`
	Steps       []yaml.Node       `yaml:"steps"`

	// Job-level configuration that must also match between the two agent jobs. Steps alone
	// are not the whole job: moving the review onto a different runner, or giving it a
	// shorter timeout, changes how it behaves without touching a single step.
	RunsOn         yaml.Node         `yaml:"runs-on"`
	TimeoutMinutes int               `yaml:"timeout-minutes"`
	Outputs        map[string]string `yaml:"outputs"`
}

type claudeWorkflow struct {
	Permissions map[string]string    `yaml:"permissions"`
	Jobs        map[string]claudeJob `yaml:"jobs"`
}

const (
	writeJob  = "claude"
	reviewJob = "claude-review"
)

func loadClaudeWorkflow(t *testing.T) claudeWorkflow {
	t.Helper()

	path := filepath.Join("..", ".github", "workflows", "claude.yml")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}

	// Deliberately NOT strict: the struct models only the fields these tests assert on, and
	// the workflow carries many more. The job-existence check below is what catches drift.
	var wf claudeWorkflow
	if err := yaml.Unmarshal(raw, &wf); err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}
	for _, name := range []string{writeJob, reviewJob, "report-status"} {
		if _, ok := wf.Jobs[name]; !ok {
			t.Fatalf("job %q missing from %s — the permission split was restructured; "+
				"re-derive these assertions rather than deleting them", name, path)
		}
	}
	return wf
}

// The security property itself: the review path cannot push, the general path still can.
func TestClaudeWorkflow_ReviewJobTokenCannotPush(t *testing.T) {
	t.Parallel()
	wf := loadClaudeWorkflow(t)

	if got := wf.Jobs[reviewJob].Permissions["contents"]; got != "read" {
		t.Errorf("%s has contents: %q, want \"read\" — a review must not be able to push "+
			"to the branch it is reviewing (#1697)", reviewJob, got)
	}

	// A review must not be able to publish its own verdict either; report-status owns that.
	if _, ok := wf.Jobs[reviewJob].Permissions["statuses"]; ok {
		t.Errorf("%s declares a statuses permission — the commit status is published by "+
			"report-status so that the reviewer does not set its own verdict", reviewJob)
	}

	// Guards the other half: this must stay a SPLIT. If someone "simplifies" by giving the
	// general path read access too, @claude can no longer be asked to make a change, and the
	// pressure to widen the review job returns.
	if got := wf.Jobs[writeJob].Permissions["contents"]; got != "write" {
		t.Errorf("%s has contents: %q, want \"write\" — non-review @claude triggers may "+
			"legitimately be asked to change code", writeJob, got)
	}
}

// The workflow-level block is only ever inherited by a job that declares none of its own,
// so the single thing it can still do is hand push access to a future job that forgets its
// block — silently re-arming what #1697 closed.
func TestClaudeWorkflow_DefaultContentsIsNotWrite(t *testing.T) {
	t.Parallel()
	wf := loadClaudeWorkflow(t)

	if got := wf.Permissions["contents"]; got != "read" {
		t.Errorf("workflow-level contents is %q, want \"read\"", got)
	}
}

// The routing must fail CLOSED. Both gates compare is_review to an explicit literal, so an
// unset value runs neither job. Written as `!=` on either side, an unset value would instead
// route a review down the write path — the exact bug this test exists to prevent.
func TestClaudeWorkflow_RoutingGatesFailClosed(t *testing.T) {
	t.Parallel()
	wf := loadClaudeWorkflow(t)

	for job, wantLiteral := range map[string]string{
		writeJob:  "is_review == 'false'",
		reviewJob: "is_review == 'true'",
	} {
		gate := wf.Jobs[job].If
		if !strings.Contains(gate, wantLiteral) {
			t.Errorf("%s gate does not compare is_review to an explicit literal "+
				"(want %q):\n%s", job, wantLiteral, gate)
		}
		if strings.Contains(gate, "is_review !=") {
			t.Errorf("%s gate tests is_review with != — an unset value would then route "+
				"to this job. Compare to an explicit literal so unset runs neither:\n%s",
				job, gate)
		}
		// A routing gate is a conjunction of requirements: the caller is allowed AND the
		// command matched. An `||` can only ADD a way in, which is the shape an accidental
		// widening takes — including a substring-satisfying `true || ...` that the two
		// checks above would otherwise accept.
		if strings.Contains(gate, "||") {
			t.Errorf("%s gate contains || — a routing gate should only ever be a "+
				"conjunction, since a disjunct adds an additional way to enter the "+
				"job:\n%s", job, gate)
		}
	}
}

// The tests above pin which TOKEN each job gets. They say nothing about which job a review
// actually lands in — that is decided by the classifier in check-permissions, the third
// moving part of the split. Without this, breaking the command string or inverting the
// ternary routes every review to the write-capable job and all the other tests stay green,
// silently restoring what #1697 closed.
func TestClaudeWorkflow_ClassifierRoutesReviewsToTheReviewJob(t *testing.T) {
	t.Parallel()
	wf := loadClaudeWorkflow(t)

	script := classifierScript(t, wf)

	// The command the routing actually keys on. A typo here sends every review to the
	// write path.
	if !strings.Contains(script, "includes('/blis-pr-review')") {
		t.Errorf("check-permissions does not test the body for '/blis-pr-review' — "+
			"reviews would route to the write-capable job:\n%s", script)
	}

	// The polarity. Inverted, reviews get write access and everything else gets read-only.
	if !strings.Contains(script, "isReview ? 'true' : 'false'") {
		t.Errorf("check-permissions does not map a matched command to is_review=true — "+
			"check the ternary has not been inverted:\n%s", script)
	}
}

// classifierScript returns the inline script of the check-permissions step that computes
// is_review, failing the test if no step does.
func classifierScript(t *testing.T, wf claudeWorkflow) string {
	t.Helper()

	for i, node := range wf.Jobs["check-permissions"].Steps {
		var step struct {
			With struct {
				Script string `yaml:"script"`
			} `yaml:"with"`
		}
		if err := node.Decode(&step); err != nil {
			t.Fatalf("decode check-permissions step %d: %v", i, err)
		}
		if strings.Contains(step.With.Script, "is_review") {
			return step.With.Script
		}
	}
	t.Fatal("no check-permissions step sets is_review — the routing classifier is gone, " +
		"so both agent gates compare against a value nothing produces")
	return ""
}

// The duplication the split forces. Everything except the permissions block and the routing
// gate must match, or a fix lands on one trigger and not the other.
func TestClaudeWorkflow_AgentJobsStayInSync(t *testing.T) {
	t.Parallel()
	wf := loadClaudeWorkflow(t)

	// Job-level configuration, not just steps: a different runner or a shorter timeout on
	// the review job is drift the step comparison below cannot see.
	write, review := wf.Jobs[writeJob], wf.Jobs[reviewJob]
	var writeRunsOn, reviewRunsOn any
	if err := write.RunsOn.Decode(&writeRunsOn); err != nil {
		t.Fatalf("decode %s runs-on: %v", writeJob, err)
	}
	if err := review.RunsOn.Decode(&reviewRunsOn); err != nil {
		t.Fatalf("decode %s runs-on: %v", reviewJob, err)
	}
	if !reflect.DeepEqual(writeRunsOn, reviewRunsOn) {
		t.Errorf("runs-on differs: %s has %#v, %s has %#v",
			writeJob, writeRunsOn, reviewJob, reviewRunsOn)
	}
	if write.TimeoutMinutes != review.TimeoutMinutes {
		t.Errorf("timeout-minutes differs: %s has %d, %s has %d",
			writeJob, write.TimeoutMinutes, reviewJob, review.TimeoutMinutes)
	}
	if !reflect.DeepEqual(write.Outputs, review.Outputs) {
		t.Errorf("outputs differ: %s has %v, %s has %v",
			writeJob, write.Outputs, reviewJob, review.Outputs)
	}

	writeSteps, reviewSteps := write.Steps, review.Steps
	if len(writeSteps) != len(reviewSteps) {
		t.Fatalf("%s has %d steps, %s has %d — keep the two agent jobs in sync",
			writeJob, len(writeSteps), reviewJob, len(reviewSteps))
	}
	for i := range writeSteps {
		var w, r any
		if err := writeSteps[i].Decode(&w); err != nil {
			t.Fatalf("decode %s step %d: %v", writeJob, i, err)
		}
		if err := reviewSteps[i].Decode(&r); err != nil {
			t.Fatalf("decode %s step %d: %v", reviewJob, i, err)
		}
		// Comments are not part of the decoded value, so the two blocks may explain
		// themselves differently; only the effective configuration has to match.
		if !reflect.DeepEqual(w, r) {
			t.Errorf("step %d differs between %s and %s.\n%s: %#v\n%s: %#v",
				i, writeJob, reviewJob, writeJob, w, reviewJob, r)
		}
	}
}

// report-status must depend on BOTH agent jobs. Dropping either one loses the commit status
// for that path — and losing it for the review path is how a review silently stops
// reporting a verdict.
func TestClaudeWorkflow_ReportStatusNeedsBothAgentJobs(t *testing.T) {
	t.Parallel()
	wf := loadClaudeWorkflow(t)

	reportStatus := wf.Jobs["report-status"]
	// `needs:` is a scalar or a sequence in Actions, and a regression to a single dependency
	// would take the scalar form — decode both so this test reports the missing dependency
	// rather than a decode error.
	var needs []string
	if reportStatus.Needs.Kind == yaml.ScalarNode {
		var one string
		if err := reportStatus.Needs.Decode(&one); err != nil {
			t.Fatalf("decode report-status needs: %v", err)
		}
		needs = []string{one}
	} else if err := reportStatus.Needs.Decode(&needs); err != nil {
		t.Fatalf("decode report-status needs: %v", err)
	}
	for _, want := range []string{writeJob, reviewJob} {
		found := false
		for _, got := range needs {
			if got == want {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("report-status does not need %q (needs: %v) — that path would "+
				"publish no commit status", want, needs)
		}
	}
}

// A verdict names the commit and tree the job judged (X22, #1705). Both agent jobs record
// them right after checkout, before the agent runs, and report-status publishes against those
// outputs and never resolves the PR head itself: a push during the 60-minute run would move
// a looked-up head onto a commit that was never examined, with a green status on it.
func TestClaudeWorkflow_VerdictIsBoundToTheJudgedCommit(t *testing.T) {
	t.Parallel()
	path := filepath.Join("..", ".github", "workflows", "claude.yml")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var wf struct {
		Jobs map[string]struct {
			Outputs map[string]string `yaml:"outputs"`
			Steps   []struct {
				ID   string `yaml:"id"`
				Uses string `yaml:"uses"`
				Run  string `yaml:"run"`
				With map[string]any
			} `yaml:"steps"`
		} `yaml:"jobs"`
	}
	if err := yaml.Unmarshal(raw, &wf); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{writeJob, reviewJob} {
		job := wf.Jobs[name]
		if job.Outputs["reviewed_sha"] == "" || job.Outputs["reviewed_tree"] == "" {
			t.Errorf("%s does not expose reviewed_sha and reviewed_tree as job outputs", name)
		}
		checkout, record, agent := -1, -1, -1
		for i, s := range job.Steps {
			switch {
			case strings.HasPrefix(s.Uses, "actions/checkout@"):
				checkout = i
			case s.ID == "reviewed":
				record = i
				if !strings.Contains(s.Run, "git rev-parse HEAD") || !strings.Contains(s.Run, "HEAD^{tree}") {
					t.Errorf("%s: the reviewed step does not record the HEAD commit and tree:\n%s", name, s.Run)
				}
			case strings.HasPrefix(s.Uses, "anthropics/claude-code-action@"):
				agent = i
			}
		}
		if checkout < 0 || checkout >= record || record >= agent {
			t.Errorf("%s: want checkout (step %d), then the reviewed step (%d), then the agent (%d)", name, checkout, record, agent)
		}
	}
	report := string(raw)
	a := strings.Index(report, "\n  report-status:")
	if a < 0 {
		t.Fatal("report-status job missing")
	}
	body := report[a:]
	for _, banned := range []string{"pulls.get", "pr_head_sha", "Resolve PR head SHA"} {
		if strings.Contains(body, banned) {
			t.Errorf("report-status still resolves the PR head itself (%q): its verdict must bind to the commit the agent job recorded", banned)
		}
	}
	if !strings.Contains(body, "needs.claude.outputs.reviewed_sha") || !strings.Contains(body, "needs.claude-review.outputs.reviewed_sha") {
		t.Error("report-status does not read reviewed_sha from both agent jobs")
	}
}

// The PR-head ref both agent jobs check out (#1674, #1677). A wrong ref does not error: the job
// runs on the default branch and only its context degrades, so this evaluates each job's own
// `ref:` expression over every event shape the workflow is triggered by. Fixtures carry only the
// payload fields the expression reads, as the event delivers them: an `issue` with a
// `pull_request` object for a comment on a PR, an `issue` without one for a plain issue, and a
// `pull_request` with no `issue` for a review comment.
func TestClaudeWorkflow_CheckoutRefPerEventShape(t *testing.T) {
	shapes := []struct {
		name  string
		event string
		ctx   map[string]any
		want  string
	}{
		{
			name:  "comment on a pull request",
			event: "issue_comment",
			ctx: map[string]any{
				"github.event.issue.number":       float64(1667),
				"github.event.issue.pull_request": map[string]any{"url": "https://api.github.com/repos/o/r/pulls/1667"},
			},
			want: "refs/pull/1667/head",
		},
		{
			name:  "comment on a plain issue",
			event: "issue_comment",
			ctx:   map[string]any{"github.event.issue.number": float64(42)},
			want:  "",
		},
		{
			name:  "review comment on a diff line",
			event: "pull_request_review_comment",
			ctx:   map[string]any{"github.event.pull_request.number": float64(1667)},
			want:  "refs/pull/1667/head",
		},
		{
			name:  "issue opened or assigned",
			event: "issues",
			ctx:   map[string]any{"github.event.issue.number": float64(42)},
			want:  "",
		},
	}

	path := filepath.Join("..", ".github", "workflows", "claude.yml")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var wf struct {
		On   map[string]any `yaml:"on"`
		Jobs map[string]struct {
			Steps []struct {
				Uses string            `yaml:"uses"`
				With map[string]string `yaml:"with"`
			} `yaml:"steps"`
		} `yaml:"jobs"`
	}
	if err := yaml.Unmarshal(raw, &wf); err != nil {
		t.Fatal(err)
	}

	// A trigger with no fixture is an event shape nobody has traced through the expression; a
	// fixture with no trigger is a shape that can no longer arrive.
	covered := map[string]bool{}
	for _, s := range shapes {
		covered[s.event] = true
	}
	for event := range wf.On {
		if !covered[event] {
			t.Errorf("claude.yml triggers on %q, which no fixture here covers: add its payload shape "+
				"and the ref it must check out", event)
		}
	}
	for event := range covered {
		if _, ok := wf.On[event]; !ok {
			t.Errorf("a fixture covers %q, which claude.yml no longer triggers on", event)
		}
	}

	for _, job := range []string{writeJob, reviewJob} {
		ref := ""
		for _, s := range wf.Jobs[job].Steps {
			if strings.HasPrefix(s.Uses, "actions/checkout@") {
				ref = strings.TrimSpace(s.With["ref"])
				break
			}
		}
		inner, hasPrefix := strings.CutPrefix(ref, "${{")
		inner, hasSuffix := strings.CutSuffix(inner, "}}")
		if !hasPrefix || !hasSuffix {
			t.Errorf("%s: the checkout ref is not a single ${{ }} expression: %q", job, ref)
			continue
		}
		for _, s := range shapes {
			ctx := map[string]any{"github.event_name": s.event}
			for k, v := range s.ctx {
				ctx[k] = v
			}
			v, err := evalGitHubExprValue(inner, ctx)
			if err != nil {
				t.Fatalf("%s: evaluate the checkout ref: %v\n\nref was:\n%s", job, err, ref)
			}
			if got := asString(v); got != s.want {
				t.Errorf("%s, %s (%s): checks out %q, want %q", job, s.name, s.event, got, s.want)
			}
		}
	}
}

// claude.yml leaves `/auto-review` to the external reviewing agent, refusal included: its author
// gate does not run on one, so an override request is not answered by a refusal from claude.yml.
func TestClaudeWorkflow_AutoReviewSkipsTheAuthorGate(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile(filepath.Join("..", ".github", "workflows", "claude.yml"))
	if err != nil {
		t.Fatal(err)
	}
	var wf struct {
		Jobs map[string]struct {
			Steps []struct {
				ID   string `yaml:"id"`
				Uses string `yaml:"uses"`
				If   string `yaml:"if"`
			} `yaml:"steps"`
		} `yaml:"jobs"`
	}
	if err := yaml.Unmarshal(raw, &wf); err != nil {
		t.Fatal(err)
	}
	found := false
	for _, j := range wf.Jobs {
		for i, s := range j.Steps {
			if s.ID != "author_gate" {
				continue
			}
			found = true
			if !strings.Contains(s.If, "steps.check.outputs.is_review != 'auto'") {
				t.Errorf("the author gate runs on /auto-review: if: %q", s.If)
			}
			if i == 0 || !strings.Contains(j.Steps[i-1].If, "is_review != 'auto'") {
				t.Errorf("the gate's checkout runs on /auto-review")
			}
		}
	}
	if !found {
		t.Fatal("claude.yml has no author_gate step")
	}
}
