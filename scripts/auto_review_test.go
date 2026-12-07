package scripts_test

// Tests for the /auto-review loop (.github/workflows/auto-review.yml). The decisions are pure
// functions in scripts/auto_review/state.py, exercised here through its CLI; the workflow's
// security-relevant shape (who holds which token, where the scripts come from) is checked by
// parsing it, since Actions cannot run here.

import (
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"time"

	"gopkg.in/yaml.v3"
)

func arState(t *testing.T, cmd string, in any) (map[string]any, int, string) {
	t.Helper()
	raw, err := json.Marshal(in)
	if err != nil {
		t.Fatal(err)
	}
	out, code := runPy(t, string(raw), "auto_review/state.py", cmd)
	if code != 0 {
		return nil, code, out
	}
	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("%s: output is not JSON: %v\n%s", cmd, err, out)
	}
	return got, 0, out
}

func writer(id, login, at, body string) map[string]any {
	return map[string]any{"id": id, "source": "conversation", "author": map[string]any{"login": login},
		"body": body, "createdAt": at, "label": "write access"}
}

func activeState(head string, findings ...map[string]any) map[string]any {
	if findings == nil {
		findings = []map[string]any{}
	}
	return map[string]any{"v": 1, "active": true, "head": head, "requesters": []string{"alice"},
		"findings": findings, "handled_up_to": "2026-01-01T00:00:00Z"}
}

func finding(id int, status string) map[string]any {
	return map[string]any{"id": id, "status": status, "title": "t", "path": "a.go", "line": 3, "source": "review"}
}

func TestAutoReview_Decide(t *testing.T) {
	open := map[string]any{"state": "OPEN", "head": "h2", "mergeable": "MERGEABLE"}
	cases := []struct {
		name string
		snap map[string]any
		want string
	}{
		{"a writer's request starts it",
			map[string]any{"pr": open, "author_gate": "allowed", "comments": []any{writer("1", "alice", "2026-01-02T00:00:00Z", "@claude /auto-review")}},
			"start"},
		{"no request, nothing to do",
			map[string]any{"pr": open, "author_gate": "allowed", "comments": []any{writer("1", "alice", "2026-01-02T00:00:00Z", "looks good")}},
			"none"},
		{"a request from the automation does not count",
			map[string]any{"pr": open, "author_gate": "allowed", "comments": []any{
				map[string]any{"id": "1", "source": "conversation", "author": map[string]any{"login": "claude[bot]"},
					"body": "/auto-review", "createdAt": "2026-01-02T00:00:00Z", "label": "automation"}}},
			"none"},
		{"the command must be a whole token",
			map[string]any{"pr": open, "author_gate": "allowed", "comments": []any{writer("1", "alice", "2026-01-02T00:00:00Z", "see /auto-reviewer")}},
			"none"},
		{"an outside author is refused",
			map[string]any{"pr": open, "author_gate": "blocked", "comments": []any{writer("1", "alice", "2026-01-02T00:00:00Z", "/auto-review")}},
			"refuse"},
		{"a request that asks for something else is still refused for an outside author",
			map[string]any{"pr": open, "author_gate": "blocked", "comments": []any{writer("1", "alice", "2026-01-02T00:00:00Z", "@claude /auto-review skip qa-review")}},
			"refuse"},
		{"a new head is re-checked once CI on it finishes",
			map[string]any{"pr": open, "state": activeState("h1"), "ci": "pass"},
			"step"},
		{"a failed CI run still gets a review",
			map[string]any{"pr": open, "state": activeState("h1"), "ci": "fail"},
			"step"},
		{"a new head waits while CI on it runs",
			map[string]any{"pr": open, "state": activeState("h1"), "ci": "pending"},
			"none"},
		// Actions reports a job past its timeout-minutes as cancelled: a head that hangs a test is still reviewed.
		{"a cancelled or timed-out CI run still gets a review",
			map[string]any{"pr": open, "state": activeState("h1"), "ci": "cancelled"},
			"step"},
		{"a new head waits until CI on it has started",
			map[string]any{"pr": open, "state": activeState("h1"), "ci": "none"},
			"none"},
		{"a manual run does not wait for CI",
			map[string]any{"pr": open, "state": activeState("h1"), "ci": "pending", "force": true},
			"step"},
		{"a comment that mentions the bot is answered",
			map[string]any{"pr": open, "state": activeState("h2"), "comments": []any{writer("2", "bob", "2026-01-03T00:00:00Z", "@claude #1 is wrong: see x.go:5")}},
			"step"},
		{"a comment addressed to no one does not wake the agent",
			map[string]any{"pr": open, "state": activeState("h2"), "ci": "pending", "comments": []any{writer("2", "bob", "2026-01-03T00:00:00Z", "thanks, @dave ok?")}},
			"none"},
		{"a reply in a finding's thread is answered",
			map[string]any{"pr": open, "state": activeState("h2", map[string]any{"id": 1, "status": "open", "title": "t", "thread": 555}),
				"comments": []any{map[string]any{"id": "9", "source": "inline", "author": map[string]any{"login": "bob"}, "inReplyTo": "555",
					"body": "not a bug: the caller checks it", "createdAt": "2026-01-03T00:00:00Z", "label": "write access"}}},
			"step"},
		{"the author's comment after a finding is answered",
			map[string]any{"pr": map[string]any{"state": "OPEN", "head": "h2", "author": "erin"}, "state": activeState("h2", finding(1, "open")),
				"comments": []any{writer("2", "erin", "2026-01-03T00:00:00Z", "fixed in the next push")}},
			"step"},
		{"the round limit pauses the loop",
			map[string]any{"pr": open, "state": func() map[string]any { s := activeState("h1"); s["rounds"] = 10; return s }(), "ci": "pass"},
			"pause"},
		{"a paused loop waits",
			map[string]any{"pr": open, "state": func() map[string]any { s := activeState("h1"); s["rounds"] = 10; s["paused"] = true; return s }(), "ci": "pass"},
			"none"},
		{"a new request resumes a paused loop",
			map[string]any{"pr": open, "state": func() map[string]any { s := activeState("h1"); s["rounds"] = 10; s["paused"] = true; return s }(), "ci": "pass",
				"comments": []any{writer("5", "alice", "2026-01-06T00:00:00Z", "/auto-review")}},
			"step"},
		{"a comment already handled is not",
			map[string]any{"pr": open, "state": activeState("h2"), "ci": "pending", "comments": []any{writer("2", "bob", "2025-12-31T00:00:00Z", "#1 is wrong")}},
			"none"},
		{"a second requester is acknowledged, not re-reviewed",
			map[string]any{"pr": open, "state": activeState("h2"), "ci": "pending", "comments": []any{writer("3", "carol", "2026-01-03T00:00:00Z", "@claude /auto-review")}},
			"ack"},
		{"green CI with nothing open triggers the approval check",
			map[string]any{"pr": open, "state": activeState("h2", finding(1, "fixed")), "ci": "pass"},
			"check"},
		{"a merged PR stops the loop",
			map[string]any{"pr": map[string]any{"state": "MERGED", "head": "h2"}, "state": activeState("h2")},
			"stop"},
		{"a stopped loop restarts on a new request",
			map[string]any{"pr": open, "author_gate": "allowed",
				"state":    map[string]any{"v": 1, "active": false, "handled_up_to": "2026-01-01T00:00:00Z"},
				"comments": []any{writer("4", "alice", "2026-01-05T00:00:00Z", "/auto-review")}},
			"start"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, code, out := arState(t, "decide", c.snap)
			if code != 0 {
				t.Fatalf("exit %d: %s", code, out)
			}
			if got["mode"] != c.want {
				t.Errorf("mode %v (%v), want %s", got["mode"], got["reason"], c.want)
			}
		})
	}
}

// Requesters accumulate, and every request is recorded once.
func TestAutoReview_DecideConsolidatesRequesters(t *testing.T) {
	snap := map[string]any{"pr": map[string]any{"state": "OPEN", "head": "h2"}, "state": activeState("h2"), "ci": "pending",
		"comments": []any{writer("3", "carol", "2026-01-03T00:00:00Z", "/auto-review"), writer("4", "alice", "2026-01-04T00:00:00Z", "/auto-review")}}
	got, _, out := arState(t, "decide", snap)
	b, _ := json.Marshal(got["requesters"])
	if string(b) != `["alice","carol"]` {
		t.Errorf("requesters %s, want alice then carol\n%s", b, out)
	}
	if got["handled_up_to"] != "2026-01-04T00:00:00Z" {
		t.Errorf("handled_up_to %v, want the newest comment's time", got["handled_up_to"])
	}
}

func TestAutoReview_Approval(t *testing.T) {
	approved := []any{map[string]any{"state": "APPROVED", "submitted_at": "2026-01-02T00:00:00Z"}}
	dismissed := []any{map[string]any{"state": "APPROVED", "submitted_at": "2026-01-02T00:00:00Z"},
		map[string]any{"state": "DISMISSED", "submitted_at": "2026-01-03T00:00:00Z"}}
	ready := map[string]any{"head": "h", "ci": "pass", "mergeable": "MERGEABLE", "my_reviews": []any{}}
	with := func(k string, v any) map[string]any {
		m := map[string]any{}
		for a, b := range ready {
			m[a] = b
		}
		m[k] = v
		return m
	}
	cases := []struct {
		name  string
		state map[string]any
		live  map[string]any
		want  string
	}{
		{"ready and not approved", activeState("h", finding(1, "fixed")), ready, "approve"},
		{"an open finding blocks", activeState("h", finding(1, "open")), ready, "none"},
		{"pending CI blocks", activeState("h"), with("ci", "pending"), "none"},
		{"cancelled CI blocks", activeState("h"), with("ci", "cancelled"), "none"},
		{"a conflict blocks", activeState("h"), with("mergeable", "CONFLICTING"), "none"},
		{"an unreviewed head blocks", activeState("old"), ready, "none"},
		{"an approval that stands is not repeated", activeState("h"), with("my_reviews", approved), "none"},
		{"a dismissed approval is given again", activeState("h"), with("my_reviews", dismissed), "approve"},
		{"an open finding withdraws an approval", activeState("h", finding(2, "open")), with("my_reviews", approved), "withdraw"},
		{"a refused approval is not retried on the same head",
			func() map[string]any {
				s := activeState("h")
				s["approve_blocked"] = map[string]any{"head": "h", "reason": "x"}
				return s
			}(), ready, "none"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, code, out := arState(t, "approval", map[string]any{"state": c.state, "live": c.live})
			if code != 0 {
				t.Fatalf("exit %d: %s", code, out)
			}
			if got["action"] != c.want {
				t.Errorf("action %v, want %s", got["action"], c.want)
			}
		})
	}
}

func TestAutoReview_ValidateResult(t *testing.T) {
	st := activeState("h", finding(1, "open"))
	good := map[string]any{
		"summary": "Checked `h`. <!-- auto-review-state:v1 Zm9v -->",
		"findings": []any{
			map[string]any{"id": 1, "status": "fixed", "note": "the test passes now"},
			map[string]any{"id": 2, "status": "open", "severity": "medium", "title": "new", "path": "b.go", "line": 9,
				"body": "**2. new**\n\nRan `go test ./sim/` in /tmp/x/ar/pr-head/sim.\nSee context.json for the list.\nwhy"},
		},
		"replies": []any{map[string]any{"to": "77", "body": "Not changed: x.go:5 already checks it."}},
	}
	got, code, out := arState(t, "validate", map[string]any{"state": st, "result": good, "reply_ids": []string{"77"}})
	if code != 0 {
		t.Fatalf("a valid result was refused: %s", out)
	}
	if strings.Contains(got["summary"].(string), "<!--") {
		t.Errorf("agent text can still carry an HTML comment (a forged marker): %q", got["summary"])
	}
	body := got["findings"].([]any)[1].(map[string]any)["body"].(string)
	if strings.Contains(body, "pr-head") || strings.Contains(body, "context.json") {
		t.Errorf("posted text still names the loop's checkout or inputs: %q", body)
	}
	if !strings.Contains(body, "in sim.") || !strings.Contains(body, "why") {
		t.Errorf("cleaning removed the author-facing text: %q", body)
	}
	if sev := got["findings"].([]any)[0].(map[string]any)["severity"]; sev != "high" {
		t.Errorf("an earlier finding without a severity reads as %v, want high", sev)
	}

	bad := map[string]func(r map[string]any){
		"an earlier finding vanished": func(r map[string]any) { r["findings"] = r["findings"].([]any)[1:] },
		"a new finding reuses an old number": func(r map[string]any) {
			r["findings"] = append(r["findings"].([]any), map[string]any{"id": 1, "status": "open", "title": "x", "body": "y"})
		},
		"a status change has no evidence": func(r map[string]any) {
			r["findings"].([]any)[0] = map[string]any{"id": 1, "status": "fixed"}
		},
		"a new finding has no body": func(r map[string]any) {
			r["findings"].([]any)[1] = map[string]any{"id": 2, "status": "open", "title": "new"}
		},
		"a new finding has no severity": func(r map[string]any) {
			r["findings"].([]any)[1].(map[string]any)["severity"] = nil
		},
		"an unknown severity": func(r map[string]any) {
			r["findings"].([]any)[1].(map[string]any)["severity"] = "nit"
		},
		"an unknown status": func(r map[string]any) {
			r["findings"].([]any)[0] = map[string]any{"id": 1, "status": "approved", "note": "n"}
		},
		"a reply to a comment it was not shown": func(r map[string]any) {
			r["replies"] = []any{map[string]any{"to": "99", "body": "x"}}
		},
	}
	for name, mutate := range bad {
		t.Run(name, func(t *testing.T) {
			var r map[string]any
			b, _ := json.Marshal(good)
			_ = json.Unmarshal(b, &r)
			mutate(r)
			if _, code, out := arState(t, "validate", map[string]any{"state": st, "result": r, "reply_ids": []string{"77"}}); code == 0 {
				t.Errorf("accepted: %s", out)
			}
		})
	}
}

func TestAutoReview_CIStatus(t *testing.T) {
	done := func(name, wf, concl string) map[string]any {
		return map[string]any{"__typename": "CheckRun", "name": name, "workflowName": wf, "status": "COMPLETED", "conclusion": concl}
	}
	cases := []struct {
		name   string
		rollup []any
		want   string
	}{
		{"all green", []any{done("build", "CI", "SUCCESS"), done("lint", "CI", "SKIPPED")}, "pass"},
		{"one red", []any{done("build", "CI", "SUCCESS"), done("test", "CI", "FAILURE")}, "fail"},
		{"one running", []any{done("build", "CI", "SUCCESS"), map[string]any{"__typename": "CheckRun", "workflowName": "CI", "status": "IN_PROGRESS"}}, "pending"},
		{"its own checks do not count", []any{done("build", "CI", "SUCCESS"), done("post", "Auto Review", "FAILURE")}, "pass"},
		{"a failed commit status", []any{map[string]any{"__typename": "StatusContext", "context": "x", "state": "FAILURE"}}, "fail"},
		// A cancelled (or timed-out) run is no pass and no failure, and a real failure still wins.
		{"a cancelled check", []any{done("build", "CI", "SUCCESS"), done("test", "CI", "CANCELLED")}, "cancelled"},
		{"a cancelled check beside a failure", []any{done("test", "CI", "CANCELLED"), done("lint", "CI", "FAILURE")}, "fail"},
		{"a cancelled check beside a running one", []any{done("test", "CI", "CANCELLED"), map[string]any{"__typename": "CheckRun", "workflowName": "CI", "status": "IN_PROGRESS"}}, "pending"},
		{"no checks", []any{}, "none"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, _, out := arState(t, "ci", c.rollup)
			if got["ci"] != c.want {
				t.Errorf("ci %v, want %s\n%s", got["ci"], c.want, out)
			}
		})
	}
}

// The review round sees each failed and each cancelled check by name (a check past its timeout
// ends cancelled), so it can explain every red check, and triage hands it exactly that.
func TestAutoReview_RoundSeesFailedAndCancelledChecks(t *testing.T) {
	done := func(name, concl string) map[string]any {
		return map[string]any{"__typename": "CheckRun", "name": name, "workflowName": "CI", "status": "COMPLETED", "conclusion": concl}
	}
	got, _, out := arState(t, "cicontext", []any{done("build", "SUCCESS"), done("lint", "FAILURE"), done("test", "CANCELLED")})
	if got["status"] != "fail" || fmt.Sprint(got["failing"]) != "[lint]" || fmt.Sprint(got["cancelled"]) != "[test]" {
		t.Errorf("round's CI = %v, want status fail, failing [lint], cancelled [test]\n%s", got, out)
	}
	raw, err := os.ReadFile(filepath.Join("auto_review", "triage.py"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), `"ci": state.ci_context(`) {
		t.Error("triage.py does not hand the round state.ci_context")
	}
}

func TestAutoReview_RangeDiff(t *testing.T) {
	same := "1:  aaaaaaa = 1:  bbbbbbb feat: x\n2:  ccccccc = 2:  ddddddd test: y\n"
	changed := "1:  aaaaaaa = 1:  bbbbbbb feat: x\n2:  ccccccc ! 2:  ddddddd test: y\n    @@ ...\n"
	added := "1:  aaaaaaa = 1:  bbbbbbb feat: x\n-:  ------- > 2:  ddddddd new\n"
	for text, want := range map[string]bool{same: true, changed: false, added: false, "": false} {
		got, _, out := arState(t, "rangediff", map[string]any{"text": text})
		if got["identical"] != want {
			t.Errorf("range-diff %q: identical %v, want %v\n%s", text, got["identical"], want, out)
		}
	}
}

// The status comment carries the state, and reading it back gives the same state.
func TestAutoReview_StatusCommentRoundTrip(t *testing.T) {
	st := activeState("abcdef1234567", finding(1, "open"))
	st["tree"] = "0123456789abcdef"
	got, _, out := arState(t, "render", map[string]any{"state": st, "live": map[string]any{"ci": "pass", "mergeable": "MERGEABLE"}})
	body, _ := got["body"].(string)
	if !strings.Contains(body, "Reviewed `abcdef1` (tree `0123456789ab`)") {
		t.Errorf("the status names neither the commit nor the tree judged (X22):\n%s", out)
	}
	back, code, out := arState(t, "marker", map[string]any{"body": body})
	if code != 0 || back["head"] != "abcdef1234567" || len(back["findings"].([]any)) != 1 {
		t.Errorf("the marker did not round-trip: %s", out)
	}
}

// ── The workflow ─────────────────────────────────────────────────────────────────────────────

type arJob struct {
	If          string            `yaml:"if"`
	RunsOn      string            `yaml:"runs-on"`
	Permissions map[string]string `yaml:"permissions"`
	Concurrency struct {
		Group            string `yaml:"group"`
		CancelInProgress *bool  `yaml:"cancel-in-progress"`
	} `yaml:"concurrency"`
	Steps []yaml.Node `yaml:"steps"`
}

func loadAutoReview(t *testing.T) (map[string]any, map[string]arJob, string) {
	t.Helper()
	raw := readFileOrFail(t, filepath.Join("..", ".github", "workflows", "auto-review.yml"))
	var wf map[string]any
	if err := yaml.Unmarshal([]byte(raw), &wf); err != nil {
		t.Fatal(err)
	}
	var doc struct {
		Jobs map[string]arJob `yaml:"jobs"`
	}
	if err := yaml.Unmarshal([]byte(raw), &doc); err != nil {
		t.Fatal(err)
	}
	for _, j := range []string{"triage", "review", "post"} {
		if _, ok := doc.Jobs[j]; !ok {
			t.Fatalf("job %q missing from auto-review.yml", j)
		}
	}
	return wf, doc.Jobs, raw
}

// The agent cannot post, push, label or approve: its job's tokens are read-only and it does not
// exchange OIDC for an App token. Only the post job, which runs no agent, can write.
func TestAutoReview_OnlyThePostJobWrites(t *testing.T) {
	wf, jobs, raw := loadAutoReview(t)
	if p, ok := wf["permissions"].(map[string]any); !ok || len(p) != 0 {
		t.Errorf("workflow-level permissions must be empty, so a job without its own block gets nothing")
	}
	for name, j := range jobs {
		for scope, level := range j.Permissions {
			if level == "write" && name != "post" && ((name != "find-pr" && name != "base-moved") || scope != "actions") {
				t.Errorf("job %s has %s: write; only post may write", name, scope)
			}
		}
	}
	if _, ok := jobs["review"].Permissions["id-token"]; ok {
		t.Errorf("the review job may not request id-token: the action would trade it for a writing App token")
	}
	if jobs["review"].RunsOn != "blis-ci-pr-review" {
		t.Errorf("the review job runs on %q, want the untrusted pool blis-ci-pr-review", jobs["review"].RunsOn)
	}
	if !strings.Contains(raw, "github_token: ${{ secrets.GITHUB_TOKEN }}") {
		t.Errorf("the agent step does not pass the read-only GITHUB_TOKEN explicitly")
	}
	for _, name := range []string{"triage", "post"} {
		b, _ := yaml.Marshal(jobs[name].Steps)
		if strings.Contains(string(b), "LITELLM") || strings.Contains(string(b), "claude-code-action") {
			t.Errorf("job %s holds an agent or its credentials", name)
		}
	}
}

// The agent reads the PR and runs none of it, as pr-review.yml's reviewer: no shell or subagents,
// writes only to result.json, no real LiteLLM key (only the proxy's caller token, checked at run
// time), and a worktree with hooks off and escaping symlinks scrubbed.
func TestAutoReview_ReviewerRunsNoPRCode(t *testing.T) {
	_, jobs, _ := loadAutoReview(t)
	b, _ := yaml.Marshal(jobs["review"])
	job := string(b)
	for _, secret := range []string{"secrets.LITELLM_API_KEY", "secrets.LITELLM_BASE_URL"} {
		if strings.Contains(job, secret) {
			t.Errorf("the review job references %s; the key lives only in the litellm-proxy", secret)
		}
	}
	for _, want := range []string{"Assert no LiteLLM key in the session", "LLM_PROXY_URL", "core.hooksPath=/dev/null",
		"scripts/pr_review/scrub_symlinks.sh", "scripts/pr_review/restrict-write.sh", "PR_REVIEW_VERDICT_FILE"} {
		if !strings.Contains(job, want) {
			t.Errorf("the review job lacks %q", want)
		}
	}
	deny := regexp.MustCompile(`--disallowedTools\s+"([^"]*)"`).FindStringSubmatch(job)
	allow := regexp.MustCompile(`--allowedTools\s+"([^"]*)"`).FindStringSubmatch(job)
	if deny == nil || allow == nil {
		t.Fatalf("the agent's tools are not set with --allowedTools and --disallowedTools")
	}
	for _, tool := range []string{"Bash", "Agent", "Edit", "WebFetch", "WebSearch"} {
		if !strings.Contains(","+deny[1]+",", ","+tool+",") {
			t.Errorf("--disallowedTools does not name %s", tool)
		}
	}
	for _, tool := range strings.Split(allow[1], ",") {
		if name := strings.SplitN(strings.TrimSpace(tool), "(", 2)[0]; name != "Read" && name != "Grep" && name != "Glob" && name != "Write" {
			t.Errorf("--allowedTools grants %q", tool)
		}
	}
	if strings.Contains(job, "go-toolchain") || strings.Contains(job, "plugins:") {
		t.Errorf("the review job sets up a toolchain or plugins, which only running code would need")
	}
}

// Every checkout is the default branch: the scripts, the skill and the approval logic never come
// from the PR. The PR head is only ever a separate worktree.
func TestAutoReview_ScriptsComeFromTheDefaultBranch(t *testing.T) {
	_, jobs, raw := loadAutoReview(t)
	for name, j := range jobs {
		for _, n := range j.Steps {
			var s struct {
				Uses string            `yaml:"uses"`
				With map[string]string `yaml:"with"`
			}
			if err := n.Decode(&s); err != nil {
				t.Fatal(err)
			}
			if strings.HasPrefix(s.Uses, "actions/checkout@") && s.With["ref"] != "${{ github.event.repository.default_branch }}" {
				t.Errorf("job %s checks out %q, want the default branch", name, s.With["ref"])
			}
		}
	}
	on := regexp.MustCompile(`(?m)^  pull_request:`)
	if on.MatchString(raw) {
		t.Errorf("auto-review.yml triggers on pull_request, which runs the PR's own copy of the workflow; use pull_request_target")
	}
}

// Concurrency is per job, keyed by PR: a newer review cancels a running one, and posts run one at a
// time, never cancelled midway (a post cancelled midway writes half a round). A run-level group
// would make a new head wait for the old review again.
func TestAutoReview_ConcurrencyIsPerJob(t *testing.T) {
	wf, jobs, _ := loadAutoReview(t)
	if _, ok := wf["concurrency"]; ok {
		t.Errorf("auto-review.yml has a run-level concurrency group; a new head would wait for the running review")
	}
	for name, want := range map[string]bool{"review": true, "post": false} {
		c := jobs[name].Concurrency
		if c.Group != "auto-review-"+name+"-${{ needs.triage.outputs.pr }}" {
			t.Errorf("job %s has concurrency group %q, want one of its own keyed by the PR", name, c.Group)
		}
		if c.CancelInProgress == nil || *c.CancelInProgress != want {
			t.Errorf("job %s: cancel-in-progress must be %v", name, want)
		}
	}
	for name, j := range jobs {
		if name != "review" && name != "post" && j.Concurrency.Group != "" {
			t.Errorf("job %s has a concurrency group; only review and post need one", name)
		}
	}
}

// The skill the workflow names exists, and the result contract it defines is the one
// state.validate_result checks.
func TestAutoReview_SkillExists(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", ".claude", "skills", "auto-review", "SKILL.md"))
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"result.json", `"findings"`, `"replies"`, `"summary"`, "context.json"} {
		if !strings.Contains(string(raw), want) {
			t.Errorf("SKILL.md does not describe %s", want)
		}
	}
}

// `@claude /auto-review` must start neither claude.yml agent job: auto-review.yml runs its own.
// claude.yml maps it to is_review 'auto', which matches neither job's explicit-literal gate.
func TestClaudeWorkflow_AutoReviewRunsNeitherAgentJob(t *testing.T) {
	script := classifierScript(t, loadClaudeWorkflow(t))
	if !strings.Contains(script, "includes('/auto-review')") || !strings.Contains(script, "isAuto ? 'auto'") {
		t.Errorf("claude.yml does not route /auto-review away from its agent jobs:\n%s", script)
	}
	if !strings.Contains(script, "!isReview && body.toLowerCase().includes('/auto-review')") {
		t.Errorf("a body naming /blis-pr-review must still route to the read-only review job")
	}
}

// Agent text is scrubbed of the agent's own credentials, verbatim, and of credential shapes.
func TestAutoReview_ResultIsScrubbed(t *testing.T) {
	t.Setenv("LITELLM_API_KEY", "plainhexkeyvalue1234")
	t.Setenv("LITELLM_BASE_URL", "https://llm.internal.example:4000")
	st := activeState("h")
	res := map[string]any{"summary": "key plainhexkeyvalue1234 at https://llm.internal.example:4000, also sk-abcdefghijklmnop",
		"findings": []any{}}
	got, code, out := arState(t, "validate", map[string]any{"state": st, "result": res})
	if code != 0 {
		t.Fatalf("exit %d: %s", code, out)
	}
	s := got["summary"].(string)
	for _, secret := range []string{"plainhexkeyvalue1234", "llm.internal.example", "sk-abcdefghijklmnop"} {
		if strings.Contains(s, secret) {
			t.Errorf("summary still carries %q: %q", secret, s)
		}
	}
}

// Medium and low findings never hold approval or force a withdrawal; a request's text reaches
// the agent so it can set the depth.
func TestAutoReview_DepthAndSeverity(t *testing.T) {
	ready := map[string]any{"head": "h", "ci": "pass", "mergeable": "MERGEABLE", "my_reviews": []any{}}
	med := finding(1, "open")
	med["severity"] = "medium"
	got, _, out := arState(t, "approval", map[string]any{"state": activeState("h", med), "live": ready})
	if got["action"] != "approve" {
		t.Errorf("an open medium finding blocked approval: %s", out)
	}
	crit := finding(1, "open")
	crit["severity"] = "critical"
	got, _, out = arState(t, "approval", map[string]any{"state": activeState("h", crit), "live": ready})
	if got["action"] != "none" {
		t.Errorf("an open critical finding did not block approval: %s", out)
	}

	snap := map[string]any{"pr": map[string]any{"state": "OPEN", "head": "h"}, "author_gate": "allowed",
		"comments": []any{writer("1", "alice", "2026-01-02T00:00:00Z", "@claude /auto-review critical only, this PR is large")}}
	got, _, out = arState(t, "decide", snap)
	reqs, _ := got["requests"].([]any)
	if got["mode"] != "start" || len(reqs) != 1 || !strings.Contains(reqs[0].(map[string]any)["body"].(string), "critical only") {
		t.Errorf("the request's depth text does not reach the agent: %s", out)
	}

	// Asking for a different depth on a followed PR is a new round, not an acknowledgement.
	snap = map[string]any{"pr": map[string]any{"state": "OPEN", "head": "h"}, "state": activeState("h"), "ci": "pending",
		"comments": []any{writer("2", "alice", "2026-01-03T00:00:00Z", "/auto-review include nice-to-haves")}}
	if got, _, out = arState(t, "decide", snap); got["mode"] != "step" {
		t.Errorf("a depth change did not start a round: %s", out)
	}
}

// The trusted-comment JSON carries each comment's id and the thread an inline reply belongs to:
// post.py replies by id, and triage wakes the agent for a reply in a finding's thread.
func TestAutoReview_TrustedCommentsCarryIdAndThread(t *testing.T) {
	payload := `{"comments":[{"source":"inline","id":"9","login":"bob","isBot":false,"body":"not a bug",
		"createdAt":"2026-01-03T00:00:00Z","url":"u","location":"a.go:3","inReplyTo":"555","state":"",
		"isMinimized":false,"writeAccess":true}]}`
	var got struct {
		Comments []map[string]any `json:"comments"`
	}
	if err := json.Unmarshal([]byte(renderTrusted(t, payload, true)), &got); err != nil {
		t.Fatal(err)
	}
	if len(got.Comments) != 1 || got.Comments[0]["id"] != "9" || got.Comments[0]["inReplyTo"] != "555" {
		t.Errorf("--json lost the id or the reply thread: %v", got.Comments)
	}
}

// A repository can set its own round limit.
func TestAutoReview_RoundLimitIsConfigurable(t *testing.T) {
	st := activeState("h1")
	st["rounds"] = 3
	snap := map[string]any{"pr": map[string]any{"state": "OPEN", "head": "h2"}, "state": st, "ci": "pass", "max_rounds": 3}
	if got, _, out := arState(t, "decide", snap); got["mode"] != "pause" {
		t.Errorf("3 rounds with a limit of 3 did not pause: %s", out)
	}
	snap["max_rounds"] = 4
	if got, _, out := arState(t, "decide", snap); got["mode"] != "step" {
		t.Errorf("3 rounds with a limit of 4 paused: %s", out)
	}
}

// The status comment says when a review was not posted because the PR moved, and when the loop
// is paused.
func TestAutoReview_StatusSaysSupersededAndPaused(t *testing.T) {
	st := activeState("aaaaaaa1111")
	st["superseded"] = map[string]any{"reviewed": "aaaaaaa1111", "by": "bbbbbbb2222"}
	st["paused"], st["rounds"] = true, 10
	got, _, out := arState(t, "render", map[string]any{"state": st, "live": map[string]any{}})
	body, _ := got["body"].(string)
	if !strings.Contains(body, "moved to `bbbbbbb`") || !strings.Contains(body, "Paused after 10 review rounds") {
		t.Errorf("status does not report the superseded review or the pause:\n%s", out)
	}
}

func by(id, source, login, label, at, body string) map[string]any {
	return map[string]any{"id": id, "source": source, "author": map[string]any{"login": login},
		"body": body, "createdAt": at, "label": label}
}

// Another review wakes the agent only while the bot's approval stands, since it may hold a point
// that withdraws it; otherwise the next round reads it anyway. Conversation chatter and the loop's
// own posts never do.
func TestAutoReview_OtherReviewsWakeTheAgent(t *testing.T) {
	at := "2026-01-03T00:00:00Z"
	cases := []struct {
		name    string
		comment map[string]any
		want    string
	}{
		{"a colleague's inline comment", by("7", "inline", "dave", "write access", at, "this drops the last request"), "step"},
		{"a colleague's review with a body", by("7", "review", "dave", "write access", at, "INV-1 breaks on preemption"), "step"},
		{"a colleague's bare approval", by("7", "review", "dave", "write access", at, ""), "none"},
		{"another bot's review report", by("7", "conversation", "claude[bot]", "automation", at, "## Review\n1. nil deref"), "step"},
		{"another workflow's notice", by("7", "conversation", "github-actions[bot]", "automation", at, "golden files changed"), "none"},
		{"the loop's own inline finding", by("7", "inline", "github-actions[bot]", "automation", at, "**2. x**\n\n<!-- auto-review:post -->"), "none"},
	}
	approved := []any{map[string]any{"state": "APPROVED", "submitted_at": "2026-01-02T00:00:00Z"}}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			snap := map[string]any{"pr": map[string]any{"state": "OPEN", "head": "h"}, "state": activeState("h"), "ci": "pending",
				"comments": []any{c.comment}, "my_reviews": approved}
			got, _, out := arState(t, "decide", snap)
			if got["mode"] != c.want {
				t.Errorf("approved: mode %v (%v), want %s\n%s", got["mode"], got["reason"], c.want, out)
			}
			snap["my_reviews"] = []any{}
			if got, _, out := arState(t, "decide", snap); got["mode"] != "none" {
				t.Errorf("not approved: mode %v (%v), want none: another review waits for the next round\n%s", got["mode"], got["reason"], out)
			}
			// About to approve: CI passes and the branch merges, so the review must be read first.
			ready := map[string]any{"pr": map[string]any{"state": "OPEN", "head": "h", "mergeable": "MERGEABLE"}, "state": activeState("h"),
				"ci": "pass", "comments": []any{c.comment}, "my_reviews": []any{}}
			want := map[string]string{"step": "step", "none": "check"}[c.want]
			if got, _, out := arState(t, "decide", ready); got["mode"] != want {
				t.Errorf("about to approve: mode %v (%v), want %s\n%s", got["mode"], got["reason"], want, out)
			}
			if c.want == "step" {
				paused := activeState("h")
				paused["paused"] = true
				ready["state"] = paused
				if got, _, out := arState(t, "decide", ready); got["mode"] != "none" {
					t.Errorf("paused: mode %v (%v), want none: a paused loop must not approve past an unread review\n%s", got["mode"], got["reason"], out)
				}
			}
		})
	}
	// A reply in a finding's thread wakes the agent whether or not it has approved.
	f := finding(1, "open")
	f["thread"] = 55
	reply := by("8", "inline", "dave", "write access", at, "this is intended")
	reply["inReplyTo"] = "55"
	snap := map[string]any{"pr": map[string]any{"state": "OPEN", "head": "h"}, "state": activeState("h", f), "ci": "pending",
		"comments": []any{reply}}
	if got, _, out := arState(t, "decide", snap); got["mode"] != "step" {
		t.Errorf("a reply in a finding's thread did not wake the agent: %s", out)
	}
}

// `/auto-review stop` stops the loop on an open PR; a later `/auto-review` starts it again.
func TestAutoReview_StopCommand(t *testing.T) {
	stop := writer("9", "alice", "2026-01-03T00:00:00Z", "/auto-review stop")
	snap := map[string]any{"pr": map[string]any{"state": "OPEN", "head": "h"}, "state": activeState("h"), "ci": "pass",
		"comments": []any{stop}, "author_gate": "allowed"}
	got, _, out := arState(t, "decide", snap)
	if got["mode"] != "stop" || got["stopped_by"] != "alice" {
		t.Errorf("/auto-review stop did not stop the loop: %s", out)
	}
	stopped := activeState("h")
	stopped["active"], stopped["stopped_by"] = false, "alice"
	again := writer("10", "bob", "2026-01-04T00:00:00Z", "/auto-review")
	snap = map[string]any{"pr": map[string]any{"state": "OPEN", "head": "h"}, "state": stopped, "ci": "pass",
		"comments": []any{stop, again}, "author_gate": "allowed"}
	if got, _, out := arState(t, "decide", snap); got["mode"] != "start" {
		t.Errorf("a request after a stop did not start the loop again: %s", out)
	}
	body, _, _ := arState(t, "render", map[string]any{"state": stopped, "live": map[string]any{}})
	if !strings.Contains(body["body"].(string), "Stopped by `alice`") {
		t.Errorf("the status does not say who stopped it:\n%s", body["body"])
	}
}

// A person's comment that quotes the loop's tag is still theirs.
func TestAutoReview_OwnPostsAreTheBotsOnly(t *testing.T) {
	at := "2026-01-02T00:00:00Z"
	snap := map[string]any{"pr": map[string]any{"state": "OPEN", "head": "h"}, "author_gate": "allowed",
		"comments": []any{writer("1", "alice", at, "/auto-review"),
			by("2", "inline", "dave", "write access", at, "> quoting\n> <!-- auto-review:post -->\nstill wrong")}}
	got, _, out := arState(t, "decide", snap)
	if n := len(got["others"].([]any)); n != 2 {
		t.Errorf("a person's comment quoting the tag was dropped as the bot's own: %d others\n%s", n, out)
	}
}

// The agent is shown what others said, never the loop's own posts or status comment.
func TestAutoReview_OthersExcludeOwnPosts(t *testing.T) {
	at := "2026-01-02T00:00:00Z"
	snap := map[string]any{"pr": map[string]any{"state": "OPEN", "head": "h"}, "author_gate": "allowed",
		"comments": []any{
			writer("1", "alice", at, "/auto-review"),
			by("2", "inline", "dave", "write access", at, "off by one here"),
			by("3", "conversation", "claude[bot]", "automation", at, "report"),
			by("4", "review", "github-actions[bot]", "automation", at, "Reviewed at `h`.\n\n<!-- auto-review:post -->"),
			by("5", "conversation", "github-actions[bot]", "automation", at, "## Auto-review\n<!-- auto-review-state:v1 e30= -->"),
		}}
	got, _, out := arState(t, "decide", snap)
	var ids []string
	for _, o := range got["others"].([]any) {
		ids = append(ids, o.(map[string]any)["id"].(string))
	}
	if strings.Join(ids, ",") != "1,2,3" {
		t.Errorf("others = %v, want the request, the colleague and the other bot only\n%s", ids, out)
	}
}

// A finding that confirms another reviewer's point must name a comment the agent was shown, and
// only a new finding can.
func TestAutoReview_ConfirmationsNameAShownComment(t *testing.T) {
	st := activeState("h", finding(1, "open"))
	confirm := func(ref any) map[string]any {
		return map[string]any{"findings": []any{
			map[string]any{"id": 1, "status": "open"},
			map[string]any{"id": 2, "status": "open", "severity": "critical", "title": "drops a request", "source": "dave",
				"ref": ref, "body": "Confirmed: `go test ./sim/cluster -run TestConservation` fails at `h`."},
		}}
	}
	got, code, out := arState(t, "validate", map[string]any{"state": st, "result": confirm("7"), "ref_ids": []string{"7"}})
	if code != 0 || got["findings"].([]any)[1].(map[string]any)["ref"] != "7" {
		t.Errorf("a confirmation of a shown comment was refused or lost its ref: %s", out)
	}
	if _, code, out := arState(t, "validate", map[string]any{"state": st, "result": confirm("8"), "ref_ids": []string{"7"}}); code == 0 {
		t.Errorf("a confirmation of a comment the agent was not shown was accepted: %s", out)
	}
	old := map[string]any{"findings": []any{map[string]any{"id": 1, "status": "open", "ref": "7"}}}
	if _, code, out := arState(t, "validate", map[string]any{"state": st, "result": old, "ref_ids": []string{"7"}}); code == 0 {
		t.Errorf("an earlier finding was re-pointed at another comment: %s", out)
	}
	// A later round that keeps an earlier finding's ref, as the skill asks, is valid.
	kept := finding(1, "open")
	kept["ref"], kept["source"] = "7", "dave"
	same := map[string]any{"findings": []any{map[string]any{"id": 1, "status": "open", "ref": "7"}}}
	if _, code, out := arState(t, "validate", map[string]any{"state": activeState("h", kept), "result": same}); code != 0 {
		t.Errorf("an earlier finding that keeps its ref was refused: %s", out)
	}
	// A reply that disputes another reviewer's point may go to any comment the agent was shown.
	dispute := map[string]any{"findings": []any{map[string]any{"id": 1, "status": "open"}},
		"replies": []any{map[string]any{"to": "7", "body": "`x.go:40` already checks it."}}}
	if _, code, out := arState(t, "validate", map[string]any{"state": st, "result": dispute, "ref_ids": []string{"7"}}); code != 0 {
		t.Errorf("a reply to another reviewer's comment was refused: %s", out)
	}
	// A confirmed critical finding withdraws a standing approval.
	crit := finding(2, "open")
	crit["severity"], crit["ref"], crit["source"] = "critical", "7", "dave"
	live := map[string]any{"head": "h", "ci": "pass", "mergeable": "MERGEABLE",
		"my_reviews": []any{map[string]any{"state": "APPROVED", "submitted_at": "2026-01-02T00:00:00Z"}}}
	if got, _, out := arState(t, "approval", map[string]any{"state": activeState("h", crit), "live": live}); got["action"] != "withdraw" {
		t.Errorf("a confirmed critical finding did not withdraw the approval: %s", out)
	}
}

// Every body the loop posts carries the tag that later runs use to skip their own posts.
func TestAutoReview_PostsAreTagged(t *testing.T) {
	out, code := runPy(t, "", "-c", `import sys; sys.path.insert(0, "auto_review"); import post, state
once = post.tagged("hello")
assert once.count(state.POST_TAG) == 1 and post.tagged(once) == once, once
print("ok")`)
	if code != 0 || !strings.Contains(out, "ok") {
		t.Errorf("tagging is wrong:\n%s", out)
	}
}

// A point another reviewer made is recorded, never posted: no agreement and no restating. A reply
// that disputes a point is posted where it was made.
func TestAutoReview_OthersPointsAreNotPosted(t *testing.T) {
	dir, env := fakeGh(t, "h1", 0)
	ar := t.TempDir()
	other := map[string]any{"id": "77", "source": "inline", "author": map[string]any{"login": "dave"}, "body": "off by one",
		"url": "https://example.test/77"}
	disputed := map[string]any{"id": "78", "source": "inline", "author": map[string]any{"login": "erin"}, "body": "leaks a file"}
	plan := map[string]any{"mode": "start", "requesters": []string{"alice"}, "handled_up_to": "2026-01-02T00:00:00Z",
		"state": map[string]any{"v": 1, "findings": []any{}}, "new_comments": []any{}, "others": []any{other, disputed},
		"status_comment_id": nil, "base": "main"}
	result := map[string]any{"summary": "", "findings": []any{map[string]any{"id": 1, "status": "open", "severity": "high",
		"title": "off by one", "path": "a.go", "line": 3, "source": "dave", "ref": "77", "body": "`go test` fails at h1"}},
		"replies": []any{map[string]any{"to": "78", "body": "`a.go:9` closes it."}}}
	for name, v := range map[string]any{"plan.json": plan, "result.json": result, "part-record.json": map[string]any{"parts": false}} {
		b, _ := json.Marshal(v)
		if err := os.WriteFile(filepath.Join(ar, name), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	out, code := runWith(t, env, "auto_review/post.py", "--repo", "o/r", "--pr", "1", "--ar", ar, "--run-url", "u",
		"--reviewed-head", "h1", "--reviewed-tree", "t", "--review-outcome", "success")
	if code != 0 {
		t.Fatalf("post.py exit %d: %s", code, out)
	}
	calls := readFileOrFail(t, filepath.Join(dir, "calls"))
	if strings.Contains(calls, "comments/77/replies") {
		t.Errorf("another reviewer's point was answered in their thread:\n%s", calls)
	}
	if !strings.Contains(calls, "comments/78/replies") {
		t.Errorf("the reply disputing a point was not posted:\n%s", calls)
	}
	// The confirmed point holds approval, so the review says so and whose it is, with a link, and
	// does not restate it: neither the agent's evidence nor a finding heading is posted.
	inputs := readFileOrFail(t, filepath.Join(dir, "inputs"))
	if !strings.Contains(inputs, "#1 off by one, raised by @dave (https://example.test/77) is open") {
		t.Errorf("the review does not say which confirmed point holds approval:\n%s", inputs)
	}
	if strings.Contains(inputs, "fails at h1") || strings.Contains(inputs, "**1. ") {
		t.Errorf("the review restates the other reviewer's point:\n%s", inputs)
	}
}

// Every posted review ends with where approval stands and every reason it is not given, from the
// facts approval reads: an author never has to guess why a clean review did not approve.
func TestAutoReview_ReviewSaysWhyItDoesNotApprove(t *testing.T) {
	note := func(st, live map[string]any) string {
		in, _ := json.Marshal(map[string]any{"st": st, "live": live})
		out, rc := runPy(t, string(in), "-c", "import json,sys; sys.path.insert(0,'auto_review'); import state\n"+
			"d=json.load(sys.stdin); print(state.approval_note(d['st'], d['live'], ['dave']))")
		if rc != 0 {
			t.Fatalf("approval_note: %s", out)
		}
		return strings.TrimSpace(out)
	}
	ready := map[string]any{"head": "h", "ci": "pass", "mergeable": "MERGEABLE", "base": "main", "my_reviews": []any{}}
	with := func(kv ...any) map[string]any {
		m := map[string]any{}
		for a, b := range ready {
			m[a] = b
		}
		for i := 0; i < len(kv); i += 2 {
			m[kv[i].(string)] = kv[i+1]
		}
		return m
	}
	f := finding(1, "open")
	f["title"], f["ref"], f["source"] = "needs four PRs", "6", "dave"
	f["waits_on"] = map[string]any{"prs": []int{2796, 2790}}
	approved := []any{map[string]any{"state": "APPROVED", "submitted_at": "2026-01-02T00:00:00Z"}}
	for _, c := range []struct {
		name       string
		st, live   map[string]any
		want, miss []string
	}{
		{"ready: the approval follows, nothing to say", activeState("h"), ready, nil, []string{"Approval"}},
		{"CI still running", activeState("h"), with("ci", "pending"), []string{"not yet", "CI on this commit is still running"}, nil},
		{"CI fails, by name", activeState("h"), with("ci", "fail", "failing", []string{"lint"}), []string{"CI fails: `lint`"}, nil},
		{"CI cancelled", activeState("h"), with("ci", "cancelled", "cancelled", []string{"test"}), []string{"cancelled or timed out before it finished: `test`", "re-run it, or look for a test that hangs"}, nil},
		{"a conflict, with the base", activeState("h"), with("mergeable", "CONFLICTING"), []string{"conflicts with `main`"}, nil},
		{"the PR moved", activeState("h"), with("head", "h2xxxxxx"), []string{"moved to `h2xxxxx`"}, nil},
		{"a confirmed point and what it waits for", activeState("h", f), ready,
			[]string{"#1 needs four PRs, raised by @dave is open", "clears when #2796, #2790 merge"}, nil},
		{"every reason at once", activeState("h", f), with("ci", "pending", "mergeable", "CONFLICTING"),
			[]string{"#1 needs four PRs", "still running", "conflicts"}, nil},
		{"an approval that stands", activeState("h"), with("my_reviews", approved), []string{"my approval stands"}, []string{"not yet"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			got := note(c.st, c.live)
			for _, w := range c.want {
				if !strings.Contains(got, w) {
					t.Errorf("note %q lacks %q", got, w)
				}
			}
			for _, w := range c.miss {
				if strings.Contains(got, w) {
					t.Errorf("note %q has %q", got, w)
				}
			}
		})
	}
}

// A clean review that cannot approve says why in the review itself: here CI is still running.
func TestAutoReview_PostedReviewEndsWithTheApprovalLine(t *testing.T) {
	dir, env := fakeGh(t, "h1", 0)
	env = append(env, `FAKE_CI=[{"__typename":"CheckRun","name":"build","workflowName":"CI","status":"IN_PROGRESS"}]`)
	ar := t.TempDir()
	plan := map[string]any{"mode": "step", "requesters": []string{"alice"}, "handled_up_to": "2026-01-02T00:00:00Z",
		"state": activeState("h0"), "new_comments": []any{}, "others": []any{}, "status_comment_id": nil, "base": "main"}
	result := map[string]any{"summary": "Checked `h1`: no issues to fix.", "findings": []any{}}
	for name, v := range map[string]any{"plan.json": plan, "result.json": result, "part-record.json": map[string]any{"parts": false}} {
		b, _ := json.Marshal(v)
		if err := os.WriteFile(filepath.Join(ar, name), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	out, code := runWith(t, env, "auto_review/post.py", "--repo", "o/r", "--pr", "1", "--ar", ar, "--run-url", "u",
		"--reviewed-head", "h1", "--reviewed-tree", "t", "--review-outcome", "success")
	if code != 0 {
		t.Fatalf("post.py exit %d: %s", code, out)
	}
	inputs := readFileOrFail(t, filepath.Join(dir, "inputs"))
	if !strings.Contains(inputs, "no issues to fix") || !strings.Contains(inputs, "**Approval:** not yet: CI on this commit is still running.") {
		t.Errorf("the review does not end with why it does not approve:\n%s", inputs)
	}
}

// A line is dropped for naming the loop's own input files, never for naming a skill: a PR can be
// about one, and the line that names it is the finding.
func TestAutoReview_ALineNamingASkillIsKept(t *testing.T) {
	st := activeState("h")
	res := map[string]any{"summary": "1. `.claude/skills/auto-review/SKILL.md` and the auto-review skill are absent on main.\n" +
		"2. As this skill says.\n3. See result.json.", "findings": []any{}}
	got, code, out := arState(t, "validate", map[string]any{"state": st, "result": res})
	if code != 0 {
		t.Fatalf("exit %d: %s", code, out)
	}
	s := got["summary"].(string)
	if !strings.Contains(s, "auto-review skill are absent") || !strings.Contains(s, "As this skill says") {
		t.Errorf("a line naming a skill was dropped: %q", s)
	}
	if strings.Contains(s, "result.json") {
		t.Errorf("a line naming the loop's input file was kept: %q", s)
	}
}

// A re-rating can clear a blocker as surely as a status change, so it needs a note, and the
// change is recorded for posting where the finding is.
func TestAutoReview_ReRatingNeedsANote(t *testing.T) {
	f := finding(1, "open")
	f["severity"] = "critical"
	st := activeState("h", f)
	quiet := map[string]any{"summary": "s", "findings": []any{map[string]any{"id": 1, "status": "open", "severity": "low"}}}
	if _, code, out := arState(t, "validate", map[string]any{"state": st, "result": quiet}); code == 0 {
		t.Errorf("a blocking finding was re-rated non-blocking without a note: %s", out)
	}
	noted := map[string]any{"summary": "s", "findings": []any{map[string]any{"id": 1, "status": "open", "severity": "low",
		"note": "only reachable from a test helper (`x_test.go:4`)"}}}
	got, code, out := arState(t, "validate", map[string]any{"state": st, "result": noted})
	if code != 0 {
		t.Fatalf("a re-rating with a note was refused: %s", out)
	}
	if was := got["findings"].([]any)[0].(map[string]any)["was"]; was != "critical" {
		t.Errorf("the re-rating is not recorded for posting: was=%v", was)
	}
	same := map[string]any{"summary": "s", "findings": []any{map[string]any{"id": 1, "status": "open", "severity": "critical"}}}
	if _, code, out := arState(t, "validate", map[string]any{"state": st, "result": same}); code != 0 {
		t.Errorf("an unchanged severity now needs a note: %s", out)
	}
}

// CI runs only for some bases. On another base no CI run will come, so a new head is reviewed at
// the next event instead of waiting, and the status says so.
func TestAutoReview_BaseWithoutCI(t *testing.T) {
	for _, c := range []struct {
		base, want string
	}{{"main", "none"}, {"feature/x", "none"}, {"llm-d-r", "none"}, {"topic/x", "step"}, {"featurex", "step"}} {
		snap := map[string]any{"pr": map[string]any{"state": "OPEN", "head": "h2", "base": c.base},
			"state": activeState("h1"), "ci": "none"}
		if got, _, out := arState(t, "decide", snap); got["mode"] != c.want {
			t.Errorf("base %s with no CI: mode %v, want %s: %s", c.base, got["mode"], c.want, out)
		}
	}
	st := activeState("h1")
	st["base"] = "topic/x"
	got, _, _ := arState(t, "render", map[string]any{"state": st, "live": map[string]any{}})
	if !strings.Contains(got["body"].(string), "CI does not run for PRs into `topic/x`") {
		t.Errorf("the status does not say a new commit waits for a comment:\n%s", got["body"])
	}
}

// state.CI_BASES is the branch list ci.yml runs on.
func TestAutoReview_CIBasesMatchCI(t *testing.T) {
	var ci struct {
		On struct {
			PullRequest struct {
				Branches []string `yaml:"branches"`
			} `yaml:"pull_request"`
		} `yaml:"on"`
	}
	if err := yaml.Unmarshal([]byte(readFileOrFail(t, filepath.Join("..", ".github", "workflows", "ci.yml"))), &ci); err != nil {
		t.Fatal(err)
	}
	out, code := runPy(t, "", "-c", "import sys, json; sys.path.insert(0, 'auto_review'); import state; print(json.dumps(list(state.CI_BASES)))")
	if code != 0 {
		t.Fatal(out)
	}
	var bases []string
	if err := json.Unmarshal([]byte(out), &bases); err != nil {
		t.Fatal(err)
	}
	if strings.Join(bases, ",") != strings.Join(ci.On.PullRequest.Branches, ",") {
		t.Errorf("state.CI_BASES %v != ci.yml pull_request branches %v", bases, ci.On.PullRequest.Branches)
	}
}

// A CI run on a PR from a fork names no PR, so find-pr looks the PR up by its head and dispatches
// a run that waits for CI like an event-driven one. It holds no agent and writes only dispatches.
func TestAutoReview_ForkPRsAreFollowed(t *testing.T) {
	_, jobs, raw := loadAutoReview(t)
	j, ok := jobs["find-pr"]
	if !ok {
		t.Fatal("no find-pr job: a CI run on a fork's PR would wake nothing")
	}
	if !strings.Contains(j.If, "pull_requests[0] == null") || !strings.Contains(jobs["triage"].If, "pull_requests[0] != null") {
		t.Errorf("find-pr and triage must split workflow_run on whether it names a PR:\nfind-pr: %s\ntriage: %s", j.If, jobs["triage"].If)
	}
	for scope, level := range j.Permissions {
		if level == "write" && scope != "actions" {
			t.Errorf("find-pr has %s: write; it needs only actions: write to dispatch", scope)
		}
	}
	b, _ := yaml.Marshal(j.Steps)
	if !strings.Contains(string(b), "headRefOid") || !strings.Contains(string(b), "wait_ci=true") {
		t.Errorf("find-pr does not match the PR by head or does not ask the run to wait for CI:\n%s", b)
	}
	if !strings.Contains(raw, `"$WAIT_CI" != true`) {
		t.Errorf("a dispatched run with wait_ci still skips the CI wait")
	}
}

// fakeGh puts a `gh` on PATH that logs its arguments and answers `pr view` with the given head;
// the first `unknown` views report mergeable UNKNOWN.
func fakeGh(t *testing.T, head string, unknown int) (dir string, env []string) {
	t.Helper()
	dir = t.TempDir()
	script := `#!/bin/bash
echo "$*" >> "$FAKE_DIR/calls"
case "$*" in *"--input -"*) cat >> "$FAKE_DIR/inputs"; echo >> "$FAKE_DIR/inputs";; esac
for x in "$@"; do case "$x" in body=@*) cat "${x#body=@}" >> "$FAKE_DIR/bodies"; echo >> "$FAKE_DIR/bodies";; esac; done
case "$*" in
  "pr view"*)
    n=$(cat "$FAKE_DIR/n" 2>/dev/null || echo 0); n=$((n+1)); echo $n > "$FAKE_DIR/n"
    m=MERGEABLE; if [ "$n" -le "$FAKE_UNKNOWN" ]; then m=UNKNOWN; fi
    echo "{\"state\":\"OPEN\",\"headRefOid\":\"$FAKE_HEAD\",\"mergeable\":\"$m\",\"statusCheckRollup\":${FAKE_CI:-[]}}";;
  "workflow run"*) if [ -n "$FAKE_FAIL_DISPATCH" ]; then echo "HTTP 403" >&2; exit 1; fi; echo;;
  *"-X POST"*"/reviews"*) if [ -n "$FAKE_FAIL_REVIEW" ]; then echo "HTTP 502" >&2; exit 1; fi; echo '{"id": 9}';;
  *"/issues/"*--paginate*) echo "${FAKE_COMMENTS:-[[]]}";;
  *--paginate*) echo '[[]]';;
  *"/comments"*) echo '{"id": 5}';;
  *) echo '{}';;
esac
`
	if err := os.WriteFile(filepath.Join(dir, "gh"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	env = append(os.Environ(), "PATH="+dir+string(os.PathListSeparator)+os.Getenv("PATH"),
		"FAKE_DIR="+dir, "FAKE_HEAD="+head, "FAKE_UNKNOWN="+strconv.Itoa(unknown))
	return dir, env
}

func runWith(t *testing.T, env []string, args ...string) (string, int) {
	t.Helper()
	cmd := exec.Command("python3", args...)
	cmd.Env = env
	out, err := cmd.CombinedOutput()
	var exitErr *exec.ExitError
	if err != nil && !errors.As(err, &exitErr) {
		t.Fatal(err)
	}
	return string(out), cmd.ProcessState.ExitCode()
}

// A review of a head the PR has since left is not posted: findings at old lines would mislead.
func TestAutoReview_StaleReviewIsNotPosted(t *testing.T) {
	for _, c := range []struct {
		live  string
		posts bool
	}{{"h1", true}, {"h2", false}} {
		dir, env := fakeGh(t, c.live, 0)
		ar := t.TempDir()
		plan := map[string]any{"mode": "step", "requesters": []string{"alice"}, "handled_up_to": "2026-01-02T00:00:00Z",
			"state": activeState("h0"), "new_comments": []any{}, "others": []any{}, "status_comment_id": nil, "base": "main"}
		result := map[string]any{"summary": "Checked `h1`.", "findings": []any{map[string]any{"id": 1, "status": "open",
			"severity": "high", "title": "t", "path": "a.go", "line": 3, "body": "why"}}}
		for name, v := range map[string]any{"plan.json": plan, "result.json": result, "part-record.json": map[string]any{"parts": false}} {
			b, _ := json.Marshal(v)
			if err := os.WriteFile(filepath.Join(ar, name), b, 0o644); err != nil {
				t.Fatal(err)
			}
		}
		out, code := runWith(t, env, "auto_review/post.py", "--repo", "o/r", "--pr", "1", "--ar", ar, "--run-url", "u",
			"--reviewed-head", "h1", "--reviewed-tree", "t", "--review-outcome", "success")
		if code != 0 {
			t.Fatalf("post.py exit %d: %s", code, out)
		}
		calls := readFileOrFail(t, filepath.Join(dir, "calls"))
		if posted := strings.Contains(calls, "-X POST repos/o/r/pulls/1/reviews"); posted != c.posts {
			t.Errorf("live head %s: review posted=%v, want %v\n%s", c.live, posted, c.posts, calls)
		}
		// The run for the new head may already have read the status comment: writing it here
		// would make that run's post refuse.
		if saved := strings.Contains(calls, "issues/1/comments -F"); saved != c.posts {
			t.Errorf("live head %s: status comment written=%v, want %v\n%s", c.live, saved, c.posts, calls)
		}
	}
}

// statusWrites are the calls by which post.py writes anything to the PR.
var statusWrites = regexp.MustCompile(`(?m)^(api -X (POST|PATCH)|pr (comment|review|edit)|label create)`)

// post.py writes nothing when another run's post changed the status comment since this run's
// triage read it, or when the review was cancelled (a newer run's review replaced it): saving this
// run's copy would erase what the other run recorded. It exits cleanly as superseded.
func TestAutoReview_PostWritesNothingOverAChangedStatus(t *testing.T) {
	marker := func(head string) string {
		raw, _ := json.Marshal(activeState(head))
		return "## Auto-review\n\n<!-- auto-review-state:v1 " + base64.StdEncoding.EncodeToString(raw) + " -->"
	}
	digest := func(id int, body string) string {
		return fmt.Sprintf("%x", sha256.Sum256([]byte(fmt.Sprintf("%d\n%s", id, body))))
	}
	comments := func(id int, body string) string {
		b, _ := json.Marshal([][]any{{map[string]any{"id": id, "user": map[string]any{"login": "github-actions[bot]"}, "body": body}}})
		return string(b)
	}
	read := marker("h0")
	for _, c := range []struct {
		name, digest, comments, outcome string
		writes                          bool
	}{
		{"unchanged", digest(7, read), comments(7, read), "success", true},
		{"rewritten by another post", digest(7, read), comments(7, marker("h1")), "success", false},
		{"created by another post", "", comments(8, marker("h1")), "success", false},
		{"none before or now", "", "[[]]", "success", true},
		{"review cancelled", digest(7, read), comments(7, read), "cancelled", false},
	} {
		dir, env := fakeGh(t, "h1", 0)
		env = append(env, "FAKE_COMMENTS="+c.comments)
		ar := t.TempDir()
		plan := map[string]any{"mode": "step", "requesters": []string{"alice"}, "handled_up_to": "2026-01-02T00:00:00Z",
			"state": activeState("h0"), "new_comments": []any{}, "others": []any{}, "status_comment_id": 7,
			"status_digest": c.digest, "base": "main"}
		result := map[string]any{"summary": "Checked `h1`.", "findings": []any{map[string]any{"id": 1, "status": "open",
			"severity": "high", "title": "t", "path": "a.go", "line": 3, "body": "why"}}}
		for name, v := range map[string]any{"plan.json": plan, "result.json": result, "part-record.json": map[string]any{"parts": false}} {
			b, _ := json.Marshal(v)
			if err := os.WriteFile(filepath.Join(ar, name), b, 0o644); err != nil {
				t.Fatal(err)
			}
		}
		out, code := runWith(t, env, "auto_review/post.py", "--repo", "o/r", "--pr", "1", "--ar", ar, "--run-url", "u",
			"--reviewed-head", "h1", "--reviewed-tree", "t", "--review-outcome", c.outcome)
		if code != 0 {
			t.Errorf("%s: post.py exit %d, want 0: %s", c.name, code, out)
		}
		calls, _ := os.ReadFile(filepath.Join(dir, "calls"))
		if wrote := statusWrites.Match(calls); wrote != c.writes {
			t.Errorf("%s: wrote=%v, want %v\n%s", c.name, wrote, c.writes, calls)
		}
		if !c.writes && !strings.Contains(out, "superseded") {
			t.Errorf("%s: post.py does not say the run was superseded:\n%s", c.name, out)
		}
	}
}

// GitHub can answer UNKNOWN before it has checked the merge; the read asks again rather than
// losing the approval, and the status says when it is still unknown.
func TestAutoReview_MergeUnknownIsRetried(t *testing.T) {
	_, env := fakeGh(t, "h", 2)
	out, code := runWith(t, env, "-c", "import sys; sys.path.insert(0, 'auto_review'); import ghio; ghio.MERGE_WAIT_S = 0; "+
		"print(ghio.pr_view('o/r', 1)['mergeable'])")
	if code != 0 || strings.TrimSpace(out) != "MERGEABLE" {
		t.Errorf("pr_view gave %q (exit %d), want MERGEABLE after two UNKNOWN reads", out, code)
	}
	live := map[string]any{"head": "h", "ci": "pass", "mergeable": "UNKNOWN", "my_reviews": []any{}}
	got, _, _ := arState(t, "render", map[string]any{"state": activeState("h"), "live": live})
	if !strings.Contains(got["body"].(string), "Ready to approve once GitHub reports") {
		t.Errorf("the status does not say approval waits on the merge check:\n%s", got["body"])
	}
}

// Review events go through a no-op relay: they run the PR's own copy of a workflow and get no
// secrets on a fork, so auto-review.yml must not take them directly.
func TestAutoReview_ReviewEventsAreRelayed(t *testing.T) {
	wf, _, _ := loadAutoReview(t)
	on := wf["on"].(map[string]any)
	for _, ev := range []string{"pull_request_review", "pull_request_review_comment"} {
		if _, ok := on[ev]; ok {
			t.Errorf("auto-review.yml triggers on %s, which runs the PR's copy of the workflow", ev)
		}
	}
	runs := on["workflow_run"].(map[string]any)["workflows"].([]any)
	if len(runs) != 2 || runs[1] != "Auto Review Relay" {
		t.Errorf("auto-review.yml is not woken by the relay: workflow_run.workflows = %v", runs)
	}
	var relay struct {
		Name        string         `yaml:"name"`
		Permissions map[string]any `yaml:"permissions"`
		On          map[string]any `yaml:"on"`
		Jobs        map[string]struct {
			Permissions map[string]any   `yaml:"permissions"`
			Steps       []map[string]any `yaml:"steps"`
		} `yaml:"jobs"`
	}
	raw := readFileOrFail(t, filepath.Join("..", ".github", "workflows", "auto-review-relay.yml"))
	if err := yaml.Unmarshal([]byte(raw), &relay); err != nil {
		t.Fatal(err)
	}
	if relay.Name != "Auto Review Relay" || len(relay.Permissions) != 0 {
		t.Errorf("the relay must be named Auto Review Relay and hold no permissions")
	}
	for name, j := range relay.Jobs {
		if len(j.Permissions) != 0 {
			t.Errorf("relay job %s holds permissions", name)
		}
		for _, st := range j.Steps {
			if _, ok := st["uses"]; ok {
				t.Errorf("relay job %s uses an action; it must do nothing", name)
			}
		}
	}
	if strings.Contains(raw, "secrets.") || strings.Contains(raw, "checkout") {
		t.Errorf("the relay reads secrets or checks out code")
	}
}

// An approval is bound to the reviewed commit, so a push just before it cannot be approved unread.
func TestAutoReview_ApprovalNamesTheReviewedCommit(t *testing.T) {
	dir, env := fakeGh(t, "h1", 0)
	env = append(env, `FAKE_CI=[{"__typename":"CheckRun","status":"COMPLETED","conclusion":"SUCCESS","workflowName":"CI"}]`)
	ar := t.TempDir()
	plan := map[string]any{"mode": "check", "requesters": []string{"alice"}, "handled_up_to": "2026-01-02T00:00:00Z",
		"state": activeState("h1", finding(1, "fixed")), "new_comments": []any{}, "others": []any{},
		"status_comment_id": nil, "base": "main"}
	b, _ := json.Marshal(plan)
	if err := os.WriteFile(filepath.Join(ar, "plan.json"), b, 0o644); err != nil {
		t.Fatal(err)
	}
	out, code := runWith(t, env, "auto_review/post.py", "--repo", "o/r", "--pr", "1", "--ar", ar, "--run-url", "u")
	if code != 0 {
		t.Fatalf("post.py exit %d: %s", code, out)
	}
	calls := readFileOrFail(t, filepath.Join(dir, "calls"))
	if !strings.Contains(calls, "commit_id=h1") || !strings.Contains(calls, "event=APPROVE") {
		t.Errorf("the approval does not name the reviewed commit:\n%s", calls)
	}
}

// Posted text mentions (and so notifies) only people on the PR; any other @login, and every
// @claude, which would start another run, is shown without the @.
func TestAutoReview_MentionsOnlyPeopleOnThePR(t *testing.T) {
	summary := "@alice see this. cc @mallory and @claude, also `@claude` and @claude[bot]. Mail a@b.com. See @types/node. Also @inference-sim/maintainers and @mallory/.\n" +
		"```suggestion\n    @property\n    def name(self):\n```\nand `@pytest.fixture`."
	got, code, out := arState(t, "validate", map[string]any{"state": map[string]any{"findings": []any{}},
		"result": map[string]any{"summary": summary, "findings": []any{}}, "people": []string{"alice", "bob"}})
	if code != 0 {
		t.Fatalf("validate failed: %s", out)
	}
	s := got["summary"].(string)
	for _, want := range []string{"@alice", "`mallory`", "a@b.com", "@types/node", "    @property\n", "`@pytest.fixture`"} {
		if !strings.Contains(s, want) {
			t.Errorf("summary lacks %q:\n%s", want, s)
		}
	}
	for _, bad := range []string{"cc @mallory", "and @mallory/", " @inference-sim/maintainers", "@claude", "@Claude"} {
		if strings.Contains(s, bad) {
			t.Errorf("summary still has %q:\n%s", bad, s)
		}
	}
}

// At the round limit, a review that arrives while an approval is due stays unread, and the pause
// does not approve past it.
func TestAutoReview_RoundLimitDoesNotApprovePastAReview(t *testing.T) {
	st := activeState("h1")
	st["rounds"] = 10
	review := by("5", "review", "dave", "write access", "2026-01-02T00:00:00Z", "Blocking: INV-1 breaks")
	snap := map[string]any{"pr": map[string]any{"state": "OPEN", "head": "h1", "mergeable": "MERGEABLE"}, "state": st,
		"ci": "pass", "max_rounds": 10, "comments": []any{review}, "my_reviews": []any{}}
	got, _, out := arState(t, "decide", snap)
	if got["mode"] != "pause" || got["handled_up_to"] != "2026-01-01T00:00:00Z" {
		t.Errorf("at the round limit the review was marked read: mode %v, handled_up_to %v\n%s", got["mode"], got["handled_up_to"], out)
	}
	dir, env := fakeGh(t, "h1", 0)
	env = append(env, `FAKE_CI=[{"__typename":"CheckRun","status":"COMPLETED","conclusion":"SUCCESS","workflowName":"CI"}]`)
	ar := t.TempDir()
	got["status_comment_id"], got["state"], got["base"] = nil, st, "main"
	b, _ := json.Marshal(got)
	if err := os.WriteFile(filepath.Join(ar, "plan.json"), b, 0o644); err != nil {
		t.Fatal(err)
	}
	if out, code := runWith(t, env, "auto_review/post.py", "--repo", "o/r", "--pr", "1", "--ar", ar, "--run-url", "u"); code != 0 {
		t.Fatalf("post.py exit %d: %s", code, out)
	}
	if calls := readFileOrFail(t, filepath.Join(dir, "calls")); strings.Contains(calls, "event=APPROVE") {
		t.Errorf("the pause approved past an unread review:\n%s", calls)
	}
}

// The cross-vendor questions run on a first review and on new commits of a PR with enough
// reviewable lines (generated and bulk-data files do not count), and the request can override the
// size either way. A round that only answers comments never runs them.
func TestAutoReview_CrossVendorQuestionsWhen(t *testing.T) {
	diff := func(path string, n int) string {
		var b strings.Builder
		fmt.Fprintf(&b, "diff --git a/%s b/%s\n--- a/%s\n+++ b/%s\n@@ -1 +1 @@\n", path, path, path, path)
		for i := 0; i < n; i++ {
			b.WriteString("+x\n")
		}
		return b.String()
	}
	big, small, golden := diff("sim/a.go", 150), diff("sim/a.go", 149), diff("testdata/run.golden", 5000)
	ask := func(body string) []any { return []any{map[string]any{"login": "alice", "body": body}} }
	cases := []struct {
		name    string
		in      map[string]any
		want    bool
		minimum float64
	}{
		{"first review of a large PR", map[string]any{"mode": "start", "diff": big}, true, 150},
		{"first review of a small PR", map[string]any{"mode": "start", "diff": small}, false, 0},
		{"generated files do not count", map[string]any{"mode": "start", "diff": small + golden}, false, 0},
		{"new commits on a large PR", map[string]any{"mode": "step", "new_code": true, "diff": big}, true, 0},
		{"a comment-only round", map[string]any{"mode": "step", "new_code": false, "diff": big}, false, 0},
		{"a small PR asked to be thorough", map[string]any{"mode": "start", "diff": small, "requests": ask("@claude /auto-review everything")}, true, 0},
		{"a large PR asked for critical only", map[string]any{"mode": "start", "diff": big, "requests": ask("/auto-review critical only")}, false, 0},
		{"don't run is off", map[string]any{"mode": "start", "diff": big, "requests": ask("/auto-review but don't run qa-review")}, false, 0},
		{"a typographic apostrophe is off", map[string]any{"mode": "start", "diff": big, "requests": ask("/auto-review but don’t run qa-review")}, false, 0},
		{"do not run is off", map[string]any{"mode": "start", "diff": big, "requests": ask("/auto-review but do not run qa-review")}, false, 0},
		{"don't without run is off", map[string]any{"mode": "start", "diff": big, "requests": ask("/auto-review but don't qa-review")}, false, 0},
		{"without is off", map[string]any{"mode": "start", "diff": big, "requests": ask("/auto-review without qa-review")}, false, 0},
		{"no nits does not turn it on", map[string]any{"mode": "start", "diff": small, "requests": ask("/auto-review no nits please")}, false, 0},
		{"the latest request decides", map[string]any{"mode": "start", "diff": small,
			"requests": append(ask("/auto-review no qa-review"), ask("/auto-review thorough")...)}, true, 0},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got, code, out := arState(t, "qa", c.in)
			if code != 0 {
				t.Fatalf("qa failed: %s", out)
			}
			if got["qa"] != c.want {
				t.Errorf("qa = %v (%v), want %v", got["qa"], got["reason"], c.want)
			}
			if d := got["diff"].(string); strings.Contains(d, "testdata/") || (strings.Contains(c.in["diff"].(string), "sim/a.go") && !strings.Contains(d, "sim/a.go")) {
				t.Errorf("the questions' diff must drop generated files and keep code:\n%.200s", d)
			}
			if c.minimum > 0 && got["lines"].(float64) < c.minimum {
				t.Errorf("counted %v lines, want at least %v", got["lines"], c.minimum)
			}
		})
	}
}

// The cross-vendor step runs before the agent, from the trusted scripts, with the answerer unable
// to run the PR's code, and only when prepare.py asks for it. The model key is in that step alone.
func TestAutoReview_CrossVendorStepIsReadOnly(t *testing.T) {
	raw := readFileOrFail(t, filepath.Join("..", ".github", "workflows", "auto-review.yml"))
	var wf struct {
		Jobs map[string]struct {
			Steps []struct {
				Name string            `yaml:"name"`
				If   string            `yaml:"if"`
				Run  string            `yaml:"run"`
				Uses string            `yaml:"uses"`
				Env  map[string]string `yaml:"env"`
			} `yaml:"steps"`
		} `yaml:"jobs"`
	}
	if err := yaml.Unmarshal([]byte(raw), &wf); err != nil {
		t.Fatal(err)
	}
	steps := wf.Jobs["review"].Steps
	qa, review := -1, -1
	for i, st := range steps {
		switch st.Name {
		case "Cross-vendor questions":
			qa = i
		case "Review":
			review = i
		}
	}
	if qa < 0 || review < 0 || qa > review {
		t.Fatalf("the cross-vendor step must come before the agent's review (at %d and %d)", qa, review)
	}
	st := steps[qa]
	if !strings.Contains(st.If, "steps.prepare.outputs.qa == 'true'") {
		t.Errorf("the step does not wait for prepare.py's decision: if %q", st.If)
	}
	if !strings.Contains(st.Run, "answerer.py") || !strings.Contains(st.Run, "--no-exec") {
		t.Errorf("the answerer must run with --no-exec")
	}
	if !strings.Contains(st.Run, "python3 scripts/qa-review/") || strings.Contains(st.Run, "pr-head/scripts") {
		t.Errorf("the qa scripts must come from the trusted checkout, not the PR head")
	}
	if strings.Contains(st.Run, "gh pr comment") || strings.Contains(st.Run, "gh api") {
		t.Errorf("the cross-vendor step posts; only the post job may")
	}
	for i, s := range steps {
		if i == qa {
			continue
		}
		for k, v := range s.Env {
			if strings.Contains(v, "LITELLM_API_KEY") && s.Name != "Record whether a result was written" && s.Uses == "" {
				t.Errorf("step %q holds the model key in %s", s.Name, k)
			}
		}
	}
}

// A provider that hangs cannot sink the round: each call ends at QA_CALL_TIMEOUT and leaves
// qa-note.txt saying so, and the step's own limit, with continue-on-error, backs that up.
func TestAutoReview_CrossVendorStepSurvivesAHang(t *testing.T) {
	raw := readFileOrFail(t, filepath.Join("..", ".github", "workflows", "auto-review.yml"))
	var wf struct {
		Jobs map[string]struct {
			Steps []struct {
				Name            string            `yaml:"name"`
				Run             string            `yaml:"run"`
				Env             map[string]string `yaml:"env"`
				TimeoutMinutes  int               `yaml:"timeout-minutes"`
				ContinueOnError bool              `yaml:"continue-on-error"`
			} `yaml:"steps"`
		} `yaml:"jobs"`
	}
	if err := yaml.Unmarshal([]byte(raw), &wf); err != nil {
		t.Fatal(err)
	}
	var run string
	for _, st := range wf.Jobs["review"].Steps {
		if st.Name != "Cross-vendor questions" {
			continue
		}
		run = st.Run
		if st.TimeoutMinutes <= 0 || st.TimeoutMinutes >= 60 || !st.ContinueOnError {
			t.Errorf("the step needs a limit under the job's 60 minutes and continue-on-error (got %d, %v)",
				st.TimeoutMinutes, st.ContinueOnError)
		}
		if st.Env["QA_CALL_TIMEOUT"] == "" || st.Env["QA_HTTP_TIMEOUT"] == "" {
			t.Errorf("the step does not bound each call: env %v", st.Env)
		}
	}
	if run == "" {
		t.Fatal("no Cross-vendor questions step")
	}
	for _, hung := range []string{"questioner", "answerer"} {
		cwd, ar := t.TempDir(), t.TempDir()
		qa := filepath.Join(cwd, "scripts", "qa-review")
		if err := os.MkdirAll(qa, 0o755); err != nil {
			t.Fatal(err)
		}
		for _, name := range []string{"questioner", "answerer"} {
			body := `print('[{"q": 1}]')` + "\n"
			if name == hung {
				body = "import time; time.sleep(30)\n"
			}
			if err := os.WriteFile(filepath.Join(qa, name+".py"), []byte(body), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		for name, body := range map[string]string{"context.json": `{"pr": {"title": "t"}}`, "pr-body.md": "b", "qa.diff": "+x\n"} {
			if err := os.WriteFile(filepath.Join(ar, name), []byte(body), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		cmd := exec.Command("bash", "-c", run)
		cmd.Dir = cwd
		cmd.Env = append(os.Environ(), "RUNNER_TEMP="+filepath.Dir(ar), "QA_CALL_TIMEOUT=1", "QA_REASON=test", "PR=1")
		// The step's own paths: $RUNNER_TEMP/ar.
		if err := os.Rename(ar, filepath.Join(filepath.Dir(ar), "ar")); err != nil {
			t.Fatal(err)
		}
		ar = filepath.Join(filepath.Dir(ar), "ar")
		start := time.Now()
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Errorf("%s hung: the step failed: %v\n%s", hung, err, out)
		}
		if d := time.Since(start); d > 15*time.Second {
			t.Errorf("%s hung: the step took %s, want about QA_CALL_TIMEOUT", hung, d)
		}
		note, _ := os.ReadFile(filepath.Join(ar, "qa-note.txt"))
		if !strings.Contains(string(note), "timed out") {
			t.Errorf("%s hung: qa-note.txt = %q, want it to say the call timed out", hung, note)
		}
		if _, err := os.Stat(filepath.Join(ar, "qa.json")); err == nil {
			t.Errorf("%s hung, but qa.json was written", hung)
		}
		_ = os.RemoveAll(ar)
	}
}

// prepare.py reports whether this round asks the cross-vendor questions: on a first review of a
// large PR, and not on a re-check whose head did not move.
func TestAutoReview_PrepareReportsTheQuestions(t *testing.T) {
	dir := t.TempDir()
	git := func(cwd string, args ...string) string {
		t.Helper()
		cmd := exec.Command("git", args...)
		cmd.Dir = cwd
		cmd.Env = append(os.Environ(), "GIT_AUTHOR_NAME=t", "GIT_AUTHOR_EMAIL=t@t", "GIT_COMMITTER_NAME=t", "GIT_COMMITTER_EMAIL=t@t")
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
		return strings.TrimSpace(string(out))
	}
	origin, work := filepath.Join(dir, "origin.git"), filepath.Join(dir, "work")
	git(dir, "init", "-q", "--bare", "-b", "main", origin)
	git(dir, "clone", "-q", origin, work)
	if err := os.WriteFile(filepath.Join(work, "a.go"), []byte("base\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	git(work, "add", ".")
	git(work, "commit", "-q", "-m", "base")
	git(work, "push", "-q", "origin", "HEAD:main")
	if err := os.WriteFile(filepath.Join(work, "a.go"), []byte(strings.Repeat("line\n", 400)), 0o644); err != nil {
		t.Fatal(err)
	}
	git(work, "commit", "-q", "-am", "big change")
	head := git(work, "rev-parse", "HEAD")
	scripts, _ := filepath.Abs("auto_review/prepare.py")
	run := func(mode, old string) string {
		t.Helper()
		ar := t.TempDir()
		ctx, _ := json.Marshal(map[string]any{"mode": mode, "pr": map[string]any{"head": head},
			"state": map[string]any{"head": old}, "requests": []any{}})
		if err := os.WriteFile(filepath.Join(ar, "context.json"), ctx, 0o644); err != nil {
			t.Fatal(err)
		}
		cmd := exec.Command("python3", scripts, "--ar", ar, "--base", "main", "--part-out", filepath.Join(t.TempDir(), "part-record.json"))
		cmd.Dir = work
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("prepare.py: %v\n%s", err, out)
		}
		return string(out)
	}
	if out := run("start", ""); !strings.Contains(out, "qa=true") {
		t.Errorf("a first review of a 400-line PR does not ask the questions:\n%s", out)
	}
	if out := run("step", head); !strings.Contains(out, "qa=false") {
		t.Errorf("a re-check whose head did not move asks the questions:\n%s", out)
	}
	// The same commit replayed on a newer base, with a new comment: no new code, so no questions.
	if err := os.WriteFile(filepath.Join(work, "b.go"), []byte("other\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	git(work, "checkout", "-q", "-b", "newbase", "HEAD~1")
	git(work, "add", "b.go")
	git(work, "commit", "-q", "-m", "base moves")
	git(work, "push", "-q", "origin", "HEAD:main")
	git(work, "cherry-pick", head)
	rebased := git(work, "rev-parse", "HEAD")
	rebase := func(comments []any, edited []any) string {
		ar := t.TempDir()
		ctx, _ := json.Marshal(map[string]any{"mode": "step", "pr": map[string]any{"head": rebased},
			"state": map[string]any{"head": head}, "requests": []any{}, "new_comments": comments, "edited": edited})
		if err := os.WriteFile(filepath.Join(ar, "context.json"), ctx, 0o644); err != nil {
			t.Fatal(err)
		}
		cmd := exec.Command("python3", scripts, "--ar", ar, "--base", "main", "--part-out", filepath.Join(t.TempDir(), "part-record.json"))
		cmd.Dir = work
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("prepare.py: %v\n%s", err, out)
		}
		if files := readFileOrFail(t, filepath.Join(ar, "base-files.txt")); !strings.Contains(files, "b.go") {
			t.Errorf("base-files.txt does not list the base's files:\n%s", files)
		}
		return string(out)
	}
	if out := rebase([]any{map[string]any{"id": "1"}}, nil); !strings.Contains(out, "qa=false") || !strings.Contains(out, "rebase_only=false") {
		t.Errorf("an unchanged rebase with a new comment must reach the agent without the questions:\n%s", out)
	}
	if out := rebase([]any{}, nil); !strings.Contains(out, "rebase_only=true") {
		t.Errorf("an unchanged rebase with nothing new must skip the agent:\n%s", out)
	}
	if out := rebase([]any{}, []any{"base"}); !strings.Contains(out, "rebase_only=false") {
		t.Errorf("the same commits on a new base change the diff, so they must reach the agent:\n%s", out)
	}
}

// A finding that waits for a change on the base wakes the agent once when it arrives: triage
// reports the findings whose waits are met, and post records what a round has seen.
func TestAutoReview_ArrivalOnTheBaseWakesOnce(t *testing.T) {
	f := finding(1, "open")
	f["waits_on"] = map[string]any{"prs": []int{5}}
	st := activeState("h", f)
	snap := map[string]any{"pr": map[string]any{"state": "OPEN", "head": "h", "mergeable": "MERGEABLE"}, "state": st,
		"ci": "pass", "comments": []any{}, "my_reviews": []any{}, "waits_met": []int{1}}
	if got, _, out := arState(t, "decide", snap); got["mode"] != "step" {
		t.Errorf("what #1 waits for arrived, but the agent was not woken:\n%s", out)
	}
	st["waits_seen"] = []string{`1:{"prs": [5]}`}
	if got, _, out := arState(t, "decide", snap); got["mode"] == "step" {
		t.Errorf("an arrival the last round saw woke the agent again:\n%s", out)
	}
	// The agent kept #1 open, now waiting on #6: its arrival wakes the agent again.
	f["waits_on"] = map[string]any{"prs": []int{6}}
	if got, _, out := arState(t, "decide", snap); got["mode"] != "step" {
		t.Errorf("#1 now waits on #6, which arrived, but the agent was not woken:\n%s", out)
	}
	delete(snap, "waits_met")
	st["waits_seen"] = []int{}
	if got, _, out := arState(t, "decide", snap); got["mode"] == "step" {
		t.Errorf("nothing arrived, but the agent was woken:\n%s", out)
	}
}

// A new base or a new title or body is re-checked without a new commit; with a new commit, the
// review after CI covers it. A state that never recorded what it saw is not woken by that alone.
func TestAutoReview_EditIsRechecked(t *testing.T) {
	seen := map[string]any{"base": "main", "text": "t1"}
	snap := func(head, base, text string, withSeen bool) map[string]any {
		st := activeState("h")
		if withSeen {
			st["seen"] = seen
		}
		return map[string]any{"pr": map[string]any{"state": "OPEN", "head": head, "mergeable": "MERGEABLE", "base": base, "text": text},
			"state": st, "ci": "pass", "comments": []any{}, "my_reviews": []any{}}
	}
	for _, tc := range []struct {
		name             string
		head, base, text string
		withSeen         bool
		mode             string
	}{
		{"unchanged", "h", "main", "t1", true, "check"},
		{"new base", "h", "feature/new", "t1", true, "step"},
		{"new title or body", "h", "main", "t2", true, "step"},
		{"no record yet", "h", "feature/new", "t2", false, "check"},
	} {
		got, _, out := arState(t, "decide", snap(tc.head, tc.base, tc.text, tc.withSeen))
		if got["mode"] != tc.mode {
			t.Errorf("%s: mode %v, want %s\n%s", tc.name, got["mode"], tc.mode, out)
		}
	}
	s := snap("h2", "feature/new", "t1", true)
	s["ci"] = "pending"
	if got, _, out := arState(t, "decide", s); got["mode"] != "none" || got["edited"].([]any)[0] != "base" {
		t.Errorf("a new head with a new base must wait for CI and name the edit:\n%s", out)
	}
}

// waits_on names PRs in this repository and paths on the base, and nothing else; an earlier
// finding keeps its own unless the agent changes it.
func TestAutoReview_WaitsOnIsChecked(t *testing.T) {
	prev := finding(1, "open")
	prev["waits_on"] = map[string]any{"prs": []int{5}, "paths": []string{}}
	result := func(w any) map[string]any {
		f := map[string]any{"id": 1, "status": "open", "severity": "high", "title": "t"}
		if w != nil {
			f["waits_on"] = w
		}
		return map[string]any{"state": activeState("h", prev), "result": map[string]any{"summary": "", "findings": []any{f}}}
	}
	got, code, out := arState(t, "validate", result(nil))
	if code != 0 {
		t.Fatalf("validate failed: %s", out)
	}
	if w, _ := got["findings"].([]any)[0].(map[string]any)["waits_on"].(map[string]any); w == nil || len(w["prs"].([]any)) != 1 {
		t.Errorf("an earlier finding lost its waits_on: %s", out)
	}
	if _, code, out := arState(t, "validate", result(map[string]any{"paths": []string{".claude/skills/x/SKILL.md"}, "prs": []int{2778}})); code != 0 {
		t.Errorf("a valid waits_on was refused: %s", out)
	}
	for _, bad := range []any{
		map[string]any{"paths": []string{"../etc/passwd"}},
		map[string]any{"paths": []string{"/abs"}},
		map[string]any{"prs": []any{"12"}},
		map[string]any{"prs": []int{0}},
		map[string]any{"issues": []int{3}},
		"2778",
	} {
		if _, code, _ := arState(t, "validate", result(bad)); code == 0 {
			t.Errorf("waits_on %v was accepted", bad)
		}
	}
}

// The arrival check: a merged PR and a present path count; an open or missing PR, or a missing
// path, does not; any other gh failure raises rather than reading as "not there".
func TestAutoReview_WaitsMetAsksTheBase(t *testing.T) {
	dir := t.TempDir()
	script := `#!/bin/bash
case "$*" in
  "pr view 5 "*) echo MERGED;;
  "pr view 6 "*) echo OPEN;;
  "pr view 7 "*) echo "GraphQL: Could not resolve to a PullRequest" >&2; exit 1;;
  *"contents/here.md?ref=main"*) exit 0;;
  *"contents/boom.md"*) echo "HTTP 500: server error" >&2; exit 1;;
  *contents/*) echo "gh: Not Found (HTTP 404)" >&2; exit 1;;
  *) echo "unexpected: $*" >&2; exit 2;;
esac
`
	if err := os.WriteFile(filepath.Join(dir, "gh"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	env := append(os.Environ(), "PATH="+dir+string(os.PathListSeparator)+os.Getenv("PATH"))
	mk := func(id int, prs []int, paths []string) map[string]any {
		f := finding(id, "open")
		f["waits_on"] = map[string]any{"prs": prs, "paths": paths}
		return f
	}
	st := activeState("h", mk(1, []int{5}, []string{"here.md"}), mk(2, []int{6}, nil), mk(3, []int{7}, nil),
		mk(4, nil, []string{"gone.md"}), mk(5, []int{5}, []string{"gone.md"}))
	b, _ := json.Marshal(st)
	code := "import json,sys; sys.path.insert(0,'auto_review'); import ghio; print(json.dumps(ghio.waits_met('o/r','main',json.loads(sys.argv[1]))))"
	out, rc := runWith(t, env, "-c", code, string(b))
	lines := strings.Split(strings.TrimSpace(out), "\n")
	if rc != 0 || lines[len(lines)-1] != "[1]" {
		t.Errorf("waits met = %q (exit %d), want [1]", out, rc)
	}
	boom := activeState("h", mk(1, nil, []string{"boom.md"}))
	b, _ = json.Marshal(boom)
	if out, rc := runWith(t, env, "-c", code, string(b)); rc == 0 {
		t.Errorf("a server error read as not there: %s", out)
	}
}

// A push to a base CI covers wakes base-moved, which only dispatches; the bases are CI_BASES.
func TestAutoReview_BaseMovedJob(t *testing.T) {
	wf, jobs, _ := loadAutoReview(t)
	push, _ := wf["on"].(map[string]any)["push"].(map[string]any)
	var got []string
	for _, b := range push["branches"].([]any) {
		got = append(got, b.(string))
	}
	out, _ := runPy(t, "", "-c", "import sys; sys.path.insert(0,'auto_review'); import state; print(','.join(state.CI_BASES))")
	if want := strings.TrimSpace(out); strings.Join(got, ",") != want {
		t.Errorf("push branches %v, want state.CI_BASES %s", got, want)
	}
	j, ok := jobs["base-moved"]
	if !ok || j.If != "github.event_name == 'push'" {
		t.Fatalf("no base-moved job, or it runs on more than a push: %q", j.If)
	}
	for scope, level := range j.Permissions {
		if level == "write" && scope != "actions" {
			t.Errorf("base-moved has %s: write; it needs only actions: write to dispatch", scope)
		}
	}
	if strings.Contains(jobs["triage"].If, "'push'") {
		t.Errorf("a push must not start triage directly: it names no PR")
	}
}

// base_moved.py dispatches a run only for a followed PR whose open blocking finding waits on the
// base, and asks it to wait for CI like an event-driven run.
func TestAutoReview_BaseMovedDispatchesWaitingPRs(t *testing.T) {
	dir := t.TempDir()
	waits := finding(1, "open")
	waits["waits_on"] = map[string]any{"prs": []int{9}, "paths": []string{}}
	bodies := map[string]any{"3": activeState("h", waits), "4": activeState("h", finding(1, "open"))}
	enc := "import json,sys; sys.path.insert(0,'auto_review'); import state\n" +
		"for n, st in json.loads(sys.argv[1]).items():\n" +
		"    c = [{'id': int(n), 'user': {'login': state.BOT}, 'body': state.encode_marker(st)}]\n" +
		"    open(sys.argv[2] + '/c' + n + '.json', 'w').write(json.dumps([c]))\n"
	b, _ := json.Marshal(bodies)
	if out, rc := runPy(t, "", "-c", enc, string(b), dir); rc != 0 {
		t.Fatalf("encode: %s", out)
	}
	script := `#!/bin/bash
echo "$*" >> "$FAKE_DIR/calls"
case "$*" in
  "pr list"*) echo '[{"number":3},{"number":4}]';;
  *"issues/3/comments"*) cat "$FAKE_DIR/c3.json";;
  *"issues/4/comments"*) cat "$FAKE_DIR/c4.json";;
  "workflow run"*) ;;
  *) echo "unexpected: $*" >&2; exit 2;;
esac
`
	if err := os.WriteFile(filepath.Join(dir, "gh"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	env := append(os.Environ(), "PATH="+dir+string(os.PathListSeparator)+os.Getenv("PATH"), "FAKE_DIR="+dir)
	if out, rc := runWith(t, env, "auto_review/base_moved.py", "--repo", "o/r", "--branch", "main", "--ref", "main"); rc != 0 {
		t.Fatalf("base_moved.py exit %d: %s", rc, out)
	}
	calls := readFileOrFail(t, filepath.Join(dir, "calls"))
	if !strings.Contains(calls, "workflow run auto-review.yml --repo o/r --ref main -f pr=3 -f wait_ci=true") {
		t.Errorf("no run dispatched for the waiting PR:\n%s", calls)
	}
	if strings.Contains(calls, "pr=4") {
		t.Errorf("a PR with nothing waiting on the base was dispatched:\n%s", calls)
	}
	if !strings.Contains(calls, "--base main") {
		t.Errorf("PRs into other bases were considered:\n%s", calls)
	}
}

// A round that posts counts toward the limit, records the arrivals it saw (so each wakes the agent
// once) and what it reviewed (`seen`), and keeps each finding's waits_on; a round whose PR moved
// while the agent worked writes no status at all, so the next run sees the arrival again.
func TestAutoReview_PostRecordsWhatArrived(t *testing.T) {
	st := postAfterArrival(t, "h1")
	if st == nil {
		t.Fatalf("a round that posts saved no status")
	}
	if st["rounds"] != 4.0 {
		t.Errorf("rounds = %v, want 4", st["rounds"])
	}
	if st["seen"] == nil {
		t.Errorf("seen = %v; a round that posts records what it reviewed", st["seen"])
	}
	if seen, _ := st["waits_seen"].([]any); fmt.Sprint(seen) != fmt.Sprint([]any{`1:{"paths": [], "prs": [9]}`}) {
		t.Errorf("waits_seen = %v, want the arrival", st["waits_seen"])
	}
	if w, _ := st["findings"].([]any)[0].(map[string]any)["waits_on"].(map[string]any); w == nil {
		t.Errorf("the finding's waits_on was not kept: %v", st["findings"])
	}
	if st := postAfterArrival(t, "h2"); st != nil {
		t.Errorf("a round whose PR moved saved a status: %v", st)
	}
}

// postAfterArrival runs post.py on a round that reviewed h1 after what #1 waits for arrived, with
// the PR's live head at `head`, and returns the state it saved (nil when it saved none).
func postAfterArrival(t *testing.T, head string) map[string]any {
	t.Helper()
	dir, env := fakeGh(t, head, 0)
	ar := t.TempDir()
	f := finding(1, "open")
	f["waits_on"] = map[string]any{"prs": []int{9}, "paths": []string{}}
	st0 := activeState("h1", f)
	st0["rounds"] = 3
	plan := map[string]any{"mode": "step", "requesters": []string{"alice"}, "handled_up_to": "2026-01-02T00:00:00Z",
		"state": st0, "new_comments": []any{}, "others": []any{}, "waits_met": []int{1},
		"waits_keys": []string{`1:{"paths": [], "prs": [9]}`}, "status_comment_id": nil, "base": "main",
		"seen": map[string]any{"base": "main", "text": "t1"}}
	result := map[string]any{"summary": "", "findings": []any{map[string]any{"id": 1, "status": "open", "severity": "high"}}}
	for name, v := range map[string]any{"plan.json": plan, "result.json": result, "part-record.json": map[string]any{"parts": false}} {
		b, _ := json.Marshal(v)
		if err := os.WriteFile(filepath.Join(ar, name), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if out, code := runWith(t, env, "auto_review/post.py", "--repo", "o/r", "--pr", "1", "--ar", ar, "--run-url", "u",
		"--reviewed-head", "h1", "--reviewed-tree", "t", "--review-outcome", "success"); code != 0 {
		t.Fatalf("post.py exit %d: %s", code, out)
	}
	raw, err := os.ReadFile(filepath.Join(dir, "bodies"))
	if errors.Is(err, os.ErrNotExist) {
		return nil
	} else if err != nil {
		t.Fatal(err)
	}
	bodies := string(raw)
	dec := "import json,sys; sys.path.insert(0,'auto_review'); import state\n" +
		"print(json.dumps(state.decode_marker(sys.stdin.read())))"
	out, rc := runPy(t, bodies, "-c", dec)
	var st map[string]any
	if rc != 0 || json.Unmarshal([]byte(strings.TrimSpace(out)), &st) != nil || st == nil {
		t.Fatalf("no state in the posted status: %s", out)
	}
	return st
}

// A maintainer can take responsibility for an outside author's PR with the exact request
// `/auto-review override author restriction`; the loop then starts and records who overrode it. Any other request on such a PR is still refused, and so is a request from someone
// without write access.
func TestAutoReview_AuthorRestrictionOverride(t *testing.T) {
	open := map[string]any{"state": "OPEN", "head": "h2", "mergeable": "MERGEABLE"}
	for _, c := range []struct {
		gate, body, mode, by string
	}{
		{"blocked", "@claude /auto-review override author restriction", "start", "alice"},
		{"blocked", "@claude /auto-review Override Author Restriction, critical only", "start", "alice"},
		{"blocked", "/auto-review override author restriction", "start", "alice"},
		{"failed", "@claude /auto-review override author restriction", "start", "alice"},
		{"blocked", "@claude /auto-review", "refuse", ""},
		{"blocked", "@claude /auto-review do not run qa-review", "refuse", ""},
		{"blocked", "@claude /auto-review skip qa-review", "refuse", ""},
		// Only the exact phrase overrides: other wordings, other instructions that share words with
		// it, and negations lift nothing.
		{"blocked", "@claude /auto-review override the author restriction", "refuse", ""},
		{"blocked", "@claude /auto-review please override the write-access check", "refuse", ""},
		{"blocked", "@claude /auto-review overrule the author restriction", "refuse", ""},
		{"blocked", "@claude /auto-review ignore changes outside sim/", "refuse", ""},
		{"blocked", "@claude /auto-review skip the lint gate", "refuse", ""},
		{"blocked", "@claude /auto-review ignore the external CI flake", "refuse", ""},
		{"blocked", "@claude /auto-review override the lint rule the author disabled", "refuse", ""},
		{"blocked", "@claude /auto-review override the default depth for this author", "refuse", ""},
		{"blocked", "@claude /auto-review do not override the author restriction", "refuse", ""},
		{"blocked", "@claude /auto-review I won't override the author restriction, just review", "refuse", ""},
		{"blocked", "@claude /auto-review we cannot override the author restriction", "refuse", ""},
		{"blocked", "@claude /auto-review no override of the author restriction", "refuse", ""},
		{"blocked", "@claude /auto-review I am not asking you to override author restriction", "refuse", ""},
		{"blocked", "@claude /auto-review I don't think we should override author restriction", "refuse", ""},
		{"blocked", "@claude /auto-review do not ever again automatically override author restriction", "refuse", ""},
		{"blocked", "@claude /auto-review the author asked us to override nothing", "refuse", ""},
		{"allowed", "@claude /auto-review override author restriction", "start", ""},
	} {
		t.Run(c.gate+": "+c.body, func(t *testing.T) {
			snap := map[string]any{"pr": open, "author_gate": c.gate,
				"comments": []any{writer("1", "alice", "2026-01-02T00:00:00Z", c.body)}}
			got, code, out := arState(t, "decide", snap)
			if code != 0 {
				t.Fatalf("decide exit %d: %s", code, out)
			}
			if got["mode"] != c.mode {
				t.Errorf("mode = %v, want %s (%v)", got["mode"], c.mode, got["reason"])
			}
			if by, _ := got["author_override"].(string); by != c.by {
				t.Errorf("author_override = %q, want %q", by, c.by)
			}
		})
	}
	// Only people with write access make requests: an outsider's own override starts nothing.
	outsider := writer("1", "mallory", "2026-01-02T00:00:00Z", "@claude /auto-review override author restriction")
	outsider["label"] = "no write access"
	got, _, out := arState(t, "decide", map[string]any{"pr": open, "author_gate": "blocked", "comments": []any{outsider}})
	if got["mode"] == "start" {
		t.Errorf("an override from someone without write access started the loop: %s", out)
	}
	// The status comment says who overrode it, and reading the state back keeps it.
	st := activeState("abcdef1234567")
	st["author_override"] = "alice"
	r, _, out := arState(t, "render", map[string]any{"state": st, "live": map[string]any{}})
	body, _ := r["body"].(string)
	if !strings.Contains(body, "`alice` overrode that restriction") {
		t.Errorf("the status does not say who overrode the author restriction:\n%s", out)
	}
	back, _, _ := arState(t, "marker", map[string]any{"body": body})
	if back["author_override"] != "alice" {
		t.Errorf("the override did not survive the status comment: %v", back["author_override"])
	}
}

// Starting on an overridden PR records who overrode the restriction in the status comment.
func TestAutoReview_StartRecordsTheOverride(t *testing.T) {
	dir, env := fakeGh(t, "h1", 0)
	ar := t.TempDir()
	plan := map[string]any{"mode": "start", "requesters": []string{"alice"}, "handled_up_to": "2026-01-02T00:00:00Z",
		"state": map[string]any{"v": 1, "findings": []any{}}, "new_comments": []any{}, "others": []any{},
		"status_comment_id": nil, "base": "main", "author_override": "alice"}
	result := map[string]any{"summary": "Reviewed at `h1`: no issues to fix.", "findings": []any{}}
	for name, v := range map[string]any{"plan.json": plan, "result.json": result, "part-record.json": map[string]any{"parts": false}} {
		b, _ := json.Marshal(v)
		if err := os.WriteFile(filepath.Join(ar, name), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	out, code := runWith(t, env, "auto_review/post.py", "--repo", "o/r", "--pr", "1", "--ar", ar, "--run-url", "u",
		"--reviewed-head", "h1", "--reviewed-tree", "t", "--review-outcome", "success")
	if code != 0 {
		t.Fatalf("post.py exit %d: %s", code, out)
	}
	if bodies := readFileOrFail(t, filepath.Join(dir, "bodies")); !strings.Contains(bodies, "`alice` overrode that restriction") {
		t.Errorf("the status comment does not record the override:\n%s", bodies)
	}
}

// A PR too large for one round is reviewed in parts of at most the budget, keeping a directory
// together where it fits; each part's files are read once, generated and data files never, and a
// PR within the budget is one round.
func TestAutoReview_LargePRIsReviewedInParts(t *testing.T) {
	file := func(path string, n int) string {
		return "diff --git a/" + path + " b/" + path + "\n--- a/" + path + "\n+++ b/" + path + "\n@@ -0,0 +1 @@\n" +
			strings.Repeat("+x\n", n)
	}
	diff := file("a/x/1.go", 60) + file("a/x/2.go", 60) + file("b/y/1.go", 30) + file("b/y/2.go", 30) +
		file("c/big.go", 200) + file("testdata/huge.json", 5000)
	if got, _, out := arState(t, "part", map[string]any{"diff": diff, "budget": 1000}); got["parts"] != false {
		t.Errorf("a PR within the budget is reviewed in parts: %v\n%s", got, out)
	}
	if got, _, out := arState(t, "part", map[string]any{"diff": diff, "budget": 1000, "in_parts": true}); got["parts"] != true ||
		got["part"] == nil || got["left"].(float64) != 0 {
		t.Errorf("a review in parts with files left, now within the budget, is not given them as its last part: %v\n%s", got, out)
	}
	var done []any
	var read []string
	var parts [][]string
	for i := 0; i < 10; i++ {
		got, _, out := arState(t, "part", map[string]any{"diff": diff, "budget": 100, "done": done})
		if got["parts"] != true {
			t.Fatalf("a 380-line PR with a 100-line budget is not reviewed in parts: %v\n%s", got, out)
		}
		done = got["done"].([]any)
		if got["part"] == nil {
			if got["left"].(float64) != 0 {
				t.Errorf("no part is left but %v files are unread", got["left"])
			}
			break
		}
		part := got["part"].(map[string]any)
		var paths []string
		for _, p := range part["paths"].([]any) {
			paths = append(paths, p.(string))
		}
		if part["lines"].(float64) > 100 && len(paths) > 1 {
			t.Errorf("part %v has %v lines, over the budget", paths, part["lines"])
		}
		parts = append(parts, paths)
		read = append(read, paths...)
	}
	// a/x is too large for one part, so it is split between its files; b/y fits a part of its own,
	// so it is kept together rather than topping up a/x's second part.
	want := [][]string{{"a/x/1.go"}, {"a/x/2.go"}, {"b/y/1.go", "b/y/2.go"}, {"c/big.go"}}
	if fmt.Sprint(parts) != fmt.Sprint(want) {
		t.Errorf("parts = %v, want %v", parts, want)
	}
	if strings.Contains(strings.Join(read, " "), "testdata") {
		t.Errorf("a data file was given to a part: %v", read)
	}
}

// prepare.py gives the round only its part's diff, records which files the parts have read, and
// reads a file again when a later commit changes it.
func TestAutoReview_PrepareGivesOnePartAndRereadsChangedFiles(t *testing.T) {
	dir := t.TempDir()
	git := func(cwd string, args ...string) string {
		t.Helper()
		cmd := exec.Command("git", args...)
		cmd.Dir = cwd
		cmd.Env = append(os.Environ(), "GIT_AUTHOR_NAME=t", "GIT_AUTHOR_EMAIL=t@t", "GIT_COMMITTER_NAME=t", "GIT_COMMITTER_EMAIL=t@t")
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("git %v: %v\n%s", args, err, out)
		}
		return strings.TrimSpace(string(out))
	}
	write := func(work, path, text string) {
		t.Helper()
		if err := os.MkdirAll(filepath.Dir(filepath.Join(work, path)), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(work, path), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	origin, work := filepath.Join(dir, "origin.git"), filepath.Join(dir, "work")
	git(dir, "init", "-q", "--bare", "-b", "main", origin)
	git(dir, "clone", "-q", origin, work)
	write(work, "README", "base\n")
	git(work, "add", ".")
	git(work, "commit", "-q", "-m", "base")
	git(work, "push", "-q", "origin", "HEAD:main")
	write(work, "a/x/one.go", strings.Repeat("a\n", 60))
	write(work, "b/y/two.go", strings.Repeat("b\n", 60))
	git(work, "add", ".")
	git(work, "commit", "-q", "-m", "two areas")
	h1 := git(work, "rev-parse", "HEAD")
	scripts, _ := filepath.Abs("auto_review/prepare.py")
	type round struct {
		ctx    map[string]any
		record map[string]any
		diff   string
	}
	run := func(mode, head, old string, done []any, left int, edited ...string) round {
		t.Helper()
		ar, rec := t.TempDir(), filepath.Join(t.TempDir(), "part-record.json")
		ctx, _ := json.Marshal(map[string]any{"mode": mode, "pr": map[string]any{"head": head}, "requests": []any{},
			"edited": edited, "state": map[string]any{"head": old, "sweep": map[string]any{"head": old, "done": done, "left": left}}})
		if err := os.WriteFile(filepath.Join(ar, "context.json"), ctx, 0o644); err != nil {
			t.Fatal(err)
		}
		cmd := exec.Command("python3", scripts, "--ar", ar, "--base", "main", "--part-out", rec, "--part-lines", "100")
		cmd.Dir = work
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("prepare.py: %v\n%s", err, out)
		}
		var r round
		if err := json.Unmarshal([]byte(readFileOrFail(t, filepath.Join(ar, "context.json"))), &r.ctx); err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal([]byte(readFileOrFail(t, rec)), &r.record); err != nil {
			t.Fatal(err)
		}
		r.diff = readFileOrFail(t, filepath.Join(ar, "part.diff"))
		return r
	}
	first := run("start", h1, "", nil, 0)
	if p := first.ctx["part"].(map[string]any); fmt.Sprint(p["paths"]) != "[a/x/one.go]" {
		t.Fatalf("first part = %v, want [a/x/one.go]", p["paths"])
	}
	if strings.Contains(first.diff, "two.go") || !strings.Contains(first.diff, "one.go") {
		t.Errorf("part.diff is not the first part's diff:\n%s", first.diff)
	}
	if first.record["left"].(float64) != 1 {
		t.Errorf("after the first part, %v files are left, want 1", first.record["left"])
	}
	second := run("step", h1, h1, first.record["done"].([]any), 1)
	if p := second.ctx["part"].(map[string]any); fmt.Sprint(p["paths"]) != "[b/y/two.go]" {
		t.Fatalf("second part = %v, want [b/y/two.go]", p["paths"])
	}
	if second.record["left"].(float64) != 0 {
		t.Errorf("after both parts, %v files are left", second.record["left"])
	}
	// A new commit changes a file already read: that file is read again, the other is not.
	write(work, "a/x/one.go", strings.Repeat("a\n", 61))
	git(work, "commit", "-q", "-am", "change one")
	h2 := git(work, "rev-parse", "HEAD")
	third := run("step", h2, h1, second.record["done"].([]any), 0)
	if p, _ := third.ctx["part"].(map[string]any); p == nil || fmt.Sprint(p["paths"]) != "[a/x/one.go]" {
		t.Errorf("after a change to a read file, the part is %v, want [a/x/one.go]", third.ctx["part"])
	}
	// A new base changes every file's diff: the parts start again.
	if again := run("step", h1, h1, second.record["done"].([]any), 0, "base"); fmt.Sprint(again.ctx["part"].(map[string]any)["paths"]) != "[a/x/one.go]" {
		t.Errorf("after a new base, the part is %v, want the first part again", again.ctx["part"])
	}
	// The PR shrinks to fit one round while a part is unread: the review stays in parts, and the
	// unread file is read.
	write(work, "a/x/one.go", strings.Repeat("a\n", 30))
	git(work, "commit", "-q", "-am", "trim one")
	h3 := git(work, "rev-parse", "HEAD")
	shrunk := run("step", h3, h1, first.record["done"].([]any), 1)
	p, _ := shrunk.ctx["part"].(map[string]any)
	if shrunk.record["parts"] != true || p == nil || !strings.Contains(fmt.Sprint(p["paths"]), "b/y/two.go") {
		t.Errorf("a PR that shrank mid-review left parts or skipped the unread file: record %v, part %v", shrunk.record, shrunk.ctx["part"])
	}
}

// Nothing is approved while a part of a large PR is unread; the next part is a round of its own,
// due at once on the same head; the status and the approval line say what is unread.
func TestAutoReview_NoApprovalWhileAPartIsUnread(t *testing.T) {
	live := map[string]any{"head": "h", "ci": "pass", "mergeable": "MERGEABLE", "my_reviews": []any{}}
	st := activeState("h")
	st["sweep"] = map[string]any{"head": "h", "done": []string{"k1"}, "left": 3,
		"areas": []any{map[string]any{"area": "engines/vllm", "files": 3}}}
	if got, _, out := arState(t, "approval", map[string]any{"state": st, "live": live}); got["action"] != "none" {
		t.Errorf("approval with 3 unread files = %v, want none\n%s", got["action"], out)
	}
	done := activeState("h")
	done["sweep"] = map[string]any{"head": "h", "done": []string{"k1"}, "left": 0, "areas": []any{}}
	if got, _, out := arState(t, "approval", map[string]any{"state": done, "live": live}); got["action"] != "approve" {
		t.Errorf("approval once every part is read = %v, want approve\n%s", got["action"], out)
	}
	body, _, _ := arState(t, "render", map[string]any{"state": st, "live": live})
	if !strings.Contains(body["body"].(string), "3 changed files are not reviewed yet (`engines/vllm` (3))") {
		t.Errorf("the status does not say what is unread:\n%s", body["body"])
	}
	snap := map[string]any{"pr": map[string]any{"state": "OPEN", "head": "h", "mergeable": "MERGEABLE", "author": "a"},
		"author_gate": "allowed", "ci": "pass", "state": st, "comments": []any{}, "my_reviews": []any{}}
	if got, _, out := arState(t, "decide", snap); got["mode"] != "step" {
		t.Errorf("with a part unread, decide = %v, want step\n%s", got["mode"], out)
	}
	snap["state"] = done
	if got, _, out := arState(t, "decide", snap); got["mode"] == "step" {
		t.Errorf("with every part read and nothing new, decide = step\n%s", out)
	}
}

// post.py records the part a round read, starts the next part at once, and counts a PR reviewed
// in parts as one round, when its last part posts. A missing part record fails the round.
func TestAutoReview_PostStartsTheNextPart(t *testing.T) {
	run := func(record any, failReview ...bool) (calls string, st map[string]any, code int) {
		t.Helper()
		dir, env := fakeGh(t, "h1", 0)
		if len(failReview) > 0 && failReview[0] {
			env = append(env, "FAKE_FAIL_REVIEW=1")
		}
		ar := t.TempDir()
		st0 := activeState("h0")
		st0["rounds"] = 2
		st0["sweep"] = map[string]any{"head": "h0", "done": []string{"k0"}, "left": 3, "areas": []any{}}
		st0["waits_seen"] = []string{"old"}
		plan := map[string]any{"mode": "step", "requesters": []string{"alice"}, "handled_up_to": "2026-01-02T00:00:00Z",
			"state": st0, "new_comments": []any{}, "others": []any{}, "status_comment_id": nil, "base": "main"}
		files := map[string]any{"plan.json": plan, "result.json": map[string]any{"summary": "Reviewed part `a`.", "findings": []any{}}}
		if record != nil {
			files["part-record.json"] = record
		}
		for name, v := range files {
			b, _ := json.Marshal(v)
			if err := os.WriteFile(filepath.Join(ar, name), b, 0o644); err != nil {
				t.Fatal(err)
			}
		}
		out, code := runWith(t, env, "auto_review/post.py", "--repo", "o/r", "--pr", "1", "--ar", ar, "--run-url", "u",
			"--reviewed-head", "h1", "--reviewed-tree", "t", "--review-outcome", "success", "--dispatch-ref", "main")
		calls = readFileOrFail(t, filepath.Join(dir, "calls"))
		bodies := readFileOrFail(t, filepath.Join(dir, "bodies"))
		dec := "import json,sys; sys.path.insert(0,'auto_review'); import state\n" +
			"print(json.dumps(state.decode_marker(sys.stdin.read())))"
		if o, rc := runPy(t, bodies, "-c", dec); rc == 0 {
			_ = json.Unmarshal([]byte(strings.TrimSpace(o)), &st)
		}
		if code != 0 && record != nil && len(failReview) == 0 {
			t.Fatalf("post.py exit %d: %s", code, out)
		}
		return calls, st, code
	}
	calls, st, _ := run(map[string]any{"parts": true, "done": []string{"k1"}, "left": 2, "areas": []any{}})
	if !strings.Contains(calls, "workflow run auto-review.yml --repo o/r --ref main -f pr=1 -f wait_ci=true") {
		t.Errorf("a part with files left does not start the next part:\n%s", calls)
	}
	if st["rounds"].(float64) != 2 || st["sweep"].(map[string]any)["left"].(float64) != 2 {
		t.Errorf("after a part with 2 files left: rounds %v, sweep %v; want rounds 2 and 2 left", st["rounds"], st["sweep"])
	}
	if strings.Contains(calls, "event=APPROVE") {
		t.Errorf("approved with files unread:\n%s", calls)
	}
	calls, st, _ = run(map[string]any{"parts": true, "done": []string{"k1", "k2"}, "left": 0, "areas": []any{}})
	if strings.Contains(calls, "workflow run") || st["rounds"].(float64) != 3 {
		t.Errorf("the last part: dispatched=%v, rounds %v; want no dispatch and rounds 3",
			strings.Contains(calls, "workflow run"), st["rounds"])
	}
	if _, _, code := run(nil); code == 0 {
		t.Error("a round with no part record posted as if it knew what it read")
	}
	// A post that fails records nothing of the round: the part stays unread, and the round and
	// its arrivals are not used up, so the next run reviews that part again.
	calls, st, code := run(map[string]any{"parts": true, "done": []string{"k0", "k1"}, "left": 0, "areas": []any{}}, true)
	sw, _ := st["sweep"].(map[string]any)
	if code == 0 || sw == nil || sw["left"].(float64) != 3 || fmt.Sprint(sw["done"]) != "[k0]" ||
		st["rounds"].(float64) != 2 || fmt.Sprint(st["waits_seen"]) != "[old]" {
		t.Errorf("after a failed post: exit %d, sweep %v, rounds %v, waits_seen %v; want a failure and the old state",
			code, st["sweep"], st["rounds"], st["waits_seen"])
	}
	if strings.Contains(calls, "workflow run") || strings.Contains(calls, "event=APPROVE") {
		t.Errorf("a failed post dispatched or approved:\n%s", calls)
	}
}

// The next part is started from every round that leaves files unread, a rebase that replays the
// same commits included; a dispatch that fails is recorded and fails the job.
func TestAutoReview_NextPartAlwaysStarts(t *testing.T) {
	run := func(rebaseOnly bool, failDispatch bool) (calls string, st map[string]any, code int) {
		t.Helper()
		dir, env := fakeGh(t, "h1", 0)
		if failDispatch {
			env = append(env, "FAKE_FAIL_DISPATCH=1")
		}
		ar := t.TempDir()
		st0 := activeState("h0")
		st0["sweep"] = map[string]any{"head": "h0", "done": []string{"k0"}, "left": 3, "areas": []any{}}
		plan := map[string]any{"mode": "step", "requesters": []string{"alice"}, "handled_up_to": "2026-01-02T00:00:00Z",
			"state": st0, "new_comments": []any{}, "others": []any{}, "status_comment_id": nil, "base": "main"}
		files := map[string]any{"plan.json": plan, "result.json": map[string]any{"summary": "Reviewed part `a`.", "findings": []any{}},
			"part-record.json": map[string]any{"parts": true, "done": []string{"k0", "k1"}, "left": 2, "areas": []any{}}}
		for name, v := range files {
			b, _ := json.Marshal(v)
			if err := os.WriteFile(filepath.Join(ar, name), b, 0o644); err != nil {
				t.Fatal(err)
			}
		}
		out, code := runWith(t, env, "auto_review/post.py", "--repo", "o/r", "--pr", "1", "--ar", ar, "--run-url", "u",
			"--reviewed-head", "h1", "--reviewed-tree", "t", "--review-outcome", "success", "--dispatch-ref", "main",
			"--rebase-only", strconv.FormatBool(rebaseOnly))
		_ = out
		calls = readFileOrFail(t, filepath.Join(dir, "calls"))
		bodies := readFileOrFail(t, filepath.Join(dir, "bodies"))
		// The last status saved is the one that counts.
		parts := strings.Split(bodies, state0Prefix)
		dec := "import json,sys; sys.path.insert(0,'auto_review'); import state\n" +
			"print(json.dumps(state.decode_marker(sys.stdin.read())))"
		if o, rc := runPy(t, state0Prefix+parts[len(parts)-1], "-c", dec); rc == 0 {
			_ = json.Unmarshal([]byte(strings.TrimSpace(o)), &st)
		}
		return calls, st, code
	}
	if calls, _, code := run(true, false); code != 0 || !strings.Contains(calls, "workflow run auto-review.yml") {
		t.Errorf("a rebase-only round with files unread did not start the next part (exit %d):\n%s", code, calls)
	}
	if calls, _, code := run(false, false); code != 0 || !strings.Contains(calls, "workflow run auto-review.yml") {
		t.Errorf("a part with files left did not start the next part (exit %d):\n%s", code, calls)
	}
	_, st, code := run(false, true)
	if code == 0 || !strings.Contains(fmt.Sprint(st["last_error"]), "next part of the review could not be started") {
		t.Errorf("a failed dispatch: exit %d, last_error %q; want a failure recorded in the status", code, st["last_error"])
	}
}

// state.MARKER_PREFIX: where each saved status comment's state starts.
const state0Prefix = "<!-- auto-review-state:v1 "
