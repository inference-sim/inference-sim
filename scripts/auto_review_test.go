package scripts_test

// Tests for the /auto-review loop (scripts/auto_review/, run by an external reviewing agent). The
// decisions are pure functions in scripts/auto_review/state.py, exercised here through its CLI;
// triage.py and post.py run against a fake gh.

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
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
	t.Parallel()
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
		// A new head is re-checked at once, whatever CI on it says.
		{"a new head is re-checked with CI passed",
			map[string]any{"pr": open, "state": activeState("h1"), "ci": "pass"},
			"step"},
		{"a new head is re-checked with CI failed",
			map[string]any{"pr": open, "state": activeState("h1"), "ci": "fail"},
			"step"},
		{"a new head is re-checked while CI on it runs",
			map[string]any{"pr": open, "state": activeState("h1"), "ci": "pending"},
			"step"},
		{"a new head is re-checked with CI cancelled",
			map[string]any{"pr": open, "state": activeState("h1"), "ci": "cancelled"},
			"step"},
		{"a new head is re-checked before CI on it has started",
			map[string]any{"pr": open, "state": activeState("h1"), "ci": "none"},
			"step"},
		{"a comment that mentions the bot is answered",
			map[string]any{"pr": open, "state": activeState("h2"), "comments": []any{writer("2", "bob", "2026-01-03T00:00:00Z", "@claude #1 is wrong: see x.go:5")}},
			"step"},
		// Only the approval check runs: nothing open, nothing for the agent.
		{"a comment addressed to no one does not wake the agent",
			map[string]any{"pr": open, "state": activeState("h2"), "ci": "pending", "comments": []any{writer("2", "bob", "2026-01-03T00:00:00Z", "thanks, @dave ok?")}},
			"check"},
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
			"check"},
		{"a second requester is acknowledged, not re-reviewed",
			map[string]any{"pr": open, "state": activeState("h2"), "ci": "pending", "comments": []any{writer("3", "carol", "2026-01-03T00:00:00Z", "@claude /auto-review")}},
			"ack"},
		{"green CI with nothing open triggers the approval check",
			map[string]any{"pr": open, "state": activeState("h2", finding(1, "fixed")), "ci": "pass"},
			"check"},
		{"running CI with nothing open triggers the approval check",
			map[string]any{"pr": open, "state": activeState("h2", finding(1, "fixed")), "ci": "pending"},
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
			t.Parallel()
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
	t.Parallel()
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
	t.Parallel()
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
		// CI is no condition: merge gating is left to the base's required checks.
		{"pending CI does not block", activeState("h"), with("ci", "pending"), "approve"},
		{"failing CI does not block", activeState("h"), with("ci", "fail"), "approve"},
		{"cancelled CI does not block", activeState("h"), with("ci", "cancelled"), "approve"},
		{"no CI does not block", activeState("h"), with("ci", "none"), "approve"},
		{"a conflict blocks", activeState("h"), with("mergeable", "CONFLICTING"), "none"},
		{"an unknown merge state blocks", activeState("h"), with("mergeable", "UNKNOWN"), "none"},
		{"deferred findings block",
			func() map[string]any {
				s := activeState("h")
				s["deferred"] = map[string]any{"reviewed": "h", "by": "h2", "findings": []any{}}
				return s
			}(), ready, "none"},
		{"an unread part blocks",
			func() map[string]any {
				s := activeState("h")
				s["sweep"] = map[string]any{"head": "h", "left": 3}
				return s
			}(), ready, "none"},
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
			t.Parallel()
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
	t.Parallel()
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
			t.Parallel()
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
	t.Parallel()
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
			t.Parallel()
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
	t.Parallel()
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
	// The round that checks a deferred review's findings must be shown them.
	if !strings.Contains(string(raw), `"deferred": (st or {}).get("deferred")`) {
		t.Error("triage.py does not hand the round state.deferred")
	}
}

func TestAutoReview_RangeDiff(t *testing.T) {
	t.Parallel()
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
	t.Parallel()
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

// The skill's two halves exist and name each other, and the result contract they define is the
// one state.validate_result checks.
func TestAutoReview_SkillExists(t *testing.T) {
	t.Parallel()
	var raw string
	for _, f := range []string{"SKILL.md", "LOOP.md"} {
		b, err := os.ReadFile(filepath.Join("..", ".claude", "skills", "auto-review", f))
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(string(b), map[string]string{"SKILL.md": "LOOP.md", "LOOP.md": "SKILL.md"}[f]) {
			t.Errorf("%s does not name the other half of the skill", f)
		}
		raw += string(b)
	}
	for _, want := range []string{"result.json", `"findings"`, `"replies"`, `"summary"`, "context.json"} {
		if !strings.Contains(raw, want) {
			t.Errorf("the auto-review skill does not describe %s", want)
		}
	}
}

// `@claude /auto-review` must start neither claude.yml agent job: an external reviewing agent runs it.
// claude.yml maps it to is_review 'auto', which matches neither job's explicit-literal gate.
func TestClaudeWorkflow_AutoReviewRunsNeitherAgentJob(t *testing.T) {
	t.Parallel()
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
	t.Parallel()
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
	t.Parallel()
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
	t.Parallel()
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

// The status comment says when the last review was deferred because the PR moved while it ran,
// how many findings wait to be checked, and when the loop is paused.
func TestAutoReview_StatusSaysDeferredAndPaused(t *testing.T) {
	t.Parallel()
	st := activeState("aaaaaaa1111")
	st["deferred"] = map[string]any{"reviewed": "aaaaaaa1111", "by": "bbbbbbb2222", "summary": "",
		"findings": []any{map[string]any{"title": "t"}, map[string]any{"title": "u"}}}
	st["paused"], st["rounds"] = true, 10
	got, _, out := arState(t, "render", map[string]any{"state": st, "live": map[string]any{}})
	body, _ := got["body"].(string)
	for _, w := range []string{"The review of `aaaaaaa` was not posted: the PR moved to `bbbbbbb`",
		"checks its 2 new findings against the new head", "Paused after 10 review rounds"} {
		if !strings.Contains(body, w) {
			t.Errorf("status lacks %q:\n%s", w, out)
		}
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
	t.Parallel()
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
			t.Parallel()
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
			// About to approve: the branch merges, so the review must be read first.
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
	t.Parallel()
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
	t.Parallel()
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
	t.Parallel()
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
	t.Parallel()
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
	t.Parallel()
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
	t.Parallel()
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
	t.Parallel()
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
		{"CI still running is no reason", activeState("h"), with("ci", "pending"), nil, []string{"Approval"}},
		{"CI failing is no reason", activeState("h"), with("ci", "fail", "failing", []string{"lint"}), nil, []string{"Approval"}},
		{"CI cancelled is no reason", activeState("h"), with("ci", "cancelled", "cancelled", []string{"test"}), nil, []string{"Approval"}},
		{"CI is never named with another reason", activeState("h"), with("ci", "fail", "failing", []string{"lint"}, "mergeable", "CONFLICTING"),
			[]string{"conflicts"}, []string{"CI", "lint"}},
		{"a conflict, with the base", activeState("h"), with("mergeable", "CONFLICTING"), []string{"conflicts with `main`"}, nil},
		{"the PR moved", activeState("h"), with("head", "h2xxxxxx"), []string{"moved to `h2xxxxx`"}, nil},
		{"a confirmed point and what it waits for", activeState("h", f), ready,
			[]string{"#1 needs four PRs, raised by @dave is open", "clears when #2796, #2790 merge"}, nil},
		{"every reason at once", activeState("h", f), with("head", "h2xxxxxx", "mergeable", "CONFLICTING"),
			[]string{"#1 needs four PRs", "moved to `h2xxxxx`", "conflicts"}, nil},
		{"an approval that stands", activeState("h"), with("my_reviews", approved), []string{"my approval stands"}, []string{"not yet"}},
		{"an approval that stands with a blocking finding open", activeState("h", f), with("my_reviews", approved),
			[]string{"not yet", "#1 needs four PRs"}, []string{"my approval stands"}},
		{"an unread part", func() map[string]any {
			s := activeState("h")
			s["sweep"] = map[string]any{"head": "h", "left": 3}
			return s
		}(), ready, []string{"3 changed files are not reviewed yet"}, nil},
		{"deferred findings", func() map[string]any {
			s := activeState("h")
			s["deferred"] = map[string]any{"reviewed": "h", "by": "h2", "findings": []any{}}
			return s
		}(), ready, []string{"a review cut short by a push are not checked yet"}, nil},
		{"a refused approval", func() map[string]any {
			s := activeState("h")
			s["approve_blocked"] = map[string]any{"head": "h", "reason": "not allowed"}
			return s
		}(), ready, []string{"the approval was refused (not allowed)"}, nil},
	} {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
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

// A clean review that cannot approve says why in the review itself: here GitHub has not said
// whether the branch merges. CI still running is no reason.
func TestAutoReview_PostedReviewEndsWithTheApprovalLine(t *testing.T) {
	t.Parallel()
	dir, env := fakeGh(t, "h1", 1000)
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
	if !strings.Contains(inputs, "no issues to fix") ||
		!strings.Contains(inputs, "**Approval:** not yet: GitHub has not yet said whether the branch merges cleanly.") ||
		strings.Contains(inputs, "CI") {
		t.Errorf("the review does not end with why it does not approve, or names CI:\n%s", inputs)
	}
}

// A clean review approves while CI on the head is still running or failing: merge gating is
// left to the base's required checks.
func TestAutoReview_ApprovesWithoutWaitingForCI(t *testing.T) {
	t.Parallel()
	clean := map[string]any{"summary": "Checked `h1`: no issues to fix.", "findings": []any{}}
	for name, ci := range map[string]string{"running": ciPending, "failing": ciFail} {
		calls, inputs, _, code := arPost(t, activeState("h0"), clean, map[string]any{"parts": false}, nil, ci)
		if code != 0 || !strings.Contains(calls, "APPROVE-PAYLOAD") {
			t.Errorf("CI %s: no approval (exit %d):\n%s\n%s", name, code, calls, inputs)
		}
	}
}

// A line is dropped for naming the loop's own input files, never for naming a skill: a PR can be
// about one, and the line that names it is the finding.
func TestAutoReview_ALineNamingASkillIsKept(t *testing.T) {
	t.Parallel()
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
	t.Parallel()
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

// A new head is reviewed at once on every base, whether or not CI runs there.
func TestAutoReview_NewHeadOnAnyBase(t *testing.T) {
	t.Parallel()
	for _, base := range []string{"main", "feature/x", "llm-d-r", "topic/x"} {
		snap := map[string]any{"pr": map[string]any{"state": "OPEN", "head": "h2", "base": base},
			"state": activeState("h1"), "ci": "none"}
		if got, _, out := arState(t, "decide", snap); got["mode"] != "step" {
			t.Errorf("base %s with no CI: mode %v, want step: %s", base, got["mode"], out)
		}
	}
}

// fakeGh puts a `gh` on PATH that logs its arguments and answers `pr view` with the given head
// (FAKE_HEAD_AFTER, when set, from the second view on); the first `unknown` views report
// mergeable UNKNOWN.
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
    h=$FAKE_HEAD; if [ -n "$FAKE_HEAD_AFTER" ] && [ "$n" -gt 1 ]; then h=$FAKE_HEAD_AFTER; fi
    echo "{\"state\":\"OPEN\",\"headRefOid\":\"$h\",\"mergeable\":\"$m\",\"statusCheckRollup\":${FAKE_CI:-[]}}";;
  *"/compare/"*) echo "${FAKE_COMPARE:-diverged}";;
  *"-X POST"*"/reviews"*)
    if [ -n "$FAKE_FAIL_REVIEW" ]; then echo "HTTP 502" >&2; exit 1; fi
    last=""; case "$*" in *"--input -"*) last=$(tail -n 1 "$FAKE_DIR/inputs");; esac
    if [ -n "$FAKE_REFUSE_LINE" ] && case "$last" in *'"comments": [{'*) true;; *) false;; esac; then
      echo '{"message":"Unprocessable Entity","errors":["Line could not be resolved"],"status":"422"}'
      echo "gh: Unprocessable Entity (HTTP 422)" >&2; exit 1; fi
    case "$last" in *'"event": "APPROVE"'*) echo "APPROVE-PAYLOAD" >> "$FAKE_DIR/calls";; esac
    if [ -n "$FAKE_REFUSE_APPROVE" ] && case "$last" in *'"event": "APPROVE"'*) true;; *) false;; esac; then
      echo "{\"message\":\"Unprocessable Entity\",\"errors\":[\"$FAKE_REFUSE_APPROVE\"],\"status\":\"422\"}"
      echo "gh: Unprocessable Entity (HTTP 422)" >&2; exit 1; fi
    echo '{"id": 9}';;
  *"/reviews?per_page"*) echo "${FAKE_MY_REVIEWS:-[[]]}";;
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

// A deferred round keeps only its new findings (one already posted is tracked in `findings`, and
// would be posted twice), and when they would make the status comment too long it drops their
// bodies and the summary rather than fail to save the state.
func TestAutoReview_DeferredKeepsNewFindingsAndFits(t *testing.T) {
	t.Parallel()
	posted := finding(1, "open")
	posted["title"] = "posted"
	fs := []any{map[string]any{"id": 1, "status": "open", "title": "posted", "path": "a.go", "line": 3}}
	for i := 2; i <= 21; i++ {
		fs = append(fs, map[string]any{"id": i, "status": "open", "severity": "high", "title": fmt.Sprintf("n%d", i),
			"path": "a.go", "line": i, "body": strings.Repeat("x", 5000)})
	}
	result := map[string]any{"summary": strings.Repeat("s", 15000), "findings": fs}
	calls, _, st, code := arPost(t, activeState("h0", posted), result, map[string]any{"parts": false}, nil,
		"FAKE_HEAD=h2", "FAKE_COMPARE=ahead")
	if code != 0 || strings.Contains(calls, "-X POST repos/o/r/pulls/1/reviews") {
		t.Fatalf("post.py exit %d, or it posted a review\n%s", code, calls)
	}
	d, _ := st["deferred"].(map[string]any)
	kept, _ := d["findings"].([]any)
	if len(kept) != 20 || d["summary"] != "" {
		t.Fatalf("deferred kept %d findings and summary of %d chars, want the 20 new ones and no summary", len(kept), len(fmt.Sprint(d["summary"])))
	}
	for _, f := range kept {
		f := f.(map[string]any)
		if f["title"] == "posted" || f["body"] != nil {
			t.Errorf("deferred finding %v: want only new findings, without bodies", f)
		}
	}
	got, _, _ := arState(t, "render", map[string]any{"state": st, "live": map[string]any{}})
	if n := len(got["body"].(string)); n > 60000 {
		t.Errorf("status comment is %d characters, over the limit", n)
	}
}

// A round whose PR moved while it ran posts nothing: its new findings and summary wait in
// `deferred`, its comments are offered again, and it counts toward the round limit. While the
// commit it read is still in the PR, that commit becomes the reviewed head, so the next round
// reviews only the change since; after a force-push that dropped it, the head stays put. A
// round that posts clears `deferred`.
func TestAutoReview_MovedHeadDefersTheReview(t *testing.T) {
	t.Parallel()
	result := map[string]any{"summary": "Checked `h1`.", "findings": []any{map[string]any{"id": 1, "status": "open",
		"severity": "high", "title": "t", "path": "a.go", "line": 3, "body": "why"},
		map[string]any{"id": 2, "status": "open", "severity": "high", "title": "u", "path": "a.go", "line": 4,
			"body": "theirs", "ref": "c9", "waits_on": map[string]any{"prs": []int{5}, "paths": []string{}}}}}
	st0 := activeState("h0")
	st0["rounds"] = 2
	st0["deferred"] = map[string]any{"reviewed": "hx", "by": "h0", "summary": "old", "findings": []any{}}
	plan := map[string]any{"handled_up_to": "2026-01-05T00:00:00Z",
		"others": []any{map[string]any{"id": "c9", "source": "inline", "author": map[string]any{"login": "bob"}, "body": "a.go:4 is wrong"}}}
	for _, c := range []struct {
		name, live, compare, head string
		posts                     bool
	}{{"head unchanged", "h1", "", "h1", true}, {"head moved on", "h2", "ahead", "h1", false},
		{"history rewritten", "h2", "diverged", "h0", false},
		// A push after post.py's one look at the PR, before it posts: the review is of the head it
		// saw, and no second look lets a newer head slip past the deferral.
		{"head moves after the look", "h1+h2", "ahead", "h1", true}} {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			live, after, _ := strings.Cut(c.live, "+")
			calls, _, st, code := arPost(t, st0, result, map[string]any{"parts": false}, plan,
				"FAKE_HEAD="+live, "FAKE_HEAD_AFTER="+after, "FAKE_COMPARE="+c.compare)
			if code != 0 {
				t.Fatalf("post.py exit %d\n%s", code, calls)
			}
			if posted := strings.Contains(calls, "-X POST repos/o/r/pulls/1/reviews"); posted != c.posts {
				t.Fatalf("review posted=%v, want %v\n%s", posted, c.posts, calls)
			}
			if before, _, ok := strings.Cut(calls, "-X POST repos/o/r/pulls/1/reviews"); ok && strings.Count(before, "pr view") != 1 {
				t.Errorf("%d reads of the PR before the post, want the one the head check used\n%s", strings.Count(before, "pr view"), before)
			}
			if st["head"] != c.head || st["rounds"] != float64(3) {
				t.Errorf("state head %v rounds %v, want %s and 3", st["head"], st["rounds"], c.head)
			}
			d, _ := st["deferred"].(map[string]any)
			if c.posts {
				if d != nil {
					t.Errorf("a posted round left deferred %v", d)
				}
				return
			}
			fs, _ := d["findings"].([]any)
			if d == nil || d["reviewed"] != "h1" || d["by"] != "h2" || d["summary"] != "Checked `h1`." || len(fs) != 2 ||
				fs[0].(map[string]any)["title"] != "t" || fs[0].(map[string]any)["body"] != "why" ||
				fs[1].(map[string]any)["ref"] != "c9" || fmt.Sprint(fs[1].(map[string]any)["waits_on"]) != "map[paths:[] prs:[5]]" {
				t.Errorf("deferred %v, want the round's findings (another reviewer's point keeping its ref) and summary, read at h1, moved to h2", d)
			}
			if st["handled_up_to"] != "2026-01-01T00:00:00Z" {
				t.Errorf("handled_up_to %v: the round's comments are not offered again", st["handled_up_to"])
			}
			snap := map[string]any{"pr": map[string]any{"state": "OPEN", "head": "h2", "base": "main"}, "state": st, "ci": "pending"}
			if got, _, out := arState(t, "decide", snap); got["mode"] != "step" {
				t.Errorf("the next triage does not start the round that checks them: mode %v\n%s", got["mode"], out)
			}
		})
	}
	// A failed round posts nothing either: its comments are offered again.
	_, _, st, _ := arPost(t, st0, map[string]any{"findings": "not a list"}, map[string]any{"parts": false}, plan)
	if st["last_error"] == "" || st["handled_up_to"] != "2026-01-01T00:00:00Z" {
		t.Errorf("failed round: last_error %q, handled_up_to %v; want an error and the old mark", st["last_error"], st["handled_up_to"])
	}
	// Deferred findings start a round even when the head is back at the commit they were read on.
	st = activeState("h1")
	st["deferred"] = map[string]any{"reviewed": "h1", "by": "h2", "findings": []any{map[string]any{"title": "t"}}}
	snap := map[string]any{"pr": map[string]any{"state": "OPEN", "head": "h1", "base": "main", "mergeable": "MERGEABLE"},
		"state": st, "ci": "pass", "comments": []any{}, "my_reviews": []any{}}
	if got, _, out := arState(t, "decide", snap); got["mode"] != "step" {
		t.Errorf("deferred findings on an unmoved head: mode %v, want step\n%s", got["mode"], out)
	}
}

// GitHub can answer UNKNOWN before it has checked the merge; the read asks again rather than
// losing the approval, and the status says when it is still unknown.
func TestAutoReview_MergeUnknownIsRetried(t *testing.T) {
	t.Parallel()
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

// An approval is bound to the reviewed commit, so a push just before it cannot be approved unread.
func TestAutoReview_ApprovalNamesTheReviewedCommit(t *testing.T) {
	t.Parallel()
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
	inputs := readFileOrFail(t, filepath.Join(dir, "inputs"))
	rs := reviews(t, inputs)
	if len(rs) != 1 || rs[0]["commit_id"] != "h1" || rs[0]["event"] != "APPROVE" {
		t.Fatalf("the approval does not name the reviewed commit:\n%s\n%s", inputs, calls)
	}
	// A check round's approval is the combined review too: the Result line and the findings list.
	body := rs[0]["body"].(string)
	if !strings.HasPrefix(body, "**Result:** no open findings; 1 finding on this PR, all closed.") ||
		!strings.Contains(body, "**Findings on this PR** (1)") {
		t.Errorf("a check round's approval lacks the Result line or the findings list:\n%s", body)
	}
	// Refused, it posts the same review as a comment that says why.
	refuseDir, refuseEnv := fakeGh(t, "h1", 0)
	refuseEnv = append(refuseEnv, `FAKE_CI=[{"__typename":"CheckRun","status":"COMPLETED","conclusion":"SUCCESS","workflowName":"CI"}]`,
		"FAKE_REFUSE_APPROVE=GitHub Actions is not permitted to approve pull requests.")
	if out, code := runWith(t, refuseEnv, "auto_review/post.py", "--repo", "o/r", "--pr", "1", "--ar", ar, "--run-url", "u"); code != 0 {
		t.Fatalf("post.py exit %d: %s", code, out)
	}
	rs = reviews(t, readFileOrFail(t, filepath.Join(refuseDir, "inputs")))
	if len(rs) != 2 || rs[1]["event"] != "COMMENT" || !strings.Contains(rs[1]["body"].(string), "**Approval:** could not approve:") {
		t.Errorf("a refused check-round approval did not post a comment saying why: %v", rs)
	}
	// That comment is the head's review: a later round at the head with nothing new stays quiet.
	refuse := []string{ciPass, "FAKE_REFUSE_APPROVE=GitHub Actions is not permitted to approve pull requests."}
	calls, _, st, _ := arPost(t, activeState("h1", finding(1, "fixed")), nil, nil, map[string]any{"mode": "check"}, refuse...)
	// Two posts: the refused approval, then the comment.
	if strings.Count(calls, "-X POST repos/o/r/pulls/1/reviews") != 2 || st["posted_head"] != "h1" {
		t.Fatalf("the refused check round did not record its comment (posted_head %v):\n%s", st["posted_head"], calls)
	}
	quiet := map[string]any{"summary": "", "findings": []any{map[string]any{"id": 1, "status": "fixed"}}}
	if calls, _, _, _ = arPost(t, st, quiet, map[string]any{"parts": false}, nil, refuse...); strings.Contains(calls, "-X POST repos/o/r/pulls/1/reviews") {
		t.Errorf("a quiet round after a refused check-round approval posted again:\n%s", calls)
	}
}

// Posted text mentions (and so notifies) only people on the PR; any other @login, and every
// @claude, which would start another run, is shown without the @.
func TestAutoReview_MentionsOnlyPeopleOnThePR(t *testing.T) {
	t.Parallel()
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
	t.Parallel()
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
	if calls := readFileOrFail(t, filepath.Join(dir, "calls")); strings.Contains(calls, "APPROVE-PAYLOAD") {
		t.Errorf("the pause approved past an unread review:\n%s", calls)
	}
}

// The cross-vendor questions run on a first review and on new commits of a PR with enough
// reviewable lines (generated and bulk-data files do not count), and the request can override the
// size either way. A round that only answers comments never runs them.
func TestAutoReview_CrossVendorQuestionsWhen(t *testing.T) {
	t.Parallel()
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
			t.Parallel()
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

// prepare.py reports whether this round asks the cross-vendor questions: on a first review of a
// large PR, and not on a re-check whose head did not move.
func TestAutoReview_PrepareReportsTheQuestions(t *testing.T) {
	t.Parallel()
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
	var deferred any
	rebase := func(comments []any, edited []any) string {
		ar := t.TempDir()
		ctx, _ := json.Marshal(map[string]any{"mode": "step", "pr": map[string]any{"head": rebased},
			"state": map[string]any{"head": head, "deferred": deferred}, "requests": []any{}, "new_comments": comments, "edited": edited})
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
	deferred = map[string]any{"reviewed": head, "by": rebased, "findings": []any{map[string]any{"title": "t"}}}
	if out := rebase([]any{}, nil); !strings.Contains(out, "rebase_only=false") {
		t.Errorf("an unchanged rebase with deferred findings must reach the agent to check them:\n%s", out)
	}
}

// A finding that waits for a change on the base wakes the agent once when it arrives: triage
// reports the findings whose waits are met, and post records what a round has seen.
func TestAutoReview_ArrivalOnTheBaseWakesOnce(t *testing.T) {
	t.Parallel()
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
// review of the new head covers it. A state that never recorded what it saw is not woken by that alone.
func TestAutoReview_EditIsRechecked(t *testing.T) {
	t.Parallel()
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
	if got, _, out := arState(t, "decide", s); got["mode"] != "step" || got["edited"].([]any)[0] != "base" {
		t.Errorf("a new head with a new base must be re-checked at once and name the edit:\n%s", out)
	}
}

// waits_on names PRs in this repository and paths on the base, and nothing else; an earlier
// finding keeps its own unless the agent changes it.
func TestAutoReview_WaitsOnIsChecked(t *testing.T) {
	t.Parallel()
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
	t.Parallel()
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

// A round that posts counts toward the limit, records the arrivals it saw (so each wakes the agent
// once) and what it reviewed (`seen`), and keeps each finding's waits_on. A round whose PR moved
// while the agent worked posts nothing, so it records no arrival as seen; it still counts, and
// what it read stays read.
func TestAutoReview_PostRecordsWhatArrived(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		head   string
		rounds float64
		seen   []any
	}{
		{"h1", 4, []any{`1:{"paths": [], "prs": [9]}`}},
		{"h2", 4, nil},
	} {
		st := postAfterArrival(t, tc.head)
		if st["rounds"] != tc.rounds {
			t.Errorf("head %s: rounds = %v, want %v", tc.head, st["rounds"], tc.rounds)
		}
		if seen, _ := st["waits_seen"].([]any); fmt.Sprint(seen) != fmt.Sprint(tc.seen) {
			t.Errorf("head %s: waits_seen = %v, want %v", tc.head, st["waits_seen"], tc.seen)
		}
		if w, _ := st["findings"].([]any)[0].(map[string]any)["waits_on"].(map[string]any); w == nil {
			t.Errorf("head %s: the finding's waits_on was not kept: %v", tc.head, st["findings"])
		}
	}
}

// postAfterArrival runs post.py on a round that reviewed h1 after what #1 waits for arrived, with
// the PR's live head at `head`, and returns the state it saved.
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
	bodies := readFileOrFail(t, filepath.Join(dir, "bodies"))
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
	t.Parallel()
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
			t.Parallel()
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
	t.Parallel()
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
	t.Parallel()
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
	t.Parallel()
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
	t.Parallel()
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

// arPost runs post.py on one round (plan state st0, the agent's result, the part record) against
// fakeGh with the live head h1, and returns the gh calls, the review payloads, the state last
// saved and the exit code.
func arPost(t *testing.T, st0, result, record map[string]any, plan map[string]any, env ...string) (calls, inputs string, st map[string]any, code int) {
	t.Helper()
	dir, e := fakeGh(t, "h1", 0)
	e = append(e, env...)
	ar := t.TempDir()
	p := map[string]any{"mode": "step", "requesters": []string{"alice"}, "handled_up_to": "2026-01-02T00:00:00Z",
		"state": st0, "new_comments": []any{}, "others": []any{}, "status_comment_id": nil, "base": "main"}
	for k, v := range plan {
		p[k] = v
	}
	files := map[string]any{"plan.json": p, "result.json": result}
	if record != nil {
		files["part-record.json"] = record
	}
	for name, v := range files {
		b, _ := json.Marshal(v)
		if err := os.WriteFile(filepath.Join(ar, name), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	out, code := runWith(t, e, "auto_review/post.py", "--repo", "o/r", "--pr", "1", "--ar", ar, "--run-url", "u",
		"--reviewed-head", "h1", "--reviewed-tree", "t", "--review-outcome", "success")
	calls = readFileOrFail(t, filepath.Join(dir, "calls"))
	if b, err := os.ReadFile(filepath.Join(dir, "inputs")); err == nil {
		inputs = string(b)
	}
	bodies := readFileOrFail(t, filepath.Join(dir, "bodies"))
	// The last status saved is the one that counts.
	parts := strings.Split(bodies, state0Prefix)
	dec := "import json,sys; sys.path.insert(0,'auto_review'); import state\n" +
		"print(json.dumps(state.decode_marker(sys.stdin.read())))"
	if o, rc := runPy(t, state0Prefix+parts[len(parts)-1], "-c", dec); rc == 0 {
		_ = json.Unmarshal([]byte(strings.TrimSpace(o)), &st)
	}
	if st == nil {
		t.Logf("post.py exit %d: %s", code, out)
	}
	return calls, inputs, st, code
}

// post.py records the part a round read and counts a PR reviewed in parts as one round, when its
// last part posts. It starts nothing: the next triage finds the part unread (state.decide). A
// missing part record fails the round, and a failed post records nothing of it.
func TestAutoReview_PostRecordsEachPart(t *testing.T) {
	t.Parallel()
	st0 := func() map[string]any {
		st := activeState("h0")
		st["rounds"] = 2
		st["sweep"] = map[string]any{"head": "h0", "done": []string{"k0"}, "left": 3, "areas": []any{}}
		st["waits_seen"] = []string{"old"}
		return st
	}
	result := map[string]any{"summary": "Reviewed part `a`.", "findings": []any{}}
	calls, _, st, code := arPost(t, st0(), result, map[string]any{"parts": true, "done": []string{"k1"}, "left": 2, "areas": []any{}}, nil)
	if code != 0 || st["rounds"].(float64) != 2 || st["sweep"].(map[string]any)["left"].(float64) != 2 {
		t.Errorf("after a part with 2 files left: exit %d, rounds %v, sweep %v; want rounds 2 and 2 left", code, st["rounds"], st["sweep"])
	}
	if strings.Contains(calls, "workflow run") || strings.Contains(calls, "APPROVE-PAYLOAD") {
		t.Errorf("a part with files left dispatched a run or approved:\n%s", calls)
	}
	calls, _, st, _ = arPost(t, st0(), result, map[string]any{"parts": true, "done": []string{"k1", "k2"}, "left": 0, "areas": []any{}}, nil)
	if strings.Contains(calls, "workflow run") || st["rounds"].(float64) != 3 {
		t.Errorf("the last part: dispatched=%v, rounds %v; want no dispatch and rounds 3", strings.Contains(calls, "workflow run"), st["rounds"])
	}
	if _, _, _, code := arPost(t, st0(), result, nil, nil); code == 0 {
		t.Error("a round with no part record posted as if it knew what it read")
	}
	// A post that fails records nothing of the round: the part stays unread, and the round and
	// its arrivals are not used up, so the next run reviews that part again.
	withHigh := map[string]any{"summary": "Reviewed part `a`.", "findings": []any{map[string]any{"id": 1, "status": "open",
		"severity": "high", "title": "t", "path": "a.go", "line": 3, "body": "why"}}}
	calls, _, st, code = arPost(t, st0(), withHigh, map[string]any{"parts": true, "done": []string{"k0", "k1"}, "left": 0, "areas": []any{}},
		nil, "FAKE_FAIL_REVIEW=1")
	sw, _ := st["sweep"].(map[string]any)
	if code == 0 || sw == nil || sw["left"].(float64) != 3 || fmt.Sprint(sw["done"]) != "[k0]" ||
		st["rounds"].(float64) != 2 || fmt.Sprint(st["waits_seen"]) != "[old]" {
		t.Errorf("after a failed post: exit %d, sweep %v, rounds %v, waits_seen %v; want a failure and the old state",
			code, st["sweep"], st["rounds"], st["waits_seen"])
	}
	if strings.Contains(calls, "workflow run") || strings.Contains(calls, "APPROVE-PAYLOAD") {
		t.Errorf("a failed post dispatched or approved:\n%s", calls)
	}
}

// A rebase that replays the same commits keeps the parts left, and starts no run either.
func TestAutoReview_RebaseOnlyKeepsThePartsLeft(t *testing.T) {
	t.Parallel()
	dir, env := fakeGh(t, "h1", 0)
	ar := t.TempDir()
	st0 := activeState("h0")
	st0["sweep"] = map[string]any{"head": "h0", "done": []string{"k0"}, "left": 3, "areas": []any{}}
	plan := map[string]any{"mode": "step", "requesters": []string{"alice"}, "handled_up_to": "2026-01-02T00:00:00Z",
		"state": st0, "new_comments": []any{}, "others": []any{}, "status_comment_id": nil, "base": "main"}
	b, _ := json.Marshal(plan)
	if err := os.WriteFile(filepath.Join(ar, "plan.json"), b, 0o644); err != nil {
		t.Fatal(err)
	}
	out, code := runWith(t, env, "auto_review/post.py", "--repo", "o/r", "--pr", "1", "--ar", ar, "--run-url", "u",
		"--reviewed-head", "h1", "--reviewed-tree", "t", "--rebase-only", "true")
	calls := readFileOrFail(t, filepath.Join(dir, "calls"))
	if code != 0 || strings.Contains(calls, "workflow run") {
		t.Errorf("a rebase-only round: exit %d, dispatched=%v; want 0 and no dispatch\n%s", code, strings.Contains(calls, "workflow run"), out)
	}
	if strings.Contains(out, "--dispatch-ref") {
		t.Errorf("post.py still takes --dispatch-ref:\n%s", out)
	}
}

// Until the last part, a part posts only its critical and high findings; the rest are held, and
// the last part posts the ones still open in its body, never inline. A held one that is fixed is
// never said, and one re-rated to blocking is said at once.
func TestAutoReview_PartsHoldNonBlockingFindings(t *testing.T) {
	t.Parallel()
	medium := map[string]any{"id": 1, "status": "open", "severity": "medium", "title": "m", "path": "a.go", "line": 3, "body": "**1. m**\n\nheld text"}
	high := map[string]any{"id": 2, "status": "open", "severity": "high", "title": "h", "path": "b.go", "line": 4, "body": "**2. h**\n\nblocking text"}
	part := func(left int) map[string]any {
		return map[string]any{"parts": true, "done": []string{"k1"}, "left": left, "areas": []any{}}
	}
	st0 := func() map[string]any {
		st := activeState("h0")
		st["sweep"] = map[string]any{"head": "h0", "done": []string{"k0"}, "left": 3, "areas": []any{}}
		return st
	}
	// A part before the last with a medium and a high finding: only the high one is posted.
	_, inputs, st, code := arPost(t, st0(), map[string]any{"summary": "Reviewed part `a`.", "findings": []any{medium, high}}, part(2), nil)
	if code != 0 || !strings.Contains(inputs, "blocking text") || strings.Contains(inputs, "held text") {
		t.Errorf("a part before the last: exit %d; want the high finding posted and the medium one held:\n%s", code, inputs)
	}
	if u, _ := st["unsaid"].([]any); len(u) != 1 {
		t.Errorf("unsaid = %v, want the medium finding", st["unsaid"])
	}
	// Only a medium finding: the part posts no review at all.
	calls, _, st, _ := arPost(t, st0(), map[string]any{"summary": "Reviewed part `a`.", "findings": []any{medium}}, part(2), nil)
	if strings.Contains(calls, "-X POST repos/o/r/pulls/1/reviews") {
		t.Errorf("a part with only a medium finding posted a review:\n%s", calls)
	}
	held := st
	// The last part posts the held finding in its body, with where it is now, never inline.
	again := map[string]any{"id": 1, "status": "open", "severity": "medium", "line": 7}
	_, inputs, st, _ = arPost(t, held, map[string]any{"summary": "Reviewed at `h1`.", "findings": []any{again}}, part(0), nil)
	var payload struct {
		Body     string           `json:"body"`
		Comments []map[string]any `json:"comments"`
	}
	_ = json.Unmarshal([]byte(strings.TrimSpace(inputs)), &payload)
	if !strings.Contains(payload.Body, "held text") || !strings.Contains(payload.Body, "At `a.go:7`") || len(payload.Comments) != 0 {
		t.Errorf("the last part: body %q, %d inline comments; want the held finding in the body at a.go:7", payload.Body, len(payload.Comments))
	}
	if u, _ := st["unsaid"].([]any); len(u) != 0 {
		t.Errorf("unsaid after the last part = %v, want empty", st["unsaid"])
	}
	// A held finding fixed before the last part is never said, not even as a status change.
	fixed := map[string]any{"id": 1, "status": "fixed", "severity": "medium", "note": "gone"}
	calls, inputs, _, code = arPost(t, held, map[string]any{"summary": "Reviewed at `h1`.", "findings": []any{fixed}}, part(0), nil)
	if code != 0 || strings.Contains(inputs, "held text") || strings.Contains(calls, "pr comment 1") {
		t.Errorf("a fixed held finding was said:\n%s\n%s", inputs, calls)
	}
	// Re-rated to high before the last part: it holds approval, so it is said now.
	raised := map[string]any{"id": 1, "status": "open", "severity": "high", "note": "it reaches the CLI"}
	_, inputs, st, _ = arPost(t, held, map[string]any{"summary": "Reviewed part `b`.", "findings": []any{raised}}, part(1), nil)
	if !strings.Contains(inputs, "held text") {
		t.Errorf("a held finding re-rated to high was not posted:\n%s", inputs)
	}
	if u, _ := st["unsaid"].([]any); len(u) != 0 {
		t.Errorf("unsaid after the re-rating = %v, want empty", st["unsaid"])
	}
}

// Holding findings back never pushes the status comment past GitHub's 65,536 characters: the
// whole rendered status counts (visible table and base64 marker), not the held text alone. With
// 38 long findings already tracked, three held 6,000-character bodies would overflow it, so the
// part posts them instead.
func TestAutoReview_HoldingNeverOverflowsTheStatus(t *testing.T) {
	t.Parallel()
	st0 := activeState("h0")
	st0["sweep"] = map[string]any{"head": "h0", "done": []string{"k0"}, "left": 3, "areas": []any{}}
	var tracked, result []any
	for i := 1; i <= 38; i++ {
		f := map[string]any{"id": i, "status": "open", "severity": "medium", "title": strings.Repeat("t", 120),
			"path": "sim/x.go", "line": 10, "source": "review", "note": strings.Repeat("n", 400), "thread": 123456789}
		tracked = append(tracked, f)
		result = append(result, map[string]any{"id": i, "status": "open", "severity": "medium", "note": strings.Repeat("n", 400)})
	}
	st0["findings"] = tracked
	for i := 39; i <= 41; i++ {
		result = append(result, map[string]any{"id": i, "status": "open", "severity": "medium", "title": "m",
			"path": "a.go", "line": 3, "body": fmt.Sprintf("**%d. m**\n\n%s", i, strings.Repeat("b", 5980))})
	}
	part := map[string]any{"parts": true, "done": []string{"k1"}, "left": 2, "areas": []any{}}
	_, inputs, st, code := arPost(t, st0, map[string]any{"summary": "Reviewed part `a`.", "findings": result}, part, nil)
	if code != 0 || st == nil {
		t.Fatalf("post.py exit %d, or no status saved", code)
	}
	if u, _ := st["unsaid"].([]any); len(u) != 0 || !strings.Contains(inputs, strings.Repeat("b", 5980)) {
		t.Errorf("held %d findings that would overflow the status, want them posted now", len(u))
	}
	out, rc := runPy(t, "", "-c", "import sys, json; sys.path.insert(0, 'auto_review'); import state\n"+
		"st = json.loads(sys.argv[1])\nprint(len(state.render_status(st, {})))", func() string { b, _ := json.Marshal(st); return string(b) }())
	if n, err := strconv.Atoi(strings.TrimSpace(out)); rc != 0 || err != nil || n > 65536 {
		t.Errorf("the saved status renders to %s characters (exit %d), over GitHub's 65,536", strings.TrimSpace(out), rc)
	}
}

// The loop's own posts are the ones by the account it posts as, AUTO_REVIEW_BOT when set.
func TestAutoReview_PosterIsConfigurable(t *testing.T) {
	at := "2026-01-02T00:00:00Z"
	snap := map[string]any{"pr": map[string]any{"state": "OPEN", "head": "h"}, "author_gate": "allowed",
		"comments": []any{
			writer("1", "alice", at, "/auto-review"),
			by("2", "review", "blis-review[bot]", "automation", at, "Reviewed at `h`.\n\n<!-- auto-review:post -->"),
			by("3", "review", "github-actions[bot]", "automation", at, "Reviewed at `h`.\n\n<!-- auto-review:post -->"),
		}}
	ids := func() string {
		got, _, out := arState(t, "decide", snap)
		var ids []string
		for _, o := range got["others"].([]any) {
			ids = append(ids, o.(map[string]any)["id"].(string))
		}
		_ = out
		return strings.Join(ids, ",")
	}
	if got := ids(); got != "1,2" {
		t.Errorf("default poster: others = %s, want 1,2 (github-actions[bot]'s post is its own)", got)
	}
	t.Setenv("AUTO_REVIEW_BOT", "blis-review[bot]")
	if got := ids(); got != "1,3" {
		t.Errorf("AUTO_REVIEW_BOT=blis-review[bot]: others = %s, want 1,3 (its own post excluded)", got)
	}
	// Its status comment is the one triage reads.
	_, env := fakeGh(t, "h", 0)
	out, code := runWith(t, append(env, "AUTO_REVIEW_BOT=blis-review[bot]"), "-c",
		"import sys; sys.path.insert(0, 'auto_review'); import ghio, state\n"+
			"m = state.encode_marker(state.empty_state() | {'active': True, 'head': 'h'})\n"+
			"ghio.paginate = lambda path: [{'id': 1, 'user': {'login': 'github-actions[bot]'}, 'body': m},\n"+
			"                              {'id': 2, 'user': {'login': 'blis-review[bot]'}, 'body': m}]\n"+
			"print(ghio.status_comment('o/r', 1)[0])")
	if code != 0 || strings.TrimSpace(out) != "2" {
		t.Errorf("status_comment with AUTO_REVIEW_BOT=blis-review[bot] = %q (exit %d), want comment 2", out, code)
	}
}

// The round reads the issues the PR closes and up to five more its body names; a number that is
// not an issue is skipped.
func TestAutoReview_ReferencedIssuesAreRead(t *testing.T) {
	t.Parallel()
	out, code := runPy(t, "", "-c", "import sys, json; sys.path.insert(0, 'auto_review'); import triage, ghio\n"+
		"seen = []\n"+
		"def write_issue(repo, n, path):\n"+
		"    if n == 12: raise ghio.GhError('not an issue')\n"+
		"    seen.append(n)\n"+
		"triage.write_issue = write_issue\n"+
		"body = 'Tracked in #2887; see #12, #3, owner/repo#9, https://x/y#7, #1 and #5.'\n"+
		"view = {'body': body, 'closingIssuesReferences': [{'number': 5}]}\n"+
		"print(json.dumps([triage.write_issues('o/r', 1, view, '/tmp'), seen,\n"+
		"                  triage.referenced(' '.join(f'#{n}' for n in range(10, 20)), 1, set())]))")
	if code != 0 {
		t.Fatalf("write_issues: %s", out)
	}
	lines := strings.Split(strings.TrimSpace(out), "\n") // #12's warning comes first
	if !strings.Contains(out, "could not read #12") || lines[len(lines)-1] != "[[5, 3, 2887], [5, 3, 2887], [10, 11, 12, 13, 14]]" {
		t.Errorf("written, read, capped = %s; want the closing #5, then #3 and #2887 (#12 is not an issue; "+
			"the PR, other repositories and URLs skipped), and at most five referenced", out)
	}
}

// state.MARKER_PREFIX: where each saved status comment's state starts.
const state0Prefix = "<!-- auto-review-state:v1 "

// reviews returns the review payloads post.py sent, in order.
func reviews(t *testing.T, inputs string) []map[string]any {
	t.Helper()
	var out []map[string]any
	for _, line := range strings.Split(inputs, "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		var r map[string]any
		if err := json.Unmarshal([]byte(line), &r); err != nil {
			t.Fatalf("payload %q: %v", line, err)
		}
		out = append(out, r)
	}
	return out
}

const ciPass = `FAKE_CI=[{"__typename":"CheckRun","status":"COMPLETED","conclusion":"SUCCESS","workflowName":"CI"}]`
const ciPending = `FAKE_CI=[{"__typename":"CheckRun","name":"build","workflowName":"CI","status":"IN_PROGRESS"}]`
const ciFail = `FAKE_CI=[{"__typename":"CheckRun","name":"build","workflowName":"CI","status":"COMPLETED","conclusion":"FAILURE"}]`

// The Result line is written from the findings, never by the agent: the open ones by name, highest
// severity first, with whose they are; findings held for the closing review are counted, not named.
func TestAutoReview_ResultLine(t *testing.T) {
	t.Parallel()
	f := func(id int, status, severity, title, source string) map[string]any {
		return map[string]any{"id": id, "status": status, "severity": severity, "title": title, "source": source}
	}
	long := strings.Repeat("word ", 20)
	for _, c := range []struct {
		name     string
		findings []map[string]any
		held     []int
		want     string
	}{
		{"none", nil, nil, "**Result:** no findings."},
		{"named, highest first, with whose", []map[string]any{f(1, "open", "medium", "m", "review"), f(2, "open", "high", "h", "dave")},
			nil, `**Result:** 2 open — high: "h" (from @dave); medium: "m".`},
		{"at most two by name", []map[string]any{f(1, "open", "low", "a", "review"), f(2, "open", "critical", "b", "review"),
			f(3, "open", "high", "c", "review"), f(4, "fixed", "high", "d", "review")},
			nil, `**Result:** 3 open — critical: "b"; high: "c"; and 1 more.`},
		{"a long title is cut", []map[string]any{f(1, "open", "high", long, "review")}, nil,
			`**Result:** 1 open — high: "` + strings.TrimSpace(long[:67]) + `…".`},
		{"all closed", []map[string]any{f(1, "fixed", "high", "a", "review"), f(2, "dropped", "low", "b", "review")},
			nil, "**Result:** no open findings; 2 findings on this PR, all closed."},
		{"only held ones open", []map[string]any{f(1, "open", "low", "a", "review"), f(2, "fixed", "high", "b", "review")},
			[]int{1}, "**Result:** nothing open to show yet; 1 held for the closing review."},
		{"held and shown", []map[string]any{f(1, "open", "low", "a", "review"), f(2, "open", "high", "b", "review")},
			[]int{1}, `**Result:** 1 open — high: "b". 1 held for the closing review.`},
	} {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			in, _ := json.Marshal(map[string]any{"findings": c.findings, "held": c.held})
			out, rc := runPy(t, string(in), "-c", "import json,sys; sys.path.insert(0,'auto_review'); import post\n"+
				"d=json.load(sys.stdin); print(post.result_line(d['findings'] or [], set(d['held'] or []), ['dave']))")
			if rc != 0 {
				t.Fatalf("result_line: %s", out)
			}
			if got := strings.TrimSpace(out); got != c.want {
				t.Errorf("got  %s\nwant %s", got, c.want)
			}
		})
	}
	// A posted review opens with it.
	_, inputs, _, code := arPost(t, activeState("h0"), map[string]any{"summary": "Checked `h1`.", "findings": []any{}},
		map[string]any{"parts": false}, nil, ciPending)
	if code != 0 {
		t.Fatal("post.py failed")
	}
	if rs := reviews(t, inputs); len(rs) != 1 || !strings.HasPrefix(rs[0]["body"].(string), "**Result:** no findings.\n\nChecked `h1`.") {
		t.Errorf("the review does not open with the Result line:\n%s", inputs)
	}
}

// The note that a finding is a claim to check is said once: on the first review that posts a
// finding, never on a review with none, and not again after.
func TestAutoReview_CheckFirstSaidOnce(t *testing.T) {
	t.Parallel()
	const note = "Each finding is a claim with its evidence"
	withFinding := func(id int) map[string]any {
		return map[string]any{"summary": "s", "findings": []any{map[string]any{"id": id, "status": "open", "severity": "high",
			"title": "t", "path": "a.go", "line": 3, "body": "why"}}}
	}
	_, inputs, st, _ := arPost(t, activeState("h0"), map[string]any{"summary": "s", "findings": []any{}},
		map[string]any{"parts": false}, map[string]any{"mode": "start"}, ciPending)
	if strings.Contains(inputs, note) || st["check_first_said"] == true {
		t.Errorf("a first review with no finding carries the note:\n%s", inputs)
	}
	_, inputs, st, _ = arPost(t, st, withFinding(1), map[string]any{"parts": false}, nil, ciPending)
	if !strings.Contains(inputs, note) || st["check_first_said"] != true {
		t.Errorf("the first review that posts a finding lacks the note (said=%v):\n%s", st["check_first_said"], inputs)
	}
	result := withFinding(2)
	result["findings"] = append([]any{map[string]any{"id": 1, "status": "open", "severity": "high"}}, result["findings"].([]any)...)
	_, inputs, _, _ = arPost(t, st, result, map[string]any{"parts": false}, nil, ciPending)
	if strings.Contains(inputs, note) || !strings.Contains(inputs, "**2. t**") {
		t.Errorf("a later finding repeats the note:\n%s", inputs)
	}
}

// A review that approves is one APPROVE review with the whole body and the list of findings;
// finish() does not approve again. A fix-only re-check that does not approve has no list.
func TestAutoReview_ApprovalIsOneReviewWithTheFindings(t *testing.T) {
	t.Parallel()
	st0 := activeState("h0", finding(1, "open"))
	st0["findings"].([]map[string]any)[0]["severity"] = "high"
	fixed := map[string]any{"summary": "Checked `h1`: #1 is fixed.", "findings": []any{
		map[string]any{"id": 1, "status": "fixed", "severity": "high", "note": "the test passes"}}}
	calls, inputs, st, _ := arPost(t, st0, fixed, map[string]any{"parts": false}, nil, ciPass)
	rs := reviews(t, inputs)
	if len(rs) != 1 || rs[0]["event"] != "APPROVE" {
		t.Fatalf("want one APPROVE review, got %d:\n%s", len(rs), inputs)
	}
	body := rs[0]["body"].(string)
	for _, w := range []string{"**Result:** no open findings; 1 finding on this PR, all closed.", "Checked `h1`: #1 is fixed.",
		"**Findings on this PR** (1)", "- #1 **high** t (`a.go:3`) — fixed"} {
		if !strings.Contains(body, w) {
			t.Errorf("the approval lacks %q:\n%s", w, body)
		}
	}
	if strings.Count(calls, "APPROVE-PAYLOAD") != 1 {
		t.Errorf("finish() approved a second time:\n%s", calls)
	}
	if st["findings_said_head"] != "h1" {
		t.Errorf("findings_said_head = %v, want h1", st["findings_said_head"])
	}
	_, inputs, _, _ = arPost(t, st0, fixed, map[string]any{"parts": false}, nil, ciPending, "FAKE_UNKNOWN=1000")
	if strings.Contains(inputs, "Findings on this PR") || strings.Contains(inputs, `"APPROVE"`) {
		t.Errorf("a fix-only re-check that does not approve lists the findings:\n%s", inputs)
	}
	// With an empty summary and no findings, the approval is still one review opening with its
	// Result line, never finish()'s short approval.
	calls, inputs, _, _ = arPost(t, activeState("h0"), map[string]any{"summary": "", "findings": []any{}},
		map[string]any{"parts": false}, nil, ciPass)
	if rs := reviews(t, inputs); len(rs) != 1 || rs[0]["event"] != "APPROVE" ||
		!strings.HasPrefix(rs[0]["body"].(string), "**Result:** no findings.") || strings.Count(calls, "APPROVE-PAYLOAD") != 1 {
		t.Errorf("an empty clean round did not approve with one combined review:\n%s\n%s", inputs, calls)
	}
	// A part with files still unread never approves, however clean.
	part := map[string]any{"parts": true, "done": []string{"k1"}, "left": 3, "areas": []any{}}
	calls, inputs, _, _ = arPost(t, st0, fixed, part, nil, ciPass)
	if strings.Contains(inputs, `"APPROVE"`) || strings.Contains(calls, "APPROVE-PAYLOAD") {
		t.Errorf("a part with 3 files unread approved:\n%s", inputs)
	}
}

// When GitHub refuses the approval, the same review posts as a comment that says why, and the
// refusal is recorded. A refusal of an inline line is retried without inline comments first, with
// the same event.
func TestAutoReview_RefusedApprovalPostsAComment(t *testing.T) {
	t.Parallel()
	clean := map[string]any{"summary": "Checked `h1`.", "findings": []any{map[string]any{"id": 1, "status": "fixed", "severity": "high"}}}
	calls, inputs, st, code := arPost(t, activeState("h0", map[string]any{"id": 1, "status": "fixed", "severity": "high",
		"title": "t", "source": "review"}), clean, map[string]any{"parts": false}, nil, ciPass,
		"FAKE_REFUSE_APPROVE=GitHub Actions is not permitted to approve pull requests.")
	if code != 0 {
		t.Fatalf("post.py failed:\n%s", calls)
	}
	rs := reviews(t, inputs)
	if len(rs) != 2 || rs[0]["event"] != "APPROVE" || rs[1]["event"] != "COMMENT" {
		t.Fatalf("want APPROVE then COMMENT, got:\n%s", inputs)
	}
	body := rs[1]["body"].(string)
	if !strings.Contains(body, "**Findings on this PR** (1)") ||
		!strings.Contains(body, "**Approval:** could not approve: the repository does not let GitHub Actions approve pull requests.") {
		t.Errorf("the comment lacks the findings or the refusal:\n%s", body)
	}
	if b, _ := st["approve_blocked"].(map[string]any); b == nil || b["head"] != "h1" {
		t.Errorf("approve_blocked = %v", st["approve_blocked"])
	}
	if strings.Count(calls, "APPROVE-PAYLOAD") != 1 {
		t.Errorf("finish() tried to approve again after the refusal:\n%s", calls)
	}

	// Another refusal is named in GitHub's words, which gh prints on stdout.
	_, inputs, _, _ = arPost(t, activeState("h0", map[string]any{"id": 1, "status": "fixed", "severity": "high",
		"title": "t", "source": "review"}), clean, map[string]any{"parts": false}, nil, ciPass,
		"FAKE_REFUSE_APPROVE=Can not approve your own pull request")
	if rs = reviews(t, inputs); len(rs) != 2 ||
		!strings.Contains(rs[1]["body"].(string), "**Approval:** could not approve: Can not approve your own pull request.") {
		t.Errorf("the comment does not give GitHub's reason:\n%s", inputs)
	}

	low := map[string]any{"summary": "Checked `h1`.", "findings": []any{map[string]any{"id": 1, "status": "open",
		"severity": "low", "title": "nit", "path": "a.go", "line": 3, "body": "why"}}}
	// A refused approval with an inline finding: the comment carries the finding on its line again.
	_, inputs, _, _ = arPost(t, activeState("h0"), low, map[string]any{"parts": false}, nil, ciPass,
		"FAKE_REFUSE_APPROVE=Can not approve your own pull request")
	if rs = reviews(t, inputs); len(rs) != 3 || rs[2]["event"] != "COMMENT" || len(rs[2]["comments"].([]any)) != 1 {
		t.Errorf("want APPROVE, APPROVE, then COMMENT with the inline finding, got:\n%s", inputs)
	}
	_, inputs, _, _ = arPost(t, activeState("h0"), low, map[string]any{"parts": false}, nil, ciPass, "FAKE_REFUSE_LINE=1")
	rs = reviews(t, inputs)
	if len(rs) != 2 || rs[1]["event"] != "APPROVE" || len(rs[1]["comments"].([]any)) != 0 ||
		!strings.Contains(rs[1]["body"].(string), "**1. nit**") {
		t.Errorf("a line refusal did not retry the approval with the finding in the body:\n%s", inputs)
	}
}

// A head carries one review: a round with nothing new stays quiet, and a fixed finding, a new head
// or a changed approval line posts again.
func TestAutoReview_OneReviewPerHead(t *testing.T) {
	t.Parallel()
	posts := func(calls string) int { return strings.Count(calls, "-X POST repos/o/r/pulls/1/reviews --input -") }
	same := map[string]any{"summary": "Checked `h1`: #1 is still open.", "findings": []any{
		map[string]any{"id": 1, "status": "open", "severity": "high"}}}
	st := activeState("h0", finding(1, "open"))
	st["findings"].([]map[string]any)[0]["severity"] = "high"
	calls, _, st, _ := arPost(t, st, same, map[string]any{"parts": false}, nil, ciPending)
	if posts(calls) != 1 || st["posted_head"] != "h1" {
		t.Fatalf("the first round at h1 did not post (posted_head %v):\n%s", st["posted_head"], calls)
	}
	first := st
	for i := 2; i <= 3; i++ {
		calls, _, st, _ = arPost(t, st, same, map[string]any{"parts": false}, nil, ciPending)
		if posts(calls) != 0 {
			t.Errorf("round %d at an unchanged head posted again:\n%s", i, calls)
		}
	}
	// CI changing is no change to the approval line; GitHub not saying whether the branch
	// merges is.
	if calls, _, _, _ = arPost(t, st, same, map[string]any{"parts": false}, nil, ciFail); posts(calls) != 0 {
		t.Errorf("CI failing changed nothing and posted again:\n%s", calls)
	}
	calls, _, unknownSt, _ := arPost(t, st, same, map[string]any{"parts": false}, nil, ciPending, "FAKE_UNKNOWN=1000")
	if posts(calls) != 1 {
		t.Errorf("the approval line changed (merge unknown) and nothing posted:\n%s", calls)
	}
	if calls, _, _, _ = arPost(t, unknownSt, same, map[string]any{"parts": false}, nil, ciPending, "FAKE_UNKNOWN=1000"); posts(calls) != 0 {
		t.Errorf("an unchanged approval line posted again:\n%s", calls)
	}
	// With nothing else to say, a changed approval line still posts.
	silent := map[string]any{"summary": "", "findings": same["findings"]}
	calls, inputs, _, _ := arPost(t, st, silent, map[string]any{"parts": false}, nil, ciPending, "FAKE_UNKNOWN=1000")
	if posts(calls) != 1 || !strings.Contains(inputs, "merges cleanly") {
		t.Errorf("a changed approval line with an empty summary did not post:\n%s", inputs)
	}
	fixed := map[string]any{"summary": "Checked `h1`: #1 is fixed.", "findings": []any{
		map[string]any{"id": 1, "status": "fixed", "severity": "high", "note": "the test passes"}}}
	if calls, _, _, _ = arPost(t, first, fixed, map[string]any{"parts": false}, nil, ciPending); posts(calls) != 1 {
		t.Errorf("a fixed finding at the same head did not post:\n%s", calls)
	}
	// After an approval, a repeat round at the head stays quiet: its line ("my approval stands")
	// is the one the approving round recorded.
	clean := map[string]any{"summary": "Checked `h1`.", "findings": []any{}}
	_, _, approvedSt, _ := arPost(t, activeState("h0"), clean, map[string]any{"parts": false}, nil, ciPass)
	stood := `FAKE_MY_REVIEWS=[[{"state":"APPROVED","submitted_at":"2026-01-03T00:00:00Z","commit_id":"h1","user":{"login":"github-actions[bot]"}}]]`
	if calls, _, _, _ = arPost(t, approvedSt, clean, map[string]any{"parts": false}, nil, ciPass, stood); posts(calls) != 0 {
		t.Errorf("a repeat round after the approval posted again:\n%s", calls)
	}
	// A fixed low finding leaves the approval line as it was: the fix alone is the news.
	lowSt := activeState("h0", finding(2, "open"))
	lowSt["findings"].([]map[string]any)[0]["severity"] = "low"
	lowOpen := map[string]any{"summary": "s", "findings": []any{map[string]any{"id": 2, "status": "open", "severity": "low"}}}
	_, _, lowSt, _ = arPost(t, lowSt, lowOpen, map[string]any{"parts": false}, nil, ciPending)
	lowFixed := map[string]any{"summary": "s", "findings": []any{map[string]any{"id": 2, "status": "fixed", "severity": "low",
		"note": "renamed"}}}
	if calls, _, _, _ = arPost(t, lowSt, lowFixed, map[string]any{"parts": false}, nil, ciPending); posts(calls) != 1 {
		t.Errorf("a fixed low finding at the same head did not post:\n%s", calls)
	}
	moved := map[string]any{}
	for k, v := range first {
		moved[k] = v
	}
	moved["posted_head"] = "h0"
	if calls, _, _, _ = arPost(t, moved, same, map[string]any{"parts": false}, nil, ciPending); posts(calls) != 1 {
		t.Errorf("a new head did not post:\n%s", calls)
	}
}
