package scripts_test

// Pins how archon.yml posts its report (#1677): it updates archon's OWN comment, found by a
// marker, and is unaffected by any other github-actions[bot] comment on the PR. The workflow
// used `gh pr comment --edit-last`, which picks the authenticated user's latest comment, and
// claude.yml's refusals are posted by that same user.

import (
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

const (
	archonMarker = "<!-- archon-report -->"
	actionsBot   = "github-actions[bot]"
)

type ghComment struct {
	ID   int `json:"id"`
	User struct {
		Login string `json:"login"`
	} `json:"user"`
	Body string `json:"body"`
}

func newComment(id int, login, body string) ghComment {
	c := ghComment{ID: id, Body: body}
	c.User.Login = login
	return c
}

// archonFakeGh serves the three REST calls the script makes from a JSON file of comments.
// Listing returns pages of two, all of them only under --paginate, so a lookup that reads just
// the first page misses a comment further down. A new comment is authored by actionsBot.
const archonFakeGh = `#!/usr/bin/env bash
set -euo pipefail
echo "$*" >> "$GH_LOG"
[[ "$1" == api ]] || { echo "fake gh: unsupported command $1" >&2; exit 64; }
shift
method=GET path="" body_file="" paginate=0
while (($#)); do
  case "$1" in
    --method) method=$2; shift 2 ;;
    --paginate) paginate=1; shift ;;
    -F) [[ "$2" == body=@* ]] || { echo "fake gh: unsupported field $2" >&2; exit 64; }
        body_file=${2#body=@}; shift 2 ;;
    -*) echo "fake gh: unsupported flag $1" >&2; exit 64 ;;
    *) path=$1; shift ;;
  esac
done
list="repos/$GH_REPO/issues/$PR_NUMBER/comments"
case "$method $path" in
  "GET $list")
    if ((paginate)); then jq -c '[range(0; length; 2) as $i | .[$i:$i+2]] | .[]' "$GH_STORE"
    else jq -c '.[0:2]' "$GH_STORE"; fi ;;
  "POST $list")
    jq --rawfile b "$body_file" '. + [{id: ((map(.id) | max // 0) + 1), user: {login: "github-actions[bot]"}, body: $b}]' \
      "$GH_STORE" > "$GH_STORE.new" && mv "$GH_STORE.new" "$GH_STORE" ;;
  "PATCH repos/$GH_REPO/issues/comments/"*)
    id=${path##*/}
    jq -e --argjson id "$id" 'any(.id == $id)' "$GH_STORE" > /dev/null || { echo "HTTP 404" >&2; exit 1; }
    jq --argjson id "$id" --rawfile b "$body_file" 'map(if .id == $id then .body = $b else . end)' \
      "$GH_STORE" > "$GH_STORE.new" && mv "$GH_STORE.new" "$GH_STORE" ;;
  *) echo "fake gh: unexpected $method $path" >&2; exit 64 ;;
esac
`

type postResult struct {
	comments []ghComment
	calls    []string
	output   string
}

// runArchonPost runs archon-post-comment.sh against the fake gh, seeded with the given
// comments, and returns the comments afterwards.
func runArchonPost(t *testing.T, seed []ghComment, report string) postResult {
	t.Helper()
	needJQ(t)

	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "gh"), []byte(archonFakeGh), 0o755); err != nil {
		t.Fatal(err)
	}
	store := filepath.Join(dir, "comments.json")
	if seed == nil {
		seed = []ghComment{}
	}
	raw, err := json.Marshal(seed)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(store, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	outputFile := filepath.Join(dir, "archon-output.md")
	if err := os.WriteFile(outputFile, []byte(report), 0o644); err != nil {
		t.Fatal(err)
	}
	log := filepath.Join(dir, "gh.log")

	cmd := exec.Command("bash", scriptPath(t, "archon-post-comment.sh"))
	cmd.Env = append(os.Environ(),
		"PATH="+dir+string(os.PathListSeparator)+os.Getenv("PATH"),
		"GH_STORE="+store, "GH_LOG="+log, "GH_REPO=o/r", "PR_NUMBER=7",
		"OUTPUT_FILE="+outputFile, "RUNNER_TEMP="+dir)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("archon-post-comment.sh: %v\n%s", err, out)
	}

	var res postResult
	res.output = string(out)
	raw, err = os.ReadFile(store)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &res.comments); err != nil {
		t.Fatal(err)
	}
	calls, err := os.ReadFile(log)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		t.Fatal(err)
	}
	for _, l := range strings.Split(strings.TrimSpace(string(calls)), "\n") {
		if l != "" {
			res.calls = append(res.calls, l)
		}
	}
	return res
}

func archonBody(report string) string { return report + "\n" + archonMarker + "\n" }

func TestArchonPost_FirstReportCreatesAMarkedComment(t *testing.T) {
	got := runArchonPost(t, nil, "## Archon\n\nfirst\n")

	if len(got.comments) != 1 {
		t.Fatalf("want 1 comment, got %d: %+v", len(got.comments), got.comments)
	}
	if want := archonBody("## Archon\n\nfirst\n"); got.comments[0].Body != want {
		t.Errorf("body = %q, want %q: the report followed by the marker line", got.comments[0].Body, want)
	}
}

// The acceptance criterion of #1677: another github-actions[bot] comment posted after archon's
// (claude.yml's author-gate refusal here) is left alone, and archon's own report is updated.
func TestArchonPost_UpdatesItsOwnCommentNotTheBotsLatest(t *testing.T) {
	refusal := "`@claude` will not run here: this was authored by `someone`, who does not hold write access to this repository."
	seed := []ghComment{
		newComment(1, "alice", "/archon-pr-review"),
		newComment(2, actionsBot, archonBody("## Archon\n\nold\n")),
		newComment(3, actionsBot, refusal),
	}

	got := runArchonPost(t, seed, "## Archon\n\nnew\n")

	if len(got.comments) != 3 {
		t.Fatalf("want the 3 comments it started with, got %d: %+v", len(got.comments), got.comments)
	}
	if want := archonBody("## Archon\n\nnew\n"); got.comments[1].Body != want {
		t.Errorf("archon's comment was not updated: body = %q, want %q", got.comments[1].Body, want)
	}
	if got.comments[2].Body != refusal {
		t.Errorf("the other github-actions[bot] comment was overwritten: %q", got.comments[2].Body)
	}
	if !strings.Contains(got.output, "Updated archon comment 2") {
		t.Errorf("output does not report the update: %q", got.output)
	}
}

// A person quoting the marker does not make their comment archon's.
func TestArchonPost_IgnoresTheMarkerInAPersonsComment(t *testing.T) {
	quote := "Archon's comment ends with " + archonMarker + ", so it is found by that."
	seed := []ghComment{
		newComment(1, actionsBot, archonBody("## Archon\n\nold\n")),
		newComment(2, "alice", quote),
	}

	got := runArchonPost(t, seed, "## Archon\n\nnew\n")

	if got.comments[1].Body != quote {
		t.Errorf("a person's comment quoting the marker was edited: %q", got.comments[1].Body)
	}
	if want := archonBody("## Archon\n\nnew\n"); got.comments[0].Body != want {
		t.Errorf("archon's comment was not updated: body = %q, want %q", got.comments[0].Body, want)
	}
}

// Archon's comment usually sits well down a long thread, past the first page of comments.
func TestArchonPost_FindsItsCommentPastTheFirstPage(t *testing.T) {
	seed := []ghComment{
		newComment(1, "alice", "first"),
		newComment(2, actionsBot, "a refusal"),
		newComment(3, "bob", "third"),
		newComment(4, actionsBot, archonBody("## Archon\n\nold\n")),
	}

	got := runArchonPost(t, seed, "## Archon\n\nnew\n")

	if len(got.comments) != 4 {
		t.Fatalf("a second archon comment was posted: %+v", got.comments)
	}
	if want := archonBody("## Archon\n\nnew\n"); got.comments[3].Body != want {
		t.Errorf("archon's comment was not updated: body = %q, want %q", got.comments[3].Body, want)
	}
}

func TestArchonPost_EmptyReportPostsNothing(t *testing.T) {
	seed := []ghComment{newComment(1, actionsBot, archonBody("## Archon\n\nold\n"))}

	got := runArchonPost(t, seed, "")

	if len(got.calls) != 0 {
		t.Errorf("gh was called for an empty report: %v", got.calls)
	}
	if got.comments[0].Body != archonBody("## Archon\n\nold\n") {
		t.Errorf("the existing comment changed: %q", got.comments[0].Body)
	}
}

// The workflow must post through the script; --edit-last is what #1677 removed.
func TestArchonWorkflow_PostsThroughTheMarkerScript(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", filepath.FromSlash(archonWorkflowRelPath)))
	if err != nil {
		t.Fatal(err)
	}
	var wf struct {
		Jobs map[string]struct {
			Steps []struct {
				Run string `yaml:"run"`
			} `yaml:"steps"`
		} `yaml:"jobs"`
	}
	if err := yaml.Unmarshal(raw, &wf); err != nil {
		t.Fatal(err)
	}
	posts := 0
	for name, job := range wf.Jobs {
		for i, s := range job.Steps {
			if strings.Contains(s.Run, "scripts/archon-post-comment.sh") {
				posts++
			}
			if strings.Contains(s.Run, "gh pr comment") {
				t.Errorf("%s step %d posts with `gh pr comment`; its --edit-last edits the bot's latest "+
					"comment, which may be another workflow's (#1677)", name, i)
			}
		}
	}
	if posts != 1 {
		t.Errorf("archon.yml runs scripts/archon-post-comment.sh in %d steps, want 1", posts)
	}
}
