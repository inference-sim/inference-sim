package scripts_test

import (
	"errors"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"testing"
)

// The branch side of the stall sweep (#1740): a delivery branch that was pushed but never got a PR.
// Flagging one labels its sub-issue `needs-human`, so as with the PR side, the selection is
// exercised here rather than reasoned about. The quiet-window comparison and the API reads stay in
// the workflow and are covered by `actionlint` plus a live delivery.

// branchCandidate is one emitted `<issue>\t<branch>\t<committedAt>` line.
type branchCandidate struct{ issue, branch string }

func branchCandidates(t *testing.T, recordsJSON string) []branchCandidate {
	t.Helper()
	needJQ(t)

	cmd := exec.Command("jq", "-r", "-f", scriptPath(t, "deliver-stall-branches.jq"))
	cmd.Stdin = strings.NewReader(recordsJSON)
	cmd.Env = []string{"PATH=" + os.Getenv("PATH")}

	var stdout, stderr strings.Builder
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	if err := cmd.Run(); err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			t.Fatalf("filter exited %d: %s", exitErr.ExitCode(), stderr.String())
		}
		t.Fatalf("running jq: %v", err)
	}

	var got []branchCandidate
	for _, line := range strings.Split(strings.TrimSpace(stdout.String()), "\n") {
		if line == "" {
			continue
		}
		fields := strings.Split(line, "\t")
		if len(fields) != 3 {
			t.Errorf("line %q is not <issue>\\t<branch>\\t<committedAt>; the sweep reads it as "+
				"three tab-separated fields", line)
			continue
		}
		if fields[2] == "" {
			t.Errorf("line %q carries no commit time; the sweep compares it against the quiet window", line)
		}
		got = append(got, branchCandidate{issue: fields[0], branch: fields[1]})
	}
	return got
}

// branchRecord builds one record as the sweep assembles it: a delivery branch for issue n, the PRs
// ever opened on it (given as their states), and the issue's state and labels.
func branchRecord(n int, issueState string, prStates []string, labels ...string) string {
	return branchRecordOn("deliver/issue-"+strconv.Itoa(n), n, issueState, prStates, labels...)
}

func branchRecordOn(branch string, n int, issueState string, prStates []string, labels ...string) string {
	var b strings.Builder
	b.WriteString(`{"branch":"` + branch + `","committedAt":"2026-01-01T00:00:00Z","prs":[`)
	for i, s := range prStates {
		if i > 0 {
			b.WriteString(",")
		}
		b.WriteString(`{"number":` + strconv.Itoa(1000+i) + `,"state":"` + s + `"}`)
	}
	b.WriteString(`],"issue":{"number":` + strconv.Itoa(n) + `,"state":"` + issueState + `","labels":[`)
	for i, l := range labels {
		if i > 0 {
			b.WriteString(",")
		}
		b.WriteString(`{"name":"` + l + `"}`)
	}
	b.WriteString(`]}}`)
	return b.String()
}

func records(elems ...string) string {
	return "[" + strings.Join(elems, ",") + "]"
}

func TestStallBranchesSelectsOnlyBranchesThatNeverGotAPR(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want []branchCandidate
	}{
		{
			// The case this detector exists for: the workflow pushed the branch, the runner was lost
			// before the agent opened the PR, and the sub-issue is still open.
			name: "a pushed branch with no PR on an open issue is flagged",
			in:   records(branchRecord(99, "open", nil)),
			want: []branchCandidate{{"99", "deliver/issue-99"}},
		},
		{
			name: "a round label on the issue is not a verdict",
			in:   records(branchRecord(98, "open", nil, "deliver:round-1")),
			want: []branchCandidate{{"98", "deliver/issue-98"}},
		},
		{
			// An open PR is the PR side's to judge; flagging here too would report it twice.
			name: "a branch with an open PR is left to the PR side",
			in:   records(branchRecord(97, "open", []string{"open"})),
			want: nil,
		},
		{
			// The false positive the issue names: the PR merged into a feature branch, so
			// `Closes #N` did not close the issue, and the branch was left behind.
			name: "a branch left behind after its PR merged is not flagged, even on an open issue",
			in:   records(branchRecord(96, "open", []string{"closed"})),
			want: nil,
		},
		{
			name: "a branch whose PR was closed and a new one opened is not flagged",
			in:   records(branchRecord(95, "open", []string{"closed", "open"})),
			want: nil,
		},
		{
			name: "a branch whose issue is closed is not flagged",
			in:   records(branchRecord(94, "closed", nil)),
			want: nil,
		},
		{
			// needs-human is also the label the sweep applies, so this is what stops a branch
			// being reported again every 30 minutes.
			name: "an issue already at needs-human is not flagged again",
			in:   records(branchRecord(93, "open", nil, "needs-human")),
			want: nil,
		},
		{
			name: "an issue at ready-for-merge is not flagged",
			in:   records(branchRecord(92, "open", nil, "ready-for-merge")),
			want: nil,
		},
		{
			// A paused delivery goes quiet by design; flagging it would overrule the operator.
			name: "a paused delivery is not flagged",
			in:   records(branchRecord(91, "open", nil, "deliver:round-2", "deliver:paused")),
			want: nil,
		},
		{
			name: "a near-miss branch name is not flagged",
			in:   records(branchRecordOn("deliver/issue-90-wip", 90, "open", nil)),
			want: nil,
		},
		{
			// The branch names one issue and the record carries another: the assembly went wrong,
			// and labelling the wrong issue is worse than missing one.
			name: "a record whose issue does not match the branch is not flagged",
			in:   records(branchRecordOn("deliver/issue-89", 88, "open", nil)),
			want: nil,
		},
		{
			name: "no delivery branches selects nothing",
			in:   records(),
			want: nil,
		},
		{
			name: "a mixed list selects exactly the PR-less open deliveries",
			in: records(
				branchRecord(1, "open", nil),
				branchRecord(2, "open", []string{"closed"}),
				branchRecord(3, "closed", nil),
				branchRecord(4, "open", nil, "deliver:paused"),
				branchRecord(5, "open", nil),
			),
			want: []branchCandidate{{"1", "deliver/issue-1"}, {"5", "deliver/issue-5"}},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := branchCandidates(t, tc.in)
			if len(got) != len(tc.want) {
				t.Fatalf("selected %v, want %v", got, tc.want)
			}
			for i := range got {
				if got[i] != tc.want[i] {
					t.Fatalf("selected %v, want %v", got, tc.want)
				}
			}
		})
	}
}

// The issues API returns PRs as well. A `deliver/issue-<N>` branch whose N is a PR number is not a
// delivery of issue N, and the sub-issue comment would land on that PR.
func TestStallBranchesSkipsANumberThatIsAPR(t *testing.T) {
	in := `[{"branch":"deliver/issue-7","committedAt":"2026-01-01T00:00:00Z","prs":[],
	         "issue":{"number":7,"state":"open","labels":[],"pull_request":{"url":"x"}}}]`
	if got := branchCandidates(t, in); len(got) != 0 {
		t.Fatalf("selected %v, want nothing", got)
	}
}

// Missing keys must not kill the filter: the sweep treats a failed filter as fatal, so one
// malformed record would disable the branch side for every delivery. A record with no `prs` key
// reads as no PRs, which the workflow guards by never building a record from an unreadable list.
func TestStallBranchesToleratesMissingKeys(t *testing.T) {
	in := `[{"branch":"deliver/issue-8","committedAt":"2026-01-01T00:00:00Z","issue":{"number":8,"state":"open"}},
	        {"branch":"deliver/issue-9","prs":[],"issue":{"number":9,"state":"open","labels":[]}},
	        {"branch":"deliver/issue-10","committedAt":"2026-01-01T00:00:00Z","prs":[]},
	        {"committedAt":"2026-01-01T00:00:00Z","prs":[],"issue":{"number":11,"state":"open"}}]`
	got := branchCandidates(t, in)
	if len(got) != 1 || got[0] != (branchCandidate{"8", "deliver/issue-8"}) {
		t.Fatalf("selected %v, want only issue 8 (9 has no commit time, 10 no issue, 11 no branch)", got)
	}
}
