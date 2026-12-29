package steward

import (
	"fmt"
	"sort"
	"strings"
	"time"
)

// ApprovalsKind is Approvals.Kind.
const ApprovalsKind = "SpaceApprovals"

// Approvals are the reviews GitHub holds on the pull request that adds a space, which the CI
// job that runs the approval check reads from the API (LIF-8). A new space's approver is the
// person whose APPROVED review GitHub holds, never only the name the steward writes, and the
// approval's day is that review's.
type Approvals struct {
	Kind string `yaml:"kind"`
	// Head is the pull request's head commit: an approval of an earlier commit does not approve
	// what merges.
	Head string `yaml:"head"`
	// Author is the pull request's author.
	Author  string   `yaml:"author"`
	Reviews []Review `yaml:"reviews"`
}

// Review is one review of the pull request: its author, its state (APPROVED,
// CHANGES_REQUESTED, COMMENTED, DISMISSED), when it was submitted (RFC 3339), the commit it
// reviewed, and the author's permission on the repository (admin, maintain, write, triage, read).
type Review struct {
	Login       string `yaml:"login"`
	State       string `yaml:"state"`
	SubmittedAt string `yaml:"submitted_at"`
	CommitID    string `yaml:"commit_id"`
	Permission  string `yaml:"permission"`
}

// LoadApprovals reads an Approvals input.
func LoadApprovals(p string) (*Approvals, error) {
	a := &Approvals{}
	if err := decodeFile(p, a); err != nil {
		return nil, err
	}
	if a.Kind != ApprovalsKind {
		return nil, fmt.Errorf("%s: kind %q, want %q", p, a.Kind, ApprovalsKind)
	}
	if len(a.Head) != 40 {
		return nil, fmt.Errorf("%s: head %q is not the pull request's 40-hex head commit", p, a.Head)
	}
	for i, r := range a.Reviews {
		if _, err := time.Parse(time.RFC3339, r.SubmittedAt); err != nil {
			return nil, fmt.Errorf("%s: reviews[%d]: submitted_at %q is not an RFC 3339 time", p, i, r.SubmittedAt)
		}
	}
	return a, nil
}

// Approved returns the day (YYYY-MM-DD, UTC) of login's approval: login's latest review that
// approves, requests changes or was dismissed must approve the head commit, and login must hold
// write access or more. A comment leaves an earlier approval standing.
func (a *Approvals) Approved(login string) (string, bool) {
	last, ok := a.standing(login)
	if !ok {
		return "", false
	}
	switch last.Permission {
	case "admin", "maintain", "write":
	default:
		return "", false
	}
	at, err := time.Parse(time.RFC3339, last.SubmittedAt)
	if err != nil {
		return "", false
	}
	return at.UTC().Format(time.DateOnly), true
}

// ByTeam reports whether the pull request's author, or a person whose latest review that
// approves, requests changes or was dismissed approves the head commit, is one of members.
func (a *Approvals) ByTeam(members []string) bool {
	for _, m := range members {
		if _, ok := a.standing(m); ok || strings.EqualFold(m, a.Author) {
			return true
		}
	}
	return false
}

// standing returns login's latest review that approves, requests changes or was dismissed,
// when it approves the head commit.
func (a *Approvals) standing(login string) (Review, bool) {
	var mine []Review
	for _, r := range a.Reviews {
		if strings.EqualFold(r.Login, login) && r.State != "COMMENTED" {
			mine = append(mine, r)
		}
	}
	sort.SliceStable(mine, func(i, j int) bool { return mine[i].SubmittedAt < mine[j].SubmittedAt })
	if len(mine) == 0 {
		return Review{}, false
	}
	last := mine[len(mine)-1]
	return last, last.State == "APPROVED" && last.CommitID == a.Head
}
