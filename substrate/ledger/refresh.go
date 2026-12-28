package ledger

import (
	"fmt"
	"regexp"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/inference-sim/inference-sim/substrate/validate/steward"
)

// Refresh items (LIF-9). The nightly job states what it found for each stewarded chip as
// findings; PlanRefresh decides which items to open, one per chip, engine and trigger while one
// is open, and which open items are past their window. GitHub cannot assign an issue to a team,
// so an item carries LabelRefresh and mentions the steward's team.
const (
	KindRefreshFindings = "RefreshFindings"
	LabelRefresh        = "steward-refresh"
)

// Triggers are the conditions that open a refresh item, each with what it says.
var Triggers = map[string]string{
	"engine_upgrade":  "an engine moved to a new upstream commit and the chip's release grid shows a lane worse than the margin of VAL-6",
	"lane_regression": "the chip's release grid shows a lane worse than the margin of VAL-6, or a missing point",
	"coverage_drift":  "the chip's space in force no longer covers a conformance scenario or dashboard model and layout it must (D12)",
	"unmatched_entry": "a kernel hash change leaves one of the chip's entries unmatched (VAL-8)",
	"fit_available":   "a fit_available entry appears for the chip (VAL-2)",
	"disagreement":    "independent and stewarded units on the chip disagree beyond the margin of VAL-6 (COV-14)",
	"prices_moved":    "a change to a gate default, the method vocabulary, a contract or an engine's lowering moved the chip's prices (LIF-3)",
	"team_missing":    "the steward's team no longer exists on GitHub (LIF-8)",
}

// RefreshFindings is the nightly job's findings.
type RefreshFindings struct {
	Kind     string    `yaml:"kind" json:"kind"`
	Findings []Finding `yaml:"findings" json:"findings"`
}

// Finding is one trigger found on a chip. Engine is empty for a trigger of the record itself.
type Finding struct {
	Chip    string `yaml:"chip" json:"chip"`
	Engine  string `yaml:"engine,omitempty" json:"engine,omitempty"`
	Trigger string `yaml:"trigger" json:"trigger"`
	Detail  string `yaml:"detail" json:"detail"`
}

// Issue is a refresh item as `gh issue list --json number,state,body,createdAt,closedAt` prints it.
type Issue struct {
	Number    int    `json:"number"`
	State     string `json:"state"`
	Body      string `json:"body"`
	CreatedAt string `json:"createdAt"`
	ClosedAt  string `json:"closedAt"`
}

// LapsedToInactive is the number of consecutive lapsed windows after which a steward is
// inactive (LIF-9). A window is identified by the release cut that closes it; it lapsed when an
// item of the chip in it was open at that cut or closed after it. A window that closes with no
// lapse resets the count.
const LapsedToInactive = 2

// RefreshPlan is what the nightly job does: the items it opens, and the state of each open one.
type RefreshPlan struct {
	Open  []NewItem   `json:"open"`
	Items []ItemState `json:"items"`
	// Inactive are the stewarded chips whose record is marked inactive or whose latest
	// LapsedToInactive closed windows all lapsed.
	Inactive []string `json:"inactive"`
}

// IsInactive reports whether chip's steward is inactive under the plan.
func (p *RefreshPlan) IsInactive(chip string) bool {
	for _, c := range p.Inactive {
		if c == chip {
			return true
		}
	}
	return false
}

// NewItem is an item to open.
type NewItem struct {
	Chip    string   `json:"chip"`
	Engine  string   `json:"engine"`
	Trigger string   `json:"trigger"`
	Title   string   `json:"title"`
	Body    string   `json:"body"`
	Labels  []string `json:"labels"`
}

// ItemState is an open item and its window: it closes at the (W+1)-th MINOR or MAJOR release
// cut after it opened, W the record's window; an item still open then has lapsed (LIF-9).
type ItemState struct {
	Number  int    `json:"number"`
	Chip    string `json:"chip"`
	Engine  string `json:"engine"`
	Trigger string `json:"trigger"`
	Opened  string `json:"opened"`
	// ClosesAt is the cut that closed the window, empty while it is open.
	ClosesAt string `json:"closes_at"`
	Lapsed   bool   `json:"lapsed"`
}

var markerRe = regexp.MustCompile(`<!-- steward-refresh chip=(\S+) engine=(\S*) trigger=(\S+) -->`)

func marker(chip, engine, trigger string) string {
	return fmt.Sprintf("<!-- steward-refresh chip=%s engine=%s trigger=%s -->", chip, engine, trigger)
}

// PlanRefresh opens an item for each finding on a chip whose record is active, unless an open
// item already holds its chip, engine and trigger, so a night that finds the same condition
// again opens nothing (idempotent). It reports every open item's window against the cuts.
func PlanRefresh(st *steward.Stewards, findings []Finding, issues []Issue, cuts []steward.Cut) (*RefreshPlan, error) {
	plan := &RefreshPlan{Open: []NewItem{}, Items: []ItemState{}, Inactive: []string{}}
	open := map[string]bool{}
	// windows holds, by chip, each closed window's cut and whether it lapsed.
	windows := map[string]map[string]bool{}
	window := func(chip, cut string, lapsed bool) {
		if windows[chip] == nil {
			windows[chip] = map[string]bool{}
		}
		windows[chip][cut] = windows[chip][cut] || lapsed
	}
	for _, is := range issues {
		m := markerRe.FindStringSubmatch(is.Body)
		if m == nil {
			continue
		}
		r, ok := st.Steward(m[1])
		if !ok {
			continue
		}
		opened, err := time.Parse(time.RFC3339, is.CreatedAt)
		if err != nil {
			return nil, fmt.Errorf("issue %d: createdAt %q is not an RFC 3339 time", is.Number, is.CreatedAt)
		}
		c, closes := WindowCloses(opened, r.RefreshWindowReleases, cuts)
		if !strings.EqualFold(is.State, "open") {
			closed, err1 := time.Parse(time.RFC3339, is.ClosedAt)
			at, err2 := time.Parse(time.RFC3339, c.At)
			if closes && err1 == nil && err2 == nil {
				window(m[1], c.Version, closed.After(at))
			}
			continue
		}
		open[m[0]] = true
		s := ItemState{Number: is.Number, Chip: m[1], Engine: m[2], Trigger: m[3], Opened: is.CreatedAt}
		if closes {
			s.ClosesAt, s.Lapsed = c.Version, true
			window(m[1], c.Version, true)
		}
		plan.Items = append(plan.Items, s)
	}
	// The streak runs over the windows in time order, whatever order the cuts came in (the
	// releases API gives the newest first).
	ordered := slices.Clone(cuts)
	sort.SliceStable(ordered, func(i, j int) bool { return ordered[i].At < ordered[j].At })
	for _, chip := range sortedKeys(st.Records()) {
		streak := 0
		for _, c := range ordered {
			if l, ok := windows[chip][c.Version]; ok && l {
				streak++
			} else if ok {
				streak = 0
			}
		}
		if st.Records()[chip].Inactive || streak >= LapsedToInactive {
			plan.Inactive = append(plan.Inactive, chip)
		}
	}
	for _, f := range findings {
		desc, ok := Triggers[f.Trigger]
		if !ok {
			return nil, fmt.Errorf("finding on %s: trigger %q is not one of LIF-9's", f.Chip, f.Trigger)
		}
		r, ok := st.Steward(f.Chip)
		if !ok || plan.IsInactive(f.Chip) {
			continue
		}
		m := marker(f.Chip, f.Engine, f.Trigger)
		if open[m] {
			continue
		}
		open[m] = true
		on := f.Chip
		if f.Engine != "" {
			on += " on " + f.Engine
		}
		plan.Open = append(plan.Open, NewItem{Chip: f.Chip, Engine: f.Engine, Trigger: f.Trigger, Labels: []string{LabelRefresh},
			Title: fmt.Sprintf("Steward refresh: %s, %s", on, f.Trigger),
			Body: fmt.Sprintf(`%s
@%s: a refresh item for %s, whose steward is %s (catalog/stewardship/records).

**Trigger.** %s.

**Detail.** %s

**Window.** %d MINOR release(s): the item closes when the %s MINOR or MAJOR release after it opened is cut. An item still open then changes the chip's published support level (COV-14) and stops the release-grid carry-forward of VAL-6; it removes nothing and refuses no run (LIF-9, D11).

GitHub cannot assign an issue to a team, so this item carries the label %s and mentions the team.`,
				m, r.Team, on, r.Organization, desc, f.Detail, r.RefreshWindowReleases, ordinal(r.RefreshWindowReleases+1), LabelRefresh)})
	}
	sort.Slice(plan.Items, func(i, j int) bool { return plan.Items[i].Number < plan.Items[j].Number })
	return plan, nil
}

// WindowCloses returns the cut that closes a window of w MINOR releases opened at opened: the
// (w+1)-th MINOR or MAJOR release cut after it, and false while that cut is not among cuts.
func WindowCloses(opened time.Time, w int, cuts []steward.Cut) (steward.Cut, bool) {
	var after []steward.Cut
	for _, c := range cuts {
		at, err := time.Parse(time.RFC3339, c.At)
		if err == nil && at.After(opened) && isMinorCut(c.Version) {
			after = append(after, c)
		}
	}
	sort.Slice(after, func(i, j int) bool { return after[i].At < after[j].At })
	if len(after) <= w {
		return steward.Cut{}, false
	}
	return after[w], true
}

var minorCut = regexp.MustCompile(`^v\d+\.\d+\.0$`)

func isMinorCut(v string) bool { return minorCut.MatchString(v) }

func ordinal(n int) string {
	switch n {
	case 2:
		return "second"
	case 3:
		return "third"
	}
	return fmt.Sprintf("%dth", n)
}
