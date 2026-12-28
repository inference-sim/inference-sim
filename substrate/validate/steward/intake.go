package steward

import (
	"cmp"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/stewardship"
)

// Times is the input that states when GitHub recorded each event the intake reads: every
// release cut, and when each submission of attempts was submitted. A submission is submitted
// at the merged_at time GitHub records for the pull request whose merge first added the file
// to main. The submitter does not control it, unlike a commit date, and a pull request opened
// early does not move it: the data the file pins is fixed when the file merges. A job builds
// the input from the GitHub API (.github/workflows/ledger.yml).
type Times struct {
	Kind string `yaml:"kind"` // "StewardshipTimes"
	// At is when the input was made, RFC 3339 in UTC: the job's "now". A deadline at or
	// before it has passed.
	At          string           `yaml:"at"`
	Cuts        []Cut            `yaml:"cuts"`
	Submissions []SubmissionTime `yaml:"submissions"`
}

// Cut is a release cut: its version and when it was published.
type Cut struct {
	Version string `yaml:"version"`
	At      string `yaml:"at"`
}

// SubmissionTime is when a submission, by its path relative to the catalog root, was submitted.
type SubmissionTime struct {
	File string `yaml:"file"`
	At   string `yaml:"at"`
}

// LoadTimes reads and checks a Times input.
func LoadTimes(p string) (*Times, error) {
	var t Times
	if err := decodeFile(p, &t); err != nil {
		return nil, err
	}
	if err := t.Validate(); err != nil {
		return nil, fmt.Errorf("%s: %w", p, err)
	}
	return &t, nil
}

func utc(s string) (time.Time, error) {
	t, err := time.Parse(time.RFC3339, s)
	if err == nil && t.Location() != time.UTC {
		err = errors.New("not in UTC")
	}
	return t, err
}

// Validate checks the input on its own.
func (t *Times) Validate() error {
	var errs []error
	if t.Kind != "StewardshipTimes" {
		errs = append(errs, fmt.Errorf("kind: %q, want \"StewardshipTimes\"", t.Kind))
	}
	if _, err := utc(t.At); err != nil {
		errs = append(errs, fmt.Errorf("at: %q is not an RFC 3339 time in UTC", t.At))
	}
	for i, c := range t.Cuts {
		if _, err := utc(c.At); err != nil || !semver.MatchString(c.Version) {
			errs = append(errs, fmt.Errorf("cuts[%d]: needs a version vX.Y.Z and an RFC 3339 time in UTC", i))
		}
	}
	seen := map[string]bool{}
	for i, s := range t.Submissions {
		if _, err := utc(s.At); err != nil || s.File == "" || seen[s.File] {
			errs = append(errs, fmt.Errorf("submissions[%d]: needs a file, listed once, and an RFC 3339 time in UTC", i))
		}
		seen[s.File] = true
	}
	return errors.Join(errs...)
}

// Now returns At.
func (t *Times) Now() time.Time { n, _ := utc(t.At); return n }

// Deadline returns the deadline of a grid drawn at drawn (D12): the later of DeadlineDays after
// the draw and the first MINOR or MAJOR release cut after it. Until that cut is among cuts,
// the deadline is not resolved: it is no earlier than the first return, and later than every
// time the cuts cover.
func Deadline(drawn time.Time, cuts []Cut) (time.Time, bool) {
	d := stewardship.NotBefore(drawn)
	var first time.Time
	for _, c := range cuts {
		at, err := utc(c.At)
		v := semver.FindStringSubmatch(c.Version)
		if err != nil || v == nil || v[3] != "0" || !at.After(drawn) {
			continue
		}
		if first.IsZero() || at.Before(first) {
			first = at
		}
	}
	if first.IsZero() {
		return d, false
	}
	if first.After(d) {
		d = first
	}
	return d, true
}

// Class is an attempt's outcome at intake (D12). Only a valid attempt takes a role.
type Class string

const (
	Valid            Class = "valid"
	Late             Class = "late"
	Misnumbered      Class = "misnumbered"
	OverBound        Class = "over the repeat bound"
	WrongFingerprint Class = "wrong fingerprint"
)

// Judged is one attempt and its class.
type Judged struct {
	Rel string
	// Entry is the attempt's place in its file's list.
	Entry   int
	Attempt stewardship.Attempt
	Class   Class
	// Detail says what made the attempt invalid.
	Detail string
	// Submitted is when the attempt was submitted; zero when the times are unknown.
	Submitted time.Time
}

// GridStatus is a grid's intake: each attempt's class, its deadline and its missing points.
type GridStatus struct {
	Grid  *stewardship.Grid
	Space *stewardship.Space
	// Deadline is the grid's deadline, or its earliest while Resolved is false.
	Deadline time.Time
	Resolved bool
	// Closed reports whether the deadline has passed at the times' At.
	Closed   bool
	Attempts []Judged
	// Missing are the drawn configurations with no valid measured attempt, in the grid's
	// order. At the deadline they are the grid's missing points.
	Missing []stewardship.Configuration
}

// Status classifies every attempt at g: late if submitted at or after the deadline;
// misnumbered if an earlier submission (by time, then path, then entry) holds its number, or
// it follows a gap in the numbering of its configuration's attempts submitted in time;
// over the repeat bound if its number exceeds the space's; wrong fingerprint if its
// fingerprint differs from the space's; valid otherwise, in that order. times may be nil, for
// a steward's offline check before the submission merges: then no attempt is late and the
// deadline has not passed. With times, a submission they do not list is refused, so a job
// never judges an attempt whose time it does not know.
func (s *Stewards) Status(g *stewardship.Grid, times *Times) (*GridStatus, error) {
	sp := s.Space(g.Chip, g.Engine, g.SpaceVersion)
	drawn, err := g.Drawn()
	if sp == nil || err != nil {
		return nil, fmt.Errorf("grid %s: no space version %d, or no draw time", g.ID(), g.SpaceVersion)
	}
	st := &GridStatus{Grid: g, Space: sp}
	var at map[string]time.Time
	if times != nil {
		st.Deadline, st.Resolved = Deadline(drawn, times.Cuts)
		st.Closed = st.Resolved && !times.Now().Before(st.Deadline)
		at = map[string]time.Time{}
		for _, x := range times.Submissions {
			at[x.File], _ = utc(x.At)
		}
	} else {
		st.Deadline = stewardship.NotBefore(drawn)
	}
	// A late attempt is classified late and never counts toward another's numbering, so a file
	// merged after the deadline cannot change how an on-time attempt is judged.
	subs, when := []Submission{}, map[string]time.Time{}
	late := func(rel string) bool { return at != nil && st.Resolved && !when[rel].Before(st.Deadline) }
	for _, sub := range s.Submissions {
		if sub.Attempts.Grid != g.ID() {
			continue
		}
		if at != nil {
			var ok bool
			if when[sub.Rel], ok = at[sub.Rel]; !ok {
				return nil, fmt.Errorf("%s: the times input does not say when it was submitted", sub.Rel)
			}
		}
		subs = append(subs, sub)
	}
	// first gives, by configuration and number, the earliest on-time copy in submission order
	// (time, then path, then entry): a later copy cannot change how an earlier one is judged.
	first := map[stewardship.Configuration]map[int]entry{}
	order := slices.Clone(subs)
	slices.SortStableFunc(order, func(a, b Submission) int {
		return cmp.Or(when[a.Rel].Compare(when[b.Rel]), strings.Compare(a.Rel, b.Rel))
	})
	for _, sub := range order {
		if late(sub.Rel) {
			continue
		}
		for i, x := range sub.Attempts.Attempts {
			if first[x.Configuration] == nil {
				first[x.Configuration] = map[int]entry{}
			}
			if _, ok := first[x.Configuration][x.Number]; !ok {
				first[x.Configuration][x.Number] = entry{sub.Rel, i}
			}
		}
	}
	for _, sub := range subs {
		for i, x := range sub.Attempts.Attempts {
			j := Judged{Rel: sub.Rel, Entry: i, Attempt: x, Class: Valid, Submitted: when[sub.Rel]}
			n := first[x.Configuration]
			switch {
			case late(sub.Rel):
				j.Class, j.Detail = Late, fmt.Sprintf("submitted %s, at or after the deadline %s", j.Submitted.Format(time.RFC3339), st.Deadline.Format(time.RFC3339))
			case n[x.Number] != entry{sub.Rel, i}:
				j.Class, j.Detail = Misnumbered, fmt.Sprintf("attempt %d is already submitted in %s, entry %d", x.Number, n[x.Number].rel, n[x.Number].i)
			case gap(n, x.Number) != 0:
				j.Class, j.Detail = Misnumbered, fmt.Sprintf("attempt %d follows no attempt %d", x.Number, gap(n, x.Number))
			case x.Number > sp.Repeats:
				j.Class, j.Detail = OverBound, fmt.Sprintf("attempt %d of at most %d", x.Number, sp.Repeats)
			case len(sp.Fingerprint.Differs(x.Fingerprint)) > 0:
				j.Class, j.Detail = WrongFingerprint, fmt.Sprintf("differs from space version %d in %v", sp.Version, sp.Fingerprint.Differs(x.Fingerprint))
			}
			st.Attempts = append(st.Attempts, j)
		}
	}
	measured := map[stewardship.Configuration]bool{}
	for _, j := range st.Attempts {
		if j.Class == Valid && j.Attempt.Outcome == stewardship.OutcomeMeasured {
			measured[j.Attempt.Configuration] = true
		}
	}
	for _, c := range g.Configurations {
		if !measured[c] {
			st.Missing = append(st.Missing, c)
		}
	}
	return st, nil
}

// entry is an attempt's place: its submission file and its index there.
type entry struct {
	rel string
	i   int
}

// gap returns the first number below n that has no attempt, or 0.
func gap(numbers map[int]entry, n int) int {
	for m := 1; m < n; m++ {
		if _, ok := numbers[m]; !ok {
			return m
		}
	}
	return 0
}

// Lines reports the status as `ledger grid-status` prints it. A release grid's missing
// configurations are listed; a candidate grid's only counted, since its configurations are
// held (D7, COV-7).
func (st *GridStatus) Lines() []string {
	g := st.Grid
	deadline := st.Deadline.Format(time.RFC3339)
	if !st.Resolved {
		deadline = "not before " + deadline + " (the first MINOR or MAJOR release cut after the draw is not yet cut)"
	}
	state := "open"
	if st.Closed {
		state = "closed"
	}
	out := []string{fmt.Sprintf("%s: %s grid of space version %d, drawn %s, deadline %s, %s", g.ID(), g.Type, g.SpaceVersion, g.DrawnAt, deadline, state)}
	counts := map[Class]int{}
	for _, j := range st.Attempts {
		counts[j.Class]++
		if j.Class != Valid {
			out = append(out, fmt.Sprintf("%s: %s attempt %d: %s: %s", j.Rel, j.Attempt.Configuration, j.Attempt.Number, j.Class, j.Detail))
		}
	}
	var cs []string
	for _, c := range []Class{Valid, Late, Misnumbered, OverBound, WrongFingerprint} {
		cs = append(cs, fmt.Sprintf("%d %s", counts[c], c))
	}
	out = append(out, fmt.Sprintf("%s: attempts: %s", g.ID(), strings.Join(cs, ", ")))
	word := "still to measure"
	if st.Closed {
		word = "missing points"
	}
	out = append(out, fmt.Sprintf("%s: %d of %d configurations %s", g.ID(), len(st.Missing), len(g.Configurations), word))
	if g.Type == stewardship.GridRelease {
		for _, c := range st.Missing {
			out = append(out, fmt.Sprintf("%s: %s: %s", g.ID(), word, c))
		}
	}
	return out
}
