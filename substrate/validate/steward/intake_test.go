package steward

import (
	"fmt"
	"math/rand"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/stewardship"
)

// deadlineByDefinition restates D12's rule as a search: the deadline is the earliest instant,
// among the 60-day mark and the cuts, that is no earlier than 60 days after the draw and by
// which a MINOR or MAJOR release has been cut after the draw.
func deadlineByDefinition(drawn time.Time, cuts []Cut) (time.Time, bool) {
	var minor []time.Time
	for _, c := range cuts {
		at, _ := time.Parse(time.RFC3339, c.At)
		if strings.HasSuffix(c.Version, ".0") && at.After(drawn) {
			minor = append(minor, at)
		}
	}
	instants := append([]time.Time{drawn.Add(60 * 24 * time.Hour)}, minor...)
	sort.Slice(instants, func(i, j int) bool { return instants[i].Before(instants[j]) })
	for _, t := range instants {
		if t.Before(drawn.Add(60 * 24 * time.Hour)) {
			continue
		}
		for _, m := range minor {
			if !m.After(t) {
				return t, true
			}
		}
	}
	return time.Time{}, false
}

// D12, differential: on generated calendars of MAJOR, MINOR and PATCH cuts, Deadline agrees
// with the rule's definition; an unresolved deadline is no earlier than 60 days after the draw.
func TestDeadlineAgreesWithItsDefinition(t *testing.T) {
	r := rand.New(rand.NewSource(7))
	base := time.Date(2027, 1, 1, 0, 0, 0, 0, time.UTC)
	resolved := 0
	for i := 0; i < 5000; i++ {
		drawn := base.Add(time.Duration(r.Intn(400*24)) * time.Hour)
		var cuts []Cut
		for j := r.Intn(6); j > 0; j-- {
			v := fmt.Sprintf("v1.%d.%d", r.Intn(9), []int{0, 0, 1, 2}[r.Intn(4)])
			if r.Intn(5) == 0 {
				v = fmt.Sprintf("v%d.0.0", 2+r.Intn(3))
			}
			cuts = append(cuts, Cut{Version: v, At: base.Add(time.Duration(r.Intn(500*24)) * time.Hour).Format(time.RFC3339)})
		}
		got, ok := Deadline(drawn, cuts)
		want, wantOK := deadlineByDefinition(drawn, cuts)
		if ok != wantOK || (ok && !got.Equal(want)) {
			t.Fatalf("drawn %s, cuts %v: Deadline %s %v, by definition %s %v", drawn, cuts, got, ok, want, wantOK)
		}
		if !ok && !got.Equal(stewardship.NotBefore(drawn)) {
			t.Fatalf("an unresolved deadline is not 60 days after the draw: %s", got)
		}
		if ok {
			resolved++
		}
	}
	if resolved < 1000 || resolved > 4000 {
		t.Fatalf("%d of 5000 calendars resolve; the generator does not exercise both cases", resolved)
	}
}

// statusFixture is a grid of two configurations of a space with a repeat bound of 2, and the
// submissions given.
func statusFixture(subs ...Submission) (*Stewards, *stewardship.Grid) {
	fp := stewardship.Fingerprint{Firmware: "1", Driver: "2", Clocks: "c", Power: "p", HostCPU: "h", HostMemory: "m", HarnessCommit: strings.Repeat("ab", 20)}
	sp := &stewardship.Space{Chip: "example-npu", Engine: "vllm", Version: 1, Repeats: 2, Fingerprint: fp}
	c := func(n int) stewardship.Configuration {
		return stewardship.Configuration{Model: "m", Layout: stewardship.Layout{TP: 1, PP: 1, DP: 1}, Workload: "w", Concurrency: n}
	}
	g := &stewardship.Grid{Chip: "example-npu", Engine: "vllm", SpaceVersion: 1, Index: 1, Type: stewardship.GridRelease,
		DrawnAt: "2027-01-01T00:00:00Z", Configurations: []stewardship.Configuration{c(1), c(2)}}
	return &Stewards{spaces: map[string][]*stewardship.Space{"example-npu/vllm": {sp}}, grids: map[string]*stewardship.Grid{g.ID(): g}, Submissions: subs}, g
}

func sub(rel string, xs ...stewardship.Attempt) Submission {
	return Submission{Rel: rel, Attempts: &stewardship.Attempts{Grid: "example-npu-vllm-1", Attempts: xs}}
}

func att(conc, n int, outcome stewardship.Outcome, edit func(*stewardship.Attempt)) stewardship.Attempt {
	st, g := statusFixture()
	a := stewardship.Attempt{Configuration: g.Configurations[conc-1], Number: n, Outcome: outcome, Fingerprint: st.Space("example-npu", "vllm", 1).Fingerprint}
	if edit != nil {
		edit(&a)
	}
	return a
}

// D12: each attempt takes exactly the class its record and time give, and a drawn configuration
// with no valid measured attempt is a missing point; a failed attempt is valid but measures
// nothing.
func TestStatusClassifiesEveryAttempt(t *testing.T) {
	m, f := stewardship.OutcomeMeasured, stewardship.OutcomeFailed
	for _, c := range []struct {
		name    string
		subs    []Submission
		times   map[string]string
		want    []Class
		missing int
	}{
		{"valid", []Submission{sub("a", att(1, 1, f, nil), att(1, 2, m, nil), att(2, 1, m, nil))}, nil, []Class{Valid, Valid, Valid}, 0},
		{"failed only", []Submission{sub("a", att(1, 1, f, nil), att(2, 1, m, nil))}, nil, []Class{Valid, Valid}, 1},
		{"gap", []Submission{sub("a", att(1, 2, m, nil), att(2, 1, m, nil))}, nil, []Class{Misnumbered, Valid}, 1},
		// The first copy of a number, in submission order (time, then path), keeps its class.
		{"repeat", []Submission{sub("a", att(1, 1, m, nil)), sub("b", att(1, 1, m, nil))}, nil, []Class{Valid, Misnumbered}, 1},
		{"earlier repeat", []Submission{sub("a", att(1, 1, m, nil)), sub("b", att(1, 1, m, nil))},
			map[string]string{"a": "2027-01-06T00:00:00Z", "b": "2027-01-05T00:00:00Z"}, []Class{Misnumbered, Valid}, 1},
		// A later on-time file repeating a measured attempt's number cannot void it.
		{"on-time repeat", []Submission{sub("a", att(1, 1, m, nil), att(2, 1, m, nil)), sub("b", att(1, 1, f, nil)), sub("c", att(1, 2, m, nil))},
			map[string]string{"a": "2027-01-05T00:00:00Z", "b": "2027-02-01T00:00:00Z", "c": "2027-02-02T00:00:00Z"}, []Class{Valid, Valid, Misnumbered, Valid}, 0},
		{"over the bound", []Submission{sub("a", att(1, 1, f, nil), att(1, 2, f, nil), att(1, 3, m, nil))}, nil, []Class{Valid, Valid, OverBound}, 2},
		{"fingerprint", []Submission{sub("a", att(1, 1, m, func(a *stewardship.Attempt) { a.Fingerprint.Clocks = "boost" }))}, nil, []Class{WrongFingerprint}, 2},
		// The deadline is 2027-03-02 (60 days), v1.1.0 having come first.
		{"late", []Submission{sub("a", att(1, 1, m, nil)), sub("b", att(2, 1, m, nil))},
			map[string]string{"a": "2027-03-01T23:59:59Z", "b": "2027-03-02T00:00:00Z"}, []Class{Valid, Late}, 1},
		// A late file repeating an on-time attempt's number leaves that attempt valid.
		{"late repeat", []Submission{sub("a", att(1, 1, m, nil), att(2, 1, m, nil)), sub("b", att(1, 1, m, nil))},
			map[string]string{"a": "2027-01-05T00:00:00Z", "b": "2027-05-01T00:00:00Z"}, []Class{Valid, Valid, Late}, 0},
		// Nor does a late file fill the gap before an on-time attempt.
		{"late gap", []Submission{sub("a", att(1, 2, m, nil), att(2, 1, m, nil)), sub("b", att(1, 1, f, nil))},
			map[string]string{"a": "2027-01-05T00:00:00Z", "b": "2027-05-01T00:00:00Z"}, []Class{Misnumbered, Valid, Late}, 1},
	} {
		t.Run(c.name, func(t *testing.T) {
			st, g := statusFixture(c.subs...)
			var times *Times
			if c.times != nil {
				times = &Times{At: "2027-06-01T00:00:00Z", Cuts: []Cut{{Version: "v1.1.0", At: "2027-01-10T00:00:00Z"}}}
				for _, k := range sortedKeys(c.times) {
					times.Submissions = append(times.Submissions, SubmissionTime{File: k, At: c.times[k]})
				}
			}
			s, err := st.Status(g, times)
			if err != nil {
				t.Fatal(err)
			}
			var got []Class
			for _, j := range s.Attempts {
				got = append(got, j.Class)
			}
			if fmt.Sprint(got) != fmt.Sprint(c.want) || len(s.Missing) != c.missing {
				t.Errorf("classes %v, %d missing; want %v, %d", got, len(s.Missing), c.want, c.missing)
			}
			if c.times != nil && !s.Closed {
				t.Error("the deadline has passed but the grid is open")
			}
		})
	}
	st, g := statusFixture(sub("a", att(1, 1, m, nil)))
	if _, err := st.Status(g, &Times{At: "2027-06-01T00:00:00Z"}); err == nil {
		t.Error("a job judged an attempt whose submission time it does not know")
	}
	// Past the 60 days but before the first MINOR cut after the draw, the deadline is not yet
	// set: the grid stays open and an attempt submitted then is in time.
	s, err := st.Status(g, &Times{At: "2027-06-01T00:00:00Z", Cuts: []Cut{{Version: "v1.0.1", At: "2027-01-10T00:00:00Z"}},
		Submissions: []SubmissionTime{{File: "a", At: "2027-05-01T00:00:00Z"}}})
	if err != nil {
		t.Fatal(err)
	}
	if s.Resolved || s.Closed || s.Attempts[0].Class != Valid {
		t.Errorf("before the deadline is cut: resolved %v, closed %v, %s", s.Resolved, s.Closed, s.Attempts[0].Class)
	}
}

// COV-7, D7: a release grid's missing points are listed; a candidate grid's only counted.
func TestMissingPointsOfACandidateGridAreOnlyCounted(t *testing.T) {
	st, g := statusFixture()
	for _, typ := range []stewardship.GridType{stewardship.GridRelease, stewardship.GridCandidate} {
		g.Type = typ
		s, err := st.Status(g, nil)
		if err != nil {
			t.Fatal(err)
		}
		listed := strings.Contains(strings.Join(s.Lines(), "\n"), g.Configurations[0].String())
		if listed != (typ == stewardship.GridRelease) {
			t.Errorf("%s grid: missing configuration listed %v", typ, listed)
		}
		if !strings.Contains(strings.Join(s.Lines(), "\n"), "2 of 2 configurations") {
			t.Errorf("%s grid: no count of the missing points:\n%s", typ, strings.Join(s.Lines(), "\n"))
		}
	}
}
