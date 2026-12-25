package stewardship_test

import (
	"fmt"
	"math/rand"
	"reflect"
	"strings"
	"testing"
	"time"

	"gopkg.in/yaml.v3"

	validate "github.com/inference-sim/inference-sim/substrate/contracts/check"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/stewardship"
)

func randomRecord(r *rand.Rand) stewardship.Record {
	rec := stewardship.Record{Kind: stewardship.RecordKind, Organization: fmt.Sprintf("Example Org %d", r.Intn(100)),
		Team: fmt.Sprintf("example-org-%d/stewards-%d", r.Intn(10), r.Intn(10)), RefreshWindowReleases: 1 + r.Intn(4),
		Contact: []string{"stewards@example.com", "https://example.com/stewards"}[r.Intn(2)], Inactive: r.Intn(2) == 0}
	for i := 0; i <= r.Intn(3); i++ {
		rec.Chips = append(rec.Chips, fmt.Sprintf("example-npu-%d", i))
	}
	return rec
}

func randomSpace(r *rand.Rand) stewardship.Space {
	s := stewardship.Space{Kind: stewardship.SpaceKind, Chip: "example-npu", Engine: "vllm", Version: 1 + r.Intn(5), Repeats: 1 + r.Intn(5),
		Fingerprint: stewardship.Fingerprint{Firmware: "1", Driver: "2", Clocks: "c", Power: "p", HostCPU: "h", HostMemory: "m",
			HarnessCommit: strings.Repeat("ab", 20)},
		Approval: stewardship.Approval{By: "example-maintainer", Date: "2026-12-01"}}
	for i := 0; i <= r.Intn(2); i++ {
		set := stewardship.Set{Workloads: []string{"chatbot"}, Concurrencies: []int{1 + r.Intn(64)}}
		// Each set has models of its own, so no configuration is in two sets.
		for j := 0; j <= r.Intn(2); j++ {
			set.Models = append(set.Models, fmt.Sprintf("model-%d-%d", i, j))
		}
		for j := 0; j <= r.Intn(2); j++ {
			set.Layouts = append(set.Layouts, stewardship.Layout{TP: 1 << j, PP: 1, DP: 1, ExpertParallel: r.Intn(2) == 0})
		}
		s.Sets = append(s.Sets, set)
	}
	return s
}

// Every well-formed record and space validates and round-trips through its YAML form.
func TestWellFormedDocumentsRoundTrip(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for i := 0; i < 200; i++ {
		rec := randomRecord(r)
		var back stewardship.Record
		roundTrip(t, &rec, &back)
		if p := back.Validate(); !p.OK() {
			t.Fatalf("a well-formed record was refused: %s", p)
		}
		s := randomSpace(r)
		var sb stewardship.Space
		roundTrip(t, &s, &sb)
		if p := sb.Validate(); !p.OK() {
			t.Fatalf("a well-formed space was refused: %s", p)
		}
	}
}

func roundTrip[T any](t *testing.T, v, back *T) {
	t.Helper()
	b, err := yaml.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	if err := validate.DecodeStrict("doc.yaml", b, back); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(v, back) {
		t.Fatalf("round trip changed the document:\n%+v\n%+v", *v, *back)
	}
}

// Every malformed record or space is refused naming the field.
func TestMalformedDocumentsAreRefusedNamingTheField(t *testing.T) {
	records := []struct {
		field string
		edit  func(*stewardship.Record)
	}{
		{"kind", func(x *stewardship.Record) { x.Kind = "Record" }},
		{"organization", func(x *stewardship.Record) { x.Organization = "" }},
		{"team", func(x *stewardship.Record) { x.Team = "no-slash" }},
		{"contact", func(x *stewardship.Record) { x.Contact = "someone" }},
		{"chips", func(x *stewardship.Record) { x.Chips = nil }},
		{"chips[1]", func(x *stewardship.Record) { x.Chips = []string{"a", "a"} }},
		{"refresh_window_releases", func(x *stewardship.Record) { x.RefreshWindowReleases = 0 }},
	}
	spaces := []struct {
		field string
		edit  func(*stewardship.Space)
	}{
		{"kind", func(x *stewardship.Space) { x.Kind = "Space" }},
		{"chip", func(x *stewardship.Space) { x.Chip = "" }},
		{"engine", func(x *stewardship.Space) { x.Engine = "" }},
		{"version", func(x *stewardship.Space) { x.Version = 0 }},
		{"sets", func(x *stewardship.Space) { x.Sets = nil }},
		{"sets[0].models", func(x *stewardship.Space) { x.Sets[0].Models = nil }},
		{"sets[0].layouts", func(x *stewardship.Space) { x.Sets[0].Layouts = nil }},
		{"sets[0].workloads", func(x *stewardship.Space) { x.Sets[0].Workloads = nil }},
		{"sets[0].concurrencies", func(x *stewardship.Space) { x.Sets[0].Concurrencies = nil }},
		{"sets[0].layouts[0].tp", func(x *stewardship.Space) { x.Sets[0].Layouts[0].TP = 0 }},
		{"sets[0].concurrencies[0]", func(x *stewardship.Space) { x.Sets[0].Concurrencies[0] = 0 }},
		{"sets[1]", func(x *stewardship.Space) { x.Sets = []stewardship.Set{x.Sets[0], x.Sets[0]} }},
		{"repeats", func(x *stewardship.Space) { x.Repeats = 0 }},
		{"fingerprint.driver", func(x *stewardship.Space) { x.Fingerprint.Driver = "" }},
		{"fingerprint.harness_commit", func(x *stewardship.Space) { x.Fingerprint.HarnessCommit = "abc" }},
		{"approval.by", func(x *stewardship.Space) { x.Approval.By = "" }},
		{"approval.date", func(x *stewardship.Space) { x.Approval.Date = "December" }},
	}
	r := rand.New(rand.NewSource(2))
	for i := 0; i < 20; i++ {
		for _, c := range records {
			rec := randomRecord(r)
			c.edit(&rec)
			requireField(t, rec.Validate(), c.field)
		}
		for _, c := range spaces {
			s := randomSpace(r)
			c.edit(&s)
			requireField(t, s.Validate(), c.field)
		}
	}
}

func requireField(t *testing.T, p *validate.Problems, field string) {
	t.Helper()
	for _, e := range p.Errors() {
		if e.Path == field {
			return
		}
	}
	t.Fatalf("no error names %s: %s", field, p)
}

// The enumeration is the sorted product of each set, each configuration once, whatever order
// the sets and their lists are written in (INV-6).
func TestConfigurationsAreTheSortedProduct(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	for i := 0; i < 100; i++ {
		s := randomSpace(r)
		got := s.Configurations()
		n := 0
		for _, set := range s.Sets {
			n += len(set.Models) * len(set.Layouts) * len(set.Workloads) * len(set.Concurrencies)
		}
		if len(got) != n {
			t.Fatalf("%d configurations, want %d", len(got), n)
		}
		shuffled := s
		shuffled.Sets = append([]stewardship.Set(nil), s.Sets...)
		r.Shuffle(len(shuffled.Sets), func(a, b int) { shuffled.Sets[a], shuffled.Sets[b] = shuffled.Sets[b], shuffled.Sets[a] })
		for j := range shuffled.Sets {
			ls := append([]stewardship.Layout(nil), shuffled.Sets[j].Layouts...)
			r.Shuffle(len(ls), func(a, b int) { ls[a], ls[b] = ls[b], ls[a] })
			shuffled.Sets[j].Layouts = ls
		}
		if !reflect.DeepEqual(shuffled.Configurations(), got) {
			t.Fatal("reordering the space's lists changed its enumeration")
		}
		for _, c := range got {
			if !s.Covers(c.Model, c.Layout) {
				t.Fatalf("the space does not cover its own configuration %s", c)
			}
		}
	}
}

// Differs names each fingerprint field that differs, and nothing for an equal fingerprint.
func TestFingerprintDiffers(t *testing.T) {
	f := randomSpace(rand.New(rand.NewSource(4))).Fingerprint
	if d := f.Differs(f); len(d) != 0 {
		t.Errorf("an equal fingerprint differs in %v", d)
	}
	g := f
	g.Driver, g.HarnessCommit = "other", strings.Repeat("cd", 20)
	if d := f.Differs(g); !reflect.DeepEqual(d, []string{"driver", "harness_commit"}) {
		t.Errorf("differs in %v, want driver and harness_commit", d)
	}
}

func randomGrid(r *rand.Rand) (stewardship.Grid, stewardship.Attempts) {
	sp := randomSpace(r)
	drawn := time.Date(2027, 1, 1+r.Intn(28), r.Intn(24), 0, 0, 0, time.UTC)
	g := stewardship.Grid{Kind: stewardship.GridKind, Type: stewardship.GridRelease, Chip: sp.Chip, Engine: sp.Engine, SpaceVersion: sp.Version,
		Index: 1 + r.Intn(5), Judges: "v1.1.0", Commit: strings.Repeat("ab", 20), DrawnAt: drawn.Format(time.RFC3339),
		DeadlineNotBefore: stewardship.NotBefore(drawn).Format(time.RFC3339), PartitionVersion: 2, SeedSHA256: strings.Repeat("0", 64),
		Configurations: sp.Configurations(), Seal: strings.Repeat("1", 64)}
	if r.Intn(2) == 0 {
		g.Type, g.Judges, g.Candidate, g.Commit = stewardship.GridCandidate, strings.Repeat("cd", 32), "example-candidate", ""
	}
	a := stewardship.Attempts{Kind: stewardship.AttemptsKind, Grid: g.ID(), Source: "example-npu-data"}
	for i, c := range g.Configurations {
		x := stewardship.Attempt{Configuration: c, Number: 1, Outcome: stewardship.OutcomeFailed, Reason: "did not start",
			Fingerprint: sp.Fingerprint, ImageDigest: "sha256:" + strings.Repeat("1", 64)}
		if r.Intn(2) == 0 {
			x.Outcome, x.Reason = stewardship.OutcomeMeasured, ""
			x.Data = &stewardship.Data{URL: "https://data.example.com/a.json", SHA256: fmt.Sprintf("%064x", i)}
		}
		a.Attempts = append(a.Attempts, x)
	}
	return g, a
}

// Every well-formed grid and submission validates and round-trips, and every configuration
// reads back from its printed form.
func TestWellFormedGridsAndAttemptsRoundTrip(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	for i := 0; i < 200; i++ {
		g, a := randomGrid(r)
		var gb stewardship.Grid
		roundTrip(t, &g, &gb)
		if p := gb.Validate(); !p.OK() {
			t.Fatalf("a well-formed grid was refused: %s", p)
		}
		var ab stewardship.Attempts
		roundTrip(t, &a, &ab)
		if p := ab.Validate(); !p.OK() {
			t.Fatalf("a well-formed submission was refused: %s", p)
		}
		for _, c := range g.Configurations {
			if back, err := stewardship.ParseConfiguration(c.String()); err != nil || back != c {
				t.Fatalf("%s read back as %+v (%v)", c, back, err)
			}
		}
	}
}

// Every malformed grid or submission is refused naming the field.
func TestMalformedGridsAndAttemptsAreRefusedNamingTheField(t *testing.T) {
	grids := []struct {
		field string
		edit  func(*stewardship.Grid)
	}{
		{"kind", func(x *stewardship.Grid) { x.Kind = "Grid" }},
		{"type", func(x *stewardship.Grid) { x.Type = "other" }},
		{"index", func(x *stewardship.Grid) { x.Index = 0 }},
		{"space_version", func(x *stewardship.Grid) { x.SpaceVersion = 0 }},
		{"judges", func(x *stewardship.Grid) { x.Judges = "abc" }},
		{"drawn_at", func(x *stewardship.Grid) { x.DrawnAt = "2027-01-04T01:00:00+01:00" }},
		{"deadline_not_before", func(x *stewardship.Grid) { x.DeadlineNotBefore = x.DrawnAt }},
		{"seed_sha256", func(x *stewardship.Grid) { x.SeedSHA256 = "" }},
		{"seal", func(x *stewardship.Grid) { x.Seal = "" }},
		{"configurations", func(x *stewardship.Grid) { x.Configurations = nil }},
		{"configurations[1]", func(x *stewardship.Grid) { x.Configurations = append(x.Configurations[:1], x.Configurations[0]) }},
	}
	attempts := []struct {
		field string
		edit  func(*stewardship.Attempts)
	}{
		{"kind", func(x *stewardship.Attempts) { x.Kind = "Attempts" }},
		{"grid", func(x *stewardship.Attempts) { x.Grid = "grid one" }},
		{"attempts", func(x *stewardship.Attempts) { x.Attempts = nil }},
		{"attempts[0].number", func(x *stewardship.Attempts) { x.Attempts[0].Number = 0 }},
		{"attempts[0].configuration.concurrency", func(x *stewardship.Attempts) { x.Attempts[0].Configuration.Concurrency = 0 }},
		{"attempts[0].outcome", func(x *stewardship.Attempts) { x.Attempts[0].Outcome = "skipped" }},
		{"attempts[0].fingerprint.clocks", func(x *stewardship.Attempts) { x.Attempts[0].Fingerprint.Clocks = "" }},
		{"attempts[0].image_digest", func(x *stewardship.Attempts) { x.Attempts[0].ImageDigest = "latest" }},
		{"attempts[0].data", func(x *stewardship.Attempts) {
			x.Attempts[0].Outcome, x.Attempts[0].Data = stewardship.OutcomeMeasured, nil
		}},
		{"attempts[0].reason", func(x *stewardship.Attempts) {
			x.Attempts[0].Outcome, x.Attempts[0].Reason = stewardship.OutcomeFailed, ""
		}},
		{"attempts[0].data.sha256", func(x *stewardship.Attempts) {
			x.Attempts[0].Data = &stewardship.Data{URL: "https://data.example.com/a.json", SHA256: "abc"}
		}},
	}
	r := rand.New(rand.NewSource(4))
	for i := 0; i < 20; i++ {
		for _, c := range grids {
			g, _ := randomGrid(r)
			c.edit(&g)
			requireField(t, g.Validate(), c.field)
		}
		for _, c := range attempts {
			_, a := randomGrid(r)
			c.edit(&a)
			requireField(t, a.Validate(), c.field)
		}
	}
}
