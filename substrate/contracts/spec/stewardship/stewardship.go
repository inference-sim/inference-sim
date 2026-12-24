// Package stewardship describes a chip's steward and the measurement spaces it pre-registers
// (design LIF-8, D12).
//
// A stewardship record, catalog/stewardship/records/<name>.yaml, names the chips a steward
// covers, the steward organization, the public GitHub team that acts for it, a contact and its
// refresh window. It is the only place a steward's role is written; it names no rule and grants
// no merge right. A measurement space, catalog/stewardship/spaces/<chip>-<engine>-v<N>.yaml,
// fixes before any draw the configurations a grid may draw for one chip and engine, the repeat
// bound and the environment fingerprint, and records the maintainer who approved it.
//
// Neither is read by a run: no Result depends on them. The checks across files (every chip is
// in the catalog, no chip is in two records, coverage, the approver) are in
// validate/stewardship; this package checks each document on its own.
package stewardship

import (
	"fmt"
	"regexp"
	"sort"

	validate "github.com/inference-sim/inference-sim/substrate/contracts/check"
)

// The values of Record.Kind and Space.Kind.
const (
	RecordKind = "StewardshipRecord"
	SpaceKind  = "MeasurementSpace"
)

// Record is a stewardship record. It carries exactly the fields LIF-8 names.
type Record struct {
	Kind string `yaml:"kind"`
	// Organization is the steward: a party, such as a chip's vendor.
	Organization string `yaml:"organization"`
	// Team is the public GitHub team that acts for the steward, as <org>/<team-slug>.
	Team string `yaml:"team"`
	// Contact is how to reach the steward: an email address or an https URL.
	Contact string `yaml:"contact"`
	// Chips are the catalog chips the record covers, each once.
	Chips []string `yaml:"chips"`
	// RefreshWindowReleases is how long a refresh item stays open, in MINOR releases: one
	// at least (LIF-9). A person who leaves the team acts for the steward for this long.
	RefreshWindowReleases int `yaml:"refresh_window_releases"`
	// Inactive marks a record whose steward let two consecutive windows lapse (LIF-9). Its
	// chips keep the record, so no other record may name them.
	Inactive bool `yaml:"inactive,omitempty"`
}

var (
	slug     = regexp.MustCompile(`^[a-z0-9][a-z0-9._-]*$`)
	team     = regexp.MustCompile(`^[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?/[a-z0-9][a-z0-9_-]*$`)
	login    = regexp.MustCompile(`^[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?$`)
	email    = regexp.MustCompile(`^[^@\s]+@[^@\s]+\.[^@\s]+$`)
	https    = regexp.MustCompile(`^https://\S+$`)
	isoDate  = regexp.MustCompile(`^\d{4}-\d{2}-\d{2}$`)
	commitRe = regexp.MustCompile(`^[0-9a-f]{40}$`)
)

// Validate checks a record on its own.
func (r *Record) Validate() *validate.Problems {
	p := &validate.Problems{}
	if r.Kind != RecordKind {
		p.Field("kind", "%q, want %q", r.Kind, RecordKind)
	}
	if r.Organization == "" {
		p.Field("organization", "required: the steward organization")
	}
	if !team.MatchString(r.Team) {
		p.Field("team", "%q is not a GitHub team, <org>/<team-slug>", r.Team)
	}
	if !email.MatchString(r.Contact) && !https.MatchString(r.Contact) {
		p.Field("contact", "%q is not an email address or an https URL", r.Contact)
	}
	if len(r.Chips) == 0 {
		p.Field("chips", "required: at least one catalog chip")
	}
	uniqueSlugs(p, "chips", r.Chips)
	if r.RefreshWindowReleases < 1 {
		p.Field("refresh_window_releases", "%d, want 1 or more: a window lasts at least one MINOR release (LIF-9)", r.RefreshWindowReleases)
	}
	return p
}

// Space is one version of a measurement space for a chip and engine (D12). The engine commit
// and image are not part of it: a grid is measured on the commit the values it judges model.
type Space struct {
	Kind   string `yaml:"kind"`
	Chip   string `yaml:"chip"`
	Engine string `yaml:"engine"`
	// Version numbers the space for its chip and engine from 1. A change is a new version,
	// which applies only to grids drawn after it merges.
	Version int `yaml:"version"`
	// Sets list the configurations: each set is the product of its models, layouts,
	// workloads and concurrencies. No configuration is in two sets.
	Sets []Set `yaml:"sets"`
	// Repeats is the number of attempts allowed at each drawn configuration.
	Repeats     int         `yaml:"repeats"`
	Fingerprint Fingerprint `yaml:"fingerprint"`
	Approval    Approval    `yaml:"approval"`
}

// Set is a product of configurations.
type Set struct {
	// Models are catalog model names.
	Models  []string `yaml:"models"`
	Layouts []Layout `yaml:"layouts"`
	// Workloads are catalog workload names.
	Workloads     []string `yaml:"workloads"`
	Concurrencies []int    `yaml:"concurrencies"`
}

// Layout is a deployment's parallelism.
type Layout struct {
	TP             int  `yaml:"tp"`
	PP             int  `yaml:"pp"`
	DP             int  `yaml:"dp"`
	ExpertParallel bool `yaml:"expert_parallel,omitempty"`
}

func (l Layout) String() string {
	s := fmt.Sprintf("tp%d-pp%d-dp%d", l.TP, l.PP, l.DP)
	if l.ExpertParallel {
		s += "-ep"
	}
	return s
}

func (l Layout) less(m Layout) bool {
	if l.TP != m.TP {
		return l.TP < m.TP
	}
	if l.PP != m.PP {
		return l.PP < m.PP
	}
	if l.DP != m.DP {
		return l.DP < m.DP
	}
	return !l.ExpertParallel && m.ExpertParallel
}

// Fingerprint is the environment a grid is measured in. An attempt whose fingerprint differs
// from its space's is invalid (D12).
type Fingerprint struct {
	Firmware   string `yaml:"firmware"`
	Driver     string `yaml:"driver"`
	Clocks     string `yaml:"clocks"`
	Power      string `yaml:"power"`
	HostCPU    string `yaml:"host_cpu"`
	HostMemory string `yaml:"host_memory"`
	// HarnessCommit is the full commit of the steward's published harness.
	HarnessCommit string `yaml:"harness_commit"`
}

// fields lists the fingerprint's fields by key, in order.
func (f Fingerprint) fields() [][2]string {
	return [][2]string{{"firmware", f.Firmware}, {"driver", f.Driver}, {"clocks", f.Clocks}, {"power", f.Power},
		{"host_cpu", f.HostCPU}, {"host_memory", f.HostMemory}, {"harness_commit", f.HarnessCommit}}
}

// Differs returns the keys of the fields in which g differs from f, in order; none when a
// submitted fingerprint matches its space's.
func (f Fingerprint) Differs(g Fingerprint) []string {
	var out []string
	gf := g.fields()
	for i, kv := range f.fields() {
		if kv[1] != gf[i][1] {
			out = append(out, kv[0])
		}
	}
	return out
}

// Approval is the maintainer who approved the space, and when. That maintainer does not act
// for the steward (LIF-8).
type Approval struct {
	// By is a GitHub login.
	By string `yaml:"by"`
	// Date is the day of the approval, YYYY-MM-DD.
	Date string `yaml:"date"`
}

// Configuration is one configuration a grid may draw.
type Configuration struct {
	Model       string `yaml:"model"`
	Layout      Layout `yaml:"layout"`
	Workload    string `yaml:"workload"`
	Concurrency int    `yaml:"concurrency"`
}

func (c Configuration) String() string {
	return fmt.Sprintf("%s %s %s c%d", c.Model, c.Layout, c.Workload, c.Concurrency)
}

func (c Configuration) less(d Configuration) bool {
	switch {
	case c.Model != d.Model:
		return c.Model < d.Model
	case c.Layout != d.Layout:
		return c.Layout.less(d.Layout)
	case c.Workload != d.Workload:
		return c.Workload < d.Workload
	}
	return c.Concurrency < d.Concurrency
}

// Configurations returns every configuration of the space, each once, sorted by model,
// layout, workload and concurrency, so the enumeration is the same on every run (INV-6).
func (s *Space) Configurations() []Configuration {
	seen := map[Configuration]bool{}
	var out []Configuration
	for _, set := range s.Sets {
		for _, c := range set.product() {
			if !seen[c] {
				seen[c] = true
				out = append(out, c)
			}
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].less(out[j]) })
	return out
}

func (set Set) product() []Configuration {
	var out []Configuration
	for _, m := range set.Models {
		for _, l := range set.Layouts {
			for _, w := range set.Workloads {
				for _, c := range set.Concurrencies {
					out = append(out, Configuration{m, l, w, c})
				}
			}
		}
	}
	return out
}

// Covers reports whether some configuration of the space runs model on layout.
func (s *Space) Covers(model string, layout Layout) bool {
	for _, set := range s.Sets {
		for _, m := range set.Models {
			for _, l := range set.Layouts {
				if m == model && l == layout {
					return true
				}
			}
		}
	}
	return false
}

// Validate checks a space on its own.
func (s *Space) Validate() *validate.Problems {
	p := &validate.Problems{}
	if s.Kind != SpaceKind {
		p.Field("kind", "%q, want %q", s.Kind, SpaceKind)
	}
	if !slug.MatchString(s.Chip) {
		p.Field("chip", "%q is not a catalog chip name", s.Chip)
	}
	if !slug.MatchString(s.Engine) {
		p.Field("engine", "%q is not an engine kind, such as vllm", s.Engine)
	}
	if s.Version < 1 {
		p.Field("version", "%d, want 1 or more", s.Version)
	}
	if len(s.Sets) == 0 {
		p.Field("sets", "required: at least one set of configurations")
	}
	where := map[Configuration]int{}
	for i, set := range s.Sets {
		at := fmt.Sprintf("sets[%d]", i)
		for _, f := range []count{{"models", len(set.Models)}, {"layouts", len(set.Layouts)}, {"workloads", len(set.Workloads)}, {"concurrencies", len(set.Concurrencies)}} {
			if f.n == 0 {
				p.Field(at+"."+f.key, "required: at least one")
			}
		}
		uniqueSlugs(p, at+".models", set.Models)
		uniqueSlugs(p, at+".workloads", set.Workloads)
		for j, l := range set.Layouts {
			lat := fmt.Sprintf("%s.layouts[%d]", at, j)
			for _, f := range []count{{"tp", l.TP}, {"pp", l.PP}, {"dp", l.DP}} {
				if f.n < 1 {
					p.Field(lat+"."+f.key, "%d, want 1 or more", f.n)
				}
			}
		}
		for j, c := range set.Concurrencies {
			if c < 1 {
				p.Field(fmt.Sprintf("%s.concurrencies[%d]", at, j), "%d, want 1 or more", c)
			}
		}
		for _, c := range set.product() {
			if other, dup := where[c]; dup && other != i {
				p.Field(at, "configuration %s is also in sets[%d]; each configuration is in one set", c, other)
				break
			}
			where[c] = i
		}
	}
	if s.Repeats < 1 {
		p.Field("repeats", "%d, want 1 or more: the attempts allowed at each configuration", s.Repeats)
	}
	for _, kv := range s.Fingerprint.fields() {
		if kv[1] == "" {
			p.Field("fingerprint."+kv[0], "required")
		}
	}
	if s.Fingerprint.HarnessCommit != "" && !commitRe.MatchString(s.Fingerprint.HarnessCommit) {
		p.Field("fingerprint.harness_commit", "%q is not a full 40-digit commit", s.Fingerprint.HarnessCommit)
	}
	if !login.MatchString(s.Approval.By) {
		p.Field("approval.by", "%q is not a GitHub login: the maintainer who approved the space", s.Approval.By)
	}
	if !isoDate.MatchString(s.Approval.Date) {
		p.Field("approval.date", "%q is not a YYYY-MM-DD day", s.Approval.Date)
	}
	return p
}

// FileName is the name a space's file must have under catalog/stewardship/spaces/.
func (s *Space) FileName() string {
	return fmt.Sprintf("%s-%s-v%d.yaml", s.Chip, s.Engine, s.Version)
}

// count is a field's key and a number to check for it.
type count struct {
	key string
	n   int
}

func uniqueSlugs(p *validate.Problems, at string, xs []string) {
	seen := map[string]bool{}
	for i, x := range xs {
		switch {
		case !slug.MatchString(x):
			p.Field(fmt.Sprintf("%s[%d]", at, i), "%q is not a catalog name", x)
		case seen[x]:
			p.Field(fmt.Sprintf("%s[%d]", at, i), "%q is listed twice", x)
		}
		seen[x] = true
	}
}
