package stewardship

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"time"

	validate "github.com/inference-sim/inference-sim/substrate/contracts/check"
)

// The values of Grid.Kind, Attempts.Kind and Request.Kind.
const (
	GridKind     = "StewardshipGrid"
	AttemptsKind = "StewardshipAttempts"
	RequestKind  = "ReleaseGridRequest"
)

// GridType is what a grid judges: a release, or a steward's pre-registered candidate (D12).
type GridType string

const (
	// GridRelease is drawn by the release job at a release cut, from keys that draw anchor.
	GridRelease GridType = "release"
	// GridCandidate is drawn by the gate job for a pre-registered candidate, from keys that
	// draw held.
	GridCandidate GridType = "candidate"
)

// DeadlineDays is how long after its draw a grid's deadline falls at the earliest (D12).
const DeadlineDays = 60

// Grid is a drawn grid, catalog/stewardship/grids/<chip>-<engine>-<index>.yaml, as the job
// that drew it wrote it. Its configurations are a function of the partition secret and of the
// other fields, so a job that holds the secret can tell a grid it did not draw (D12).
type Grid struct {
	Kind string   `yaml:"kind"`
	Type GridType `yaml:"type"`
	Chip string   `yaml:"chip"`
	// Engine and SpaceVersion name the measurement space in force when the grid was drawn.
	Engine       string `yaml:"engine"`
	SpaceVersion int    `yaml:"space_version"`
	// Index numbers the grids of the chip and engine from 1, in the order they were drawn.
	Index int `yaml:"index"`
	// Judges is what the grid judges: the release version (vX.Y.Z) the release job is cutting,
	// which names the release before its tag and commit exist, or the candidate's values_sha256.
	Judges string `yaml:"judges"`
	// Commit is the commit the release's tag names, at which a release grid is drawn; empty for
	// a candidate grid.
	Commit string `yaml:"commit,omitempty"`
	// Candidate is the pre-registration a candidate grid judges; empty for a release grid.
	Candidate string `yaml:"candidate,omitempty"`
	// DrawnAt is when the grid was drawn, RFC 3339 in UTC.
	DrawnAt string `yaml:"drawn_at"`
	// DeadlineNotBefore is DeadlineDays after DrawnAt. The deadline is the later of it and the
	// first MINOR or MAJOR release cut after DrawnAt.
	DeadlineNotBefore string `yaml:"deadline_not_before"`
	// PartitionVersion and SeedSHA256 name the secret the grid was drawn with.
	PartitionVersion int    `yaml:"partition_version"`
	SeedSHA256       string `yaml:"seed_sha256"`
	// Configurations are the drawn configurations, in the space's order.
	Configurations []Configuration `yaml:"configurations"`
	// Seal is the partition secret's HMAC over every other field, so a grid whose draw time,
	// deadline or configurations were edited after the draw is refused.
	Seal string `yaml:"seal"`
}

// Request is a steward's request for a release grid,
// catalog/stewardship/requests/<chip>-<engine>-<release>.yaml. A release grid is drawn only on
// request: once the request merges, the release-grids job draws the grid of the chip and engine
// for the release, which must then be the newest published one.
type Request struct {
	Kind    string `yaml:"kind"`
	Chip    string `yaml:"chip"`
	Engine  string `yaml:"engine"`
	Release string `yaml:"release"`
}

// FileName is the request's file name.
func (r *Request) FileName() string { return fmt.Sprintf("%s-%s-%s.yaml", r.Chip, r.Engine, r.Release) }

// Validate checks a request on its own.
func (r *Request) Validate() *validate.Problems {
	p := &validate.Problems{}
	if r.Kind != RequestKind {
		p.Field("kind", "%q, want %q", r.Kind, RequestKind)
	}
	if !slug.MatchString(r.Chip) {
		p.Field("chip", "%q is not a catalog chip name", r.Chip)
	}
	if !slug.MatchString(r.Engine) {
		p.Field("engine", "%q is not an engine kind", r.Engine)
	}
	if !ReleaseVersion.MatchString(r.Release) {
		p.Field("release", "%q is not a release version vX.Y.Z", r.Release)
	}
	return p
}

// ID is the grid's name: its file name without .yaml.
func (g *Grid) ID() string { return fmt.Sprintf("%s-%s-%d", g.Chip, g.Engine, g.Index) }

// Drawn returns DrawnAt as a time.
func (g *Grid) Drawn() (time.Time, error) { return time.Parse(time.RFC3339, g.DrawnAt) }

// NotBefore returns the earliest deadline of a grid drawn at t.
func NotBefore(t time.Time) time.Time { return t.Add(DeadlineDays * 24 * time.Hour) }

var (
	hex64  = regexp.MustCompile(`^[0-9a-f]{64}$`)
	digest = regexp.MustCompile(`^sha256:[0-9a-f]{64}$`)
	// ReleaseVersion is a release's version, the tag it is cut under.
	ReleaseVersion = regexp.MustCompile(`^v[0-9]+\.[0-9]+\.[0-9]+$`)
	commitSHA      = regexp.MustCompile(`^[0-9a-f]{40}$`)
	gridRef        = regexp.MustCompile(`^[a-z0-9][a-z0-9._-]*-[1-9][0-9]*$`)
)

// Validate checks a grid on its own.
func (g *Grid) Validate() *validate.Problems {
	p := &validate.Problems{}
	if g.Kind != GridKind {
		p.Field("kind", "%q, want %q", g.Kind, GridKind)
	}
	if !slug.MatchString(g.Chip) {
		p.Field("chip", "%q is not a catalog chip name", g.Chip)
	}
	if !slug.MatchString(g.Engine) {
		p.Field("engine", "%q is not an engine kind", g.Engine)
	}
	if g.SpaceVersion < 1 {
		p.Field("space_version", "%d, want 1 or more", g.SpaceVersion)
	}
	if g.Index < 1 {
		p.Field("index", "%d, want 1 or more", g.Index)
	}
	switch g.Type {
	case GridRelease:
		if !ReleaseVersion.MatchString(g.Judges) {
			p.Field("judges", "%q is not a release version vX.Y.Z", g.Judges)
		}
		if g.Candidate != "" {
			p.Field("candidate", "a release grid judges no candidate")
		}
		if !commitSHA.MatchString(g.Commit) {
			p.Field("commit", "%q is not the 40-hex commit the release's tag names", g.Commit)
		}
	case GridCandidate:
		if !hex64.MatchString(g.Judges) {
			p.Field("judges", "%q is not the candidate's values_sha256", g.Judges)
		}
		if !slug.MatchString(g.Candidate) {
			p.Field("candidate", "%q is not a pre-registration id", g.Candidate)
		}
		if g.Commit != "" {
			p.Field("commit", "a candidate grid is drawn at no release commit")
		}
	default:
		p.Field("type", "%q, want %s or %s", g.Type, GridRelease, GridCandidate)
	}
	if drawn, err := g.Drawn(); err != nil || drawn.Location() != time.UTC {
		p.Field("drawn_at", "%q is not an RFC 3339 time in UTC", g.DrawnAt)
	} else if want := NotBefore(drawn).Format(time.RFC3339); g.DeadlineNotBefore != want {
		p.Field("deadline_not_before", "%q, want %s: %d days after drawn_at", g.DeadlineNotBefore, want, DeadlineDays)
	}
	if g.PartitionVersion < 1 {
		p.Field("partition_version", "%d, want 1 or more", g.PartitionVersion)
	}
	if !hex64.MatchString(g.SeedSHA256) {
		p.Field("seed_sha256", "%q is not a SHA-256", g.SeedSHA256)
	}
	if !hex64.MatchString(g.Seal) {
		p.Field("seal", "%q is not an HMAC-SHA-256", g.Seal)
	}
	if len(g.Configurations) == 0 {
		p.Field("configurations", "required: the drawn configurations")
	}
	seen := map[Configuration]bool{}
	for i, c := range g.Configurations {
		if seen[c] {
			p.Field(fmt.Sprintf("configurations[%d]", i), "%s is drawn twice", c)
		}
		seen[c] = true
	}
	return p
}

// Attempts is one submission of attempts at a grid's configurations,
// catalog/stewardship/attempts/<grid>/<name>.yaml. It commits identifiers and hashes, never
// measured values: the data is hosted by the steward and pinned by SHA-256 (X12).
type Attempts struct {
	Kind string `yaml:"kind"`
	// Grid is the id of the grid the attempts were made at; the directory the file is in.
	Grid string `yaml:"grid"`
	// Source is the stewarded ledger source the measurements are filed under.
	Source   string    `yaml:"source"`
	Attempts []Attempt `yaml:"attempts"`
}

// Outcome is what an attempt produced.
type Outcome string

const (
	OutcomeMeasured Outcome = "measured"
	OutcomeFailed   Outcome = "failed"
)

// Attempt is one attempt at a drawn configuration. Every attempt is submitted, a failed one
// included (D12).
type Attempt struct {
	Configuration Configuration `yaml:"configuration"`
	// Number counts the attempts at the configuration from 1, starting from the draw.
	Number      int         `yaml:"number"`
	Outcome     Outcome     `yaml:"outcome"`
	Fingerprint Fingerprint `yaml:"fingerprint"`
	// ImageDigest is the engine image the attempt ran, sha256:<64 hex>.
	ImageDigest string `yaml:"image_digest"`
	// Data pins what the attempt wrote: required when it measured, optional when it failed.
	Data *Data `yaml:"data,omitempty"`
	// Reason says why a failed attempt failed.
	Reason string `yaml:"reason,omitempty"`
}

// Data is a file the steward hosts, pinned by SHA-256.
type Data struct {
	URL    string `yaml:"url"`
	SHA256 string `yaml:"sha256"`
}

// Validate checks a submission on its own.
func (a *Attempts) Validate() *validate.Problems {
	p := &validate.Problems{}
	if a.Kind != AttemptsKind {
		p.Field("kind", "%q, want %q", a.Kind, AttemptsKind)
	}
	if !gridRef.MatchString(a.Grid) {
		p.Field("grid", "%q is not a grid id, <chip>-<engine>-<index>", a.Grid)
	}
	if !slug.MatchString(a.Source) {
		p.Field("source", "%q is not a ledger source id", a.Source)
	}
	if len(a.Attempts) == 0 {
		p.Field("attempts", "required: at least one attempt")
	}
	for i, x := range a.Attempts {
		at := fmt.Sprintf("attempts[%d]", i)
		if x.Number < 1 {
			p.Field(at+".number", "%d, want 1 or more", x.Number)
		}
		if x.Configuration.Concurrency < 1 {
			p.Field(at+".configuration.concurrency", "required: the concurrency the attempt ran at")
		}
		for _, kv := range x.Fingerprint.fields() {
			if kv[1] == "" {
				p.Field(at+".fingerprint."+kv[0], "required")
			}
		}
		if !digest.MatchString(x.ImageDigest) {
			p.Field(at+".image_digest", "%q is not sha256:<64 hex>", x.ImageDigest)
		}
		if x.Data != nil {
			if !https.MatchString(x.Data.URL) {
				p.Field(at+".data.url", "%q is not an https URL", x.Data.URL)
			}
			if !hex64.MatchString(x.Data.SHA256) {
				p.Field(at+".data.sha256", "%q is not a SHA-256", x.Data.SHA256)
			}
		}
		switch x.Outcome {
		case OutcomeMeasured:
			if x.Data == nil {
				p.Field(at+".data", "required: a measured attempt pins its data")
			}
		case OutcomeFailed:
			if strings.TrimSpace(x.Reason) == "" {
				p.Field(at+".reason", "required: why the attempt failed")
			}
		default:
			p.Field(at+".outcome", "%q, want %s or %s", x.Outcome, OutcomeMeasured, OutcomeFailed)
		}
	}
	return p
}

var configRe = regexp.MustCompile(`^(\S+) tp(\d+)-pp(\d+)-dp(\d+)(-ep)? (\S+) c(\d+)$`)

// ParseConfiguration reads the form Configuration.String writes.
func ParseConfiguration(s string) (Configuration, error) {
	m := configRe.FindStringSubmatch(s)
	if m == nil {
		return Configuration{}, fmt.Errorf("%q is not a configuration, <model> tp<N>-pp<N>-dp<N>[-ep] <workload> c<N>", s)
	}
	n := func(i int) int { v, _ := strconv.Atoi(m[i]); return v }
	return Configuration{Model: m[1], Layout: Layout{TP: n(2), PP: n(3), DP: n(4), ExpertParallel: m[5] != ""}, Workload: m[6], Concurrency: n(7)}, nil
}
