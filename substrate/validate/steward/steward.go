// Package steward checks a catalog's stewardship records and measurement spaces across files
// (design LIF-8, D12): every chip a record names is in the catalog and in no other record, a
// space is for a stewarded chip, names catalog models and workloads, numbers its versions
// from 1 with no gap, covers what its chip and engine require, and was approved by a
// maintainer who does not act for the steward.
//
// validate-catalog and `ledger validate` both run Check, so a steward's offline check and CI
// print the same refusal.
package steward

import (
	"bytes"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts"
	validate "github.com/inference-sim/inference-sim/substrate/contracts/check"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/stewardship"
)

// The catalog directories of the stewardship files, relative to the catalog root. A submission
// of attempts is AttemptsDir/<grid id>/<name>.yaml.
const (
	RecordsDir  = "stewardship/records"
	SpacesDir   = "stewardship/spaces"
	GridsDir    = "stewardship/grids"
	AttemptsDir = "stewardship/attempts"
	RequestsDir = "stewardship/requests"
)

// Inputs are what Check reads besides the catalog. Each is optional: when absent, its check
// does not run.
type Inputs struct {
	// Required lists what each chip and engine's space must cover. The conformance scenarios
	// are not defined in this repository and the dashboard's points are in another, so the
	// caller states them.
	Required *Required
	// Membership resolves who acts for each steward's team. Team membership is not committed
	// data, so the caller states it.
	Membership *Membership
	// Base is the catalog root at the pull request's merge base. When set, only the spaces it
	// does not hold have their approver and coverage judged: a merged space cannot change (D12),
	// so it is not judged again against members who joined the team after it merged, nor against
	// requirements that grew after it merged; that drift is a refresh finding (CoverageGaps).
	// A new space's chip must have the base's stewardship record, byte for byte, so its
	// approver is judged against the record in force.
	Base string
	// Draws is the record of the drawn grids; when set, every committed grid must be one of them.
	Draws *Draws
	// Approvals are the pull request's reviews; when set, a new space's approval.by must have
	// approved it on GitHub, and the approver is judged on the day of that review.
	Approvals *Approvals
}

// File is one stewardship file's outcome.
type File struct {
	// Rel is the file's path relative to the catalog root, slash-separated.
	Rel string
	// Err is set when the file could not be read or decoded; Problems is then nil.
	Err      error
	Problems *validate.Problems
	Summary  string
}

// Lines returns the refusal as both commands print it: one "<rel>: <problem>" line per
// error, none for a file that passes.
func (f File) Lines() []string {
	if f.Err != nil {
		return []string{f.Rel + ": " + f.Err.Error()}
	}
	var out []string
	for _, p := range f.Problems.All() {
		out = append(out, f.Rel+": "+p.String())
	}
	return out
}

// OK reports whether the file passes.
func (f File) OK() bool { return f.Err == nil && f.Problems.OK() }

// Check checks every stewardship file under root, in path order. The error is for a directory
// that could not be read.
func Check(root string, in Inputs) ([]File, error) {
	files, _, err := check(root, in)
	return files, err
}

func check(root string, in Inputs) ([]File, *Stewards, error) {
	chips, err := stems(filepath.Join(root, "hardware"), false)
	if err != nil {
		return nil, nil, err
	}
	models, err := stems(filepath.Join(root, "models"), true)
	if err != nil {
		return nil, nil, err
	}
	workloads, err := stems(filepath.Join(root, "workloads"), false)
	if err != nil {
		return nil, nil, err
	}
	recordPaths, err := yamlFiles(root, RecordsDir)
	if err != nil {
		return nil, nil, err
	}
	spacePaths, err := yamlFiles(root, SpacesDir)
	if err != nil {
		return nil, nil, err
	}
	var out []File
	owner := map[string]string{}
	records := map[string]*stewardship.Record{}
	for _, rel := range recordPaths {
		f := File{Rel: rel}
		r, err := parse(root, rel, contracts.ParseStewardshipRecord)
		if err != nil {
			f.Err = err
			out = append(out, f)
			continue
		}
		f.Problems = r.Validate()
		for i, chip := range r.Chips {
			at := fmt.Sprintf("chips[%d]", i)
			if !chips[chip] {
				f.Problems.Field(at, "%q is not a catalog chip (hardware/%s.yaml)", chip, chip)
			}
			if other, dup := owner[chip]; dup && other != rel {
				f.Problems.Field(at, "%q is also in %s; a chip is in one stewardship record (LIF-8)", chip, other)
				continue
			}
			owner[chip] = rel
			records[chip] = r
		}
		f.Summary = fmt.Sprintf("%s, %d chip(s), team %s", r.Organization, len(r.Chips), r.Team)
		out = append(out, f)
	}
	spaces := map[string]*stewardship.Space{}
	versions := map[string][]int{}
	var loaded []File
	for _, rel := range spacePaths {
		f := File{Rel: rel}
		s, err := parse(root, rel, contracts.ParseMeasurementSpace)
		if err != nil {
			f.Err = err
			out = append(out, f)
			continue
		}
		f.Problems = s.Validate()
		if path.Base(rel) != s.FileName() {
			f.Problems.Field("version", "the file is %s; version %d of chip %s and engine %s is %s", path.Base(rel), s.Version, s.Chip, s.Engine, s.FileName())
		}
		rec := records[s.Chip]
		if rec == nil {
			f.Problems.Field("chip", "%q is in no stewardship record; a space is for a stewarded chip (D12)", s.Chip)
		}
		for i, set := range s.Sets {
			for j, m := range set.Models {
				if !models[m] {
					f.Problems.Field(fmt.Sprintf("sets[%d].models[%d]", i, j), "%q is not a catalog model (models/%s/)", m, m)
				}
			}
			for j, w := range set.Workloads {
				if !workloads[w] {
					f.Problems.Field(fmt.Sprintf("sets[%d].workloads[%d]", i, j), "%q is not a catalog workload (workloads/%s.yaml)", w, w)
				}
			}
		}
		if rec != nil && !merged(in.Base, rel) {
			// The approver is judged against the steward's record in force, never one the same
			// pull request writes: its team and refresh window are the base's.
			if in.Base != "" && !sameFile(root, in.Base, owner[s.Chip]) {
				f.Problems.Field("chip", "%s is not the merge base's; a pull request that adds a space leaves its chip's stewardship record as merged, so the approver is judged against the record in force (LIF-8)", owner[s.Chip])
			}
			day := s.Approval.Date
			if in.Approvals != nil {
				var ok bool
				if day, ok = in.Approvals.Approved(s.Approval.By); !ok {
					f.Problems.Field("approval.by", "GitHub holds no standing APPROVED review of this pull request by %s with write access; the space's approver is the maintainer who approves it there (LIF-8)", s.Approval.By)
				}
			}
			if in.Membership != nil && day != "" {
				if acts, why := in.Membership.ActsFor(rec.Team, s.Approval.By, day, rec.RefreshWindowReleases); acts {
					f.Problems.Field("approval.by", "%s acts for the steward (%s), so cannot approve its space (LIF-8)", s.Approval.By, why)
				}
			}
		}
		key := s.Chip + "/" + s.Engine
		versions[key] = append(versions[key], s.Version)
		spaces[rel] = s
		f.Summary = fmt.Sprintf("%s %s v%d, %d configuration(s)", s.Chip, s.Engine, s.Version, len(s.Configurations()))
		loaded = append(loaded, f)
	}
	for i := range loaded {
		f := &loaded[i]
		s := spaces[f.Rel]
		vs := versions[s.Chip+"/"+s.Engine]
		sort.Ints(vs)
		if v := firstGap(vs); v != 0 && s.Version == vs[len(vs)-1] && v < s.Version {
			f.Problems.Field("version", "chip %s and engine %s have no space version %d; versions count from 1 with no gap", s.Chip, s.Engine, v)
		}
		if in.Required != nil && s.Version == vs[len(vs)-1] && !merged(in.Base, f.Rel) {
			for _, q := range uncovered(s, in.Required) {
				f.Problems.Field("sets", "no configuration runs %s on %s, which %s requires; the space in force covers every conformance scenario and dashboard model and layout of its chip and engine (D12)", q.Model, q.Layout, q.From)
			}
		}
	}
	out = append(out, loaded...)
	st := &Stewards{byChip: records, spaces: map[string][]*stewardship.Space{}, grids: map[string]*stewardship.Grid{}}
	for _, sp := range spaces {
		key := sp.Chip + "/" + sp.Engine
		st.spaces[key] = append(st.spaces[key], sp)
	}
	for _, vs := range st.spaces {
		sort.Slice(vs, func(i, j int) bool { return vs[i].Version < vs[j].Version })
	}
	gf, err := checkGrids(root, st)
	if err != nil {
		return nil, nil, err
	}
	if in.Draws != nil {
		in.Draws.checkRecorded(gf, st)
	}
	af, err := checkAttempts(root, st)
	if err != nil {
		return nil, nil, err
	}
	rf, err := checkRequests(root, st, in)
	if err != nil {
		return nil, nil, err
	}
	out = append(append(append(out, gf...), af...), rf...)
	sort.Slice(out, func(i, j int) bool { return out[i].Rel < out[j].Rel })
	return out, st, nil
}

// RequestFile is a request for a release grid and its id, its file name without .yaml.
type RequestFile struct {
	ID      string
	Request *stewardship.Request
}

// checkRequests reads the requests for release grids: each names a stewarded chip and an engine
// with a space in force, under <chip>-<engine>-<n>.yaml with n counting from 1. A request new
// against the base is the steward team's: its pull request's author or a standing approver of
// its head commit is a member of the chip's team now (in.Approvals, in.Membership).
func checkRequests(root string, st *Stewards, in Inputs) ([]File, error) {
	paths, err := yamlFiles(root, RequestsDir)
	if err != nil {
		return nil, err
	}
	var out []File
	numbers := map[string][]int{}
	for _, rel := range paths {
		f := File{Rel: rel}
		r, err := parse(root, rel, contracts.ParseReleaseGridRequest)
		if err != nil {
			f.Err = err
			out = append(out, f)
			continue
		}
		f.Problems = r.Validate()
		id := strings.TrimSuffix(path.Base(rel), ".yaml")
		key := r.Chip + "/" + r.Engine
		if n, err := strconv.Atoi(strings.TrimPrefix(id, r.Chip+"-"+r.Engine+"-")); err != nil || n < 1 || id != fmt.Sprintf("%s-%s-%d", r.Chip, r.Engine, n) {
			f.Problems.Field("chip", "the file is %s; a request of chip %s and engine %s is %s-%s-<n>.yaml, n counting from 1", path.Base(rel), r.Chip, r.Engine, r.Chip, r.Engine)
		} else {
			numbers[key] = append(numbers[key], n)
		}
		rec := st.byChip[r.Chip]
		switch {
		case rec == nil:
			f.Problems.Field("chip", "%q is in no stewardship record; a release grid is requested for a stewarded chip (D12)", r.Chip)
		case len(st.spaces[key]) == 0:
			f.Problems.Field("engine", "chip %s has no measurement space for engine %q", r.Chip, r.Engine)
		case in.Approvals != nil && !merged(in.Base, rel) && !in.Approvals.ByTeam(in.Membership.Members(rec.Team)):
			f.Problems.Field("chip", "neither the pull request's author (%s) nor a standing approver of its head commit is a member of %s now; a release grid is requested by the steward's team (LIF-8)", in.Approvals.Author, rec.Team)
		}
		st.Requests = append(st.Requests, RequestFile{ID: id, Request: r})
		f.Summary = fmt.Sprintf("a request for a release grid of %s %s", r.Chip, r.Engine)
		out = append(out, f)
	}
	for i := range out {
		if out[i].Problems == nil {
			continue
		}
		r := st.Requests[slices.IndexFunc(st.Requests, func(q RequestFile) bool { return RequestsDir+"/"+q.ID+".yaml" == out[i].Rel })].Request
		ns := numbers[r.Chip+"/"+r.Engine]
		sort.Ints(ns)
		if v := firstGap(ns); v != 0 {
			out[i].Problems.Field("chip", "chip %s and engine %s have no request %d; requests count from 1 with no gap", r.Chip, r.Engine, v)
		}
	}
	return out, nil
}

// parse reads root/rel and decodes it, naming it by rel, so the refusal reads the same from
// any checkout.
func parse[T any](root, rel string, decode func(string, []byte) (T, error)) (T, error) {
	b, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
	if err != nil {
		var zero T
		return zero, err
	}
	return decode(rel, b)
}

// merged reports whether the catalog at base holds rel; with no base, nothing is merged.
func merged(base, rel string) bool {
	if base == "" {
		return false
	}
	_, err := os.Stat(filepath.Join(base, filepath.FromSlash(rel)))
	return err == nil
}

// sameFile reports whether the catalogs at root and base hold rel with the same bytes.
func sameFile(root, base, rel string) bool {
	a, errA := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
	b, errB := os.ReadFile(filepath.Join(base, filepath.FromSlash(rel)))
	return errA == nil && errB == nil && bytes.Equal(a, b)
}

// firstGap returns the first of 1, 2, ... missing from the versions, or 0 when none is
// missing up to the largest.
func firstGap(vs []int) int {
	have := map[int]bool{}
	for _, v := range vs {
		have[v] = true
	}
	for v := 1; v <= len(vs); v++ {
		if !have[v] {
			return v
		}
	}
	return 0
}

// Stewards is a catalog's stewardship files: which record covers each chip, the versions of each
// chip and engine's space, the drawn grids and the submitted attempts. The nightly check that
// each record's team still exists, which opens a refresh item when it does not (LIF-9), needs
// the network and so reads the records through Load in the nightly job, not here.
type Stewards struct {
	byChip map[string]*stewardship.Record
	// spaces holds each chip and engine's versions, by "<chip>/<engine>", in version order.
	spaces map[string][]*stewardship.Space
	grids  map[string]*stewardship.Grid
	// Requests are the stewards' requests for release grids, in file order.
	Requests []RequestFile
	// Submissions are the submissions of attempts, in path order.
	Submissions []Submission
}

// Submission is one file of attempts and its path relative to the catalog root.
type Submission struct {
	Rel      string
	Attempts *stewardship.Attempts
}

// Load reads the stewardship files under root, refusing any that fails Check without inputs.
func Load(root string) (*Stewards, error) {
	files, st, err := check(root, Inputs{})
	if err != nil {
		return nil, err
	}
	var errs []error
	for _, f := range files {
		for _, l := range f.Lines() {
			errs = append(errs, errors.New(l))
		}
	}
	if err := errors.Join(errs...); err != nil {
		return nil, err
	}
	return st, nil
}

// Steward returns the record that covers chip, if any. Its steward is active unless the
// record is marked inactive.
func (s *Stewards) Steward(chip string) (*stewardship.Record, bool) {
	r, ok := s.byChip[chip]
	return r, ok
}

func uncovered(s *stewardship.Space, r *Required) []Requirement {
	var out []Requirement
	for _, q := range r.Requirements {
		if q.Chip == s.Chip && q.Engine == s.Engine && !s.Covers(q.Model, q.Layout) {
			out = append(out, q)
		}
	}
	return out
}

// CoverageGaps returns, for each space in force, the requirements it does not cover. A merged
// space is never refused for them; the nightly opens a refresh item instead (LIF-9).
func CoverageGaps(st *Stewards, r *Required) map[*stewardship.Space][]Requirement {
	out := map[*stewardship.Space][]Requirement{}
	for _, s := range st.InForce() {
		if q := uncovered(s, r); len(q) > 0 {
			out[s] = q
		}
	}
	return out
}

// Required is the input that states what spaces must cover.
type Required struct {
	Kind         string        `yaml:"kind"` // "RequiredConfigurations"
	Requirements []Requirement `yaml:"requirements"`
}

// Requirement is a model and layout that the space in force for a chip and engine must
// include.
type Requirement struct {
	Chip   string             `yaml:"chip"`
	Engine string             `yaml:"engine"`
	Model  string             `yaml:"model"`
	Layout stewardship.Layout `yaml:"layout"`
	// From names what requires it: a conformance scenario, or a dashboard point.
	From string `yaml:"from"`
}

// Membership is the input that states who acts for each team: its members now, the people
// who left it and when, and the MINOR and MAJOR release cuts that measure a refresh window.
type Membership struct {
	Kind     string    `yaml:"kind"` // "TeamMembership"
	Teams    []Team    `yaml:"teams"`
	Releases []Release `yaml:"releases"`
}

// Team is one GitHub team's members.
type Team struct {
	Team     string      `yaml:"team"`
	Members  []string    `yaml:"members"`
	Departed []Departure `yaml:"departed,omitempty"`
}

// Departure is a person who left a team, and the day they left (YYYY-MM-DD).
type Departure struct {
	Login string `yaml:"login"`
	Left  string `yaml:"left"`
}

// Release is a release cut: its version and day (YYYY-MM-DD).
type Release struct {
	Version string `yaml:"version"`
	Date    string `yaml:"date"`
}

var (
	semver  = regexp.MustCompile(`^v?(\d+)\.(\d+)\.(\d+)$`)
	isoDate = regexp.MustCompile(`^\d{4}-\d{2}-\d{2}$`)
)

// Members returns team's members now; none with no membership input.
func (m *Membership) Members(team string) []string {
	if m == nil {
		return nil
	}
	for _, t := range m.Teams {
		if strings.EqualFold(t.Team, team) {
			return t.Members
		}
	}
	return nil
}

// ActsFor reports whether login acts for team on date, and why (LIF-8): a person acts for a
// steward while on its team, and for one refresh window of window MINOR releases after
// leaving it, a window closing when the (window+1)-th MINOR or MAJOR release after it opened
// is cut (LIF-9). A team the input does not list is treated as acting, so a missing input
// never passes an approval.
func (m *Membership) ActsFor(team, login, date string, window int) (bool, string) {
	for _, t := range m.Teams {
		if t.Team != team {
			continue
		}
		for _, x := range t.Members {
			if strings.EqualFold(x, login) {
				return true, "a member of " + team
			}
		}
		for _, d := range t.Departed {
			if !strings.EqualFold(d.Login, login) {
				continue
			}
			// A date before d.Left counts no cut, so a person still on the team then acts.
			if n := m.cuts(d.Left, date); n <= window {
				return true, fmt.Sprintf("left %s on %s, %d MINOR or MAJOR release(s) before, within the %d-release refresh window", team, d.Left, n, window)
			}
		}
		return false, ""
	}
	return true, "the membership input lists no team " + team
}

// RecordMembership is the record of the next night: each team's members are now's, and a
// login on a team's members before and not now has left it today, added to the departures
// kept from before. GitHub reports no departure, so the record is the only source of one.
// A team now does not list keeps its record from before. Releases are left for the caller.
func RecordMembership(before *Membership, now map[string][]string, today string) *Membership {
	m := &Membership{Kind: "TeamMembership", Teams: []Team{}, Releases: []Release{}}
	old := map[string]Team{}
	for _, t := range before.Teams {
		old[t.Team] = t
	}
	for _, name := range sortedKeys(now) {
		t := Team{Team: name, Members: append([]string{}, now[name]...), Departed: append([]Departure{}, old[name].Departed...)}
		sort.Strings(t.Members)
		for _, login := range old[name].Members {
			if !slices.ContainsFunc(t.Members, func(x string) bool { return strings.EqualFold(x, login) }) {
				t.Departed = append(t.Departed, Departure{Login: login, Left: today})
			}
		}
		m.Teams = append(m.Teams, t)
		delete(old, name)
	}
	for _, name := range sortedKeys(old) {
		m.Teams = append(m.Teams, old[name])
	}
	return m
}

// cuts counts the MINOR and MAJOR releases cut after from and on or before to.
func (m *Membership) cuts(from, to string) int {
	n := 0
	for _, r := range m.Releases {
		if v := semver.FindStringSubmatch(r.Version); v != nil && v[3] == "0" && r.Date > from && r.Date <= to {
			n++
		}
	}
	return n
}

// Validate checks the membership input on its own.
func (m *Membership) Validate() error {
	var errs []error
	if m.Kind != "TeamMembership" {
		errs = append(errs, fmt.Errorf("kind: %q, want \"TeamMembership\"", m.Kind))
	}
	for i, t := range m.Teams {
		if t.Team == "" {
			errs = append(errs, fmt.Errorf("teams[%d].team: required", i))
		}
		for j, d := range t.Departed {
			if d.Login == "" || !isoDate.MatchString(d.Left) {
				errs = append(errs, fmt.Errorf("teams[%d].departed[%d]: needs a login and a YYYY-MM-DD left day", i, j))
			}
		}
	}
	for i, r := range m.Releases {
		if !semver.MatchString(r.Version) || !isoDate.MatchString(r.Date) {
			errs = append(errs, fmt.Errorf("releases[%d]: needs a version vX.Y.Z and a YYYY-MM-DD day", i))
		}
	}
	return errors.Join(errs...)
}

// Validate checks the requirements input on its own.
func (r *Required) Validate() error {
	var errs []error
	if r.Kind != "RequiredConfigurations" {
		errs = append(errs, fmt.Errorf("kind: %q, want \"RequiredConfigurations\"", r.Kind))
	}
	for i, q := range r.Requirements {
		if q.Chip == "" || q.Engine == "" || q.Model == "" || q.From == "" {
			errs = append(errs, fmt.Errorf("requirements[%d]: needs a chip, an engine, a model and what requires it (from)", i))
		}
		if q.Layout.TP < 1 || q.Layout.PP < 1 || q.Layout.DP < 1 {
			errs = append(errs, fmt.Errorf("requirements[%d].layout: tp, pp and dp are 1 or more", i))
		}
	}
	return errors.Join(errs...)
}

// LoadInputs reads the optional input files; an empty path leaves that input absent.
func LoadInputs(requiredPath, membershipPath string) (Inputs, error) {
	var in Inputs
	if requiredPath != "" {
		in.Required = &Required{}
		if err := decodeFile(requiredPath, in.Required); err != nil {
			return in, err
		}
		if err := in.Required.Validate(); err != nil {
			return in, fmt.Errorf("%s: %w", requiredPath, err)
		}
	}
	if membershipPath != "" {
		in.Membership = &Membership{}
		if err := decodeFile(membershipPath, in.Membership); err != nil {
			return in, err
		}
		if err := in.Membership.Validate(); err != nil {
			return in, fmt.Errorf("%s: %w", membershipPath, err)
		}
	}
	return in, nil
}

func decodeFile(p string, dst any) error {
	raw, err := os.ReadFile(p)
	if err != nil {
		return err
	}
	return validate.DecodeStrict(p, raw, dst)
}

// stems returns the names under dir: of its subdirectories when dirs, else of its *.yaml
// files. A missing directory has none.
func stems(dir string, dirs bool) (map[string]bool, error) {
	entries, err := os.ReadDir(dir)
	if errors.Is(err, fs.ErrNotExist) {
		return map[string]bool{}, nil
	}
	if err != nil {
		return nil, err
	}
	out := map[string]bool{}
	for _, e := range entries {
		switch {
		case dirs && e.IsDir():
			out[e.Name()] = true
		case !dirs && !e.IsDir() && path.Ext(e.Name()) == ".yaml":
			out[strings.TrimSuffix(e.Name(), ".yaml")] = true
		}
	}
	return out, nil
}

// yamlFiles returns the *.yaml files directly under root/rel, as slash paths relative to root.
// Any other file there is refused, so a misnamed record is not silently skipped.
func yamlFiles(root, rel string) ([]string, error) {
	entries, err := os.ReadDir(filepath.Join(root, filepath.FromSlash(rel)))
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var out []string
	for _, e := range entries {
		if e.IsDir() || path.Ext(e.Name()) != ".yaml" {
			return nil, fmt.Errorf("%s/%s: not a .yaml file; %s holds only .yaml files", rel, e.Name(), rel)
		}
		out = append(out, rel+"/"+e.Name())
	}
	return out, nil
}

// CheckSpacesAgainstBase is D12's check against the catalog at the pull request's merge base:
// a space version, a drawn grid, a submission of attempts or a request, once merged, is never changed or
// removed. A change to a space is a new version, which applies only to grids drawn after it
// merges; a grid and its attempts are a record of what happened. baseRoot is the base's whole
// catalog: a base that holds only part of it (its ledger alone, say) is refused, since in it
// every merged file would look absent and the check would compare nothing.
func CheckSpacesAgainstBase(baseRoot, root string) error {
	if fi, err := os.Stat(filepath.Join(baseRoot, "models")); err != nil || !fi.IsDir() {
		return fmt.Errorf("%s has no models/, so it is not the merge base's whole catalog; give check-base the base's whole catalog, or a merged file is compared with nothing (D12)", baseRoot)
	}
	base, err := yamlFiles(baseRoot, SpacesDir)
	if err != nil {
		return err
	}
	grids, err := yamlFiles(baseRoot, GridsDir)
	if err != nil {
		return err
	}
	requests, err := yamlFiles(baseRoot, RequestsDir)
	if err != nil {
		return err
	}
	base = append(append(base, grids...), requests...)
	dirs, err := os.ReadDir(filepath.Join(baseRoot, filepath.FromSlash(AttemptsDir)))
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	for _, d := range dirs {
		rels, err := yamlFiles(baseRoot, AttemptsDir+"/"+d.Name())
		if err != nil {
			return err
		}
		base = append(base, rels...)
	}
	var errs []error
	for _, rel := range base {
		b, err := os.ReadFile(filepath.Join(baseRoot, filepath.FromSlash(rel)))
		if err != nil {
			return err
		}
		c, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
		switch {
		case errors.Is(err, fs.ErrNotExist):
			errs = append(errs, fmt.Errorf("%s: removed; a merged stewardship file stays (D12)", rel))
		case err != nil:
			return err
		case !bytes.Equal(b, c):
			errs = append(errs, fmt.Errorf("%s: changed; a merged stewardship file is never changed, and a change to a space is a new version (D12)", rel))
		}
	}
	return errors.Join(errs...)
}
