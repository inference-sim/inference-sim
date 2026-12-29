package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/contracts"
	validate "github.com/inference-sim/inference-sim/substrate/contracts/check"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/stewardship"
	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"
	"github.com/inference-sim/inference-sim/substrate/ledger"
	"github.com/inference-sim/inference-sim/substrate/validate/steward"
)

// The steward's subcommands (design §12.11, D12). draw-grids and steward-gate hold the seed and
// run only in the release and gate jobs; the others run offline on a steward's checkout.

func loadTimes(p string) (*steward.Times, error) {
	if p == "" {
		return nil, nil
	}
	return steward.LoadTimes(p)
}

func parseUTC(flag, s string) (time.Time, error) {
	t, err := time.Parse(time.RFC3339, s)
	if err != nil || t.Location() != time.UTC {
		return time.Time{}, usageError{fmt.Sprintf("-%s: %q is not an RFC 3339 time in UTC", flag, s)}
	}
	return t, nil
}

// seedAssigner loads the ledger at dir and returns it with an Assigner under LEDGER_SEED.
func seedAssigner(dir string) (*ledger.Ledger, *ledger.Assigner, error) {
	l, err := ledger.Load(dir, roleKeys)
	if err != nil {
		return nil, nil, err
	}
	seed, err := seedFromEnv()
	if err != nil {
		return nil, nil, err
	}
	a, err := ledger.NewAssigner(l.Config, l.Legacy, roleKeys, seed)
	return l, a, err
}

// useGrids gives the stewarded units their prospective roles when the ledger's catalog holds
// drawn grids; with none, every role is what it was without them.
func useGrids(a *ledger.Assigner, l *ledger.Ledger, timesPath string) error {
	if len(l.Stewards.Grids()) == 0 {
		return nil
	}
	times, err := loadTimes(timesPath)
	if err != nil {
		return err
	}
	return a.UseGrids(l.Stewards, times)
}

// cmdDrawGrids answers each unanswered request for a release grid (catalog/stewardship/requests)
// of an active stewarded chip and engine with the chip and engine's release grid of -release,
// the newest published release, drawing it when there is none yet; or draws a pre-registered
// candidate's grid. It writes each grid to -out as <grid id>.yaml and the answers to
// -out/answers.json. The drawing workflow appends both to the draws record at once
// (record-draws); the release bot or a maintainer then commits the grids under
// catalog/stewardship/grids/. The used keys, the next index, the budget and the answered
// requests are counted from the record.
func cmdDrawGrids(args []string, stdout io.Writer) error {
	fs := flags("draw-grids")
	release := fs.String("release", "", "the release version (vX.Y.Z) the grids judge")
	commit := fs.String("commit", "", "for -release: the commit the release's tag names, which the job checked out")
	drawsPath := fs.String("draws", "", "the StewardshipDraws record (absent: nothing drawn yet)")
	candidate := fs.String("candidate", "", "the pre-registered candidate the grid judges")
	at := fs.String("at", "", "the draw time, RFC 3339 in UTC")
	timesPath := fs.String("times", "", "the StewardshipTimes input: the release cuts, for the newest release and a candidate's budget")
	issuesPath := fs.String("issues", "", "for -release: the refresh items, as refresh-items reads them; a chip whose steward lapsed two windows is drawn no grid (LIF-9)")
	gates := fs.String("gates", "registry/gates", "the gates directory: min_points and the candidates")
	out := fs.String("out", "", "directory to write the grids into")
	if err := parse(fs, args, 1, "draw-grids (-release VERSION -commit SHA -times FILE | -candidate ID -times FILE) -draws FILE -at TIME [-issues FILE] [-gates DIR] -out DIR LEDGER"); err != nil {
		return err
	}
	if (*release == "") == (*candidate == "") || *out == "" || *drawsPath == "" {
		return usageError{"one of -release and -candidate, and -draws and -out, are required"}
	}
	if *release != "" && (!stewardship.ReleaseVersion.MatchString(*release) || len(*commit) != 40 || *timesPath == "") {
		return usageError{fmt.Sprintf("-release %q must be a release version vX.Y.Z, with -commit the 40-hex commit its tag names and -times", *release)}
	}
	draws, err := steward.LoadDraws(*drawsPath)
	if err != nil {
		return err
	}
	drawnAt, err := parseUTC("at", *at)
	if err != nil {
		return err
	}
	l, a, err := seedAssigner(fs.Arg(0))
	if err != nil {
		return err
	}
	l.Stewards.UseDraws(draws)
	if err := a.VerifyGrids(l.Stewards); err != nil {
		return err
	}
	points, err := ledger.GateMinPoints(*gates)
	if err != nil {
		return err
	}
	st := l.Stewards
	draw := func(t stewardship.GridType, sp *stewardship.Space, judges, cand string) (*stewardship.Grid, error) {
		c := ""
		if t == stewardship.GridRelease {
			c = *commit
		}
		index := ledger.NextIndex(st, sp.Chip, sp.Engine)
		used, err := ledger.UsedKeys(st, sp.Chip, sp.Engine, index)
		if err != nil {
			return nil, err
		}
		return a.DrawGrid(ledger.GridDraw{Type: t, Space: sp, Index: index, Judges: judges, Commit: c, Candidate: cand, DrawnAt: drawnAt, Points: points}, used)
	}
	var grids []*stewardship.Grid
	var answers []steward.Answer
	if *release != "" {
		// One draw per release, of the newest: an older release's grid would judge prices a
		// newer one already published.
		times, err := loadTimes(*timesPath)
		if err != nil {
			return err
		}
		if n := times.Newest(); n != *release {
			return fmt.Errorf("%s is not the newest published release (%q); release grids are drawn only for it (D12)", *release, n)
		}
		drawn := map[string]string{}
		for _, g := range draws.Grids {
			if g.Type == stewardship.GridRelease && g.Judges == *release {
				drawn[g.Chip+"/"+g.Engine] = g.ID()
			}
		}
		plan := &ledger.RefreshPlan{}
		if *issuesPath != "" {
			if *timesPath == "" {
				return usageError{"-issues needs -times"}
			}
			if plan, err = refreshPlan(filepath.Dir(fs.Arg(0)), *issuesPath, *timesPath, nil); err != nil {
				return err
			}
		}
		for _, sp := range st.InForce() {
			var pending []string
			for _, q := range st.Requests {
				if _, done := draws.Answered(q.ID); q.Request.Chip == sp.Chip && q.Request.Engine == sp.Engine && !done {
					pending = append(pending, q.ID)
				}
			}
			if r, ok := st.Steward(sp.Chip); !ok || r.Inactive || len(pending) == 0 {
				continue
			}
			answer := func(grid string) {
				for _, q := range pending {
					answers = append(answers, steward.Answer{Request: q, Grid: grid})
				}
			}
			if id := drawn[sp.Chip+"/"+sp.Engine]; id != "" {
				answer(id)
				_, _ = fmt.Fprintf(stdout, "%s answered by %s, the release grid of %s already drawn\n", strings.Join(pending, ", "), id, *release)
				continue
			}
			if plan.IsInactive(sp.Chip) {
				_, _ = fmt.Fprintf(stdout, "no release grid for %s %s: its steward lapsed %d refresh windows (LIF-9)\n", sp.Chip, sp.Engine, ledger.LapsedToInactive)
				continue
			}
			g, err := draw(stewardship.GridRelease, sp, *release, "")
			if errors.Is(err, ledger.ErrSpaceTooSmall) {
				_, _ = fmt.Fprintf(stdout, "no release grid for %s %s: %v\n", sp.Chip, sp.Engine, err)
				continue
			}
			if err != nil {
				return err
			}
			grids = append(grids, g)
			answer(g.ID())
		}
	} else {
		times, err := loadTimes(*timesPath)
		if err != nil || times == nil {
			return fmt.Errorf("a candidate's budget is counted from the release cuts, so -times is required (%v)", err)
		}
		cands, _, err := ledger.LoadSteward(*gates)
		if err != nil {
			return err
		}
		c := cands[*candidate]
		if c == nil {
			return fmt.Errorf("no pre-registration %s under %s/%s; a candidate grid is drawn only for a merged pre-registration (D12)", *candidate, *gates, ledger.DirSteward)
		}
		if err := ledger.CheckDrawable(st, c, times.Cuts, drawnAt); err != nil {
			return err
		}
		var sp *stewardship.Space
		for _, s := range st.InForce() {
			if s.Chip == c.Chip && s.Engine == c.Engine {
				sp = s
			}
		}
		if sp == nil {
			return fmt.Errorf("%s: chip %s and engine %s have no measurement space", c.ID, c.Chip, c.Engine)
		}
		g, err := draw(stewardship.GridCandidate, sp, c.ValuesSHA256, c.ID)
		if err != nil {
			return err
		}
		grids = append(grids, g)
	}
	if len(grids) == 0 && len(answers) == 0 {
		_, _ = fmt.Fprintln(stdout, "no grid drawn")
		return nil
	}
	if err := os.MkdirAll(*out, 0o755); err != nil {
		return err
	}
	if len(answers) > 0 {
		b, err := json.Marshal(answers)
		if err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(*out, "answers.json"), b, 0o644); err != nil {
			return err
		}
	}
	for _, g := range grids {
		b, err := yamlBytes(g, "# Drawn by the "+map[stewardship.GridType]string{stewardship.GridRelease: "release", stewardship.GridCandidate: "gate"}[g.Type]+" job (design D12). Do not edit.\n")
		if err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(*out, g.ID()+".yaml"), b, 0o644); err != nil {
			return err
		}
		_, _ = fmt.Fprintf(stdout, "drew %s grid %s: %d configurations, deadline not before %s\n", g.Type, g.ID(), len(g.Configurations), g.DeadlineNotBefore)
	}
	return nil
}

// cmdRecordDraws appends drawn grids to the draws record and writes it back. The drawing
// workflow runs it at once, in a job that holds no seed, and pushes the record.
func cmdRecordDraws(args []string, stdout io.Writer) error {
	fs := flags("record-draws")
	record := fs.String("record", "", "the StewardshipDraws record to append to (absent: a new record)")
	answersPath := fs.String("answers", "", "the answers draw-grids wrote (answers.json), when it wrote any")
	if err := fs.Parse(args); err != nil || *record == "" {
		return usageError{"usage: ledger record-draws -record FILE [-answers FILE] GRID..."}
	}
	var answers []steward.Answer
	if *answersPath != "" {
		b, err := os.ReadFile(*answersPath)
		if err != nil {
			return err
		}
		if err := json.Unmarshal(b, &answers); err != nil {
			return fmt.Errorf("%s: %w", *answersPath, err)
		}
	}
	d, err := steward.LoadDraws(*record)
	if err != nil {
		return err
	}
	var grids []*stewardship.Grid
	for _, p := range fs.Args() {
		g, err := contracts.LoadStewardshipGrid(p)
		if err != nil {
			return err
		}
		grids = append(grids, g)
	}
	if err := d.Record(grids, answers); err != nil {
		return err
	}
	b, err := yamlBytes(d, "# The record of every grid drawn (design D12), appended by the drawing jobs. Do not edit.\n")
	if err != nil {
		return err
	}
	_, _ = fmt.Fprintf(stdout, "recorded %d grid(s) and %d answer(s), %d grid(s) in all\n", len(grids), len(answers), len(d.Grids))
	return os.WriteFile(*record, b, 0o644)
}

// cmdStewardGate writes the gate's verdict on a candidate after its grid's deadline (VAL-6).
func cmdStewardGate(args []string, stdout io.Writer) error {
	fs := flags("steward-gate")
	candidate := fs.String("candidate", "", "the pre-registered candidate")
	setPath := fs.String("set", "", "the coefficient set file that holds the candidate's values")
	lanesPath := fs.String("lanes", "", "the dashboard's StewardLanes judgment of the candidate")
	timesPath := fs.String("times", "", "the StewardshipTimes input")
	drawsPath := fs.String("draws", "", "the StewardshipDraws record")
	gates := fs.String("gates", "registry/gates", "the gates directory")
	out := fs.String("out", "", "the verdict file to write")
	if err := parse(fs, args, 1, "steward-gate -candidate ID -set FILE [-lanes FILE] -times FILE -draws FILE [-gates DIR] -out FILE LEDGER"); err != nil {
		return err
	}
	if *candidate == "" || *setPath == "" || *timesPath == "" || *drawsPath == "" || *out == "" {
		return usageError{"-candidate, -set, -times, -draws and -out are required"}
	}
	draws, err := steward.LoadDraws(*drawsPath)
	if err != nil {
		return err
	}
	times, err := loadTimes(*timesPath)
	if err != nil {
		return err
	}
	l, a, err := seedAssigner(fs.Arg(0))
	if err != nil {
		return err
	}
	l.Stewards.UseDraws(draws)
	cands, _, err := ledger.LoadSteward(*gates)
	if err != nil {
		return err
	}
	c := cands[*candidate]
	if c == nil {
		return fmt.Errorf("no pre-registration %s", *candidate)
	}
	var g *stewardship.Grid
	for _, x := range l.Stewards.Grids() {
		if x.Candidate == c.ID {
			g = x
		}
	}
	if g == nil {
		return fmt.Errorf("%s: no grid is drawn for it", c.ID)
	}
	if err := a.VerifyGrid(l.Stewards, g); err != nil {
		return err
	}
	status, err := l.Stewards.Status(g, times)
	if err != nil {
		return err
	}
	set, err := contracts.LoadCoefficientSet(*setPath)
	if err != nil {
		return err
	}
	var lanes *ledger.StewardLanes
	if *lanesPath != "" {
		lanes = &ledger.StewardLanes{}
		raw, err := os.ReadFile(*lanesPath)
		if err != nil {
			return err
		}
		if err := validate.DecodeStrict(*lanesPath, raw, lanes); err != nil {
			return err
		}
	}
	v, err := ledger.JudgeCandidate(c, set, l.Published[ledger.RoleFit], status, lanes)
	if err != nil {
		return err
	}
	if err := a.SealVerdict(v); err != nil {
		return err
	}
	b, err := yamlBytes(v, "# Written by the gate job (VAL-6, D12). Do not edit.\n")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(*out), 0o755); err != nil {
		return err
	}
	if err := os.WriteFile(*out, b, 0o644); err != nil {
		return err
	}
	_, _ = fmt.Fprintf(stdout, "%s: passed %v: %s\n", c.ID, v.Passed, v.Reason)
	return nil
}

func cmdCandidateHash(args []string, stdout io.Writer) error {
	fs := flags("candidate-hash")
	chip := fs.String("chip", "", "the stewarded chip")
	if err := parse(fs, args, 1, "candidate-hash -chip CHIP SET_FILE"); err != nil {
		return err
	}
	h, err := ledger.CandidateHash(fs.Arg(0), *chip)
	if err != nil {
		return err
	}
	_, _ = fmt.Fprintln(stdout, h)
	return nil
}

// cmdCandidateSet makes a copy of a release's registry the registry a candidate is scored with:
// its set file holds the release's entries with only the chip's replaced by the candidate's,
// whose hash it checks; it prints the hash of the values the file then holds (VAL-6, D12).
func cmdCandidateSet(args []string, stdout io.Writer) error {
	fs := flags("candidate-set")
	chip := fs.String("chip", "", "the stewarded chip")
	values := fs.String("values", "", "the pre-registered values_sha256")
	name := fs.String("set", "", "the pre-registration's set, the one replaced")
	reg := fs.String("registry", "", "a copy of the release's registry, whose set file is replaced")
	if err := parse(fs, args, 1, "candidate-set -chip CHIP -set NAME -values SHA256 -registry DIR CANDIDATE_SET_FILE"); err != nil {
		return err
	}
	cand, err := os.ReadFile(fs.Arg(0))
	if err != nil {
		return err
	}
	set, err := contracts.ParseCoefficientSet(fs.Arg(0), cand)
	if err != nil {
		return err
	}
	if set.Name != *name {
		return fmt.Errorf("%s holds set %q, not the pre-registered %q", fs.Arg(0), set.Name, *name)
	}
	path := filepath.Join(*reg, "coefficients", set.Name+".yaml")
	release, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	out, err := ledger.CandidateSet(release, cand, *chip, *values)
	if err != nil {
		return err
	}
	if err := os.WriteFile(path, out, 0o644); err != nil {
		return err
	}
	h, err := ledger.CandidateHash(path, *chip)
	if err != nil {
		return err
	}
	_, _ = fmt.Fprintln(stdout, h)
	return nil
}

// cmdPreregister writes a steward's pre-registration for its pull request: the candidate's
// values are fixed by their hash before any grid is drawn (D12).
func cmdPreregister(args []string, stdout io.Writer) error {
	fs := flags("preregister")
	id := fs.String("id", "", "the pre-registration id")
	chip := fs.String("chip", "", "the stewarded chip")
	engine := fs.String("engine", "", "the engine")
	out := fs.String("out", "", "the record to write, registry/gates/steward/<id>.yaml")
	if err := parse(fs, args, 1, "preregister -id ID -chip CHIP -engine ENGINE -out FILE SET_FILE"); err != nil {
		return err
	}
	set, err := contracts.LoadCoefficientSet(fs.Arg(0))
	if err != nil {
		return err
	}
	h, err := ledger.ValuesHash(ledger.CandidateEntries(set, *chip))
	if err != nil {
		return err
	}
	c := ledger.StewardCandidate{Kind: ledger.KindStewardCandidate, ID: *id, Chip: *chip, Engine: *engine, Set: set.Name, ValuesSHA256: h}
	if err := c.Validate(); err != nil {
		return err
	}
	b, err := yamlBytes(c, "# A steward's pre-registration (VAL-6, D12): written by `ledger preregister`.\n")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(*out), 0o755); err != nil {
		return err
	}
	if err := os.WriteFile(*out, b, 0o644); err != nil {
		return err
	}
	_, _ = fmt.Fprintf(stdout, "%s: values_sha256 %s\n", c.ID, h)
	return nil
}

// cmdGridStatus prints each grid's deadline, its attempts by class and its missing points. It
// runs offline; with -times it judges lateness and whether the deadline has passed.
func cmdGridStatus(args []string, stdout io.Writer) error {
	fs := flags("grid-status")
	timesPath := fs.String("times", "", "the StewardshipTimes input")
	configs := fs.Bool("configs", false, "print each grid's drawn configurations, one per line, for a harness to measure")
	if err := fs.Parse(args); err != nil || fs.NArg() < 1 {
		return usageError{"usage: ledger grid-status [-times FILE | -configs] CATALOG [GRID...]"}
	}
	times, err := loadTimes(*timesPath)
	if err != nil {
		return err
	}
	st, err := steward.Load(fs.Arg(0))
	if err != nil {
		return err
	}
	want := map[string]bool{}
	for _, id := range fs.Args()[1:] {
		if st.Grid(id) == nil {
			return fmt.Errorf("no grid %s", id)
		}
		want[id] = true
	}
	for _, g := range st.Grids() {
		if len(want) > 0 && !want[g.ID()] {
			continue
		}
		if *configs {
			for _, c := range g.Configurations {
				_, _ = fmt.Fprintln(stdout, c)
			}
			continue
		}
		s, err := st.Status(g, times)
		if err != nil {
			return err
		}
		for _, l := range s.Lines() {
			_, _ = fmt.Fprintln(stdout, l)
		}
	}
	return nil
}

// cmdAttempt is the reference harness's record writer: it appends one attempt to a submission
// file, numbered after every attempt at the configuration already submitted to the grid or in
// the file, with the fingerprint the harness read and the data pinned by SHA-256.
func cmdAttempt(args []string, stdout io.Writer) error {
	fs := flags("attempt")
	gridID := fs.String("grid", "", "the grid id")
	source := fs.String("source", "", "the stewarded source")
	config := fs.String("config", "", "the configuration, as grid-status prints it")
	outcome := fs.String("outcome", "", "measured or failed")
	fpPath := fs.String("fingerprint", "", "a YAML file of the environment fingerprint")
	image := fs.String("image", "", "the engine image digest, sha256:<64 hex>")
	dataPath := fs.String("data", "", "the data file the attempt wrote")
	url := fs.String("url", "", "where the steward hosts the data file")
	reason := fs.String("reason", "", "why a failed attempt failed")
	out := fs.String("out", "", "the submission file to append to, under stewardship/attempts/<grid>/")
	if err := parse(fs, args, 1, "attempt -grid G -source S -config C -outcome O -fingerprint FILE -image DIGEST [-data FILE -url URL] [-reason TEXT] -out FILE CATALOG"); err != nil {
		return err
	}
	cfg, err := stewardship.ParseConfiguration(*config)
	if err != nil {
		return usageError{err.Error()}
	}
	x := stewardship.Attempt{Configuration: cfg, Outcome: stewardship.Outcome(*outcome), ImageDigest: *image, Reason: *reason}
	raw, err := os.ReadFile(*fpPath)
	if err != nil {
		return err
	}
	if err := validate.DecodeStrict(*fpPath, raw, &x.Fingerprint); err != nil {
		return err
	}
	if *dataPath != "" {
		b, err := os.ReadFile(*dataPath)
		if err != nil {
			return err
		}
		sum := sha256.Sum256(b)
		x.Data = &stewardship.Data{URL: *url, SHA256: hex.EncodeToString(sum[:])}
	}
	st, err := steward.Load(fs.Arg(0))
	if err != nil {
		return err
	}
	sub := &stewardship.Attempts{Kind: stewardship.AttemptsKind, Grid: *gridID, Source: *source}
	if b, err := os.ReadFile(*out); err == nil {
		if sub, err = contracts.ParseStewardshipAttempts(*out, b); err != nil {
			return err
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	for _, s := range append(st.Submissions, steward.Submission{Attempts: sub}) {
		if s.Attempts.Grid != *gridID {
			continue
		}
		for _, y := range s.Attempts.Attempts {
			if y.Configuration == cfg && y.Number > x.Number {
				x.Number = y.Number
			}
		}
	}
	x.Number++
	sub.Attempts = append(sub.Attempts, x)
	if p := sub.Validate(); !p.OK() {
		return fmt.Errorf("the attempt is malformed: %s", p)
	}
	b, err := yamlBytes(sub, "# Written by `ledger attempt` (design D12). Submit every attempt, a failed one included.\n")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(*out), 0o755); err != nil {
		return err
	}
	if err := os.WriteFile(*out, b, 0o644); err != nil {
		return err
	}
	_, _ = fmt.Fprintf(stdout, "%s: attempt %d at %s, %s\n", *out, x.Number, cfg, x.Outcome)
	return nil
}

// cmdFitEntry is the reference fitting template's writer: it prints one registry entry for a
// value fitted to the steward's fit units, with its method and a measured_case source citing
// each unit, scoped to the chip (D1, T-V2).
func cmdFitEntry(args []string, stdout io.Writer) error {
	fs := flags("fit-entry")
	name := fs.String("name", "", "the coefficient name")
	value := fs.String("value", "", "the fitted value")
	units := fs.String("units", "", "its units")
	method := fs.String("method", "", "measured or calibrated")
	chip := fs.String("chip", "", "the stewarded chip")
	fitUnits := fs.String("fit-units", "", "the unit_ids the fit read, comma separated")
	validated := fs.String("validated", "", "for calibrated: the held-out metrics it was checked against, comma separated")
	rationale := fs.String("rationale", "", "for calibrated: the reasoning")
	if err := parse(fs, args, 0, "fit-entry -name N -value V -units U -method M -chip C -fit-units A,B [-validated M,N] [-rationale TEXT]"); err != nil {
		return err
	}
	v, err := strconv.ParseFloat(*value, 64)
	if err != nil {
		return usageError{fmt.Sprintf("-value: %q is not a number", *value)}
	}
	m := vocab.Method(*method)
	if m != vocab.MethodMeasured && m != vocab.MethodCalibrated {
		return usageError{"-method: a value fitted to data is measured or calibrated, never assumed (D1)"}
	}
	e := coefficient.Entry{Value: v, Units: vocab.Unit(*units), Method: m, Fitted: true,
		Scope: coefficient.Scope{Hardware: []string{*chip}}, Rationale: *rationale}
	for _, id := range strings.Split(*fitUnits, ",") {
		if id = strings.TrimSpace(id); id != "" {
			e.Sources = append(e.Sources, coefficient.Source{Kind: vocab.SourceMeasuredCase, Cite: ledger.FitUnitCite + id, Role: vocab.RolePrimary})
		}
	}
	if *validated != "" {
		e.Validated = strings.Split(*validated, ",")
	}
	p := &validate.Problems{}
	coefficient.ValidateProvenance(p, *name, e.Value, coefficient.Provenance{Method: e.Method, Fitted: e.Fitted,
		Sources: e.Sources, Rationale: e.Rationale, Validated: e.Validated})
	if len(e.Sources) == 0 {
		p.Field(*name+".sources", "cite the fit units the value was fitted to (-fit-units)")
	}
	if !p.OK() {
		return fmt.Errorf("the entry is malformed: %s", p)
	}
	// The registry writes an entry as a single-key map naming it, so its name is not a field.
	var fields yaml.Node
	if err := fields.Encode(e); err != nil {
		return err
	}
	for i := 0; i+1 < len(fields.Content); i += 2 {
		if fields.Content[i].Value == "name" {
			fields.Content = append(fields.Content[:i], fields.Content[i+2:]...)
			break
		}
	}
	entry := &yaml.Node{Kind: yaml.MappingNode, Content: []*yaml.Node{{Kind: yaml.ScalarNode, Value: *name}, &fields}}
	b, err := yamlBytes(&yaml.Node{Kind: yaml.SequenceNode, Content: []*yaml.Node{entry}}, "")
	if err != nil {
		return err
	}
	_, err = stdout.Write(b)
	return err
}
