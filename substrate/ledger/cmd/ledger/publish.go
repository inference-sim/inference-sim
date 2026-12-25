package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/contracts"
	validate "github.com/inference-sim/inference-sim/substrate/contracts/check"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/stewardship"
	"github.com/inference-sim/inference-sim/substrate/ledger"
	"github.com/inference-sim/inference-sim/substrate/validate/dataset"
	"github.com/inference-sim/inference-sim/substrate/validate/registry"
	"github.com/inference-sim/inference-sim/substrate/validate/steward"
)

// The publishing subcommands (COV-14, LIF-9, VAL-6 Reach): the support inputs the dashboard's
// scoring reads, the nightly refresh items, the record of team departures and the release's
// carry-forward check. None holds the seed.

func writeJSON(path string, v any, stdout io.Writer) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	b = append(b, '\n')
	if path == "" {
		_, err = stdout.Write(b)
		return err
	}
	return os.WriteFile(path, b, 0o644)
}

// cmdSupportInputs writes the support inputs of every catalog chip and engine for a release.
func cmdSupportInputs(args []string, stdout io.Writer) error {
	fs := flags("support-inputs")
	release := fs.String("release", "", "VERSION=COMMIT: the release described")
	prev := fs.String("previous", "", "the release before it")
	gates := fs.String("gates", "registry/gates", "main's gates directory")
	engines := fs.String("engines", "vllm,sglang", "the engine kinds")
	drawsPath := fs.String("draws", "", "the StewardshipDraws record (absent: nothing drawn yet)")
	timesPath := fs.String("times", "", "the StewardshipTimes input")
	issuesPath := fs.String("issues", "", "the refresh items, as refresh-items reads them")
	out := fs.String("out", "", "the file to write (default stdout)")
	repo := fs.String("repo", "", "a clone of the repository, for each release no -tree names")
	var trees, conformance, lowered urlList
	fs.Var(&trees, "tree", "VERSION=DIR: a checkout of the repository at a release (repeatable)")
	fs.Var(&lowered, "lowered", "VERSION=ENGINE[,ENGINE]: the engines whose lowering changed from VERSION to the release (repeatable)")
	fs.Var(&conformance, "conformance", "CHIP/ENGINE=RESULT: a conformance scenario's Result (repeatable)")
	if err := parse(fs, args, 1, "support-inputs -release VERSION=COMMIT [-previous VERSION] (-tree VERSION=DIR... | -repo DIR) [-lowered VERSION=ENGINE,...]... -draws FILE -times FILE [-issues FILE] [-gates DIR] [-engines A,B] [-conformance CHIP/ENGINE=RESULT]... [-out FILE] LEDGER"); err != nil {
		return err
	}
	version, commit, ok := strings.Cut(*release, "=")
	if !ok || *drawsPath == "" || *timesPath == "" {
		return usageError{"-release VERSION=COMMIT, -draws and -times are required"}
	}
	times, err := loadTimes(*timesPath)
	if err != nil {
		return err
	}
	draws, err := steward.LoadDraws(*drawsPath)
	if err != nil {
		return err
	}
	catalog := filepath.Dir(fs.Arg(0))
	in := ledger.SupportSources{Catalog: catalog, Ledger: fs.Arg(0), Gates: *gates, Draws: draws, Release: version, Commit: commit,
		Previous: *prev, Engines: strings.Split(*engines, ","), Conformance: map[string][]result.SelectedEntries{}, Times: times}
	in.Lowered = map[string][]string{}
	for _, l := range lowered {
		v, es, ok := strings.Cut(l, "=")
		if !ok {
			return usageError{fmt.Sprintf("-lowered %q: want VERSION=ENGINE[,ENGINE]", l)}
		}
		in.Lowered[v] = append(in.Lowered[v], strings.Split(es, ",")...)
	}
	dirs := map[string]string{}
	for _, t := range trees {
		v, dir, ok := strings.Cut(t, "=")
		if !ok {
			return usageError{fmt.Sprintf("-tree %q: want VERSION=DIR", t)}
		}
		dirs[v] = dir
	}
	scratch, err := os.MkdirTemp("", "support-inputs-")
	if err != nil {
		return err
	}
	defer func() {
		_ = os.RemoveAll(scratch)
		if *repo != "" {
			_ = exec.Command("git", "-C", *repo, "worktree", "prune").Run()
		}
	}()
	in.Tree = func(v string) (string, error) {
		if d, ok := dirs[v]; ok {
			return d, nil
		}
		if *repo == "" || !stewardship.ReleaseVersion.MatchString(v) {
			return "", fmt.Errorf("no checkout of release %s is given (-tree %s=DIR or -repo DIR)", v, v)
		}
		d := filepath.Join(scratch, v)
		if b, err := exec.Command("git", "-C", *repo, "worktree", "add", "-q", "--detach", d, v).CombinedOutput(); err != nil {
			return "", fmt.Errorf("checking out %s from %s: %v: %s", v, *repo, err, b)
		}
		dirs[v] = d
		return d, nil
	}
	if *issuesPath != "" {
		if in.Plan, err = refreshPlan(catalog, *issuesPath, *timesPath, nil); err != nil {
			return err
		}
	}
	for _, c := range conformance {
		key, path, ok := strings.Cut(c, "=")
		if !ok || !strings.Contains(key, "/") {
			return usageError{fmt.Sprintf("-conformance %q: want CHIP/ENGINE=RESULT", c)}
		}
		r, err := contracts.LoadResult(path)
		if err != nil {
			return err
		}
		in.Conformance[key] = append(in.Conformance[key], r.SelectedEntries)
	}
	s, err := ledger.BuildSupportInputs(in)
	if err != nil {
		return err
	}
	return writeJSON(*out, s, stdout)
}

// cmdStewardFindings prints the refresh findings the substrate sees by itself (LIF-9):
// fit_available, unmatched_entry and coverage_drift.
func cmdStewardFindings(args []string, stdout io.Writer) error {
	fs := flags("steward-findings")
	reg := fs.String("registry", "registry", "the registry directory")
	require := fs.String("require", "", "the RequiredConfigurations input (absent: no coverage drift)")
	var conformance urlList
	fs.Var(&conformance, "conformance", "a conformance scenario's Result (repeatable)")
	if err := parse(fs, args, 1, "steward-findings [-registry DIR] [-require FILE] [-conformance RESULT]... LEDGER"); err != nil {
		return err
	}
	l, err := ledger.Load(fs.Arg(0), roleKeys)
	if err != nil {
		return err
	}
	in := ledger.FindingSources{Stewards: l.Stewards, Sources: l.Sources, Sets: map[string]*coefficient.Set{}, Fit: l.Published[ledger.RoleFit], Units: l.Units}
	paths, err := registry.SetPaths(*reg)
	if err != nil {
		return err
	}
	for _, p := range paths {
		if in.Sets[dataset.Stem(p)], err = contracts.LoadCoefficientSet(p); err != nil {
			return err
		}
	}
	tables, err := filepath.Glob(filepath.Join(*reg, "inputs", "kernel_impls.*.json"))
	if err != nil {
		return err
	}
	for _, p := range tables {
		t, err := contracts.LoadKernelImplTable(p)
		if err != nil {
			return err
		}
		in.Tables = append(in.Tables, t)
	}
	for _, p := range conformance {
		r, err := contracts.LoadResult(p)
		if err != nil {
			return err
		}
		in.Reports = append(in.Reports, r.SelectedEntries)
	}
	if *require != "" {
		got, err := steward.LoadInputs(*require, "")
		if err != nil {
			return err
		}
		in.Required = got.Required
	}
	f, err := ledger.StewardFindings(in)
	if err != nil {
		return err
	}
	return writeJSON("", ledger.RefreshFindings{Kind: ledger.KindRefreshFindings, Findings: f}, stdout)
}

// cmdSealJudgments takes each closed release grid's judgment from a checkout of accuracy-
// dashboard at a pinned commit, checks it is the judgment of that grid, and writes it sealed to
// -out for the release bot to commit (VAL-6 Reach, D12). A grid already judged is skipped; a
// closed grid the dashboard has not judged is refused, so the carry-forward never runs blind.
func cmdSealJudgments(args []string, stdout io.Writer) error {
	fs := flags("seal-judgments")
	dashboard := fs.String("dashboard", "", "a checkout of accuracy-dashboard at -commit")
	commit := fs.String("commit", "", "the dashboard commit, 40 hex")
	drawsPath := fs.String("draws", "", "the StewardshipDraws record")
	timesPath := fs.String("times", "", "the StewardshipTimes input")
	gates := fs.String("gates", "registry/gates", "the gates directory")
	out := fs.String("out", "", "the directory to write the sealed judgments into")
	if err := parse(fs, args, 1, "seal-judgments -dashboard DIR -commit SHA -draws FILE -times FILE [-gates DIR] -out DIR LEDGER"); err != nil {
		return err
	}
	if *dashboard == "" || len(*commit) != 40 || *drawsPath == "" || *timesPath == "" || *out == "" {
		return usageError{"-dashboard, -commit (40 hex), -draws, -times and -out are required"}
	}
	times, err := loadTimes(*timesPath)
	if err != nil {
		return err
	}
	draws, err := steward.LoadDraws(*drawsPath)
	if err != nil {
		return err
	}
	l, a, err := seedAssigner(fs.Arg(0))
	if err != nil {
		return err
	}
	l.Stewards.UseDraws(draws)
	have, err := ledger.LoadReleaseJudgments(*gates)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(*out, 0o755); err != nil {
		return err
	}
	var errs []error
	for _, g := range l.Stewards.Grids() {
		if g.Type != stewardship.GridRelease || have[g.ID()] != nil {
			continue
		}
		if times.Void(g) {
			_, _ = fmt.Fprintf(stdout, "%s judges %s, which is no published release: void\n", g.ID(), g.Judges)
			continue
		}
		st, err := l.Stewards.Status(g, times)
		if err != nil {
			return err
		}
		if !st.Closed {
			continue
		}
		p := filepath.Join(*dashboard, "data", "supplemental", "steward", "judgments", g.ID()+".json")
		raw, err := os.ReadFile(p)
		if err != nil {
			errs = append(errs, fmt.Errorf("release grid %s is closed and the dashboard at %s has not judged it: %w", g.ID(), *commit, err))
			continue
		}
		var j ledger.ReleaseJudgment
		if err := validate.DecodeStrict(p, raw, &j); err != nil {
			errs = append(errs, err)
			continue
		}
		if j.Kind != ledger.KindReleaseJudgment || j.Grid != g.ID() || j.Release != g.Judges || j.Missing != len(st.Missing) || j.Seal != "" {
			errs = append(errs, fmt.Errorf("%s: not the judgment of grid %s of %s with %d missing point(s)", p, g.ID(), g.Judges, len(st.Missing)))
			continue
		}
		sum := sha256.Sum256(raw)
		j.Dashboard, j.SHA256 = *commit, hex.EncodeToString(sum[:])
		if err := a.SealJudgment(&j); err != nil {
			return err
		}
		b, err := yamlBytes(&j, "# Taken from accuracy-dashboard and sealed by the release job (design D12). Do not edit.\n")
		if err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(*out, g.ID()+".yaml"), b, 0o644); err != nil {
			return err
		}
		_, _ = fmt.Fprintf(stdout, "sealed the judgment of %s (regressed: %t)\n", g.ID(), j.Regressed())
	}
	return errors.Join(errs...)
}

func loadIssues(p string) ([]ledger.Issue, error) {
	var is []ledger.Issue
	raw, err := os.ReadFile(p)
	if err != nil {
		return nil, err
	}
	return is, json.Unmarshal(raw, &is)
}

// cmdRefreshItems prints the nightly job's refresh plan (LIF-9).
func cmdRefreshItems(args []string, stdout io.Writer) error {
	fs := flags("refresh-items")
	issuesPath := fs.String("issues", "", "the open and closed refresh items, as gh issue list --json number,state,body,createdAt,closedAt prints them")
	timesPath := fs.String("times", "", "the StewardshipTimes input: the release cuts")
	var findings urlList
	fs.Var(&findings, "findings", "a RefreshFindings file (repeatable)")
	if err := parse(fs, args, 1, "refresh-items -issues FILE -times FILE [-findings FILE]... CATALOG"); err != nil {
		return err
	}
	if *issuesPath == "" || *timesPath == "" {
		return usageError{"-issues and -times are required"}
	}
	plan, err := refreshPlan(fs.Arg(0), *issuesPath, *timesPath, findings)
	if err != nil {
		return err
	}
	return writeJSON("", plan, stdout)
}

func refreshPlan(catalog, issuesPath, timesPath string, findingFiles []string) (*ledger.RefreshPlan, error) {
	st, err := steward.Load(catalog)
	if err != nil {
		return nil, err
	}
	issues, err := loadIssues(issuesPath)
	if err != nil {
		return nil, err
	}
	times, err := steward.LoadTimes(timesPath)
	if err != nil {
		return nil, err
	}
	var all []ledger.Finding
	for _, p := range findingFiles {
		var f ledger.RefreshFindings
		if err := decodeStrictJSONOrYAML(p, &f); err != nil {
			return nil, err
		}
		if f.Kind != ledger.KindRefreshFindings {
			return nil, fmt.Errorf("%s: kind %q, want %q", p, f.Kind, ledger.KindRefreshFindings)
		}
		all = append(all, f.Findings...)
	}
	return ledger.PlanRefresh(st, all, issues, times.Cuts)
}

func decodeStrictJSONOrYAML(p string, dst any) error {
	raw, err := os.ReadFile(p)
	if err != nil {
		return err
	}
	return validate.DecodeStrict(p, raw, dst)
}

// cmdMembers records the steward teams' members and who left them since the last record
// (LIF-8). GitHub reports only a team's current members, so a departure is known only by
// comparing two nights; the nightly job keeps the record it writes.
func cmdMembers(args []string, stdout io.Writer) error {
	fs := flags("members")
	current := fs.String("current", "", `each team's current members, {"<org>/<team>": ["login", ...]}`)
	previous := fs.String("previous", "", "the TeamMembership the last night wrote")
	timesPath := fs.String("times", "", "the StewardshipTimes input: the release cuts")
	today := fs.String("today", "", "the day, YYYY-MM-DD")
	out := fs.String("out", "", "the TeamMembership file to write")
	if err := parse(fs, args, 0, "members -current FILE [-previous FILE] -times FILE -today DAY -out FILE"); err != nil {
		return err
	}
	if *current == "" || *timesPath == "" || *today == "" || *out == "" {
		return usageError{"-current, -times, -today and -out are required"}
	}
	if _, err := time.Parse("2006-01-02", *today); err != nil {
		return usageError{fmt.Sprintf("-today %q is not YYYY-MM-DD", *today)}
	}
	var now map[string][]string
	raw, err := os.ReadFile(*current)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(raw, &now); err != nil {
		return fmt.Errorf("%s: %w", *current, err)
	}
	before := &steward.Membership{Kind: "TeamMembership"}
	if *previous != "" {
		in, err := steward.LoadInputs("", *previous)
		if err != nil {
			return err
		}
		before = in.Membership
	}
	times, err := steward.LoadTimes(*timesPath)
	if err != nil {
		return err
	}
	m := steward.RecordMembership(before, now, *today)
	for _, c := range times.Cuts {
		m.Releases = append(m.Releases, steward.Release{Version: c.Version, Date: c.At[:10]})
	}
	b, err := yaml.Marshal(m)
	if err != nil {
		return err
	}
	return os.WriteFile(*out, b, 0o644)
}

// cmdCarryForward is the release's check of VAL-6's carry-forward: while a stewarded chip's
// latest judged release grid shows a regression, the release carries the last unregressed
// release's value for each value the steward proposed since. It holds the seed, to verify the
// seals of the judgments and verdicts it reads.
func cmdCarryForward(args []string, stdout io.Writer) error {
	fs := flags("carry-forward")
	gates := fs.String("gates", "registry/gates", "the gates directory")
	coefficients := fs.String("coefficients", "registry/coefficients", "the release's coefficient sets")
	issuesPath := fs.String("issues", "", "the refresh items, as refresh-items reads them")
	timesPath := fs.String("times", "", "the StewardshipTimes input: the release cuts")
	drawsPath := fs.String("draws", "", "the StewardshipDraws record")
	sealed := fs.String("judgments", "", "a directory of judgments seal-judgments wrote this run, beside the committed ones")
	if err := parse(fs, args, 1, "carry-forward -issues FILE -times FILE -draws FILE [-judgments DIR] [-gates DIR] [-coefficients DIR] LEDGER"); err != nil {
		return err
	}
	if *issuesPath == "" || *timesPath == "" || *drawsPath == "" {
		return usageError{"-issues, -times and -draws are required"}
	}
	catalog := filepath.Dir(fs.Arg(0))
	plan, err := refreshPlan(catalog, *issuesPath, *timesPath, nil)
	if err != nil {
		return err
	}
	times, err := loadTimes(*timesPath)
	if err != nil {
		return err
	}
	draws, err := steward.LoadDraws(*drawsPath)
	if err != nil {
		return err
	}
	l, a, err := seedAssigner(fs.Arg(0))
	if err != nil {
		return err
	}
	l.Stewards.UseDraws(draws)
	cands, verdicts, err := ledger.LoadSteward(*gates)
	if err != nil {
		return err
	}
	judgments, err := ledger.LoadReleaseJudgments(*gates)
	if err != nil {
		return err
	}
	if *sealed != "" {
		more, err := ledger.LoadReleaseJudgmentsIn(*sealed)
		if err != nil {
			return err
		}
		maps.Copy(judgments, more)
	}
	in := ledger.CarryInputs{Stewards: l.Stewards, Judgments: judgments, Candidates: cands, Verdicts: verdicts, Lapsed: map[string]bool{},
		Times: times, Seals: a,
		Sets: func(id string) (*coefficient.Set, error) {
			return contracts.LoadCoefficientSet(filepath.Join(*gates, ledger.DirSteward, "sets", id+".yaml"))
		},
		At: func(release, set string) (*coefficient.Set, error) {
			rel := "./" + filepath.ToSlash(filepath.Join(*coefficients, set+".yaml"))
			raw, err := exec.Command("git", "show", release+":"+rel).Output()
			if err != nil {
				return nil, fmt.Errorf("git show %s:%s: %w", release, rel, err)
			}
			return contracts.ParseCoefficientSet(rel, raw)
		}}
	for _, it := range plan.Items {
		in.Lapsed[it.Chip] = in.Lapsed[it.Chip] || it.Lapsed
	}
	for _, chip := range plan.Inactive {
		in.Lapsed[chip] = true
	}
	carries, err := ledger.CarryForward(in)
	if err != nil {
		return err
	}
	for _, k := range carries {
		_, _ = fmt.Fprintf(stdout, "%s/%s: %s carries release %s's value\n", k.Chip, k.Engine, k.Entry, k.Since)
	}
	return ledger.CheckCarried(carries, *coefficients)
}

// cmdTeams prints each active stewardship record's team and its chips, one record per line,
// tab-separated, for the nightly job to read the team from GitHub (LIF-8).
func cmdTeams(args []string, stdout io.Writer) error {
	fs := flags("teams")
	if err := parse(fs, args, 1, "teams CATALOG"); err != nil {
		return err
	}
	st, err := steward.Load(fs.Arg(0))
	if err != nil {
		return err
	}
	chips := map[string][]string{}
	for chip, r := range st.Records() {
		if !r.Inactive {
			chips[r.Team] = append(chips[r.Team], chip)
		}
	}
	for _, team := range slices.Sorted(maps.Keys(chips)) {
		slices.Sort(chips[team])
		if _, err := fmt.Fprintf(stdout, "%s\t%s\n", team, strings.Join(chips[team], ",")); err != nil {
			return err
		}
	}
	return nil
}
