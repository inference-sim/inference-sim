package main

import (
	"encoding/json"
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
	"github.com/inference-sim/inference-sim/substrate/ledger"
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
	release := fs.String("release", "", "the release commit")
	reg := fs.String("registry", "", "the release's registry directory")
	prev := fs.String("previous", "", "the previous release's registry directory")
	gates := fs.String("gates", "registry/gates", "main's gates directory")
	engines := fs.String("engines", "vllm,sglang", "the engine kinds")
	timesPath := fs.String("times", "", "the StewardshipTimes input")
	out := fs.String("out", "", "the file to write (default stdout)")
	var lowered, conformance urlList
	fs.Var(&lowered, "lowered", "an engine whose lowering the release changed (repeatable)")
	fs.Var(&conformance, "conformance", "CHIP/ENGINE=RESULT: a conformance scenario's Result (repeatable)")
	if err := parse(fs, args, 1, "support-inputs -release COMMIT -registry DIR [-previous DIR] [-gates DIR] [-engines A,B] [-lowered ENGINE]... [-conformance CHIP/ENGINE=RESULT]... -times FILE [-out FILE] LEDGER"); err != nil {
		return err
	}
	if *release == "" || *reg == "" || *timesPath == "" {
		return usageError{"-release, -registry and -times are required"}
	}
	times, err := loadTimes(*timesPath)
	if err != nil {
		return err
	}
	in := ledger.SupportSources{Catalog: filepath.Dir(fs.Arg(0)), Ledger: fs.Arg(0), Release: *release, Registry: *reg,
		Previous: *prev, Gates: *gates, Engines: strings.Split(*engines, ","), Lowered: map[string]bool{},
		Conformance: map[string][]result.SelectedEntries{}, Times: times}
	for _, e := range lowered {
		in.Lowered[e] = true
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
	issuesPath := fs.String("issues", "", "the open and closed refresh items, as gh issue list --json number,state,body,createdAt prints them")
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
// release's value for each value the steward proposed since.
func cmdCarryForward(args []string, stdout io.Writer) error {
	fs := flags("carry-forward")
	gates := fs.String("gates", "registry/gates", "the gates directory")
	coefficients := fs.String("coefficients", "registry/coefficients", "the release's coefficient sets")
	issuesPath := fs.String("issues", "", "the refresh items, as refresh-items reads them")
	timesPath := fs.String("times", "", "the StewardshipTimes input: the release cuts")
	if err := parse(fs, args, 1, "carry-forward -issues FILE -times FILE [-gates DIR] [-coefficients DIR] CATALOG"); err != nil {
		return err
	}
	if *issuesPath == "" || *timesPath == "" {
		return usageError{"-issues and -times are required"}
	}
	plan, err := refreshPlan(fs.Arg(0), *issuesPath, *timesPath, nil)
	if err != nil {
		return err
	}
	st, err := steward.Load(fs.Arg(0))
	if err != nil {
		return err
	}
	cands, verdicts, err := ledger.LoadSteward(*gates)
	if err != nil {
		return err
	}
	judgments, err := ledger.LoadReleaseJudgments(*gates)
	if err != nil {
		return err
	}
	in := ledger.CarryInputs{Stewards: st, Judgments: judgments, Candidates: cands, Verdicts: verdicts, Lapsed: map[string]bool{},
		Sets: func(id string) (*coefficient.Set, error) {
			return contracts.LoadCoefficientSet(filepath.Join(*gates, ledger.DirSteward, "sets", id+".yaml"))
		},
		At: func(commit, set string) (*coefficient.Set, error) {
			rel := "./" + filepath.ToSlash(filepath.Join(*coefficients, set+".yaml"))
			raw, err := exec.Command("git", "show", commit+":"+rel).Output()
			if err != nil {
				return nil, fmt.Errorf("git show %s:%s: %w", commit, rel, err)
			}
			return contracts.ParseCoefficientSet(rel, raw)
		}}
	for _, it := range plan.Items {
		in.Lapsed[it.Chip] = in.Lapsed[it.Chip] || it.Lapsed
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
