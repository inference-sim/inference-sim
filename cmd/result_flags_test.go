package cmd

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/spf13/pflag"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
)

// #1871 review B1: every flag that can change what a run simulates is recorded in the Result,
// either in input (and listed as exempt here with where) or as an overrides row. The guard walks
// both commands' real flag sets: setting any flag that is not exempt to a value other than its
// default produces an override row naming it, and an exempt flag names its home. A new flag
// fails this test until it is recorded or exempted with a reason.
func TestResultFlags_EveryFlagIsRecordedOrExempt(t *testing.T) {
	for _, c := range []struct {
		name string
		fs   *pflag.FlagSet
	}{{"run", runCmd.Flags()}, {"replay", replayCmd.Flags()}} {
		exempt := resultFlagsExempt[c.name]
		for name, why := range exempt {
			if c.fs.Lookup(name) == nil && name != "help" { // cobra adds --help at execution
				t.Errorf("%s: exempt flag --%s does not exist (stale entry)", c.name, name)
			}
			if strings.TrimSpace(why) == "" {
				t.Errorf("%s: exempt flag --%s gives no reason", c.name, name)
			}
		}
		n := 0
		c.fs.VisitAll(func(f *pflag.Flag) {
			if _, ok := exempt[f.Name]; ok {
				return
			}
			n++
			fs := pflag.NewFlagSet(c.name, pflag.ContinueOnError)
			fs.AddFlag(cloneFlag(t, f))
			v := otherValue(t, f)
			if err := fs.Set(f.Name, v); err != nil {
				t.Errorf("%s: --%s=%s: %v", c.name, f.Name, v, err)
				return
			}
			got, err := flagOverrides(c.name, fs)
			if err != nil {
				t.Errorf("%s: --%s: %v", c.name, f.Name, err)
				return
			}
			if len(got) != 1 || got[0].Setting != f.Name || got[0].Source != "--"+f.Name || got[0].Run == "" {
				t.Errorf("%s: setting --%s=%s records %+v, want one override row naming it", c.name, f.Name, v, got)
			}
		})
		if n < 20 {
			t.Fatalf("non-vacuity: %s has only %d recorded flags", c.name, n)
		}
	}
}

// A flag left at its default, or set to it, records nothing: the default is part of what the
// scenario and the build already state.
func TestResultFlags_ADefaultValueRecordsNothing(t *testing.T) {
	fs := pflag.NewFlagSet("run", pflag.ContinueOnError)
	fs.AddFlag(cloneFlag(t, runCmd.Flags().Lookup("timeout")))
	if err := fs.Set("timeout", runCmd.Flags().Lookup("timeout").DefValue); err != nil {
		t.Fatal(err)
	}
	if got, err := flagOverrides("run", fs); err != nil || len(got) != 0 {
		t.Errorf("--timeout at its default recorded %+v (%v)", got, err)
	}
}

// A file flag is recorded by the file's sha256, never its path, and a file that cannot be read
// is an error naming the flag.
func TestResultFlags_AFileFlagIsPinnedBySHA256(t *testing.T) {
	dir := t.TempDir()
	spec := filepath.Join(dir, "spec.yaml")
	if err := os.WriteFile(spec, []byte("version: \"2\"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	fs := pflag.NewFlagSet("run", pflag.ContinueOnError)
	fs.AddFlag(cloneFlag(t, runCmd.Flags().Lookup("workload-spec")))
	if err := fs.Set("workload-spec", spec); err != nil {
		t.Fatal(err)
	}
	got, err := flagOverrides("run", fs)
	if err != nil || len(got) != 1 || got[0].Run != "sha256:"+bytesDigest([]byte("version: \"2\"\n")) {
		t.Errorf("--workload-spec recorded %+v (%v), want its sha256", got, err)
	}
	if strings.Contains(got[0].Run, dir) {
		t.Errorf("the recorded value carries the host path: %q", got[0].Run)
	}
	if err := fs.Set("workload-spec", filepath.Join(dir, "absent.yaml")); err != nil {
		t.Fatal(err)
	}
	if _, err := flagOverrides("run", fs); err == nil || !strings.Contains(err.Error(), "--workload-spec") {
		t.Errorf("an unreadable --workload-spec was not refused naming the flag: %v", err)
	}
}

// The reviewer's cases through the real CLI: each flag changes the metrics and changes the
// Result's overrides and name, so two documents with the same input, overrides and revisions
// describe the same simulation (INV-6).
func TestResultFlags_SimulationAffectingFlagsChangeTheDocument(t *testing.T) {
	base, stderr, err := runKernelCLI(t, resultRunArgs()...)
	if err != nil {
		t.Fatalf("baseline: %v\n%s", err, lastLines(stderr, 3))
	}
	b := parseResult(t, base)
	for _, extra := range [][]string{
		{"--timeout", "2"},
		{"--prefix-tokens", "512"},
		{"--gateway-latency", "5000"},
		{"--gateway-latency-per-1k-tokens", "1850"},
		{"--output-tokens", "64", "--output-tokens-max", "128", "--output-tokens-stdev", "16"},
		{"--num-instances", "2"},
	} {
		out, stderr, err := runKernelCLI(t, resultRunArgs(extra...)...)
		if err != nil {
			t.Fatalf("%v: %v\n%s", extra, err, lastLines(stderr, 3))
		}
		r := parseResult(t, out)
		if jsonEqual(t, r.Metrics, b.Metrics) {
			t.Fatalf("non-vacuity: %v left the metrics unchanged", extra)
		}
		if jsonEqual(t, r.Overrides, b.Overrides) || r.Name == b.Name {
			t.Errorf("%v changed the metrics but not the overrides (%+v) and name (%q)", extra, r.Overrides, r.Name)
		}
	}
}

// cloneFlag is a copy of f with a fresh value of the same type, so setting it leaves the
// command's own flag untouched.
func cloneFlag(t *testing.T, f *pflag.Flag) *pflag.Flag {
	t.Helper()
	fs := pflag.NewFlagSet("clone", pflag.ContinueOnError)
	switch f.Value.Type() {
	case "int":
		fs.Int(f.Name, 0, "")
	case "int64":
		fs.Int64(f.Name, 0, "")
	case "float64":
		fs.Float64(f.Name, 0, "")
	case "bool":
		fs.Bool(f.Name, false, "")
	case "duration":
		fs.Duration(f.Name, 0, "")
	case "string":
		fs.String(f.Name, "", "")
	default: // optionalBool and other custom values parse as a bool or a string
		fs.String(f.Name, "", "")
	}
	c := fs.Lookup(f.Name)
	if err := c.Value.Set(f.DefValue); err != nil && f.DefValue != "" {
		t.Fatalf("--%s: default %q: %v", f.Name, f.DefValue, err)
	}
	c.DefValue = f.DefValue
	c.Changed = false
	return c
}

// otherValue is a value for f that differs from its default.
func otherValue(t *testing.T, f *pflag.Flag) string {
	t.Helper()
	if resultFlagFiles[f.Name] {
		p := filepath.Join(t.TempDir(), f.Name)
		if err := os.WriteFile(p, []byte(f.Name), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	switch f.Value.Type() {
	case "int", "int64":
		if f.DefValue == "7" {
			return "8"
		}
		return "7"
	case "float64":
		if f.DefValue == "0.5" {
			return "0.25"
		}
		return "0.5"
	case "bool":
		if f.DefValue == "true" {
			return "false"
		}
		return "true"
	case "duration":
		return "7s"
	}
	if f.DefValue == "x" {
		return "y"
	}
	return "x"
}

// SIM-10 (#2062): a flag that simulates nothing but writes a section of the Result -- the
// saturation section, the engine's server series, the router's fitness score and trace
// summary -- changes the document, so it is recorded: its section differs from the baseline,
// and so do the overrides and the name. A flag that is exempt changes no byte of the
// document outside runtime and the artifact paths (--counterfactual-k, --lazy-generation,
// --log, --view). Removing a flag's row from resultFlagsExempt is what makes the first half
// pass; adding one of these flags back to it makes this test fail.
func TestResultFlags_ReportOnlyFlagsAreRecordedAndExemptFlagsChangeNothing(t *testing.T) {
	base, stderr, err := runKernelCLI(t, resultRunArgs()...)
	if err != nil {
		t.Fatalf("baseline: %v\n%s", err, lastLines(stderr, 3))
	}
	b := parseResult(t, base)
	for _, tc := range []struct {
		flags   []string
		section string
	}{
		{[]string{"--detectors", "settle"}, "saturation"},
		{[]string{"--server-series-interval-s", "1"}, "engine"},
		{[]string{"--fitness-weights", "throughput:1"}, "router"},
		{[]string{"--trace-level", "decisions", "--summarize-trace"}, "router"},
	} {
		out, stderr, err := runKernelCLI(t, resultRunArgs(tc.flags...)...)
		if err != nil {
			t.Fatalf("%v: %v\n%s", tc.flags, err, lastLines(stderr, 3))
		}
		r := parseResult(t, out)
		// The report sections sit under reports in schema 2.
		was, _ := resultValue(resultDoc(t, base), "reports."+tc.section)
		now, _ := resultValue(resultDoc(t, out), "reports."+tc.section)
		if jsonEqual(t, was, now) {
			t.Fatalf("non-vacuity: %v left the %s section unchanged", tc.flags, tc.section)
		}
		// The frame document records it (the observations are its fields), with the option as
		// the source, and the name tells the run apart from the baseline.
		if tc.flags[0] != "--fitness-weights" {
			if jsonEqual(t, r.Input.FrameDocument, b.Input.FrameDocument) || r.Name == b.Name ||
				!resolvedFromOption(r, tc.flags[0]) {
				t.Errorf("%v changed the %s section but not the frame record (%+v) or the name (%q): SIM-10",
					tc.flags, tc.section, r.Input.FrameDocument, r.Name)
			}
		} else if jsonEqual(t, r.Overrides, b.Overrides) || r.Name == b.Name {
			t.Errorf("%v changed the %s section but not the overrides (%+v) and name (%q): SIM-10",
				tc.flags, tc.section, r.Overrides, r.Name)
		}
	}
	// Each exempt flag is added to a baseline that already has every flag it needs.
	decisions, stderr, err := runKernelCLI(t, resultRunArgs("--trace-level", "decisions", "--summarize-trace")...)
	if err != nil {
		t.Fatalf("--trace-level decisions: %v\n%s", err, lastLines(stderr, 3))
	}
	for _, tc := range []struct {
		base  string
		flags []string
	}{
		{decisions, []string{"--trace-level", "decisions", "--summarize-trace", "--counterfactual-k", "2"}},
		{base, []string{"--log", "info"}},
		{base, []string{"--view", "summary"}},
	} {
		out, stderr, err := runKernelCLI(t, resultRunArgs(tc.flags...)...)
		if err != nil {
			t.Fatalf("%v: %v\n%s", tc.flags, err, lastLines(stderr, 3))
		}
		// --counterfactual-k is a frame observation: the frame record states it, and nothing
		// else in the document moves.
		if a, c := withoutFrameRecord(t, tc.base), withoutFrameRecord(t, out); a != c {
			t.Errorf("exempt %v changed the Result: %s", tc.flags, firstDiff(a, c))
		}
	}
}

// SIM-10 (#2054): every flag of run and replay is recorded in input.options or listed in
// optionsExcluded with its reason, and a recorded file flag is pinned by sha256, never its path.
func TestResultFlags_EveryFlagIsAnInputOptionOrExcluded(t *testing.T) {
	for _, c := range []struct {
		name string
		fs   *pflag.FlagSet
	}{{"run", runCmd.Flags()}, {"replay", replayCmd.Flags()}} {
		n := 0
		c.fs.VisitAll(func(f *pflag.Flag) {
			if why, ok := optionsExcluded[f.Name]; ok {
				if strings.TrimSpace(why) == "" {
					t.Errorf("%s: --%s is excluded with no reason", c.name, f.Name)
				}
				return
			}
			if optionFileFlags[f.Name] {
				return // needs a file; TestResultFlags_AFileFlagIsPinnedBySHA256 covers the digest
			}
			n++
			fs := pflag.NewFlagSet(c.name, pflag.ContinueOnError)
			fs.AddFlag(cloneFlag(t, f))
			v := otherValue(t, f)
			if err := fs.Set(f.Name, v); err != nil {
				t.Errorf("%s: --%s=%s: %v", c.name, f.Name, v, err)
				return
			}
			got, err := inputOptions(c.name, fs)
			if err != nil || len(got) != 1 || got[0].Name != f.Name || got[0].Source != result.OptionCommandLine || got[0].Value == "" {
				t.Errorf("%s: setting --%s=%s records %+v (%v), want one option naming it", c.name, f.Name, v, got, err)
			}
		})
		if n < 20 {
			t.Fatalf("non-vacuity: %s records only %d options", c.name, n)
		}
	}
	for name := range optionsExcluded {
		if runCmd.Flags().Lookup(name) == nil && replayCmd.Flags().Lookup(name) == nil && name != "help" {
			t.Errorf("--%s is excluded but no command has it (stale entry)", name)
		}
	}
}

// resolvedFromOption reports whether the Result's resolved inputs name the option as the source
// of some field.
func resolvedFromOption(r *result.Result, option string) bool {
	for _, in := range r.Input.Resolved {
		if in.Source.Kind == result.SourceCommandLine && "--"+in.Source.Flag == option {
			return true
		}
	}
	return false
}

// withoutFrameRecord is stdout without the runtime block and without the frame record
// (input.frame_document and input.resolved): the parts of the document that say how the run was
// stated, which a flag that simulates and reports nothing still changes.
func withoutFrameRecord(t *testing.T, stdout string) string {
	t.Helper()
	r := parseResult(t, stdout)
	r.Runtime, r.Input.FrameDocument, r.Input.Resolved = nil, nil, nil
	data, err := result.Marshal(r, result.FormatJSON)
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}
