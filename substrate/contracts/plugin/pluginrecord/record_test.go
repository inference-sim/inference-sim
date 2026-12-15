package pluginrecord_test

import (
	"errors"
	"math/rand"
	"reflect"
	"runtime/debug"
	"slices"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginrecord"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result/pluginrec"
	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"
)

const (
	blisPath   = "github.com/inference-sim/inference-sim"
	pluginPath = "example.com/scaler"
	digest     = "1111111111111111111111111111111111111111111111111111111111111111"
)

var cite = []coefficient.Source{{Kind: vocab.SourceModel, Cite: "evidence/latency.md", Role: vocab.RolePrimary}}

// hpa0 is a plugin of a seam that is not the control-loop seam; loop0 is a control loop.
var (
	hpa0  = plugin.InstanceID{Seam: "scalers", Name: "hpa", Position: 0}
	loop0 = plugin.InstanceID{Seam: "control_loops", Name: "hpa", Position: 0}
)

// pluginBinary is the build information of a plugin binary: the plugin's own module is the
// main module at a tag, and BLIS and the router fork are dependencies.
func pluginBinary() *debug.BuildInfo {
	return &debug.BuildInfo{
		Main: debug.Module{Path: pluginPath, Version: "v1.2.0"},
		Deps: []*debug.Module{
			{Path: "example.com/helpers", Version: "v0.3.0"},
			{Path: blisPath, Version: "v0.26.0"},
			{Path: "github.com/llm-d/llm-d-router", Version: "v1.0.0", Replace: &debug.Module{Path: "github.com/inference-sim/llm-d-router", Version: "v1.0.0-blis.6"}},
		},
	}
}

// build is a Build over info whose digest counts its calls.
func build(info *debug.BuildInfo, calls *int) pluginrecord.Build {
	return pluginrecord.Build{Info: info, ExecutableSHA256: func() (string, error) { *calls++; return digest, nil }}
}

func resolved(id plugin.InstanceID, setting, value string, kind result.SourceKind) pluginconfig.Resolved {
	field := id.Seam + ".plugins[" + string(rune('0'+id.Position)) + "].settings." + setting
	return pluginconfig.Resolved{ID: id, Canonical: []byte(setting + ": " + value + "\n"), Inputs: []result.ResolvedInput{{
		Field: "scenario." + field, Value: value, Source: result.InputSource{Kind: kind, Document: "scenario", Field: field}}}}
}

func hosted(id plugin.InstanceID, pkg string) pluginrecord.Hosted {
	return pluginrecord.Hosted{ID: id, Package: pkg, Settings: resolved(id, "target", "0.8", result.SourceDocument),
		Evidence: pluginrecord.Evidence{
			Parameters: []pluginrec.Parameter{{Name: "scale_up_latency", Value: 30, Units: "s", Method: vocab.MethodMeasured, Sources: slices.Clone(cite)}},
			Status: &pluginrec.Evidence{Status: pluginrec.EvidenceVerified, Sources: slices.Clone(cite),
				Strength: pluginrec.Strength{Coverage: "every decision of the replay corpus", Cases: 1457, Sampling: pluginrec.SamplingExhaustive, Bound: "exact"}},
		}}
}

func start(t *testing.T, b pluginrecord.Build, hs ...pluginrecord.Hosted) *pluginrecord.Record {
	t.Helper()
	rec, err := pluginrecord.Start(b, hs)
	if err != nil {
		t.Fatal(err)
	}
	return rec
}

// attached is the record rec puts in a Result with metrics and a kernel report.
func attached(t *testing.T, rec *pluginrecord.Record) *result.Result {
	t.Helper()
	r := &result.Result{Metrics: map[string]result.Figure{"ttft_mean_ms": {}}, Reports: result.Reports{Kernel: map[string]any{"decode": 1}}}
	if err := rec.Attach(r); err != nil {
		t.Fatal(err)
	}
	return r
}

// No plugin instance: no record, and Attach leaves the Result as it was.
func TestStart_NoInstanceIsNoRecord(t *testing.T) {
	rec, err := pluginrecord.Start(pluginrecord.Build{}, nil)
	if err != nil || rec != nil {
		t.Fatalf("Start(no instance) = %v, %v; want no record", rec, err)
	}
	r := &result.Result{Name: "x"}
	if err := rec.Attach(r); err != nil || r.Plugins != nil {
		t.Errorf("a nil record attached %+v (%v)", r.Plugins, err)
	}
}

// In a plugin binary BLIS is a dependency: its version is its own module entry's, the main
// module is recorded as the main module, and the plugin's module is the one that holds its
// factory's package (the longest module path containing it), with its version.
func TestStart_VersionsComeFromTheBuildInformation(t *testing.T) {
	calls := 0
	h := hosted(hpa0, pluginPath+"/hpa")
	other := hosted(plugin.InstanceID{Seam: "scalers", Name: "helper", Position: 1}, "example.com/helpers/loop")
	rec := start(t, build(pluginBinary(), &calls), other, h)
	pl := attached(t, rec).Plugins
	want := pluginrec.Build{
		Main:            pluginrec.Module{Path: pluginPath, Version: "v1.2.0"},
		BLIS:            pluginrec.Module{Path: blisPath, Version: "v0.26.0"},
		Reproducibility: pluginrec.Reproducibility{Status: pluginrec.Reproducible},
	}
	if !reflect.DeepEqual(pl.Build, want) {
		t.Errorf("build\n got %+v\nwant %+v", pl.Build, want)
	}
	if calls != 0 {
		t.Errorf("a reproducible build read its executable's digest %d times", calls)
	}
	if len(pl.Instances) != 2 || pl.Instances[0].ID != "scalers/hpa#0" || pl.Instances[1].ID != "scalers/helper#1" {
		t.Fatalf("instances are sorted by seam and position: %+v", pl.Instances)
	}
	if m := pl.Instances[0].Module; m != (pluginrec.Module{Path: pluginPath, Version: "v1.2.0"}) {
		t.Errorf("hpa's module = %+v", m)
	}
	if m := pl.Instances[1].Module; m != (pluginrec.Module{Path: "example.com/helpers", Version: "v0.3.0"}) {
		t.Errorf("helper's module = %+v", m)
	}
	in := pl.Instances[0]
	if in.Settings.Canonical != "target: 0.8\n" || len(in.Settings.Resolved) != 1 || in.Settings.Resolved[0].Source.Kind != pluginrec.SourceDocument {
		t.Errorf("settings = %+v", in.Settings)
	}
	if len(in.Parameters) != 1 || in.Evidence == nil || in.Evidence.Status != pluginrec.EvidenceVerified {
		t.Errorf("parameters and evidence = %+v, %+v", in.Parameters, in.Evidence)
	}
}

// BLIS as the main module (stock blis, or a binary built in BLIS's module) is both the main
// module and BLIS's entry; a factory of the main package is the main module's.
func TestStart_BLISAsTheMainModule(t *testing.T) {
	info := &debug.BuildInfo{Main: debug.Module{Path: blisPath, Version: "v0.26.0"}}
	calls := 0
	pl := attached(t, start(t, build(info, &calls), hosted(hpa0, blisPath+"/sim/plugins/hpa"))).Plugins
	if pl.Build.Main != pl.Build.BLIS || pl.Build.BLIS.Path != blisPath || pl.Instances[0].Module.Path != blisPath {
		t.Errorf("build %+v, module %+v", pl.Build, pl.Instances[0].Module)
	}
	plugBin := pluginBinary()
	pl = attached(t, start(t, build(plugBin, &calls), hosted(hpa0, "main"))).Plugins
	if pl.Instances[0].Module.Path != pluginPath {
		t.Errorf("a main-package factory's module = %+v, want the main module", pl.Instances[0].Module)
	}
}

// BLISModule reads BLIS's entry whether it is the main module or a dependency, and
// ModuleOf takes the longest module path that holds the package, at a path boundary.
func TestModuleOf(t *testing.T) {
	info := pluginBinary()
	info.Deps = append(info.Deps, &debug.Module{Path: "example.com/helpers/v2", Version: "v2.0.0"})
	for pkg, want := range map[string]string{
		pluginPath:                        pluginPath,
		pluginPath + "/hpa":               pluginPath,
		"example.com/helpers/v2/loop":     "example.com/helpers/v2",
		"example.com/helpers/loop":        "example.com/helpers",
		blisPath + "/substrate/contracts": blisPath,
		"main":                            pluginPath,
	} {
		if m, ok := pluginrecord.ModuleOf(info, pkg); !ok || m.Path != want {
			t.Errorf("ModuleOf(%q) = %q, %v; want %q", pkg, m.Path, ok, want)
		}
	}
	for _, pkg := range []string{"example.com/scalerx", "example.com", ""} {
		if m, ok := pluginrecord.ModuleOf(info, pkg); ok {
			t.Errorf("ModuleOf(%q) = %q; want none", pkg, m.Path)
		}
	}
	if m, ok := pluginrecord.BLISModule(info); !ok || m.Version != "v0.26.0" {
		t.Errorf("BLISModule of a plugin binary = %+v, %v", m, ok)
	}
	if m, ok := pluginrecord.BLISModule(&debug.BuildInfo{Main: debug.Module{Path: blisPath, Version: "(devel)"}}); !ok || m.Version != "(devel)" {
		t.Errorf("BLISModule of stock blis = %+v, %v", m, ok)
	}
}

// A dirty tree, an unversioned module and a local replacement each make the build
// not_reproducible, with the reason and the module, and the executable's sha256; a local
// replacement's directory is never recorded.
func TestStart_NotReproducibleBuilds(t *testing.T) {
	type reason = pluginrec.ReproducibilityReason
	for name, c := range map[string]struct {
		edit func(*debug.BuildInfo)
		want []reason
	}{
		"a dirty tree": {func(i *debug.BuildInfo) {
			i.Settings = []debug.BuildSetting{{Key: "vcs.modified", Value: "true"}}
		}, []reason{{Reason: pluginrec.ReasonDirtyTree, Module: pluginPath}}},
		"a dirty pseudo-version": {func(i *debug.BuildInfo) {
			i.Main.Version = "v1.2.1-0.20261211000000-abcdefabcdef+dirty"
		}, []reason{{Reason: pluginrec.ReasonDirtyTree, Module: pluginPath}}},
		"an unversioned main module": {func(i *debug.BuildInfo) {
			i.Main.Version = "(devel)"
		}, []reason{{Reason: pluginrec.ReasonUnversionedModule, Module: pluginPath}}},
		"a local replacement of BLIS": {func(i *debug.BuildInfo) {
			i.Deps[1].Replace = &debug.Module{Path: "../inference-sim"}
		}, []reason{{Reason: pluginrec.ReasonLocalReplacement, Module: blisPath}}},
		"a local replacement as build information states it": {func(i *debug.BuildInfo) {
			i.Deps[1].Replace = &debug.Module{Path: "/home/me/inference-sim", Version: "(devel)"}
		}, []reason{{Reason: pluginrec.ReasonLocalReplacement, Module: blisPath}}},
		"an unversioned dependency the record does not name, as a Go workspace links it": {func(i *debug.BuildInfo) {
			i.Deps[0].Version = "(devel)"
		}, []reason{{Reason: pluginrec.ReasonUnversionedModule, Module: "example.com/helpers"}}},
		"a dependency with no version": {func(i *debug.BuildInfo) {
			i.Deps[0].Version = ""
		}, []reason{{Reason: pluginrec.ReasonUnversionedModule, Module: "example.com/helpers"}}},
		"a local replacement of a module the record does not name": {func(i *debug.BuildInfo) {
			i.Deps = append(i.Deps, &debug.Module{Path: "example.com/unrelated", Version: "v1.0.0", Replace: &debug.Module{Path: "/tmp/x"}})
		}, []reason{{Reason: pluginrec.ReasonLocalReplacement, Module: "example.com/unrelated"}}},
		"all of them, sorted": {func(i *debug.BuildInfo) {
			i.Main.Version = "(devel)"
			i.Settings = []debug.BuildSetting{{Key: "vcs.modified", Value: "true"}}
			i.Deps[1].Replace = &debug.Module{Path: "../inference-sim"}
		}, []reason{{Reason: pluginrec.ReasonDirtyTree, Module: pluginPath}, {Reason: pluginrec.ReasonLocalReplacement, Module: blisPath},
			{Reason: pluginrec.ReasonUnversionedModule, Module: pluginPath}}},
	} {
		t.Run(name, func(t *testing.T) {
			info := pluginBinary()
			c.edit(info)
			calls := 0
			r := attached(t, start(t, build(info, &calls), hosted(hpa0, pluginPath+"/hpa")))
			got := r.Plugins.Build.Reproducibility
			want := pluginrec.Reproducibility{Status: pluginrec.NotReproducible, Reasons: c.want, ExecutableSHA256: digest}
			if !reflect.DeepEqual(got, want) {
				t.Errorf("reproducibility\n got %+v\nwant %+v", got, want)
			}
			if calls != 1 {
				t.Errorf("the digest was read %d times, want once", calls)
			}
			b, err := result.Marshal(r, result.FormatJSON)
			if err != nil {
				t.Fatal(err)
			}
			if strings.Contains(string(b), "../inference-sim") || strings.Contains(string(b), "/tmp/x") || strings.Contains(string(b), "/home/me") {
				t.Errorf("a local replacement's directory is in the Result:\n%s", b)
			}
		})
	}
}

// Start refuses, at start-up: no build information, a factory package no module holds, an
// instance given twice, settings of another instance, a setting with no source, a parameter
// the coefficient rule rejects or that cites no source, evidence outside the vocabulary, and a
// not_reproducible build whose digest cannot be read.
func TestStart_Refusals(t *testing.T) {
	for name, c := range map[string]struct {
		b    func() pluginrecord.Build
		hs   func() []pluginrecord.Hosted
		want string
	}{
		"no build information": {func() pluginrecord.Build { return pluginrecord.Build{} }, nil, "no module build information"},
		"a file-list build": {func() pluginrecord.Build {
			// go build main.go: no main module, though BLIS's packages are listed as a dependency.
			return pluginrecord.Build{Info: &debug.BuildInfo{Deps: []*debug.Module{{Path: blisPath, Version: "(devel)"}}}}
		}, nil, "build it as a Go module"},
		"BLIS in no module": {func() pluginrecord.Build {
			return pluginrecord.Build{Info: &debug.BuildInfo{Main: debug.Module{Path: pluginPath, Version: "v1.0.0"}}}
		}, nil, "BLIS's"},
		"a package no module holds": {nil, func() []pluginrecord.Hosted { return []pluginrecord.Hosted{hosted(hpa0, "example.org/x")} }, `no module holding its factory's package "example.org/x"`},
		"an instance twice": {nil, func() []pluginrecord.Hosted {
			return []pluginrecord.Hosted{hosted(hpa0, pluginPath), hosted(hpa0, pluginPath)}
		}, "given twice"},
		"settings of another instance": {nil, func() []pluginrecord.Hosted {
			h := hosted(hpa0, pluginPath)
			h.Settings.ID.Position = 3
			return []pluginrecord.Hosted{h}
		}, "its settings are those of scalers/hpa#3"},
		"a setting with no source": {nil, func() []pluginrecord.Hosted {
			h := hosted(hpa0, pluginPath)
			h.Settings.Inputs[0].Source = result.InputSource{}
			return []pluginrecord.Hosted{h}
		}, "has no source"},
		"a parameter the coefficient rule rejects": {nil, func() []pluginrecord.Hosted {
			h := hosted(hpa0, pluginPath)
			h.Evidence.Parameters[0].Method = vocab.MethodAssumed
			return []pluginrecord.Hosted{h}
		}, `method "assumed" requires a rationale`},
		"a parameter with no source": {nil, func() []pluginrecord.Hosted {
			h := hosted(hpa0, pluginPath)
			h.Evidence.Parameters[0].Sources = nil
			return []pluginrecord.Hosted{h}
		}, "cites at least one source, whatever its method"},
		"an evidence status outside the vocabulary": {nil, func() []pluginrecord.Hosted {
			h := hosted(hpa0, pluginPath)
			h.Evidence.Status.Status = "verified, not validated"
			return []pluginrecord.Hosted{h}
		}, "evidence.status"},
		"an unreadable digest": {func() pluginrecord.Build {
			info := pluginBinary()
			info.Main.Version = "(devel)"
			return pluginrecord.Build{Info: info, ExecutableSHA256: func() (string, error) { return "", errors.New("gone") }}
		}, nil, "gone"},
	} {
		t.Run(name, func(t *testing.T) {
			b := pluginrecord.Build{Info: pluginBinary()}
			if c.b != nil {
				b = c.b()
			}
			hs := []pluginrecord.Hosted{hosted(hpa0, pluginPath)}
			if c.hs != nil {
				hs = c.hs()
			}
			rec, err := pluginrecord.Start(b, hs)
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Errorf("Start = %v, %v; want an error containing %q", rec, err, c.want)
			}
		})
	}
}

// Start keeps its own copy of what the caller hands it: changing the caller's evidence (its
// status, strength and sources, and a parameter's sources) or settings after Start changes
// neither the record nor its validity.
func TestStart_TheRecordIsItsOwnCopy(t *testing.T) {
	calls := 0
	h := hosted(hpa0, pluginPath)
	rec := start(t, build(pluginBinary(), &calls), h)
	want := attached(t, start(t, build(pluginBinary(), &calls), hosted(hpa0, pluginPath))).Plugins
	h.Evidence.Status.Status = "G2"
	h.Evidence.Status.Strength.Cases = 0
	h.Evidence.Status.Sources[0].Cite = ""
	h.Evidence.Parameters[0].Sources[0].Cite = ""
	h.Evidence.Parameters[0].Value = 0
	h.Settings.Inputs[0].Source.Kind = ""
	got := attached(t, rec).Plugins
	if !reflect.DeepEqual(got, want) {
		t.Errorf("the record changed with the caller's values:\n got %+v\nwant %+v", got.Instances[0], want.Instances[0])
	}
}

// An instance that acted is a dependency of every simulated section the Result states, and one
// that did not act of none; the Result's validator accepts the record.
func TestAttach_TheConservativeDependencyRule(t *testing.T) {
	calls := 0
	idle := plugin.InstanceID{Seam: "scalers", Name: "idle", Position: 1}
	rec := start(t, build(pluginBinary(), &calls), hosted(hpa0, pluginPath), hosted(idle, pluginPath))
	if err := rec.Acted(hpa0); err != nil {
		t.Fatal(err)
	}
	if err := rec.Acted(hpa0); err != nil {
		t.Fatalf("a second Acted: %v", err)
	}
	r := attached(t, rec)
	want := map[string][]string{}
	for _, s := range []string{"window", "metrics", "requests", "reports.kernel"} {
		want[s] = []string{"scalers/hpa#0"}
	}
	if !reflect.DeepEqual(r.Plugins.Sections, want) {
		t.Errorf("sections\n got %v\nwant %v", r.Plugins.Sections, want)
	}
	if !r.Plugins.Instances[0].Acted || r.Plugins.Instances[1].Acted {
		t.Errorf("acted = %v, %v", r.Plugins.Instances[0].Acted, r.Plugins.Instances[1].Acted)
	}
	for _, p := range r.Validate().Errors() {
		if strings.HasPrefix(p.Path, "plugins") {
			t.Errorf("the Result refuses the record: %s", p)
		}
	}
	// No instance acted: no section depends on a plugin.
	r = attached(t, start(t, build(pluginBinary(), &calls), hosted(hpa0, pluginPath)))
	if r.Plugins.Sections != nil {
		t.Errorf("no instance acted, yet sections = %v", r.Plugins.Sections)
	}
}

// Acted refuses an instance the record does not hold and a call after Attach; Attach refuses
// a second call and a Result that already holds a record.
func TestRecorder_Refusals(t *testing.T) {
	calls := 0
	rec := start(t, build(pluginBinary(), &calls), hosted(hpa0, pluginPath))
	if err := rec.Acted(plugin.InstanceID{Seam: "scalers", Name: "hpa", Position: 1}); err == nil {
		t.Error("Acted on an instance the run does not have")
	}
	if err := rec.Attach(&result.Result{Plugins: &pluginrec.Record{}}); err == nil {
		t.Error("Attach to a Result that already has a record")
	}
	attached(t, rec)
	if err := rec.Acted(hpa0); err == nil {
		t.Error("Acted after Attach")
	}
	if err := rec.Attach(&result.Result{}); err == nil {
		t.Error("a second Attach")
	}
	var none *pluginrecord.Record
	if err := none.Acted(hpa0); err == nil {
		t.Error("Acted on a run with no record")
	}
}

// A plugin built through the seam's registry and the configuration rule is read for the record
// through its guard: its factory's package, its resolved settings and its evidence (or none,
// for a plugin that does not implement Evidenced); a failing or panicking Evidence is a
// *plugin.CallError naming the instance and the call.
func TestHostedOf(t *testing.T) {
	s := plugin.NewSeam[loop, struct{}, struct{}, struct{}]("control_loops", nil)
	s.Register("evidenced", newEvidenced, struct{}{})
	s.Register("silent", newSilent, struct{}{})
	s.Register("failing", newFailing, struct{}{})
	s.Register("panicking", newPanicking, struct{}{})
	entries := []pluginconfig.Entry{
		{Seam: "control_loops", Position: 0, Name: "evidenced"}, {Seam: "control_loops", Position: 1, Name: "silent"},
		{Seam: "control_loops", Position: 2, Name: "failing"}, {Seam: "control_loops", Position: 3, Name: "panicking"},
	}
	built, err := pluginconfig.Build(s, entries, func(plugin.InstanceID) plugin.Streams {
		return plugin.StreamsFunc(func(string) *rand.Rand { return rand.New(rand.NewSource(1)) }) //nolint:gosec // a test stream
	}, struct{}{})
	if err != nil {
		t.Fatal(err)
	}
	const here = "github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginrecord_test"
	h, err := pluginrecord.HostedOf(built[0])
	if err != nil {
		t.Fatal(err)
	}
	if h.ID != built[0].ID() || h.Package != here || !reflect.DeepEqual(h.Settings, built[0].Resolved) ||
		len(h.Evidence.Parameters) != 1 || h.Evidence.Status == nil {
		t.Errorf("hosted = %+v", h)
	}
	// The evidence is the caller's copy.
	h.Evidence.Parameters[0].Sources[0].Cite = "changed"
	if again, _ := pluginrecord.HostedOf(built[0]); again.Evidence.Parameters[0].Sources[0].Cite != cite[0].Cite {
		t.Error("changing the hosted evidence changed the plugin's")
	}
	if h, err := pluginrecord.HostedOf(built[1]); err != nil || h.Evidence.Status != nil || h.Evidence.Parameters != nil {
		t.Errorf("a plugin without Evidenced: %+v, %v", h.Evidence, err)
	}
	for _, i := range []int{2, 3} {
		_, err := pluginrecord.HostedOf(built[i])
		var ce *plugin.CallError
		if !errors.As(err, &ce) || ce.Call != "Evidence" || ce.ID != built[i].ID() {
			t.Errorf("instance %d: err = %v, want a *plugin.CallError of the call Evidence", i, err)
		}
	}
	// The record of a test binary: BLIS is the main module and holds the factory's package.
	info, _ := debug.ReadBuildInfo()
	calls := 0
	// A control loop states its upstream (its host gives it) and verified or validated evidence.
	h.Upstream = &pluginrec.Upstream{Controller: "a test loop", Version: "v1"}
	h.Evidence.Status.Status = pluginrec.EvidenceVerified
	rec, err := pluginrecord.Start(build(info, &calls), []pluginrecord.Hosted{h})
	if err != nil {
		t.Fatal(err)
	}
	if pl := attached(t, rec).Plugins; pl.Instances[0].Module.Path != blisPath || pl.Build.BLIS.Path != blisPath {
		t.Errorf("a test binary's record: %+v", pl)
	}
}

type loop interface {
	plugin.Finisher[struct{}]
}

type silent struct{}

func (silent) Finish() (struct{}, error)             { return struct{}{}, nil }
func (silent) Settings() (plugin.Settings, error)    { return plugin.Settings{}, nil }
func newSilent(plugin.Build[struct{}]) (loop, error) { return silent{}, nil }

type evidenced struct {
	silent
	ev pluginrecord.Evidence
}

func (e *evidenced) Evidence() (pluginrecord.Evidence, error) { return e.ev, nil }

func newEvidenced(plugin.Build[struct{}]) (loop, error) {
	return &evidenced{ev: pluginrecord.Evidence{
		Parameters: []pluginrec.Parameter{{Name: "p", Value: 1, Units: "s", Method: vocab.MethodMeasured, Sources: []coefficient.Source{cite[0]}}},
		Status: &pluginrec.Evidence{Status: pluginrec.EvidenceConformant, Sources: []coefficient.Source{cite[0]},
			Strength: pluginrec.Strength{Coverage: "the seam's conformance suite", Cases: 3, Sampling: pluginrec.SamplingExhaustive, Bound: "every law holds"}},
	}}, nil
}

type failing struct{ silent }

func (failing) Evidence() (pluginrecord.Evidence, error) {
	return pluginrecord.Evidence{}, errors.New("no evidence today")
}
func newFailing(plugin.Build[struct{}]) (loop, error) { return failing{}, nil }

type panicking struct{ silent }

func (panicking) Evidence() (pluginrecord.Evidence, error) { panic("boom") }
func newPanicking(plugin.Build[struct{}]) (loop, error)    { return panicking{}, nil }

// A control loop's host gives its upstream controller, and the record states it with the status
// the loop's evidence gives in the list of control loops' terms (#2826 H4): verified evidence
// gives verified, not validated; validated evidence gives validated. A plugin with no upstream
// given has no control_loop, as before.
func TestStart_AControlLoopIsRecordedWithItsUpstreamAndStatus(t *testing.T) {
	up := pluginrec.Upstream{Controller: "Kubernetes HorizontalPodAutoscaler", Version: "v1.32.0"}
	for ev, want := range map[pluginrec.EvidenceStatus]pluginrec.ControlLoopStatus{
		pluginrec.EvidenceVerified: "verified, not validated", pluginrec.EvidenceValidated: "validated",
	} {
		h := hosted(loop0, pluginPath+"/hpa")
		h.Evidence.Status.Status = ev
		h.Upstream = &up
		in := attached(t, start(t, build(pluginBinary(), new(int)), h)).Plugins.Instances[0]
		if in.ControlLoop == nil || in.ControlLoop.Upstream != up || in.ControlLoop.Status != want {
			t.Errorf("%s evidence: control_loop %+v, want %+v with status %q", ev, in.ControlLoop, up, want)
		}
	}
	if in := attached(t, start(t, build(pluginBinary(), new(int)), hosted(hpa0, pluginPath+"/hpa"))).Plugins.Instances[0]; in.ControlLoop != nil {
		t.Errorf("a plugin given no upstream is recorded as a control loop: %+v", in.ControlLoop)
	}
}

// A control loop whose evidence gives it no status, none or conformant, or that names no
// upstream controller or version, is refused at start-up, naming the loop (SIM-14).
func TestStart_RefusesAControlLoopWithoutItsStatusOrUpstream(t *testing.T) {
	for name, c := range map[string]struct {
		edit func(h *pluginrecord.Hosted)
		want string
	}{
		"no evidence":         {func(h *pluginrecord.Hosted) { h.Evidence.Status = nil }, "control loop control_loops/hpa#0 states no evidence"},
		"conformant evidence": {func(h *pluginrecord.Hosted) { h.Evidence.Status.Status = pluginrec.EvidenceConformant }, `control loop control_loops/hpa#0 states "conformant" evidence`},
		"no controller":       {func(h *pluginrecord.Hosted) { h.Upstream.Controller = "" }, "control loop control_loops/hpa#0 names the upstream controller"},
		"no version":          {func(h *pluginrecord.Hosted) { h.Upstream.Version = "" }, "control loop control_loops/hpa#0 names the version"},
	} {
		t.Run(name, func(t *testing.T) {
			h := hosted(loop0, pluginPath+"/hpa")
			h.Upstream = &pluginrec.Upstream{Controller: "Kubernetes HorizontalPodAutoscaler", Version: "v1.32.0"}
			c.edit(&h)
			if _, err := pluginrecord.Start(build(pluginBinary(), new(int)), []pluginrecord.Hosted{h}); err == nil || !strings.Contains(err.Error(), c.want) {
				t.Errorf("err %v, want one containing %q", err, c.want)
			}
		})
	}
}
