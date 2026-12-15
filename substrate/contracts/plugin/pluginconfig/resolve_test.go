package pluginconfig_test

import (
	"math/rand"
	"reflect"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"

	validate "github.com/inference-sim/inference-sim/substrate/contracts/check"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
)

// scaler is a test plugin as a real one would be written: it decodes its settings strictly,
// fills in its defaults and reports every setting with its source.
type scaler struct {
	given    []byte
	resolved scalerSettings
	sources  []plugin.SettingSource
	finished bool
}

type scalerSettings struct {
	Target *float64       `yaml:"target"`
	Window *scalerWindow  `yaml:"window"`
	Labels map[string]any `yaml:"labels,omitempty"`
}

type scalerWindow struct {
	Seconds *int `yaml:"seconds"`
}

func (s *scaler) Finish() (struct{}, error) { s.finished = true; return struct{}{}, nil }

func (s *scaler) Settings() (plugin.Settings, error) {
	b, err := yaml.Marshal(s.resolved)
	if err != nil {
		return plugin.Settings{}, err
	}
	return plugin.Settings{Canonical: b, Sources: s.sources}, nil
}

type loop interface {
	plugin.Finisher[struct{}]
}

type seam = plugin.Seam[loop, struct{}, struct{}, struct{}]

func scalerFactory(b plugin.Build[struct{}]) (loop, error) {
	var set scalerSettings
	if len(b.Settings) > 0 {
		if err := validate.DecodeStrict(b.ID.String(), b.Settings, &set); err != nil {
			return nil, err
		}
	}
	s := &scaler{given: b.Settings}
	add := func(setting string, k plugin.SourceKind) {
		s.sources = append(s.sources, plugin.SettingSource{Setting: setting, Kind: k})
	}
	if set.Target == nil {
		t := 0.5
		set.Target = &t
		add("target", plugin.SourceSchemaDefault)
	} else {
		add("target", plugin.SourceDocument)
	}
	if set.Window == nil {
		set.Window = &scalerWindow{}
	}
	if set.Window.Seconds == nil {
		sec := 300 // the upstream controller's stabilization window
		set.Window.Seconds = &sec
		add("window.seconds", plugin.SourceUpstreamDefault)
	} else {
		add("window.seconds", plugin.SourceDocument)
	}
	if set.Labels != nil {
		add("labels", plugin.SourceDocument)
	}
	s.resolved = set
	return s, nil
}

// silent does not report its settings.
type silent struct{}

func (silent) Finish() (struct{}, error) { return struct{}{}, nil }

func newSeam() *seam {
	s := plugin.NewSeam[loop, struct{}, struct{}, struct{}]("control_loops", nil)
	s.Register("scaler", scalerFactory, struct{}{})
	s.Register("silent", func(plugin.Build[struct{}]) (loop, error) { return silent{}, nil }, struct{}{})
	return s
}

func streams(plugin.InstanceID) plugin.Streams {
	return plugin.StreamsFunc(func(string) *rand.Rand { return rand.New(rand.NewSource(1)) }) //nolint:gosec // a test stream
}

func entries(t *testing.T, list string) []pluginconfig.Entry {
	t.Helper()
	l, err := parse(t, head+"control_loops:\n  plugins:\n"+list)
	if err != nil {
		t.Fatal(err)
	}
	return l.Of("control_loops")
}

// The plugin gets its settings byte for byte; a default it fills in comes back with its
// source; the record is the canonical form and one resolved input per setting, sorted, in the
// Result's own form.
func TestBuild_RecordsCanonicalSettingsWithTheirSources(t *testing.T) {
	es := entries(t, "    - name: scaler\n      settings:\n        target: 0.80\n    - name: scaler\n")
	built, err := pluginconfig.Build(newSeam(), es, streams, struct{}{})
	if err != nil {
		t.Fatal(err)
	}
	if len(built) != 2 {
		t.Fatalf("built %d instances, want 2", len(built))
	}
	first := built[0]
	var got []byte
	if err := first.Call("inspect", func(p loop) error { got = p.(*scaler).given; return nil }); err != nil {
		t.Fatal(err)
	}
	if string(got) != "target: 0.80\n" {
		t.Errorf("the plugin got settings %q, want the entry's as written", got)
	}
	if first.ID().String() != "control_loops/scaler#0" || first.Resolved.ID != first.ID() {
		t.Errorf("IDs %s and %s, want control_loops/scaler#0", first.ID(), first.Resolved.ID)
	}
	if want := "target: 0.8\nwindow:\n    seconds: 300\n"; string(first.Resolved.Canonical) != want {
		t.Errorf("canonical %q, want %q", first.Resolved.Canonical, want)
	}
	want := []result.ResolvedInput{
		{Field: "scenario.control_loops.plugins[0].settings.target", Value: "0.8",
			Source: result.InputSource{Kind: result.SourceDocument, Document: "scenario", Field: "control_loops.plugins[0].settings.target"}},
		{Field: "scenario.control_loops.plugins[0].settings.window.seconds", Value: "300",
			Source: result.InputSource{Kind: result.SourceUpstreamDefault, Document: "scenario", Field: "control_loops.plugins[0].settings.window.seconds"}},
	}
	if !reflect.DeepEqual(first.Resolved.Inputs, want) {
		t.Errorf("inputs\n got %+v\nwant %+v", first.Resolved.Inputs, want)
	}
	second := built[1].Resolved.Inputs
	if len(second) != 2 || second[0].Source.Kind != result.SourceSchemaDefault || second[0].Value != "0.5" ||
		second[0].Field != "scenario.control_loops.plugins[1].settings.target" {
		t.Errorf("the second instance's plugin-filled target: got %+v", second)
	}
	// The record holds the Result's rule for resolved inputs (SIM-20).
	r := result.Result{}
	r.Input.Resolved = append(append([]result.ResolvedInput(nil), first.Resolved.Inputs...), second...)
	for _, p := range r.Validate().All() {
		if strings.Contains(p.Path, "input.resolved") {
			t.Errorf("the Result refuses the record: %s", p)
		}
	}
}

// A name the seam has not registered is refused, listing the registered ones, and naming the
// entry; so is a plugin that refuses its settings, a plugin that does not report them, and a
// seam with no block.
func TestBuild_Refusals(t *testing.T) {
	for name, c := range map[string]struct {
		list string
		want []string
	}{
		"unknown name":     {"    - name: scaler\n    - name: hap\n", []string{"control_loops.plugins[1]", "line 7", `no plugin "hap"`, "[scaler, silent]"}},
		"unknown setting":  {"    - name: scaler\n      settings:\n        targte: 1\n", []string{"control_loops.plugins[0]", "control_loops/scaler#0", "targte"}},
		"does not report":  {"    - name: silent\n", []string{"control_loops.plugins[0]", "control_loops/silent#0", "Settings", "plugin.Configured"}},
		"inexact a number": {"    - name: scaler\n      settings:\n        window: {seconds: 1.5}\n", []string{"control_loops/scaler#0", "1.5 is not an integer"}},
	} {
		_, err := pluginconfig.Build(newSeam(), entries(t, c.list), streams, struct{}{})
		if err == nil {
			t.Errorf("%s: want a refusal", name)
			continue
		}
		for _, w := range c.want {
			if !strings.Contains(err.Error(), w) {
				t.Errorf("%s: refusal %q does not say %q", name, err, w)
			}
		}
	}
	other := plugin.NewSeam[loop, struct{}, struct{}, struct{}]("kv_stores", nil)
	if _, err := pluginconfig.Build(other, nil, streams, struct{}{}); err == nil || !strings.Contains(err.Error(), "no block") {
		t.Errorf("a seam with no block: got %v", err)
	}
	es := entries(t, "    - name: scaler\n")
	es[0].Seam = "kv_stores"
	if _, err := pluginconfig.Build(newSeam(), es, streams, struct{}{}); err == nil || !strings.Contains(err.Error(), `seam "kv_stores"'s block`) {
		t.Errorf("an entry of another seam: got %v", err)
	}
}

func entry(settings string) pluginconfig.Entry {
	e := pluginconfig.Entry{Seam: "control_loops", Name: "p", Position: 0}
	if settings != "" {
		e.Settings = []byte(settings)
	}
	return e
}

func src(setting string, k plugin.SourceKind) plugin.SettingSource {
	return plugin.SettingSource{Setting: setting, Kind: k}
}

const doc, schema, upstream = plugin.SourceDocument, plugin.SourceSchemaDefault, plugin.SourceUpstreamDefault

// Resolve holds every report to the rule; each case breaks it once.
func TestResolve_Refusals(t *testing.T) {
	for name, c := range map[string]struct {
		given, canonical string
		sources          []plugin.SettingSource
		want             string
	}{
		"unknown kind":         {"a: 1\n", "a: 1\n", []plugin.SettingSource{src("a", "command_line")}, `source "command_line" is not one of`},
		"names nothing":        {"", "a: 1\n", []plugin.SettingSource{src("a", schema), src("b", schema)}, `"b" has a source but names no setting`},
		"empty name":           {"", "a: 1\n", []plugin.SettingSource{src("a", schema), src("", schema)}, `"" has a source but names no setting`},
		"two sources":          {"", "a: 1\n", []plugin.SettingSource{src("a", schema), src("a", upstream)}, "has two sources"},
		"nested sources":       {"", "w: {s: 1}\n", []plugin.SettingSource{src("w", schema), src("w.s", schema)}, "has two sources"},
		"no source":            {"", "a: 1\nw: {s: 1, t: 2}\n", []plugin.SettingSource{src("a", schema), src("w.s", schema)}, `["w.t"] have no source`},
		"document, not stated": {"", "a: 1\n", []plugin.SettingSource{src("a", doc)}, "sourced to the deployment, which does not state it"},
		"default, but stated":  {"a: 2\n", "a: 1\n", []plugin.SettingSource{src("a", schema)}, "sourced to a default (schema_default), but the deployment states it"},
		"stated, dropped":      {"a: 1\nb: 2\n", "a: 1\n", []plugin.SettingSource{src("a", doc)}, "states settings.b, which its canonical settings leave out"},
		"nested, dropped":      {"w: {s: 1, x: 2}\n", "w: {s: 1}\n", []plugin.SettingSource{src("w.s", doc)}, "states settings.w.x"},
		"not a mapping":        {"", "[1]\n", nil, "are not a YAML mapping"},
		"two documents":        {"", "a: 1\n---\nb: 2\n", nil, "more than one YAML document"},
		"key twice":            {"", "a: 1\na: 2\n", nil, "given twice"},
		"alias":                {"", "a: &x 1\nb: *x\n", nil, "alias *x"},
		"dotted key":           {"", "w:\n  a.b: 1\n", []plugin.SettingSource{src("w", schema)}, `"a.b" under "w" is not a plain name`},
		"partly stated":        {"w: {s: 5}\n", "w: {s: 5, unit: s}\n", []plugin.SettingSource{src("w", doc)}, `does not state "w.unit" under it`},
		"number key":           {"", "1: 1\n", nil, "is not a plain name"},
		"unparsable":           {"", "a: [\n", nil, "canonical settings"},
	} {
		_, err := pluginconfig.Resolve(entry(c.given), plugin.Settings{Canonical: []byte(c.canonical), Sources: c.sources})
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: got %v, want a refusal saying %q", name, err, c.want)
		}
	}
}

// A source may name a mapping, which is then one setting; a list or a mapping is recorded in
// YAML flow form; a plugin that takes no settings reports none.
func TestResolve_Values(t *testing.T) {
	r, err := pluginconfig.Resolve(entry("labels: {app: x, tier: web}\n"), plugin.Settings{
		Canonical: []byte("labels:\n  app: x # a comment\n  tier: web\nlevels: [3, 1]\nempty: {}\n"),
		Sources:   []plugin.SettingSource{src("levels", schema), src("labels", doc), src("empty", upstream)},
	})
	if err != nil {
		t.Fatal(err)
	}
	got := map[string]string{}
	for _, in := range r.Inputs {
		got[strings.TrimPrefix(in.Field, "scenario.control_loops.plugins[0].settings.")] = in.Value
	}
	want := map[string]string{"labels": "{app: x, tier: web}", "levels": "[3, 1]", "empty": "{}"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("values %v, want %v", got, want)
	}
	if r.Inputs[0].Field > r.Inputs[1].Field || r.Inputs[1].Field > r.Inputs[2].Field {
		t.Errorf("inputs are not sorted by field: %+v", r.Inputs)
	}
	none, err := pluginconfig.Resolve(entry(""), plugin.Settings{})
	if err != nil || len(none.Inputs) != 0 || len(none.Canonical) != 0 {
		t.Errorf("no settings: got %+v, %v", none, err)
	}
	if _, err := pluginconfig.Resolve(entry("a: 1\n"), plugin.Settings{}); err == nil {
		t.Error("a plugin that reports no settings when the deployment states one is refused")
	}
}

// The report is the host's own copy: a plugin that changes its canonical bytes later does not
// change the record.
func TestResolve_TheRecordIsACopy(t *testing.T) {
	canon := []byte("a: 1\n")
	r, err := pluginconfig.Resolve(entry(""), plugin.Settings{Canonical: canon, Sources: []plugin.SettingSource{src("a", schema)}})
	if err != nil {
		t.Fatal(err)
	}
	canon[3] = '9'
	if string(r.Canonical) != "a: 1\n" {
		t.Errorf("the record changed with the plugin's bytes: %q", r.Canonical)
	}
}
