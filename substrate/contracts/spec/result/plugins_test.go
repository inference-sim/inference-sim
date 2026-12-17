package result

import (
	"bytes"
	"reflect"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result/pluginrec"
	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"
)

// pluginRecord is a valid record of one acted instance in a Result r: every simulated section r
// states depends on it.
func pluginRecord(r *Result) *pluginrec.Record {
	cite := []coefficient.Source{{Kind: vocab.SourceModel, Cite: "evidence/scale_latency.md", Role: vocab.RolePrimary}}
	sections := map[string][]string{}
	for _, s := range r.SimulatedSections() {
		sections[s] = []string{"control_loops/hpa#0"}
	}
	return &pluginrec.Record{
		Build: pluginrec.Build{
			Main:            pluginrec.Module{Path: "example.com/scaler", Version: "v1.2.0"},
			BLIS:            pluginrec.Module{Path: "github.com/inference-sim/inference-sim", Version: "v0.26.0"},
			Reproducibility: pluginrec.Reproducibility{Status: pluginrec.Reproducible},
		},
		Instances: []pluginrec.Instance{{
			ID: "control_loops/hpa#0", Module: pluginrec.Module{Path: "example.com/scaler", Version: "v1.2.0"},
			Package: "example.com/scaler/hpa",
			Settings: pluginrec.Settings{Canonical: "target: 0.8\n", Resolved: []pluginrec.Setting{{
				Field: "scenario.control_loops.plugins[0].settings.target", Value: "0.8",
				Source: pluginrec.SettingSource{Kind: pluginrec.SourceDocument, Document: "scenario", Field: "control_loops.plugins[0].settings.target"}}}},
			Parameters: []pluginrec.Parameter{{Name: "scale_up_latency", Value: 30, Units: "s", Method: vocab.MethodMeasured, Sources: cite}},
			Evidence: &pluginrec.Evidence{Status: pluginrec.EvidenceVerified, Sources: cite,
				Strength: pluginrec.Strength{Coverage: "every decision of the replay corpus", Cases: 1457, Sampling: pluginrec.SamplingExhaustive, Bound: "exact"}},
			Acted: true,
			ControlLoop: &pluginrec.ControlLoop{Status: pluginrec.ControlLoopVerified,
				Upstream: pluginrec.Upstream{Controller: "Kubernetes HorizontalPodAutoscaler", Version: "v1.32.0"}},
		}},
		Sections: sections,
	}
}

// A Result with no plugin has no plugins key in either encoding, so its bytes are those of a
// Result written before the field existed.
func TestPlugins_ANoPluginResultHasNoKey(t *testing.T) {
	r := valid()
	for _, f := range []Format{FormatJSON, FormatYAML} {
		b, err := Marshal(r, f)
		if err != nil {
			t.Fatal(err)
		}
		if bytes.Contains(b, []byte("plugins")) {
			t.Errorf("%s: a Result with no plugin carries a plugins key:\n%s", f, b)
		}
	}
}

// A Result with a valid record validates, and the record round-trips through both encodings.
func TestPlugins_AValidRecordRoundTrips(t *testing.T) {
	r := valid()
	r.Plugins = pluginRecord(r)
	if p := r.Validate(); !p.OK() {
		t.Fatalf("the Result is refused: %v", p.Errors())
	}
	for _, f := range []Format{FormatJSON, FormatYAML} {
		b, err := Marshal(r, f)
		if err != nil {
			t.Fatal(err)
		}
		var back Result
		if err := Unmarshal(b, &back); err != nil {
			t.Fatalf("%s: %v", f, err)
		}
		if !reflect.DeepEqual(back.Plugins, r.Plugins) {
			t.Errorf("%s: the record does not round-trip:\n got %+v\nwant %+v", f, back.Plugins, r.Plugins)
		}
	}
}

// A control loop's part of its record is under the key control_loop in both encodings, and an
// instance that is no control loop has no such key (#2826 H4).
func TestPlugins_AControlLoopIsNamedUnderItsKey(t *testing.T) {
	r := valid()
	r.Plugins = pluginRecord(r)
	key := map[Format]string{FormatJSON: `"control_loop":`, FormatYAML: "control_loop:"}
	for _, f := range []Format{FormatJSON, FormatYAML} {
		b, err := Marshal(r, f)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Contains(b, []byte(key[f])) {
			t.Errorf("%s: the record has no key %s:\n%s", f, key[f], b)
		}
		for _, k := range []string{"Kubernetes HorizontalPodAutoscaler", "v1.32.0", "verified, not validated"} {
			if !bytes.Contains(b, []byte(k)) {
				t.Errorf("%s: the record does not carry %q:\n%s", f, k, b)
			}
		}
		r.Plugins.Instances[0].ControlLoop = nil
		if b, _ = Marshal(r, f); bytes.Contains(b, []byte(key[f])) {
			t.Errorf("%s: an instance that is no control loop carries %s:\n%s", f, key[f], b)
		}
		r.Plugins = pluginRecord(r)
	}
}

// The Result's validation holds its record to the record's rule, against the sections the
// Result states: a record whose sections omit one the Result states is refused, as is one that
// breaks the record's own rule.
func TestPlugins_TheResultValidatesItsRecord(t *testing.T) {
	r := valid()
	r.Plugins = pluginRecord(r)
	r.Goodput = &Goodput{} // a section the record does not list
	r.Plugins.Instances[0].Settings.Resolved[0].Source = pluginrec.SettingSource{}
	var got []string
	for _, p := range r.Validate().Errors() {
		got = append(got, p.String())
	}
	for _, want := range []string{"plugins.sections.goodput", "has no source"} {
		if !strings.Contains(strings.Join(got, "\n"), want) {
			t.Errorf("want a problem containing %q, got %v", want, got)
		}
	}
}

// The simulated sections are the window and the request counts always, and each other section
// when the Result states it.
func TestSimulatedSections(t *testing.T) {
	r := &Result{}
	if got := r.SimulatedSections(); !reflect.DeepEqual(got, []string{"window", "requests"}) {
		t.Errorf("an empty Result: %v", got)
	}
	r.Metrics = map[string]Figure{"x": {}}
	r.RequestRows = []RequestRow{{}}
	r.Goodput = &Goodput{}
	r.Breakdowns = &Breakdowns{}
	r.Reports = Reports{Engine: map[string]any{"a": 1}, Router: map[string]any{"a": 1}, Kernel: map[string]any{"a": 1}, Saturation: map[string]any{"a": 1}}
	want := []string{"window", "metrics", "requests", "request_rows", "goodput", "breakdowns",
		"reports.engine", "reports.router", "reports.kernel", "reports.saturation"}
	if got := r.SimulatedSections(); !reflect.DeepEqual(got, want) {
		t.Errorf("a full Result: got %v, want %v", got, want)
	}
}
