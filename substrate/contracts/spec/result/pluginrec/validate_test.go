package pluginrec

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/check"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"
)

var cite = []coefficient.Source{{Kind: vocab.SourceModel, Cite: "evidence/scale_latency.md", Role: vocab.RolePrimary}}

// pluginRecord is a valid record of one acted instance of a plugin built as its own module at a
// tagged version, in a binary whose main module is the plugin's and whose BLIS is a dependency.
func pluginRecord() *Record {
	return &Record{
		Build: Build{
			Main:            Module{Path: "example.com/scaler", Version: "v1.2.0"},
			BLIS:            Module{Path: "github.com/inference-sim/inference-sim", Version: "v0.26.0"},
			Reproducibility: Reproducibility{Status: Reproducible},
		},
		Instances: []Instance{{
			ID: "control_loops/hpa#0", Module: Module{Path: "example.com/scaler", Version: "v1.2.0"},
			Package: "example.com/scaler/hpa",
			Settings: Settings{Canonical: "target: 0.8\n", Resolved: []Setting{{
				Field: "scenario.control_loops.plugins[0].settings.target", Value: "0.8",
				Source: SettingSource{Kind: SourceDocument, Document: "scenario", Field: "control_loops.plugins[0].settings.target"}}}},
			Parameters: []Parameter{
				{Name: "scale_up_latency", Value: 30, Units: "s", Method: vocab.MethodMeasured, Sources: cite},
				{Name: "tolerance", Value: 0.1, Units: "dimensionless", Method: vocab.MethodAssumed, Rationale: "the upstream default", Sources: cite},
			},
			Evidence: &Evidence{Status: EvidenceVerified,
				Strength: Strength{Coverage: "every decision of the upstream controller's replay corpus", Cases: 1457, Sampling: SamplingExhaustive, Bound: "exact"},
				Sources:  cite},
			Acted:       true,
			ControlLoop: &ControlLoop{Upstream: Upstream{Controller: "Kubernetes HorizontalPodAutoscaler", Version: "v1.32.0"}, Status: ControlLoopVerified},
		}},
		Sections: sectionsOf("control_loops/hpa#0"),
	}
}

// stated are the simulated sections of the Result the record is validated in.
var stated = []string{"window", "metrics", "requests"}

func sectionsOf(ids ...string) map[string][]string {
	out := map[string][]string{}
	for _, s := range stated {
		out[s] = ids
	}
	return out
}

// pluginErrors are the record's validation problems in a Result that states the sections
// stated.
func pluginErrors(pl *Record) []string {
	p := &validate.Problems{}
	pl.Validate(p, stated)
	var out []string
	for _, e := range p.Errors() {
		out = append(out, e.String())
	}
	return out
}

// A valid record, and a valid not_reproducible one, are accepted.
func TestValidRecords(t *testing.T) {
	if errs := pluginErrors(pluginRecord()); len(errs) > 0 {
		t.Fatalf("a valid record is refused: %v", errs)
	}
	pl := pluginRecord()
	pl.Build.Main.Version = "(devel)"
	pl.Build.BLIS.Replace = &ModuleReplace{Local: true}
	pl.Build.Reproducibility = Reproducibility{Status: NotReproducible,
		Reasons: []ReproducibilityReason{
			{Reason: ReasonDirtyTree, Module: "example.com/scaler"},
			{Reason: ReasonLocalReplacement, Module: "github.com/inference-sim/inference-sim"},
			{Reason: ReasonUnversionedModule, Module: "example.com/scaler"},
		},
		ExecutableSHA256: strings.Repeat("ab", 32)}
	if errs := pluginErrors(pl); len(errs) > 0 {
		t.Fatalf("a not_reproducible build is refused: %v", errs)
	}
	pl = pluginRecord()
	pl.Instances[0].Acted = false
	pl.Sections = nil
	if errs := pluginErrors(pl); len(errs) > 0 {
		t.Fatalf("an instance that did not act, and no section listed: %v", errs)
	}
}

// Each way a record can be wrong is refused, at its field.
func TestRefusals(t *testing.T) {
	for name, c := range map[string]struct {
		edit func(pl *Record)
		want string
	}{
		"no instance": {func(pl *Record) { pl.Instances = nil; pl.Sections = nil }, "plugins.instances"},
		"a setting with no source": {func(pl *Record) {
			pl.Instances[0].Settings.Resolved[0].Source = SettingSource{}
		}, "has no source"},
		"a setting of another kind": {func(pl *Record) {
			pl.Instances[0].Settings.Resolved[0].Source = SettingSource{Kind: "command_line", Document: "scenario", Field: "x"}
		}, "a plugin setting comes from the document"},
		"a setting of another entry": {func(pl *Record) {
			pl.Instances[0].Settings.Resolved[0].Field = "scenario.control_loops.plugins[1].settings.target"
		}, "names a setting of the instance's entry"},
		"a parameter the coefficient rule rejects": {func(pl *Record) {
			pl.Instances[0].Parameters[1].Rationale = ""
		}, `parameters[1].rationale: method "assumed" requires a rationale`},
		"a fitted placeholder": {func(pl *Record) {
			pl.Instances[0].Parameters[1].Fitted = true
		}, "parameters[1].fitted"},
		"a calibrated parameter with no measured case": {func(pl *Record) {
			pl.Instances[0].Parameters[1].Method = vocab.MethodCalibrated
			pl.Instances[0].Parameters[1].Fitted = true
		}, "method calibrated requires at least one source of kind"},
		"a measured parameter with no source": {func(pl *Record) {
			pl.Instances[0].Parameters[0].Sources = nil
		}, `parameters[0].sources: a plugin's modeled parameter cites at least one source, whatever its method ("measured")`},
		"a parameter of an unknown method": {func(pl *Record) {
			pl.Instances[0].Parameters[0].Method = "fitted"
		}, "parameters[0].method"},
		"a parameter with no name": {func(pl *Record) {
			pl.Instances[0].Parameters[0].Name = ""
		}, "parameters[0].name: required"},
		"a parameter with no unit": {func(pl *Record) {
			pl.Instances[0].Parameters[0].Units = ""
		}, "parameters[0].units"},
		"parameters out of order": {func(pl *Record) {
			ps := pl.Instances[0].Parameters
			ps[0], ps[1] = ps[1], ps[0]
		}, "sorted by name"},
		"a source with no citation": {func(pl *Record) {
			pl.Instances[0].Parameters[0].Sources = []coefficient.Source{{Kind: vocab.SourceModel, Role: vocab.RolePrimary}}
		}, "parameters[0].sources[0].cite"},
		"an evidence status outside the vocabulary": {func(pl *Record) {
			pl.Instances[0].Evidence.Status = "verified, not validated"
		}, "evidence.status"},
		"an evidence status as a rank": {func(pl *Record) {
			pl.Instances[0].Evidence.Status = "G2"
		}, "evidence.status"},
		"evidence of no case": {func(pl *Record) {
			pl.Instances[0].Evidence.Strength.Cases = 0
		}, "evidence.strength.cases"},
		"evidence neither exhaustive nor sampled": {func(pl *Record) {
			pl.Instances[0].Evidence.Strength.Sampling = "partial"
		}, "evidence.strength.sampling"},
		"evidence with no bound": {func(pl *Record) {
			pl.Instances[0].Evidence.Strength.Bound = ""
		}, "evidence.strength.bound"},
		"evidence with no coverage": {func(pl *Record) {
			pl.Instances[0].Evidence.Strength.Coverage = " "
		}, "evidence.strength.coverage"},
		"evidence with no source": {func(pl *Record) {
			pl.Instances[0].Evidence.Sources = nil
		}, "evidence.sources"},
		"a malformed ID": {func(pl *Record) { pl.Instances[0].ID = "hpa" }, "instances[0].id"},
		"two instances out of order": {func(pl *Record) {
			second := pl.Instances[0]
			second.ID = "control_loops/hpa#1"
			second.Settings.Resolved = nil
			pl.Instances = []Instance{second, pl.Instances[0]}
			pl.Sections = sectionsOf("control_loops/hpa#0", "control_loops/hpa#1")
		}, "sorted by seam and then position"},
		"a package outside its module": {func(pl *Record) {
			pl.Instances[0].Package = "example.com/scalerx/hpa"
		}, "is not in module"},
		"a main-package factory outside the main module": {func(pl *Record) {
			pl.Instances[0].Package = "main"
			pl.Instances[0].Module.Path = "example.com/other"
		}, "a factory of the main package is in the main module"},
		"a module with no version": {func(pl *Record) {
			pl.Instances[0].Module.Version = ""
		}, "instances[0].module.version"},
		"a local replacement with a path": {func(pl *Record) {
			pl.Build.BLIS.Replace = &ModuleReplace{Local: true, Path: "/home/me/blis"}
		}, "a local replacement records no path"},
		"a reproducible build with a local replacement": {func(pl *Record) {
			pl.Instances[0].Module.Replace = &ModuleReplace{Local: true}
		}, "needs the reason local_replacement"},
		"a reproducible build with an unversioned module": {func(pl *Record) {
			pl.Build.Main.Version = "(devel)"
		}, "needs the reason unversioned_module"},
		"a not_reproducible build with no digest": {func(pl *Record) {
			pl.Build.Reproducibility = Reproducibility{Status: NotReproducible,
				Reasons: []ReproducibilityReason{{Reason: ReasonDirtyTree, Module: "example.com/scaler"}}}
		}, "executable_sha256"},
		"a not_reproducible build with no reason": {func(pl *Record) {
			pl.Build.Reproducibility = Reproducibility{Status: NotReproducible, ExecutableSHA256: strings.Repeat("0", 64)}
		}, "a not_reproducible build states why"},
		"a reproducible build that states a reason": {func(pl *Record) {
			pl.Build.Reproducibility.Reasons = []ReproducibilityReason{{Reason: ReasonDirtyTree, Module: "example.com/scaler"}}
		}, "a reproducible build has no reason not to be"},
		"a reproducible build with a digest": {func(pl *Record) {
			pl.Build.Reproducibility.ExecutableSHA256 = strings.Repeat("0", 64)
		}, "only a not_reproducible build"},
		"an unknown status": {func(pl *Record) { pl.Build.Reproducibility.Status = "clean" }, "reproducibility.status"},
		"an unknown reason": {func(pl *Record) {
			pl.Build.Reproducibility = Reproducibility{Status: NotReproducible, ExecutableSHA256: strings.Repeat("0", 64),
				Reasons: []ReproducibilityReason{{Reason: "forked", Module: "example.com/scaler"}}}
		}, "reasons[0].reason"},
		"an instance recorded twice": {func(pl *Record) {
			pl.Instances = append(pl.Instances, pl.Instances[0])
		}, "instance control_loops/hpa#0 is recorded twice"},
		"an empty package":     {func(pl *Record) { pl.Instances[0].Package = "" }, "instances[0].package: required"},
		"an empty module path": {func(pl *Record) { pl.Instances[0].Module.Path = "" }, "instances[0].module.path: required"},
		"a module replacement missing its version": {func(pl *Record) {
			pl.Instances[0].Module.Replace = &ModuleReplace{Path: "example.com/fork"}
		}, "a module replacement names its path and version"},
		"a module replacement missing its path": {func(pl *Record) {
			pl.Build.BLIS.Replace = &ModuleReplace{Version: "v1.0.0"}
		}, "build.blis.replace: a module replacement names its path and version"},
		"reasons out of order": {func(pl *Record) {
			pl.Build.Main.Version = "(devel)"
			pl.Build.Reproducibility = Reproducibility{Status: NotReproducible, ExecutableSHA256: strings.Repeat("0", 64),
				Reasons: []ReproducibilityReason{{Reason: ReasonUnversionedModule, Module: "example.com/scaler"}, {Reason: ReasonDirtyTree, Module: "example.com/scaler"}}}
		}, "reasons[1]: reasons are sorted by reason and module, each once"},
		"a reason twice": {func(pl *Record) {
			pl.Build.Reproducibility = Reproducibility{Status: NotReproducible, ExecutableSHA256: strings.Repeat("0", 64),
				Reasons: []ReproducibilityReason{{Reason: ReasonDirtyTree, Module: "example.com/scaler"}, {Reason: ReasonDirtyTree, Module: "example.com/scaler"}}}
		}, "reasons[1]: reasons are sorted by reason and module, each once"},
		"a reason with no module": {func(pl *Record) {
			pl.Build.Reproducibility = Reproducibility{Status: NotReproducible, ExecutableSHA256: strings.Repeat("0", 64),
				Reasons: []ReproducibilityReason{{Reason: ReasonDirtyTree}}}
		}, "reasons[0].module: required"},
		"an evidence source with no citation": {func(pl *Record) {
			pl.Instances[0].Evidence.Sources = []coefficient.Source{{Kind: vocab.SourceModel, Role: vocab.RolePrimary}}
		}, "evidence.sources[0].cite: required"},
		"settings out of order": {func(pl *Record) {
			r := pl.Instances[0].Settings.Resolved
			pl.Instances[0].Settings.Resolved = append(r, r[0])
		}, "settings are listed once each, sorted by field"},
		"a document source that names no field": {func(pl *Record) {
			pl.Instances[0].Settings.Resolved[0].Source.Field = ""
		}, "a document source names the document and the field"},
		"a section missing an acted instance": {func(pl *Record) {
			delete(pl.Sections, "metrics")
		}, "plugins.sections.metrics"},
		"a section the Result does not state": {func(pl *Record) {
			pl.Sections["reports.saturation"] = []string{"control_loops/hpa#0"}
		}, "plugins.sections.reports.saturation"},
		"a section naming an instance that did not act": {func(pl *Record) {
			pl.Instances[0].Acted = false
		}, "plugins.sections"},
	} {
		t.Run(name, func(t *testing.T) {
			pl := pluginRecord()
			c.edit(pl)
			errs := pluginErrors(pl)
			if !strings.Contains(strings.Join(errs, "\n"), c.want) {
				t.Errorf("want a problem containing %q, got %v", c.want, errs)
			}
		})
	}
}

// controlLoopRecord is pluginRecord, whose instance is a control loop (#2826 H4).
func controlLoopRecord() *Record { return pluginRecord() }

// The Result's rule for a control loop's status, over every evidence a loop can state and every
// status it can record: a record is valid exactly when the evidence is verified or validated and
// the status is the list of control loops' term for it (verified, not validated; validated).
// Otherwise it is refused at the evidence when the evidence gives no status, and at the status
// when it is not the evidence's.
func TestControlLoopStatusIsTheEvidences(t *testing.T) {
	statuses := []ControlLoopStatus{"", ControlLoopVerified, ControlLoopValidated, "verified", "conformant"}
	evidences := []EvidenceStatus{"", EvidenceVerified, EvidenceValidated, EvidenceConformant}
	// The list of control loops' own terms, as a Result states them.
	gives := map[EvidenceStatus]ControlLoopStatus{EvidenceVerified: "verified, not validated", EvidenceValidated: "validated"}
	for _, ev := range evidences {
		for _, st := range statuses {
			pl := controlLoopRecord()
			if ev == "" {
				pl.Instances[0].Evidence = nil
			} else {
				pl.Instances[0].Evidence.Status = ev
			}
			pl.Instances[0].ControlLoop.Status = st
			errs := strings.Join(pluginErrors(pl), "\n")
			want, gave := gives[ev]
			switch {
			case gave && st == want:
				if errs != "" {
					t.Errorf("%q evidence recorded as %q is refused: %s", ev, st, errs)
				}
			case !gave:
				if !strings.Contains(errs, "instances[0].evidence") || !strings.Contains(errs, "control loop control_loops/hpa#0") {
					t.Errorf("%q evidence recorded as %q: want a refusal at the evidence naming the loop, got %q", ev, st, errs)
				}
			default:
				if !strings.Contains(errs, "instances[0].control_loop.status") {
					t.Errorf("%q evidence recorded as %q: want a refusal at the status, got %q", ev, st, errs)
				}
			}
		}
	}
	for ev, want := range gives {
		if got, ok := ControlLoopStatusOf(ev); !ok || got != want {
			t.Errorf("ControlLoopStatusOf(%q) = %q, %v; want %q", ev, got, ok, want)
		}
	}
	if got, ok := ControlLoopStatusOf(EvidenceConformant); ok || got != "" {
		t.Errorf("conformant evidence gives the status %q", got)
	}
}

// A control loop names the controller it models and its version, each with no surrounding white
// space, and only an instance of the control-loop seam is one.
func TestControlLoopRefusals(t *testing.T) {
	for name, c := range map[string]struct {
		edit func(pl *Record)
		want string
	}{
		"no controller":       {func(pl *Record) { pl.Instances[0].ControlLoop.Upstream.Controller = " " }, "control_loop.upstream.controller: required"},
		"no version":          {func(pl *Record) { pl.Instances[0].ControlLoop.Upstream.Version = "" }, "control_loop.upstream.version: required"},
		"a padded version":    {func(pl *Record) { pl.Instances[0].ControlLoop.Upstream.Version = " v1.32.0 " }, `control_loop.upstream.version: " v1.32.0 " starts or ends with white space`},
		"a padded controller": {func(pl *Record) { pl.Instances[0].ControlLoop.Upstream.Controller += "\n" }, "control_loop.upstream.controller"},
		"no control_loop":     {func(pl *Record) { pl.Instances[0].ControlLoop = nil }, "instances[0].control_loop: required: control loop control_loops/hpa#0 states the upstream controller"},
		"another seam's":      {func(pl *Record) { retag(pl, "kv_stores/certus#0") }, `only an instance of seam control_loops is a control loop, got seam "kv_stores"`},
	} {
		t.Run(name, func(t *testing.T) {
			pl := controlLoopRecord()
			c.edit(pl)
			if errs := pluginErrors(pl); !strings.Contains(strings.Join(errs, "\n"), c.want) {
				t.Errorf("want a problem containing %q, got %v", c.want, errs)
			}
		})
	}
	pl := controlLoopRecord()
	retag(pl, "kv_stores/certus#0")
	pl.Instances[0].ControlLoop = nil
	if errs := pluginErrors(pl); len(errs) > 0 {
		t.Errorf("an instance of another seam with no control_loop is refused: %v", errs)
	}
}

// retag gives the record's one instance the ID id, under its seam's settings and sections.
func retag(pl *Record, id string) {
	in := &pl.Instances[0]
	seam := strings.SplitN(id, "/", 2)[0]
	in.ID = id
	for i := range in.Settings.Resolved {
		in.Settings.Resolved[i].Field = strings.Replace(in.Settings.Resolved[i].Field, "control_loops", seam, 1)
	}
	pl.Sections = sectionsOf(id)
}
