package pluginrec

import (
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/vocab"
)

// Record is the record of the out-of-tree plugins a run used (inference-sim/inference-sim#2888
// H2): the build that holds them, each instance's module, settings, modeled parameters and
// evidence, and which simulated sections of the Result depend on which instances. A run that
// used no plugin has no record, and its Result has no plugins key.
//
// Every version here comes from the binary's build information, never from a plugin's own
// claim. A citation a plugin's parameter or evidence makes resolves at its instance's module
// and version (Module), never at a branch.
type Record struct {
	// Build is the binary the run's plugins were built into.
	Build Build `yaml:"build"`
	// Instances are the run's plugin instances, sorted by seam and then position.
	Instances []Instance `yaml:"instances"`
	// Sections lists, for each simulated section the Result states (result.Result.SimulatedSections), the
	// IDs of the plugin instances it depends on, sorted. Dependency is decided conservatively:
	// an instance that acted (Instance.Acted) is a dependency of every simulated section,
	// since its effect reaches every later event, and one that did not act is a dependency of
	// none. A section with no dependency is not listed, and its grade is BLIS's own. A finer,
	// per-figure rule can replace this one without changing the field.
	Sections map[string][]string `yaml:"sections,omitempty"`
}

// Build is the binary a run's plugins were built into, as its build information states it.
type Build struct {
	// Main is the binary's main module: the plugin binary's own module, or BLIS's when the
	// binary is stock blis or a binary built inside BLIS's module.
	Main Module `yaml:"main"`
	// BLIS is BLIS's module entry, whether BLIS is the main module or a dependency of the plugin
	// binary. revisions.simulator names the same build.
	BLIS Module `yaml:"blis"`
	// Reproducibility says whether the build information identifies the code the binary holds.
	Reproducibility Reproducibility `yaml:"reproducibility"`
}

// Module is one Go module of the binary, as its build information states it.
type Module struct {
	// Path is the module path.
	Path string `yaml:"path"`
	// Version is the module's version: a release tag or a pseudo-version, or "(devel)" for a
	// main module built with no version control information.
	Version string `yaml:"version"`
	// Replace is the module's replacement, when the build replaced it.
	Replace *ModuleReplace `yaml:"replace,omitempty"`
}

// ModuleReplace is a module's replacement: another module at a version, or a local directory,
// whose path is never recorded (a host path is never a value of the Result).
type ModuleReplace struct {
	Path    string `yaml:"path,omitempty"`
	Version string `yaml:"version,omitempty"`
	// Local is true for a replacement by a local directory, which has no version.
	Local bool `yaml:"local,omitempty"`
}

// Reproducibility says whether a build's information identifies the code it holds. A
// not_reproducible build is allowed, as a dirty stock build is, and it records the sha256 of the
// running executable, which then identifies the build: two such builds can share their
// revisions and hold different code.
type Reproducibility struct {
	Status ReproducibilityStatus `yaml:"status"`
	// Reasons say why a not_reproducible build is so, sorted by reason and module, each once.
	// Empty for a reproducible build.
	Reasons []ReproducibilityReason `yaml:"reasons,omitempty"`
	// ExecutableSHA256 is the sha256 of the running executable, lowercase hex, for a
	// not_reproducible build, and only for one.
	ExecutableSHA256 string `yaml:"executable_sha256,omitempty"`
}

// ReproducibilityStatus is whether a build's information identifies its code.
type ReproducibilityStatus string

const (
	// Reproducible: every module of the build is at a version, none replaced by a local
	// directory, and the main module's tree was clean.
	Reproducible ReproducibilityStatus = "reproducible"
	// NotReproducible: the build information cannot say what code the binary holds.
	NotReproducible ReproducibilityStatus = "not_reproducible"
)

// ReproducibilityReason is one reason a build is not reproducible, and the module it is about.
type ReproducibilityReason struct {
	Reason NotReproducibleReason `yaml:"reason"`
	Module string                `yaml:"module"`
}

// NotReproducibleReason is why a build is not reproducible.
type NotReproducibleReason string

const (
	// ReasonDirtyTree: the main module was built from a tree with uncommitted changes.
	ReasonDirtyTree NotReproducibleReason = "dirty_tree"
	// ReasonUnversionedModule: a module the record names has no version: "(devel)", or none.
	ReasonUnversionedModule NotReproducibleReason = "unversioned_module"
	// ReasonLocalReplacement: a module of the build was replaced by a local directory.
	ReasonLocalReplacement NotReproducibleReason = "local_replacement"
)

// Instance is one plugin instance of the run.
type Instance struct {
	// ID is the instance's ID, seam/name#position (contracts/plugin.InstanceID).
	ID string `yaml:"id"`
	// Module is the module the plugin's code was built from, taken from the build information
	// by the package of the plugin's registered factory (Package).
	Module Module `yaml:"module"`
	// Package is the import path of the package that defines the plugin's registered
	// factory, read from the binary's symbol table: "main" for the main package.
	Package string `yaml:"package"`
	// Settings are the settings the instance ran with, as the plugin resolved them.
	Settings Settings `yaml:"settings"`
	// Parameters are the plugin's modeled parameters, sorted by name: the numbers its model
	// rests on, each with its evidence. A grade reads them by their method, as it reads the
	// kernel's coefficients.
	Parameters []Parameter `yaml:"parameters,omitempty"`
	// Evidence is the evidence for the plugin's own behaviour, which lives in the plugin's
	// repository. Absent when the plugin states none, which is no evidence.
	Evidence *Evidence `yaml:"evidence,omitempty"`
	// Acted is true when the instance returned an action or priced a value during the run, so
	// that every simulated section depends on it (Record.Sections).
	Acted bool `yaml:"acted"`
	// ControlLoop is what a control loop adds to its instance's record (inference-sim#2826 H4,
	// SIM-14): the upstream controller it models and its validation status. Where its evidence
	// is, and its kind and strength, are Evidence, which a control loop states. Required on an
	// instance of the seam control_loops, and absent for an instance of any other seam.
	ControlLoop *ControlLoop `yaml:"control_loop,omitempty"`
}

// ControlLoopSeam is the control-loop seam's name (contracts/controlloop.SeamName): only its
// instances are control loops.
const ControlLoopSeam = "control_loops"

// ControlLoop is a control loop's own part of its record: what the list of control loops
// (sim/cluster ControlLoops) states for a built-in loop.
type ControlLoop struct {
	// Upstream is the controller the loop models, as the loop registered it.
	Upstream Upstream `yaml:"upstream"`
	// Status is the loop's validation status in the list of control loops' terms. It is never
	// stated apart from the loop's evidence: it is ControlLoopStatusOf the evidence's kind.
	Status ControlLoopStatus `yaml:"status"`
}

// Upstream is the controller a control loop models and the version of it the loop follows, such
// as a release tag or a commit.
type Upstream struct {
	Controller string `yaml:"controller"`
	Version    string `yaml:"version"`
}

// ControlLoopStatus is a control loop's validation status (design section 8.9), the list of
// control loops' vocabulary.
type ControlLoopStatus string

const (
	// ControlLoopVerified: checked against the upstream's code or a written rule, and no measured
	// cluster run was compared with it.
	ControlLoopVerified ControlLoopStatus = "verified, not validated"
	// ControlLoopValidated: held-out measured runs agree with it within a stated bound.
	ControlLoopValidated ControlLoopStatus = "validated"
)

// ControlLoopStatusOf is the status a control loop's evidence of kind s gives it: validated
// evidence gives validated, verified evidence gives verified, not validated. Conformant
// evidence gives none: passing the seam's suite checks a loop against the contract, not
// against the controller it models.
func ControlLoopStatusOf(s EvidenceStatus) (ControlLoopStatus, bool) {
	switch s {
	case EvidenceValidated:
		return ControlLoopValidated, true
	case EvidenceVerified:
		return ControlLoopVerified, true
	}
	return "", false
}

// Settings are a plugin instance's settings as it resolved them (#2888 H7).
type Settings struct {
	// Canonical is the plugin's canonical settings, a YAML mapping as the plugin reported it;
	// empty when it takes none.
	Canonical string `yaml:"canonical,omitempty"`
	// Resolved is each setting with its value and its source (SIM-20), sorted by field. A
	// field is the setting's path in the scenario file, which holds the deployment, such as
	// scenario.control_loops.plugins[0].settings.target; its source is the document, a
	// schema default or an upstream default.
	Resolved []Setting `yaml:"resolved,omitempty"`
}

// Setting is one resolved setting and its source (SIM-20), under the keys of the Result's
// resolved inputs (input.resolved).
type Setting struct {
	// Field is the setting's path in the scenario file, such as
	// scenario.control_loops.plugins[0].settings.target.
	Field string `yaml:"field"`
	// Value is the canonical value as text.
	Value  string        `yaml:"value"`
	Source SettingSource `yaml:"source"`
}

// SettingSource is where a setting's value came from: the document stated it, or a default of
// the plugin's settings schema or of the upstream it models applies.
type SettingSource struct {
	Kind SourceKind `yaml:"kind"`
	// Document and Field name the document and the field that stated the value, or whose
	// default applies: the scenario file and the setting's path in it.
	Document string `yaml:"document,omitempty"`
	Field    string `yaml:"field,omitempty"`
}

// SourceKind is where a setting's value came from, in the input-source kinds of the Result's
// resolved inputs (SIM-20) that a plugin setting can have; their values are the Result's.
type SourceKind string

const (
	SourceDocument        SourceKind = "document"
	SourceSchemaDefault   SourceKind = "schema_default"
	SourceUpstreamDefault SourceKind = "upstream_default"
)

// Parameter is one number a plugin's model rests on, such as a device latency or a
// coefficient, with the registry coefficient's own evidence fields under the same keys, held
// to the same rule (coefficient.ValidateProvenance). A plugin is stricter than the registry in
// one place: a parameter cites a source whatever its method.
type Parameter struct {
	Name  string  `yaml:"name"`
	Value float64 `yaml:"value"`
	// Units is the value's unit, in the plugin's own words (such as "s" or "replicas"); a
	// plugin's quantities are not the cost model's, so it is not a vocab.Unit.
	Units           string                 `yaml:"units"`
	Method          vocab.Method           `yaml:"method"`
	Fitted          bool                   `yaml:"fitted"`
	Rationale       string                 `yaml:"rationale,omitempty"`
	Sources         []coefficient.Source   `yaml:"sources"`
	TransferredFrom string                 `yaml:"transferred_from,omitempty"`
	TransferRule    string                 `yaml:"transfer_rule,omitempty"`
	Validated       coefficient.MetricList `yaml:"validated,omitempty"`
}

// Provenance is the parameter's evidence record, as coefficient.ValidateProvenance reads it.
func (m Parameter) Provenance() coefficient.Provenance {
	return coefficient.Provenance{Method: m.Method, Fitted: m.Fitted, Sources: m.Sources, Rationale: m.Rationale,
		TransferredFrom: m.TransferredFrom, TransferRule: m.TransferRule, Validated: m.Validated}
}

// Evidence is the evidence for a plugin's own behaviour: its kind, its strength and where
// it is. The kinds are not ranks: an exhaustive, exact replay of a controller's decisions
// (verified) can be stronger evidence than a few measured runs with wide error bands
// (validated), so a grade reads the kind and the strength together.
type Evidence struct {
	Status   EvidenceStatus `yaml:"status"`
	Strength Strength       `yaml:"strength"`
	// Sources cite the evidence, in the plugin's repository at its module's version or
	// elsewhere; at least one.
	Sources []coefficient.Source `yaml:"sources"`
}

// EvidenceStatus is the kind of a plugin's evidence, one vocabulary for every seam.
type EvidenceStatus string

const (
	// EvidenceValidated: held-out measurements of the real system agree within a stated bound.
	EvidenceValidated EvidenceStatus = "validated"
	// EvidenceVerified: checked against the upstream's code or a written rule, with no
	// measured comparison.
	EvidenceVerified EvidenceStatus = "verified"
	// EvidenceConformant: passes its seam's conformance suite, and nothing more.
	EvidenceConformant EvidenceStatus = "conformant"
)

// Strength is how strong a plugin's evidence is.
type Strength struct {
	// Coverage says what the evidence covers, such as "every scaling decision of the upstream
	// controller's test corpus" or "3 measured runs of one deployment".
	Coverage string `yaml:"coverage"`
	// Cases is how many cases the evidence checked: samples, decisions or laws; at least one.
	Cases int `yaml:"cases"`
	// Sampling says whether the cases are the whole set Coverage names or a sample of it.
	Sampling Sampling `yaml:"sampling"`
	// Bound is the bound the evidence states, such as "exact" or "TTFT within 17%".
	Bound string `yaml:"bound"`
}

// Sampling is whether evidence checked every case of what it covers or a sample.
type Sampling string

const (
	SamplingExhaustive Sampling = "exhaustive"
	SamplingSampled    Sampling = "sampled"
)
