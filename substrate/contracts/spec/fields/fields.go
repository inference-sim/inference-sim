// Package fields describes an engine repository's field list: fields.json, which classifies
// every configuration field and every environment variable one release of an engine reads
// (design VLM-3), and gives each the estimation rule a scoring harness applies when a
// recorded run did not state a value the simulation needs (design §11.2).
//
// The engine repository writes the list and publishes it at its root. The accuracy dashboard
// and the configuration search read it through the simulator's `fields` command, and hold no
// table of their own (COV-3, CFG-3). This package is the list's one definition: its Go type,
// its validator, and its strict loader.
//
// A list is JSON. Parse refuses an unknown key, a duplicate key, trailing data and a number
// that does not convert exactly (SUB-12), then validates. Marshal writes the canonical bytes,
// so a repository checks its committed file by comparing it with Marshal of what Parse read.
//
// The yaml tags repeat the json tags. The list is read only as JSON; the yaml tags let the
// repository's documentation test, which reads yaml tags, check the reference page's key
// tables against these types as it checks every other document's.
package fields

// Kind is the value of FieldList.Kind.
const Kind = "FieldList"

// FieldList is one engine release's field list.
type FieldList struct {
	Kind string `json:"kind" yaml:"kind"`
	// Engine names the engine and the release whose fields the list classifies.
	Engine Engine `json:"engine" yaml:"engine"`
	// Fields holds one entry per configuration field and environment variable, sorted by
	// name and then by source, in byte order.
	Fields []Field `json:"fields" yaml:"fields"`
}

// Engine names an engine kind and one of its releases, as a scenario's engine block does.
type Engine struct {
	// Kind is the engine kind the repository registers, for example "vllm".
	Kind string `json:"kind" yaml:"kind"`
	// Version is the upstream release, for example "0.35.0".
	Version string `json:"version" yaml:"version"`
}

// Field is one configuration field or environment variable of the release.
type Field struct {
	// Name is the upstream's own name: the configuration field as the upstream spells it, or
	// the environment variable.
	Name string `json:"name" yaml:"name"`
	// Source says which kind of name Name is.
	Source Source `json:"source" yaml:"source"`
	// WriteAs says where a scenario states the field's value, so a tool that writes scenarios
	// learns it from the list and keeps no copy of the engine's rules. The engine derives it
	// from the keys its engine block takes. It was added to the list after the list's first
	// form, so it is optional: a list written before it still parses (SUB-1). An engine that
	// publishes it states it on every entry.
	WriteAs *WriteAs `json:"write_as,omitempty" yaml:"write_as,omitempty"`
	// Status is how the engine port treats the field.
	Status Status `json:"status" yaml:"status"`
	// Evidence supports Status. Exactly one of its keys is set, the one Status requires.
	Evidence Evidence `json:"evidence" yaml:"evidence"`
	// ValueClasses are the classes of values the evidence covers (design VLM-3). Required for
	// a modelled or proven-inert field and not allowed for any other: a field with no evidence
	// covers no class.
	ValueClasses *ValueClasses `json:"value_classes,omitempty" yaml:"value_classes,omitempty"`
	// Estimation is the rule a scoring harness applies when a run did not record the field,
	// or set it to a value the port does not model (design §11.2).
	Estimation Estimation `json:"estimation" yaml:"estimation"`
}

// Source is the kind of name a field has.
type Source string

const (
	// SourceConfig is a configuration field, named as the upstream names it.
	SourceConfig Source = "config"
	// SourceEnv is an environment variable.
	SourceEnv Source = "env"
)

// WriteAs is where a scenario states a field's value.
type WriteAs struct {
	// In is the part of the scenario that takes the value.
	In Placement `json:"in" yaml:"in"`
	// Path is the dotted path of the key under In: each dot is one level of nesting, so
	// "quantization_config.moe.weight" is written quantization_config: {moe: {weight: ...}}.
	// For PlacementFlag it is the command-line option, "--api-server-count". Required with
	// engine, engine.env, pool.parallel and flag; not allowed with derived and none.
	Path string `json:"path,omitempty" yaml:"path,omitempty"`
	// From is the scenario setting the engine derives the value from, as a dotted path of the
	// Deployment document in which "pool" is the pool's own block: "pd_transfer.connector",
	// "pool.role". Required with derived, and not allowed with any other placement.
	From string `json:"from,omitempty" yaml:"from,omitempty"`
}

// Placement is the part of a scenario that takes a field's value.
type Placement string

const (
	// PlacementEngine: a key of the pool's engine block, at Path.
	PlacementEngine Placement = "engine"
	// PlacementEngineEnv: a key of the engine block's env map; Path is the variable.
	PlacementEngineEnv Placement = "engine.env"
	// PlacementPoolParallel: a key of the pool's parallel block, at Path.
	PlacementPoolParallel Placement = "pool.parallel"
	// PlacementFlag: a command-line option of the simulator; Path is the option.
	PlacementFlag Placement = "flag"
	// PlacementDerived: no key states it; the engine derives it from the setting From names.
	PlacementDerived Placement = "derived"
	// PlacementNone: no scenario key takes the field, and the engine refuses it at its name.
	PlacementNone Placement = "none"
)

// Status is how the engine port treats a field (design VLM-3).
type Status string

const (
	// StatusModelled: the port reads the field and it changes a decision. Evidence.Traces
	// names the recorded traces that set it.
	StatusModelled Status = "modelled"
	// StatusProvenInert: the field changes no decision, shown by Evidence.Proof, a test or a
	// reviewed argument (design §7.4, tier T1).
	StatusProvenInert Status = "proven_inert"
	// StatusNotModelled: the port refuses the field when it is set away from its default.
	// Evidence.Issue names the issue that tracks it.
	StatusNotModelled Status = "not_modelled"
	// StatusInertUnproven: believed inert, without a proof yet. Evidence.Note says why it is
	// believed inert. Allowed only until M2 (release plan §3.3, "The field list's starting
	// point"): by then every such field has a proof or another status.
	StatusInertUnproven Status = "inert_unproven"
)

// Evidence supports a field's status. Exactly one key is set: Traces for modelled, Proof for
// proven_inert, Issue for not_modelled, Note for inert_unproven.
type Evidence struct {
	// Traces are the paths, relative to the engine repository's root, of recorded traces
	// whose scenarios set the field.
	Traces []string `json:"traces,omitempty" yaml:"traces,omitempty"`
	// Proof names the test or states the argument that shows the field inert.
	Proof string `json:"proof,omitempty" yaml:"proof,omitempty"`
	// Issue is the issue that tracks modelling the field, as "<owner>/<repo>#<n>".
	Issue string `json:"issue,omitempty" yaml:"issue,omitempty"`
	// Note says why the field is believed inert.
	Note string `json:"note,omitempty" yaml:"note,omitempty"`
}

// Rule is an estimation rule (design §11.2).
type Rule string

const (
	// RuleLeaveUnset: leave the field unset, so the engine resolves the upstream's default
	// (design X19).
	RuleLeaveUnset Rule = "leave_unset"
	// RuleSubstitute: a stated setting stands in for the unmodelled one. Estimation.Setting
	// holds it and Estimation.Reason says why it is a fair stand-in.
	RuleSubstitute Rule = "substitute"
	// RuleNone: no estimate exists. A point that needs one is not scored.
	RuleNone Rule = "none"
)

// Estimation is a field's estimation rule.
type Estimation struct {
	Rule Rule `json:"rule" yaml:"rule"`
	// Setting is the stand-in, as configuration field names and values. Only with
	// RuleSubstitute.
	Setting map[string]any `json:"setting,omitempty" yaml:"setting,omitempty"`
	// Reason says why Setting stands in for the field. Only with RuleSubstitute.
	Reason string `json:"reason,omitempty" yaml:"reason,omitempty"`
	// Preserves is a sentence naming what the upstream resolves identically when the field is
	// left unset or stated as Setting. Only with RuleLeaveUnset or RuleSubstitute, and required
	// with ValidWhen.
	Preserves string `json:"preserves,omitempty" yaml:"preserves,omitempty"`
	// ValidWhen says when the stand-in is exact: the stand-in is exact for a recorded value
	// when at least one clause holds. A value no clause covers is not stood in for. Absent,
	// the rule applies to every value. Only with RuleLeaveUnset or RuleSubstitute. Exact
	// evaluates it.
	ValidWhen []Clause `json:"valid_when,omitempty" yaml:"valid_when,omitempty"`
	// Approximates is an execution-mode substitution for a field that has no exact stand-in:
	// for the recorded values and parts its clauses cover, the point is priced with Mode in
	// place of the mode the value selects, and carries that substitution by name (design
	// §11.3, "an execution mode is substituted"). It is never exact (Exact does not read it),
	// and is allowed only with rule none. Approximate evaluates it.
	Approximates *Approximation `json:"approximates,omitempty" yaml:"approximates,omitempty"`
}

// Approximation is the execution mode a field is priced as where no measured data describes
// the one its value selects, the evidence the approximation rests on, and what it leaves out.
type Approximation struct {
	// Mode is the setting the point is priced with instead, as configuration field names and
	// values: the execution mode substituted.
	Mode map[string]any `json:"mode" yaml:"mode"`
	// Evidence names the measurement that prices Mode, and why it is the nearest one.
	Evidence string `json:"evidence" yaml:"evidence"`
	// Differs is a sentence saying what differs between the mode the value selects and Mode.
	Differs string `json:"differs" yaml:"differs"`
	// When lists the clauses the approximation covers: a recorded value it applies to holds at
	// least one. A value no clause covers is not approximated. Required.
	When []Clause `json:"when" yaml:"when"`
}
