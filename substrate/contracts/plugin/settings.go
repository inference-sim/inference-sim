package plugin

import (
	"bytes"
	"errors"
	"slices"
)

// Configured is what every plugin instance implements to report its settings as it resolved
// them (#2888 H7): each setting it runs with, the defaults it filled in included, in the
// plugin's canonical form, and where each one came from. A seam's host asks an instance for
// them through Instance.Settings once, after the factory returns and before the run's first
// event, and refuses the run at start-up when they break the configuration rule
// (contracts/plugin/pluginconfig); the run's Result records them (H2).
//
// It is an interface of its own, not part of the factory's signature, so a seam's instance
// interface and its registrations are unchanged by it, and the settings reported are those of
// the instance that runs: the factory has already decoded them to build it.
type Configured interface {
	Settings() (Settings, error)
}

// Settings is a plugin instance's report of its settings (Configured).
type Settings struct {
	// Canonical is every setting the instance runs with, defaults included, as one YAML
	// mapping (JSON is a subset) in the plugin's canonical form: the same settings give the same
	// bytes, however the deployment spelled them. Empty when the plugin takes no settings.
	Canonical []byte
	// Sources says where each setting in Canonical came from, one entry per setting.
	Sources []SettingSource
}

// SettingSource is where one setting's value came from.
type SettingSource struct {
	// Setting is the setting's path in Canonical, its keys joined by '.', such as "target" or
	// "window.seconds". It may name a mapping, which is then one setting with one source.
	Setting string
	// Kind is where the value came from.
	Kind SourceKind
}

// SourceKind is where a setting's value came from, in the input-source kinds BLIS uses for
// every resolved input (SIM-20). Their values are the Result's own (result.SourceKind).
type SourceKind string

const (
	// SourceDocument: the deployment stated the setting in the entry's settings.
	SourceDocument SourceKind = "document"
	// SourceSchemaDefault: the deployment left the setting out and the plugin's own settings
	// schema names the default it used.
	SourceSchemaDefault SourceKind = "schema_default"
	// SourceUpstreamDefault: the deployment left the setting out and the plugin applies the
	// default of the upstream it models, as the upstream would apply it.
	SourceUpstreamDefault SourceKind = "upstream_default"
)

// Settings returns the instance's report of its settings (Configured), through Guard as the
// call "Settings". It refuses, with a *CallError, an instance whose plugin does not implement
// Configured and a call after Finish. The report is the caller's own copy.
func (in *Instance[I, R]) Settings() (Settings, error) {
	const call = "Settings"
	if in.finished {
		return Settings{}, &CallError{ID: in.id, Call: call, Err: errors.New("the instance is already finished")}
	}
	c, ok := any(in.plugin).(Configured)
	if !ok {
		return Settings{}, &CallError{ID: in.id, Call: call, Err: errors.New("the plugin does not report its settings: every plugin implements plugin.Configured")}
	}
	var s Settings
	err := Guard(in.id, call, func() error {
		var err error
		s, err = c.Settings()
		return err
	})
	if err != nil {
		return Settings{}, err
	}
	return Settings{Canonical: bytes.Clone(s.Canonical), Sources: slices.Clone(s.Sources)}, nil
}
