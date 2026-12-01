package workload

import (
	"bytes"
	"embed"
	"fmt"
	"sort"

	"gopkg.in/yaml.v3"
)

// Client profiles: the timing of the load generators that drive a closed loop, by client
// identity. A profile belongs to the workload's client (the program that sends the requests),
// not to the server it sends them to, so it is keyed by the client's identity (the trace's
// client_id, or the name `--client` gives) and nothing else. A server-side jitter is the
// engine's host-overhead coefficients' business (substrate/registry, keyed by code identity and
// host CPU, VAL-14).
//
// A run takes a profile only where the client is named and an entry exists. With no entry the
// run is byte-identical to one without profiles (SIM-4); the shipped files are the only entries.

//go:embed clientprofiles/*.yaml
var clientProfileFS embed.FS

// ClientProfile is one client's fitted timing.
type ClientProfile struct {
	// Client is the identity the entry is keyed by.
	Client string `yaml:"client"`
	// Program names the code the entry describes (the load generator and the commit or version
	// the fit's measurements were taken with), so a different client is a different entry.
	Program string `yaml:"program"`
	// ReissueDelay is the delay between a response's end and the next request.
	ReissueDelay ReissueDelaySpec `yaml:"reissue_delay"`
	// Units states the unit of each field, as the coefficient registry does for its values.
	Units ClientProfileUnits `yaml:"units"`
	// Method is how the values were obtained: fitted, assumed or measured.
	Method string `yaml:"method"`
	// Fit records the data the values were fitted to and the objective, so the entry can be
	// refitted and audited. Empty for an assumed entry.
	Fit map[string]any `yaml:"fit,omitempty"`
	// Rationale is the reasoning, for a reader weighing the value.
	Rationale string `yaml:"rationale,omitempty"`
}

// ClientProfileUnits are the units of ClientProfile's fields.
type ClientProfileUnits struct {
	MedianUs string `yaml:"median_us"`
	Sigma    string `yaml:"sigma"`
}

// The units a profile must state. Checked at load, so a value in another unit is refused rather
// than read as microseconds.
const (
	ClientMedianUnit = "microseconds"
	ClientSigmaUnit  = "dimensionless"
)

type clientProfileFile struct {
	Kind     string          `yaml:"kind"`
	Profiles []ClientProfile `yaml:"profiles"`
}

// Validate checks one entry.
func (p *ClientProfile) Validate() error {
	if p.Client == "" {
		return fmt.Errorf("a client profile names no client")
	}
	if p.Program == "" {
		return fmt.Errorf("client profile %q names no program", p.Client)
	}
	if p.Units.MedianUs != ClientMedianUnit || p.Units.Sigma != ClientSigmaUnit {
		return fmt.Errorf("client profile %q states units %q and %q; reissue_delay is %s and %s",
			p.Client, p.Units.MedianUs, p.Units.Sigma, ClientMedianUnit, ClientSigmaUnit)
	}
	switch p.Method {
	case "fitted", "measured", "assumed":
	default:
		return fmt.Errorf("client profile %q has method %q; fitted, measured or assumed", p.Client, p.Method)
	}
	if p.Method == "fitted" && len(p.Fit) == 0 {
		return fmt.Errorf("client profile %q is fitted and records no fit", p.Client)
	}
	return p.ReissueDelay.Validate("client profile " + p.Client + ".reissue_delay")
}

// ParseClientProfiles reads a profile file's bytes, refusing unknown keys and invalid entries.
func ParseClientProfiles(data []byte) ([]ClientProfile, error) {
	var f clientProfileFile
	dec := yaml.NewDecoder(bytes.NewReader(data))
	dec.KnownFields(true)
	if err := dec.Decode(&f); err != nil {
		return nil, fmt.Errorf("client profiles: %w", err)
	}
	if f.Kind != "ClientProfileSet" {
		return nil, fmt.Errorf("client profiles: kind is %q, want ClientProfileSet", f.Kind)
	}
	seen := map[string]bool{}
	for i := range f.Profiles {
		if err := f.Profiles[i].Validate(); err != nil {
			return nil, err
		}
		if seen[f.Profiles[i].Client] {
			return nil, fmt.Errorf("client profiles: %q appears twice", f.Profiles[i].Client)
		}
		seen[f.Profiles[i].Client] = true
	}
	return f.Profiles, nil
}

// ClientProfiles is the table of the shipped profile files, by client identity.
func ClientProfiles() (map[string]ClientProfile, error) {
	entries, err := clientProfileFS.ReadDir("clientprofiles")
	if err != nil {
		return nil, err
	}
	names := make([]string, 0, len(entries))
	for _, e := range entries {
		names = append(names, e.Name())
	}
	sort.Strings(names)
	out := map[string]ClientProfile{}
	for _, n := range names {
		data, err := clientProfileFS.ReadFile("clientprofiles/" + n)
		if err != nil {
			return nil, err
		}
		ps, err := ParseClientProfiles(data)
		if err != nil {
			return nil, fmt.Errorf("clientprofiles/%s: %w", n, err)
		}
		for _, p := range ps {
			if _, dup := out[p.Client]; dup {
				return nil, fmt.Errorf("clientprofiles/%s: client %q is in another file too", n, p.Client)
			}
			out[p.Client] = p
		}
	}
	return out, nil
}

// ClientNone is the `--client` value that takes no profile even where the trace names a client
// that has one.
const ClientNone = "none"

// ReissueFor is the reissue delay the profile of client gives, or nil: no entry, or ClientNone.
func ReissueFor(client string) (*ReissueDelaySpec, error) {
	if client == "" || client == ClientNone {
		return nil, nil
	}
	table, err := ClientProfiles()
	if err != nil {
		return nil, err
	}
	p, ok := table[client]
	if !ok {
		return nil, nil
	}
	r := p.ReissueDelay
	if !r.Active() {
		return nil, nil
	}
	return &r, nil
}

// ApplyClientProfiles gives every blueprint the reissue delay of its client's profile. override
// names the client whose profile every session takes instead (the `--client` flag); "" takes each
// blueprint's own ClientID, and ClientNone takes none. A blueprint that already states a delay
// keeps it.
func ApplyClientProfiles(blueprints []SessionBlueprint, override string) error {
	if override == ClientNone {
		return nil
	}
	cache := map[string]*ReissueDelaySpec{}
	for i := range blueprints {
		if blueprints[i].Reissue != nil {
			continue
		}
		id := blueprints[i].ClientID
		if override != "" {
			id = override
		}
		r, ok := cache[id]
		if !ok {
			var err error
			if r, err = ReissueFor(id); err != nil {
				return err
			}
			cache[id] = r
		}
		blueprints[i].Reissue = r
	}
	return nil
}
