package version

import (
	"fmt"
	"os"
	"regexp"

	validate "github.com/inference-sim/inference-sim/substrate/contracts/check"
)

// commitSHA is a full upstream commit: 40 lowercase hex digits, the form stack.json records
// and a Result's engine record states.
var commitSHA = regexp.MustCompile(`^[0-9a-f]{40}$`)

// Decode reads the version document at path strictly, without validating it. A caller that
// reports the document's findings itself (the schema command) uses it.
func Decode(path string) (*Document, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var d Document
	if err := validate.DecodeStrict(path, data, &d); err != nil {
		return nil, err
	}
	return &d, nil
}

// Load reads and validates the version document at path.
func Load(path string) (*Document, error) {
	d, err := Decode(path)
	if err != nil {
		return nil, err
	}
	if p := d.Validate(); !p.OK() {
		return nil, fmt.Errorf("%s: %w", path, p)
	}
	return d, nil
}

// Parse reads a version document strictly and validates it. The document is JSON, and it is
// decoded as every BLIS document is (check.DecodeStrict, and JSON is YAML): an unknown key, a
// key that appears twice, a second document or a number that does not convert is refused.
// name is the file or source, for messages.
func Parse(name string, data []byte) (*Document, error) {
	var d Document
	if err := validate.DecodeStrict(name, data, &d); err != nil {
		return nil, err
	}
	if p := d.Validate(); !p.OK() {
		return nil, fmt.Errorf("%s: %w", name, p)
	}
	return &d, nil
}

// Validate checks a document on its own.
func (d *Document) Validate() *validate.Problems {
	p := &validate.Problems{}
	if d.InferenceSim == "" {
		p.Field("inference_sim", "required: the simulator release tag or commit this build runs")
	}
	if d.Substrate == "" {
		p.Field("substrate", "required: the substrate release this build embeds")
	}
	if len(d.Engines) == 0 {
		p.Field("engines", "required: one record per engine kind the build runs")
	}
	seen := map[string]bool{}
	for i := range d.Engines {
		e := &d.Engines[i]
		at := &validate.Problems{}
		e.validate(at)
		if e.Kind != "" {
			if seen[e.Kind] {
				at.Errorf("a second record for kind %q: a build reports one per kind", e.Kind)
			}
			seen[e.Kind] = true
		}
		p.Merge(fmt.Sprintf("engines[%d]", i), at)
	}
	if d.LLMD != nil {
		at := &validate.Problems{}
		d.LLMD.validate(at)
		p.Merge("llm_d", at)
	}
	return p
}

// validate checks one engine record.
func (e *Engine) validate(p *validate.Problems) {
	if e.Kind == "" {
		p.Field("kind", "required")
	}
	if e.Version == "" {
		p.Field("version", "required: the upstream release this build runs")
	}
	if !commitSHA.MatchString(e.Commit) {
		p.Field("commit", "must be the full upstream commit this build runs, 40 lowercase hex digits, got %q", e.Commit)
	}
	if e.KernelBehaviourVersion == "" {
		p.Field("kernel_behaviour_version", "required: the release whose engine behaviour the cost model runs")
	}
	if !commitSHA.MatchString(e.KernelBehaviourCommit) {
		p.Field("kernel_behaviour_commit", "must be the full commit of kernel_behaviour_version, 40 lowercase hex digits, got %q", e.KernelBehaviourCommit)
	}
	if len(e.Roles) == 0 {
		p.Field("roles", "required: at least the colocated role")
	}
	seen := map[string]bool{}
	for _, r := range e.Roles {
		if !r.Valid() {
			p.Field("roles", "%q is not a deployment role", r)
			continue
		}
		if seen[string(r)] {
			p.Field("roles", "%q appears twice", r)
		}
		seen[string(r)] = true
	}
}

// validate checks the router pin.
func (l *LLMD) validate(p *validate.Problems) {
	if l.Version == "" {
		p.Field("version", "required: the llm-d release the router fork is based on")
	}
	if !commitSHA.MatchString(l.Commit) {
		p.Field("commit", "must be the full llm-d commit, 40 lowercase hex digits, got %q", l.Commit)
	}
	if l.RouterFork == "" {
		p.Field("router_fork", "required: the fork release this build hosts")
	}
}
