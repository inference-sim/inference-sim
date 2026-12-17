package pluginrec

import (
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/check"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
)

// lowerHex64 is a sha256 in lowercase hex.
var lowerHex64 = regexp.MustCompile(`^[0-9a-f]{64}$`)

// pluginInstanceID is an instance ID's form, seam/name#position, with the names of
// contracts/plugin.
var pluginInstanceID = regexp.MustCompile(`^([A-Za-z0-9][A-Za-z0-9._-]*)/([A-Za-z0-9][A-Za-z0-9._-]*)#(0|[1-9][0-9]*)$`)

// unversioned reports whether a module version names no version.
func unversioned(v string) bool { return v == "" || v == "(devel)" }

// Validate holds the record to #2888 H2, reporting under plugins, its key in the Result.
// stated are the simulated sections the Result states (result.Result.SimulatedSections).
func (pl *Record) Validate(p *validate.Problems, stated []string) {
	if len(pl.Instances) == 0 {
		p.Field("plugins.instances", "a run that used no plugin has no plugins record")
	}
	pl.Build.Main.validate(p, "plugins.build.main")
	pl.Build.BLIS.validate(p, "plugins.build.blis")
	type key struct {
		seam string
		pos  int
	}
	var prev *key
	ids := map[string]bool{}
	acted := []string{}
	modules := []Module{pl.Build.Main, pl.Build.BLIS}
	for i, in := range pl.Instances {
		at := fmt.Sprintf("plugins.instances[%d]", i)
		m := pluginInstanceID.FindStringSubmatch(in.ID)
		if m == nil {
			p.Field(at+".id", "is seam/name#position, got %q", in.ID)
		} else {
			pos, _ := strconv.Atoi(m[3])
			k := key{m[1], pos}
			if ids[in.ID] {
				p.Field(at+".id", "instance %s is recorded twice", in.ID)
			} else if prev != nil && (k.seam < prev.seam || (k.seam == prev.seam && k.pos <= prev.pos)) {
				p.Field(at+".id", "instances are sorted by seam and then position, each position once")
			}
			prev = &k
			in.Settings.validate(p, at+".settings", m[1], m[3])
		}
		ids[in.ID] = true
		if in.Acted {
			acted = append(acted, in.ID)
		}
		in.Module.validate(p, at+".module")
		modules = append(modules, in.Module)
		switch {
		case in.Package == "":
			p.Field(at+".package", "required: the package of the plugin's registered factory")
		case in.Package == "main":
			if in.Module.Path != pl.Build.Main.Path {
				p.Field(at+".module", "a factory of the main package is in the main module %q, got %q", pl.Build.Main.Path, in.Module.Path)
			}
		case in.Package != in.Module.Path && !strings.HasPrefix(in.Package, in.Module.Path+"/"):
			p.Field(at+".module", "package %q is not in module %q; the module is the one that holds the factory's package", in.Package, in.Module.Path)
		}
		validateParameters(p, at+".parameters", in.Parameters)
		if in.Evidence != nil {
			in.Evidence.validate(p, at+".evidence")
		}
		if in.ControlLoop != nil {
			in.ControlLoop.validate(p, at, in)
		} else if m != nil && m[1] == ControlLoopSeam {
			p.Field(at+".control_loop", "required: control loop %s states the upstream controller it models and its validation status (SIM-14)", in.ID)
		}
	}
	pl.Build.Reproducibility.validate(p, modules)
	slices.Sort(acted)
	// The conservative rule: every acted instance is a dependency of every simulated section
	// the Result states, and nothing else is listed.
	want := map[string][]string{}
	if len(acted) > 0 {
		for _, s := range stated {
			want[s] = acted
		}
	}
	for _, s := range sortedKeys(pl.Sections) {
		if _, ok := want[s]; !ok {
			p.Field("plugins.sections."+s, "lists dependencies of a section that is not a simulated section the Result states, or that no instance that acted reaches; the instances that acted are %v", acted)
		}
	}
	for _, s := range sortedKeys(want) {
		if got := pl.Sections[s]; !slices.Equal(got, want[s]) {
			p.Field("plugins.sections."+s, "depends on %v, the instances that acted (an instance that acted is a dependency of every simulated section), got %v", want[s], got)
		}
	}
}

func (m Module) validate(p *validate.Problems, at string) {
	if m.Path == "" {
		p.Field(at+".path", "required")
	}
	if m.Version == "" {
		p.Field(at+".version", "required: the version the build information states, or (devel)")
	}
	if rp := m.Replace; rp != nil {
		switch {
		case rp.Local && (rp.Path != "" || rp.Version != ""):
			p.Field(at+".replace", "a local replacement records no path or version (a host path is never a value)")
		case !rp.Local && (rp.Path == "" || rp.Version == ""):
			p.Field(at+".replace", "a module replacement names its path and version")
		}
	}
}

// validate holds the status to the reasons, and the reasons to the modules the record names:
// each unversioned or locally replaced module among them is a reason.
func (rp Reproducibility) validate(p *validate.Problems, modules []Module) {
	const at = "plugins.build.reproducibility"
	need := map[ReproducibilityReason]bool{}
	for _, m := range modules {
		if unversioned(m.Version) && m.Path != "" {
			need[ReproducibilityReason{ReasonUnversionedModule, m.Path}] = true
		}
		if m.Replace != nil && m.Replace.Local && m.Path != "" {
			need[ReproducibilityReason{ReasonLocalReplacement, m.Path}] = true
		}
	}
	for i, r := range rp.Reasons {
		rat := fmt.Sprintf("%s.reasons[%d]", at, i)
		switch r.Reason {
		case ReasonDirtyTree, ReasonUnversionedModule, ReasonLocalReplacement:
		default:
			p.Field(rat+".reason", "%q is not one of dirty_tree, unversioned_module, local_replacement", r.Reason)
		}
		if r.Module == "" {
			p.Field(rat+".module", "required: the module the reason is about")
		}
		if i > 0 {
			q := rp.Reasons[i-1]
			if r.Reason < q.Reason || (r.Reason == q.Reason && r.Module <= q.Module) {
				p.Field(rat, "reasons are sorted by reason and module, each once")
			}
		}
		delete(need, r)
	}
	for _, r := range sortedReasons(need) {
		p.Field(at+".reasons", "module %s needs the reason %s", r.Module, r.Reason)
	}
	switch rp.Status {
	case Reproducible:
		if len(rp.Reasons) > 0 {
			p.Field(at+".status", "a reproducible build has no reason not to be")
		}
		if rp.ExecutableSHA256 != "" {
			p.Field(at+".executable_sha256", "only a not_reproducible build records its executable's digest")
		}
	case NotReproducible:
		if len(rp.Reasons) == 0 {
			p.Field(at+".reasons", "a not_reproducible build states why")
		}
		if !lowerHex64.MatchString(rp.ExecutableSHA256) {
			p.Field(at+".executable_sha256", "a not_reproducible build records the sha256 of its executable, 64 lowercase hex digits, got %q", rp.ExecutableSHA256)
		}
	default:
		p.Field(at+".status", "%q is not one of reproducible, not_reproducible", rp.Status)
	}
}

func sortedReasons(m map[ReproducibilityReason]bool) []ReproducibilityReason {
	out := make([]ReproducibilityReason, 0, len(m))
	for r := range m {
		out = append(out, r)
	}
	slices.SortFunc(out, func(a, b ReproducibilityReason) int {
		if c := strings.Compare(string(a.Reason), string(b.Reason)); c != 0 {
			return c
		}
		return strings.Compare(a.Module, b.Module)
	})
	return out
}

// validate holds an instance's settings to SIM-20: each setting has a source, a document or a
// default, and is named under the instance's own entry of the deployment.
func (s Settings) validate(p *validate.Problems, at, seam, position string) {
	prefix := "scenario." + seam + ".plugins[" + position + "].settings."
	for i, r := range s.Resolved {
		rat := fmt.Sprintf("%s.resolved[%d]", at, i)
		if i > 0 && r.Field <= s.Resolved[i-1].Field {
			p.Field(rat+".field", "settings are listed once each, sorted by field")
		}
		switch r.Source.Kind {
		case "":
			p.Field(rat+".source", "setting %q has no source; every setting states where its value came from (SIM-20)", r.Field)
		case SourceDocument, SourceSchemaDefault, SourceUpstreamDefault:
			if r.Source.Document == "" || r.Source.Field == "" {
				p.Field(rat+".source", "a %s source names the document and the field", r.Source.Kind)
			}
		default:
			p.Field(rat+".source.kind", "a plugin setting comes from the document, a schema default or an upstream default, got %q", r.Source.Kind)
		}
		if !strings.HasPrefix(r.Field, prefix) || len(r.Field) == len(prefix) {
			p.Field(rat+".field", "names a setting of the instance's entry, %s<setting>, got %q", prefix, r.Field)
		}
	}
}

// validateParameters holds modeled parameters to the registry coefficient's rule, and to the
// plugins' stricter one: a source whatever the method.
func validateParameters(p *validate.Problems, at string, ps []Parameter) {
	for i, m := range ps {
		mat := fmt.Sprintf("%s[%d]", at, i)
		switch {
		case m.Name == "":
			p.Field(mat+".name", "required")
		case i > 0 && m.Name <= ps[i-1].Name:
			p.Field(mat+".name", "parameters are sorted by name, each once")
		}
		if strings.TrimSpace(m.Units) == "" {
			p.Field(mat+".units", "required: the value's unit")
		}
		coefficient.ValidateProvenance(p, mat, m.Value, m.Provenance())
		if len(m.Sources) == 0 {
			p.Field(mat+".sources", "a plugin's modeled parameter cites at least one source, whatever its method (%q)", m.Method)
		}
	}
}

func (e Evidence) validate(p *validate.Problems, at string) {
	switch e.Status {
	case EvidenceValidated, EvidenceVerified, EvidenceConformant:
	default:
		p.Field(at+".status", "%q is not one of validated, verified, conformant", e.Status)
	}
	st := e.Strength
	if strings.TrimSpace(st.Coverage) == "" {
		p.Field(at+".strength.coverage", "required: what the evidence covers")
	}
	if st.Cases < 1 {
		p.Field(at+".strength.cases", "the evidence checked at least one case, got %d", st.Cases)
	}
	if st.Sampling != SamplingExhaustive && st.Sampling != SamplingSampled {
		p.Field(at+".strength.sampling", "%q is not one of exhaustive, sampled", st.Sampling)
	}
	if strings.TrimSpace(st.Bound) == "" {
		p.Field(at+".strength.bound", "required: the bound the evidence states, such as exact")
	}
	if len(e.Sources) == 0 {
		p.Field(at+".sources", "required: where the evidence is")
	}
	coefficient.ValidateSources(p, at+".sources", e.Sources)
}

func sortedKeys[V any](m map[string]V) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	slices.Sort(out)
	return out
}

// validate holds a control loop's part of instance in to SIM-14: it is an instance of the
// control-loop seam, it names the upstream controller and version it models, and it states
// evidence whose kind gives it a status in the list of control loops' terms, which is the status
// it records.
func (c ControlLoop) validate(p *validate.Problems, at string, in Instance) {
	if m := pluginInstanceID.FindStringSubmatch(in.ID); m != nil && m[1] != ControlLoopSeam {
		p.Field(at+".control_loop", "only an instance of seam %s is a control loop, got seam %q", ControlLoopSeam, m[1])
	}
	for _, f := range []struct{ key, v, what string }{
		{"controller", c.Upstream.Controller, "the upstream controller it models (SIM-14)"},
		{"version", c.Upstream.Version, "the version of the controller it models"},
	} {
		switch strings.TrimSpace(f.v) {
		case "":
			p.Field(at+".control_loop.upstream."+f.key, "required: control loop %s names %s", in.ID, f.what)
		case f.v:
		default:
			p.Field(at+".control_loop.upstream."+f.key, "%q starts or ends with white space", f.v)
		}
	}
	if in.Evidence == nil {
		p.Field(at+".evidence", "control loop %s states no evidence; a control loop states where its evidence is and whether it is verified or validated (SIM-14, design 8.9)", in.ID)
		return
	}
	want, ok := ControlLoopStatusOf(in.Evidence.Status)
	if !ok {
		p.Field(at+".evidence.status", "control loop %s states %q evidence, which gives it no status in the list of control loops' terms; its evidence is verified or validated", in.ID, in.Evidence.Status)
		return
	}
	if c.Status != want {
		p.Field(at+".control_loop.status", "is %q, the status its %s evidence gives, got %q", want, in.Evidence.Status, c.Status)
	}
}
