package pluginrecord

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"reflect"
	"runtime/debug"
	"slices"
	"strings"

	validate "github.com/inference-sim/inference-sim/substrate/contracts/check"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin"
	"github.com/inference-sim/inference-sim/substrate/contracts/plugin/pluginconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result/pluginrec"
)

// Evidenced is what a plugin instance implements to report the numbers its model rests on and
// the evidence for its behaviour. It is an interface of its own, as plugin.Configured is, so a
// seam's instance interface and its factories are unchanged by it, and a plugin with nothing to
// report does not implement it. The host reads it once, at start-up (HostedOf).
type Evidenced interface {
	Evidence() (Evidence, error)
}

// Evidence is a plugin instance's report of its modeled parameters and its evidence.
type Evidence struct {
	// Parameters are the plugin's modeled parameters, each with the registry coefficient's
	// evidence fields and a source.
	Parameters []pluginrec.Parameter
	// Status is the evidence for the plugin's behaviour: its kind, its strength and where it
	// is. Nil when the plugin states none.
	Status *pluginrec.Evidence
}

// Hosted is one plugin instance of a run, as its host hands it to the record.
type Hosted struct {
	ID plugin.InstanceID
	// Package is the import path of the package of the instance's registered factory
	// (plugin.Instance.Package).
	Package string
	// Settings are the instance's resolved settings (pluginconfig.Resolve).
	Settings pluginconfig.Resolved
	// Evidence is what the instance reported through Evidenced, or none.
	Evidence Evidence
	// Upstream is, for a control loop, the upstream controller it models, which its seam's
	// host reads from the loop's registration; nil for a plugin of any other seam. Start records
	// it with the status the loop's evidence gives (pluginrec.ControlLoopStatusOf), and refuses
	// a loop whose evidence gives none.
	Upstream *pluginrec.Upstream
}

// HostedOf reads an instance a run built (pluginconfig.Build) for the record: its factory's
// package, its settings, and its evidence, through the instance's guard as the call "Evidence"
// (a plugin that does not implement Evidenced reports none). The evidence is the caller's copy.
func HostedOf[I plugin.Finisher[R], R any](in pluginconfig.Instance[I, R]) (Hosted, error) {
	h := Hosted{ID: in.ID(), Package: in.Package(), Settings: in.Resolved}
	err := in.Call("Evidence", func(p I) error {
		e, ok := any(p).(Evidenced)
		if !ok {
			return nil
		}
		ev, err := e.Evidence()
		h.Evidence = cloneEvidence(ev)
		return err
	})
	if err != nil {
		return Hosted{}, err
	}
	return h, nil
}

func cloneEvidence(e Evidence) Evidence {
	out := Evidence{Parameters: slices.Clone(e.Parameters)}
	for i := range out.Parameters {
		out.Parameters[i].Sources = slices.Clone(out.Parameters[i].Sources)
		out.Parameters[i].Validated = slices.Clone(out.Parameters[i].Validated)
	}
	if e.Status != nil {
		s := *e.Status
		s.Sources = slices.Clone(s.Sources)
		out.Status = &s
	}
	return out
}

// Build is the binary a run's plugins are built into: its build information, and the digest of
// its executable, which Start asks for only when the build is not reproducible.
type Build struct {
	Info             *debug.BuildInfo
	ExecutableSHA256 func() (string, error)
}

// RunningBuild is the running binary's build.
func RunningBuild() Build {
	info, _ := debug.ReadBuildInfo()
	return Build{Info: info, ExecutableSHA256: runningExecutableSHA256}
}

// runningExecutableSHA256 is the sha256 of the running executable, lowercase hex.
func runningExecutableSHA256() (string, error) {
	path, err := os.Executable()
	if err != nil {
		return "", err
	}
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// blisPackage is a package of BLIS's module, whose module entry is BLIS's.
var blisPackage = reflect.TypeOf(plugin.InstanceID{}).PkgPath()

// BLISModule is BLIS's module entry in the build information: the main module when BLIS is the
// binary's main module, else BLIS's entry among its dependencies (a plugin binary). False when
// the build information names neither.
func BLISModule(info *debug.BuildInfo) (debug.Module, bool) { return ModuleOf(info, blisPackage) }

// ModuleOf is the module of the build that holds the package pkg: the main module for "main",
// else the module whose path is the longest that is pkg or a prefix of it at a '/'. False when
// the build information names none.
func ModuleOf(info *debug.BuildInfo, pkg string) (debug.Module, bool) {
	if info == nil || pkg == "" {
		return debug.Module{}, false
	}
	if pkg == "main" {
		return info.Main, info.Main.Path != ""
	}
	var best *debug.Module
	for _, m := range append([]*debug.Module{&info.Main}, info.Deps...) {
		if m == nil || m.Path == "" || (pkg != m.Path && !strings.HasPrefix(pkg, m.Path+"/")) {
			continue
		}
		if best == nil || len(m.Path) > len(best.Path) {
			best = m
		}
	}
	if best == nil {
		return debug.Module{}, false
	}
	return *best, true
}

// LocalReplacement reports whether the build replaced m by a local directory. Build information
// gives such a replacement no version, or "(devel)"; a replacement by another module always
// has one.
func LocalReplacement(m debug.Module) bool {
	return m.Replace != nil && (m.Replace.Version == "" || m.Replace.Version == "(devel)")
}

// moduleRecord is a module as the Result records it; a local replacement records no path.
func moduleRecord(m debug.Module) pluginrec.Module {
	out := pluginrec.Module{Path: m.Path, Version: m.Version}
	if out.Version == "" {
		out.Version = "(devel)"
	}
	if r := m.Replace; r != nil {
		if LocalReplacement(m) {
			out.Replace = &pluginrec.ModuleReplace{Local: true}
		} else {
			out.Replace = &pluginrec.ModuleReplace{Path: r.Path, Version: r.Version}
		}
	}
	return out
}

// Recorder is what a seam's host calls during a run: Acted, when an instance returned an action
// or priced a value, which makes it a dependency of every simulated section. Calling it again
// for the same instance changes nothing.
type Recorder interface {
	Acted(id plugin.InstanceID) error
}

// Record is the plugin record of one run, from its start to its Result.
type Record struct {
	plugins  pluginrec.Record
	index    map[plugin.InstanceID]int
	attached bool
}

var _ Recorder = (*Record)(nil)

// Start begins the record of a run's plugin instances, at start-up, before the run's first
// event. It returns nil for a run with no instance, whose Result gets no record. It refuses,
// naming the instance: an instance given twice, settings resolved for another instance, a
// factory package the build information names no module for, and a record the Result's rule
// refuses (a setting with no source, a modeled parameter the registry coefficient's rule
// rejects or that cites no source, evidence outside its vocabulary or without its strength, a
// control loop with no upstream controller, no version of it, or evidence that is absent or
// conformant).
// It refuses build information it does not have, and a not_reproducible build whose
// executable's digest it cannot read.
func Start(b Build, hosted []Hosted) (*Record, error) {
	if len(hosted) == 0 {
		return nil, nil
	}
	if b.Info == nil || b.Info.Main.Path == "" {
		return nil, errors.New("plugins: the binary carries no module build information (it was built from a file list, or outside Go modules), so no plugin's module and version can be recorded; build it as a Go module")
	}
	hs := slices.Clone(hosted)
	slices.SortFunc(hs, func(a, c Hosted) int {
		if d := strings.Compare(a.ID.Seam, c.ID.Seam); d != 0 {
			return d
		}
		return a.ID.Position - c.ID.Position
	})
	blis, ok := BLISModule(b.Info)
	if !ok {
		return nil, fmt.Errorf("plugins: the build information names no module holding %s, BLIS's", blisPackage)
	}
	rec := &Record{index: map[plugin.InstanceID]int{}}
	rec.plugins.Build.Main = moduleRecord(b.Info.Main)
	rec.plugins.Build.BLIS = moduleRecord(blis)
	for i, h := range hs {
		if _, dup := rec.index[h.ID]; dup {
			return nil, fmt.Errorf("plugin %s is given twice", h.ID)
		}
		rec.index[h.ID] = i
		if h.Settings.ID != h.ID {
			return nil, fmt.Errorf("plugin %s: its settings are those of %s", h.ID, h.Settings.ID)
		}
		mod, ok := ModuleOf(b.Info, h.Package)
		if !ok {
			return nil, fmt.Errorf("plugin %s: the build information names no module holding its factory's package %q, so its version cannot be recorded", h.ID, h.Package)
		}
		// The record is the caller's copy from here on, so nothing the caller holds can change
		// it after it is validated.
		ev := cloneEvidence(h.Evidence)
		in := pluginrec.Instance{
			ID: h.ID.String(), Module: moduleRecord(mod), Package: h.Package,
			Settings:   pluginrec.Settings{Canonical: string(h.Settings.Canonical), Resolved: settingsOf(h.Settings.Inputs)},
			Parameters: ev.Parameters, Evidence: ev.Status,
		}
		slices.SortStableFunc(in.Parameters, func(a, c pluginrec.Parameter) int { return strings.Compare(a.Name, c.Name) })
		if h.Upstream != nil {
			// The status is the evidence's, never stated apart from it; evidence that gives
			// none leaves it empty, which the Result's rule refuses below, naming the loop.
			in.ControlLoop = &pluginrec.ControlLoop{Upstream: *h.Upstream}
			if ev.Status != nil {
				in.ControlLoop.Status, _ = pluginrec.ControlLoopStatusOf(ev.Status.Status)
			}
		}
		rec.plugins.Instances = append(rec.plugins.Instances, in)
	}
	reasons := reasonsOf(b.Info, rec.plugins)
	rec.plugins.Build.Reproducibility = pluginrec.Reproducibility{Status: pluginrec.Reproducible}
	if len(reasons) > 0 {
		if b.ExecutableSHA256 == nil {
			return nil, errors.New("plugins: the build is not reproducible and no digest of its executable is available")
		}
		d, err := b.ExecutableSHA256()
		if err != nil {
			return nil, fmt.Errorf("plugins: the build is not reproducible, and its executable's sha256 cannot be read: %w", err)
		}
		rec.plugins.Build.Reproducibility = pluginrec.Reproducibility{Status: pluginrec.NotReproducible, Reasons: reasons, ExecutableSHA256: d}
	}
	if err := check(rec.plugins); err != nil {
		return nil, err
	}
	return rec, nil
}

// reasonsOf are the reasons a build is not reproducible, sorted by reason and module: a dirty
// main module, each module the record names that has no version, each other module of the
// build that has no version and no replacement (a Go workspace links each of its modules as a
// (devel) dependency, so nothing in the record would identify that module's code), and each
// module of the build replaced by a local directory.
func reasonsOf(info *debug.BuildInfo, pl pluginrec.Record) []pluginrec.ReproducibilityReason {
	set := map[pluginrec.ReproducibilityReason]bool{}
	dirty := strings.HasSuffix(info.Main.Version, "+dirty")
	for _, s := range info.Settings {
		if s.Key == "vcs.modified" && s.Value == "true" {
			dirty = true
		}
	}
	if dirty {
		set[pluginrec.ReproducibilityReason{Reason: pluginrec.ReasonDirtyTree, Module: info.Main.Path}] = true
	}
	named := []pluginrec.Module{pl.Build.Main, pl.Build.BLIS}
	for _, in := range pl.Instances {
		named = append(named, in.Module)
	}
	for _, m := range named {
		if m.Version == "(devel)" {
			set[pluginrec.ReproducibilityReason{Reason: pluginrec.ReasonUnversionedModule, Module: m.Path}] = true
		}
	}
	for _, m := range info.Deps {
		if m != nil && m.Replace == nil && (m.Version == "" || m.Version == "(devel)") {
			set[pluginrec.ReproducibilityReason{Reason: pluginrec.ReasonUnversionedModule, Module: m.Path}] = true
		}
	}
	for _, m := range append([]*debug.Module{&info.Main}, info.Deps...) {
		if m != nil && LocalReplacement(*m) {
			set[pluginrec.ReproducibilityReason{Reason: pluginrec.ReasonLocalReplacement, Module: m.Path}] = true
		}
	}
	out := make([]pluginrec.ReproducibilityReason, 0, len(set))
	for r := range set {
		out = append(out, r)
	}
	slices.SortFunc(out, func(a, b pluginrec.ReproducibilityReason) int {
		if d := strings.Compare(string(a.Reason), string(b.Reason)); d != 0 {
			return d
		}
		return strings.Compare(a.Module, b.Module)
	})
	return out
}

// Acted records that an instance returned an action or priced a value. It refuses an instance
// the record does not hold, and a call after Attach.
func (r *Record) Acted(id plugin.InstanceID) error {
	if r == nil {
		return fmt.Errorf("plugin %s: the run records no plugin", id)
	}
	if r.attached {
		return fmt.Errorf("plugin %s: the record is already in the Result", id)
	}
	i, ok := r.index[id]
	if !ok {
		return fmt.Errorf("plugin %s: the run has no such instance", id)
	}
	r.plugins.Instances[i].Acted = true
	return nil
}

// Attach puts the record in res, after the run's last event: every instance that acted is a
// dependency of every simulated section res states. A nil record (a run with no plugin)
// leaves res unchanged. It refuses a Result that already has a record and a second Attach.
// The record was held to the Result's rule at Start, and the sections it adds follow that
// rule by construction.
func (r *Record) Attach(res *result.Result) error {
	if r == nil {
		return nil
	}
	if r.attached {
		return errors.New("plugins: the record is already in a Result")
	}
	if res.Plugins != nil {
		return errors.New("plugins: the Result already has a plugins record")
	}
	pl := r.plugins
	pl.Instances = slices.Clone(pl.Instances)
	var acted []string
	for _, in := range pl.Instances {
		if in.Acted {
			acted = append(acted, in.ID)
		}
	}
	slices.Sort(acted)
	pl.Sections = nil
	if len(acted) > 0 {
		pl.Sections = map[string][]string{}
		for _, s := range res.SimulatedSections() {
			pl.Sections[s] = slices.Clone(acted)
		}
	}
	res.Plugins = &pl
	r.attached = true
	return nil
}

// check holds the record to its rule as it stands at start-up, before any instance acted, so
// no section depends on one yet.
func check(pl pluginrec.Record) error {
	p := &validate.Problems{}
	pl.Validate(p, nil)
	var msgs []string
	for _, e := range p.Errors() {
		msgs = append(msgs, e.Path+": "+e.Message)
	}
	if len(msgs) > 0 {
		return fmt.Errorf("plugins: the record breaks the Result's rule: %s", strings.Join(msgs, "; "))
	}
	return nil
}

// settingsOf are a plugin's resolved settings (pluginconfig.Resolved) as the record keeps them.
func settingsOf(inputs []result.ResolvedInput) []pluginrec.Setting {
	var out []pluginrec.Setting
	for _, in := range inputs {
		out = append(out, pluginrec.Setting{Field: in.Field, Value: in.Value, Source: pluginrec.SettingSource{
			Kind: pluginrec.SourceKind(in.Source.Kind), Document: in.Source.Document, Field: in.Source.Field}})
	}
	return out
}
