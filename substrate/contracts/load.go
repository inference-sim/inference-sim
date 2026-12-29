package contracts

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strings"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/contracts/check"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/acceptance"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/connector"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/evaluation"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/frame"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/homes"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/kernelimpls"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/measurement"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/pointrecord"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/routertable"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/routing"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/scenario"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/stewardship"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/workload"
)

// Loading is separate from validation on purpose. A parse failure and a validation
// failure need different responses — the first is a malformed file, the second a
// well-formed document that says something wrong — and a combined call would report
// them through one channel.
//
// Every loader rejects unknown fields. A misspelled key that parsed silently would
// leave a document that validates while omitting the setting its author intended,
// which is the failure mode hardest to notice: the document looks right and the
// estimate is wrong for a reason nothing reports.

// LoadScenario reads a scenario document. It does not validate; call Validate.
func LoadScenario(path string) (*scenario.Scenario, error) {
	var s scenario.Scenario
	if err := decodeStrict(path, &s); err != nil {
		return nil, err
	}
	return &s, nil
}

// LoadBundle reads a scenario and the deployment applied to it from one file, as two YAML
// documents separated by `---`, with the same strict decoding as LoadScenario and
// LoadDeployment. A measurement row names a deployment by a single filename, which is why
// the pair shares a file.
//
// It does not run Validate; call that for the documents' rules. It does refuse, naming the
// file, a shape no caller can use: an empty file, a file with no deployment document, and a
// deployment with no pools. Every caller reads at least one pool,
// several as Pools[0] without a length check of their own, so refusing a pool-less
// deployment here turns what would be an index panic far from the file into an error that
// names it.
func LoadBundle(path string) (*scenario.Scenario, *deployment.Deployment, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, fmt.Errorf("opening %s: %w", path, err)
	}
	defer func() { _ = f.Close() }() // read-only: a close error loses nothing

	data, err := io.ReadAll(f)
	if err != nil {
		return nil, nil, fmt.Errorf("reading %s: %w", path, err)
	}
	if err := validate.CheckSize(path, len(data)); err != nil {
		return nil, nil, err
	}
	// Each of the two documents is held to the strict rules before it is decoded.
	check := yaml.NewDecoder(bytes.NewReader(data))
	for i, target := range []reflect.Type{reflect.TypeOf(&scenario.Scenario{}), reflect.TypeOf(&deployment.Deployment{})} {
		var doc yaml.Node
		if err := check.Decode(&doc); err != nil {
			break // the decode below reports an empty or a one-document file
		}
		if err := validate.CheckNode(&doc, target); err != nil {
			return nil, nil, fmt.Errorf("decoding the %s in %s: %w", []string{"scenario", "deployment"}[i], path, err)
		}
	}
	dec := yaml.NewDecoder(bytes.NewReader(data))
	dec.KnownFields(true)

	var sc scenario.Scenario
	if err := dec.Decode(&sc); err != nil {
		if errors.Is(err, io.EOF) {
			return nil, nil, fmt.Errorf("%s is empty: a kernel needs a scenario and the "+
				"deployment applied to it", path)
		}
		return nil, nil, fmt.Errorf("decoding the scenario in %s: %w", path, homes.Annotate(err, homes.Scenario))
	}

	var dep deployment.Deployment
	if err := dec.Decode(&dep); err != nil {
		if errors.Is(err, io.EOF) {
			return nil, nil, fmt.Errorf("%s holds a scenario but no deployment: the pools "+
				"a kernel prices live in a second YAML document, separated by `---`", path)
		}
		return nil, nil, fmt.Errorf("decoding the deployment in %s: %w", path, homes.Annotate(err, homes.Deployment))
	}
	if err := dec.Decode(&yaml.Node{}); !errors.Is(err, io.EOF) {
		return nil, nil, fmt.Errorf("%s holds more than a scenario and a deployment: a third "+
			"YAML document would be ignored", path)
	}

	if len(dep.Pools) == 0 {
		return nil, nil, fmt.Errorf(
			"the deployment in %s declares no pools: there is nothing to price", path)
	}

	return &sc, &dep, nil
}

// LoadDeployment reads a deployment document — the tunable configuration applied to a
// scenario. It does not validate; call Validate.
func LoadDeployment(path string) (*deployment.Deployment, error) {
	var d deployment.Deployment
	if err := decodeStrict(path, &d); err != nil {
		return nil, err
	}
	return &d, nil
}

// LoadModelGraph reads a derived model graph.
func LoadModelGraph(path string) (*model.Graph, error) { return loadFile(path, ParseModelGraph) }

// ParseModelGraph decodes a derived model graph from data, naming path in an error.
func ParseModelGraph(path string, data []byte) (*model.Graph, error) {
	var g model.Graph
	if err := decodeStrictBytes(path, data, &g); err != nil {
		return nil, err
	}
	return &g, nil
}

// LoadModelIdentity reads a model entry's identity manifest, blis-catalog's
// models/<name>/model.yaml: the name the entry claims and the provenance of the vendor
// config beside it. Unlike a chip, a fabric or a workload, this file carries its name IN
// the document — the catalog requires that name to match the directory — so the loader
// does not stamp it; the caller checks it against the directory, as it does for a graph.
func LoadModelIdentity(path string) (*model.Identity, error) {
	return loadFile(path, ParseModelIdentity)
}

// ParseModelIdentity decodes a model entry's model.yaml from data.
func ParseModelIdentity(path string, data []byte) (*model.Identity, error) {
	var id model.Identity
	if err := decodeStrictBytes(path, data, &id); err != nil {
		return nil, err
	}
	return &id, nil
}

// LoadChip reads a chip descriptor from blis-catalog's hardware namespace. The file
// carries no name — identity is the filename — so the loader stamps Chip.Name from the
// path stem. The Chip type tags Name `yaml:"-"`, so the stamp is the field's only source:
// there is no in-file name to prefer, hence no `if Name == ""` guard, and an in-file
// `name` is rejected under strict decode (#27).
func LoadChip(path string) (*hardware.Chip, error) { return loadFile(path, ParseChip) }

// ParseChip decodes a chip descriptor from data and names it from path's stem, as LoadChip
// does.
func ParseChip(path string, data []byte) (*hardware.Chip, error) {
	var c hardware.Chip
	if err := decodeStrictBytes(path, data, &c); err != nil {
		return nil, err
	}
	c.Name = stem(path)
	return &c, nil
}

// LoadFabric reads a fabric descriptor from blis-catalog's networks namespace, naming it
// from the filename as LoadChip does: the stamp is Fabric.Name's only source, and an
// in-file `name` is a rejected unknown field (#27).
func LoadFabric(path string) (*hardware.Fabric, error) { return loadFile(path, ParseFabric) }

// ParseFabric decodes a fabric descriptor from data and names it from path's stem.
func ParseFabric(path string, data []byte) (*hardware.Fabric, error) {
	var f hardware.Fabric
	if err := decodeStrictBytes(path, data, &f); err != nil {
		return nil, err
	}
	f.Name = stem(path)
	return &f, nil
}

// LoadRouterEntry reads one router-table entry from the catalog's routers namespace, naming
// it from the filename as LoadChip does. It does not validate; call Validate.
func LoadRouterEntry(path string) (*routertable.Entry, error) {
	return loadFile(path, ParseRouterEntry)
}

// ParseRouterEntry decodes a router-table entry from data and names it from path's stem.
func ParseRouterEntry(path string, data []byte) (*routertable.Entry, error) {
	var e routertable.Entry
	if err := decodeStrictBytes(path, data, &e); err != nil {
		return nil, err
	}
	e.Name = stem(path)
	return &e, nil
}

// LoadStewardshipRecord reads a stewardship record (LIF-8). It does not validate; call Validate.
func LoadStewardshipRecord(path string) (*stewardship.Record, error) {
	return loadFile(path, ParseStewardshipRecord)
}

// ParseStewardshipRecord decodes a stewardship record from data.
func ParseStewardshipRecord(path string, data []byte) (*stewardship.Record, error) {
	var r stewardship.Record
	if err := decodeStrictBytes(path, data, &r); err != nil {
		return nil, err
	}
	return &r, nil
}

// LoadMeasurementSpace reads one version of a measurement space (D12). It does not validate;
// call Validate.
func LoadMeasurementSpace(path string) (*stewardship.Space, error) {
	return loadFile(path, ParseMeasurementSpace)
}

// ParseMeasurementSpace decodes a measurement space from data.
func ParseMeasurementSpace(path string, data []byte) (*stewardship.Space, error) {
	var s stewardship.Space
	if err := decodeStrictBytes(path, data, &s); err != nil {
		return nil, err
	}
	return &s, nil
}

// ParseReleaseGridRequest decodes a steward's request for a release grid from data.
func ParseReleaseGridRequest(path string, data []byte) (*stewardship.Request, error) {
	var r stewardship.Request
	if err := decodeStrictBytes(path, data, &r); err != nil {
		return nil, err
	}
	return &r, nil
}

// LoadStewardshipGrid reads a drawn grid (D12). It does not validate; call Validate.
func LoadStewardshipGrid(path string) (*stewardship.Grid, error) {
	return loadFile(path, ParseStewardshipGrid)
}

// ParseStewardshipGrid decodes a drawn grid from data.
func ParseStewardshipGrid(path string, data []byte) (*stewardship.Grid, error) {
	var g stewardship.Grid
	if err := decodeStrictBytes(path, data, &g); err != nil {
		return nil, err
	}
	return &g, nil
}

// LoadStewardshipAttempts reads a submission of attempts at a grid (D12). It does not
// validate; call Validate.
func LoadStewardshipAttempts(path string) (*stewardship.Attempts, error) {
	return loadFile(path, ParseStewardshipAttempts)
}

// ParseStewardshipAttempts decodes a submission of attempts from data.
func ParseStewardshipAttempts(path string, data []byte) (*stewardship.Attempts, error) {
	var a stewardship.Attempts
	if err := decodeStrictBytes(path, data, &a); err != nil {
		return nil, err
	}
	return &a, nil
}

// LoadCoefficientSet reads a coefficient set from blis-registry.
func LoadCoefficientSet(path string) (*coefficient.Set, error) {
	return loadFile(path, ParseCoefficientSet)
}

// ParseCoefficientSet decodes a coefficient set from data.
func ParseCoefficientSet(path string, data []byte) (*coefficient.Set, error) {
	var s coefficient.Set
	if err := decodeStrictBytes(path, data, &s); err != nil {
		return nil, err
	}
	return &s, nil
}

// LoadConnectorRegistry reads a KV-connector registry. It does not validate; call
// Validate on the result.
func LoadConnectorRegistry(path string) (*connector.Registry, error) {
	var r connector.Registry
	if err := decodeStrict(path, &r); err != nil {
		return nil, err
	}
	return &r, nil
}

// LoadAcceptanceProfileSet reads an acceptance-profile set from blis-registry's
// acceptance namespace. It does not validate; call Validate.
func LoadAcceptanceProfileSet(path string) (*acceptance.ProfileSet, error) {
	return loadFile(path, ParseAcceptanceProfileSet)
}

// ParseAcceptanceProfileSet decodes an acceptance-profile set from data.
func ParseAcceptanceProfileSet(path string, data []byte) (*acceptance.ProfileSet, error) {
	var s acceptance.ProfileSet
	if err := decodeStrictBytes(path, data, &s); err != nil {
		return nil, err
	}
	return &s, nil
}

// LoadRoutingProfileSet reads a routing-profile set from blis-registry's routing
// namespace. It does not validate; call Validate.
func LoadRoutingProfileSet(path string) (*routing.ProfileSet, error) {
	return loadFile(path, ParseRoutingProfileSet)
}

// ParseRoutingProfileSet decodes a routing-profile set from data.
func ParseRoutingProfileSet(path string, data []byte) (*routing.ProfileSet, error) {
	var s routing.ProfileSet
	if err := decodeStrictBytes(path, data, &s); err != nil {
		return nil, err
	}
	return &s, nil
}

// LoadWorkload reads a traffic shape from blis-catalog's workloads namespace. The file
// carries no name — identity is the filename — so the loader stamps Shape.Name from the
// path stem. The Shape type tags Name `yaml:"-"`, so the stamp is the field's only
// source: there is no in-file name to prefer, hence no `if Name == ""` guard, and an
// in-file `name` is rejected under strict decode. Chip and Fabric now follow this same
// rule (#27), so the three by-filename entities are single-sourced identically.
//
// A replay workload (a file whose top-level key is replay:) is not a shape; it is refused
// here with a pointer to LoadCatalogWorkload, which reads either form.
func LoadWorkload(path string) (*workload.Shape, error) {
	w, err := LoadCatalogWorkload(path)
	if err != nil {
		return nil, err
	}
	if w.Shape == nil {
		return nil, fmt.Errorf("%s is a replay or protocol workload, not a shape; load it with LoadCatalogWorkload", path)
	}
	return w.Shape, nil
}

// LoadWorkloadSpec reads a workload generator specification, strictly. It does not
// validate; call Validate. A v1 specification's class names and ServeGen's removed
// time_window are not mapped: the first is refused by Validate, the second is an unknown
// key here.
func LoadWorkloadSpec(path string) (*workload.Spec, error) {
	var s workload.Spec
	if err := decodeStrict(path, &s); err != nil {
		return nil, err
	}
	return &s, nil
}

// LoadFrame reads a frame document (design §8.6). It does not validate; call Validate.
func LoadFrame(path string) (*frame.Document, error) {
	f, err := loadFile(path, frame.Parse)
	return f, homes.Annotate(err, homes.Frame)
}

// LoadCatalogWorkload reads one catalog workloads/<name>.yaml in either form: a traffic
// shape, or a replay workload when the file's top-level key is replay:. Both are named
// from the path stem, and both decode strictly. A replay file may carry the catalog's
// `_comment` keys at its top level, as a shape may.
func LoadCatalogWorkload(path string) (*workload.CatalogWorkload, error) {
	return loadFile(path, ParseCatalogWorkload)
}

// ParseCatalogWorkload decodes one catalog workload, a shape or a replay, from data, naming
// it from path's stem.
func ParseCatalogWorkload(path string, b []byte) (*workload.CatalogWorkload, error) {
	var doc yaml.Node
	if err := yaml.Unmarshal(b, &doc); err != nil {
		return nil, fmt.Errorf("decoding %s: %w", path, err)
	}
	if topLevelKey(&doc, "protocol") {
		return parseCatalogProtocol(path, &doc)
	}
	if err := validate.CheckNode(&doc, reflect.TypeOf(&catalogReplayFile{})); err != nil && topLevelKey(&doc, "replay") {
		return nil, fmt.Errorf("decoding %s: %w", path, err)
	}
	if !topLevelKey(&doc, "replay") {
		var s workload.Shape
		if err := decodeStrictBytes(path, b, &s); err != nil {
			return nil, err
		}
		s.Name = stem(path)
		return &workload.CatalogWorkload{Shape: &s}, nil
	}
	top := doc.Content[0]
	if err := validate.RejectUnknownKeys(top, catalogReplayFile{}, validate.IgnoreCatalogComments); err != nil {
		return nil, fmt.Errorf("decoding %s: %w", path, err)
	}
	validate.StripCatalogComments(top)
	// The comment keys are gone; decode what remains with the strict decoder, so a typo
	// nested anywhere in the replay is still an unknown field.
	clean, err := yaml.Marshal(top)
	if err != nil {
		return nil, fmt.Errorf("decoding %s: %w", path, err)
	}
	var f catalogReplayFile
	dec := yaml.NewDecoder(bytes.NewReader(clean))
	dec.KnownFields(true)
	if err := dec.Decode(&f); err != nil {
		return nil, fmt.Errorf("decoding %s: %w", path, err)
	}
	if f.Replay == nil {
		return nil, fmt.Errorf("decoding %s: replay: is empty", path)
	}
	return &workload.CatalogWorkload{Replay: &workload.CatalogReplay{
		Name: stem(path), ReplayDefinition: *f.Replay}}, nil
}

// parseCatalogProtocol decodes a workloads/<name>.yaml whose top-level key is protocol:, a
// benchmark client's protocol. It decodes strictly, as a replay does, and accepts the catalog's
// `_comment` provenance keys at the top level.
func parseCatalogProtocol(path string, doc *yaml.Node) (*workload.CatalogWorkload, error) {
	top := doc.Content[0]
	if err := validate.RejectUnknownKeys(top, catalogProtocolFile{}, validate.IgnoreCatalogComments); err != nil {
		return nil, fmt.Errorf("decoding %s: %w", path, err)
	}
	validate.StripCatalogComments(top)
	clean, err := yaml.Marshal(top)
	if err != nil {
		return nil, fmt.Errorf("decoding %s: %w", path, err)
	}
	var f catalogProtocolFile
	dec := yaml.NewDecoder(bytes.NewReader(clean))
	dec.KnownFields(true)
	if err := dec.Decode(&f); err != nil {
		return nil, fmt.Errorf("decoding %s: %w", path, err)
	}
	if f.Protocol == nil {
		return nil, fmt.Errorf("decoding %s: protocol: is empty", path)
	}
	return &workload.CatalogWorkload{Protocol: &workload.CatalogProtocol{
		Name: stem(path), ProtocolDefinition: *f.Protocol}}, nil
}

// catalogProtocolFile is the catalog protocol file form.
type catalogProtocolFile struct {
	Protocol *workload.ProtocolDefinition `yaml:"protocol"`
}

// catalogReplayFile is the catalog replay file form.
type catalogReplayFile struct {
	Replay *workload.ReplayDefinition `yaml:"replay"`
}

// topLevelKey reports whether a document's top-level mapping has key.
func topLevelKey(doc *yaml.Node, key string) bool {
	if doc.Kind != yaml.DocumentNode || len(doc.Content) == 0 || doc.Content[0].Kind != yaml.MappingNode {
		return false
	}
	m := doc.Content[0]
	for i := 0; i+1 < len(m.Content); i += 2 {
		if m.Content[i].Value == key {
			return true
		}
	}
	return false
}

// LoadEvaluationRun reads a measured run.
func LoadEvaluationRun(path string) (*evaluation.Run, error) {
	var r evaluation.Run
	if err := decodeStrict(path, &r); err != nil {
		return nil, err
	}
	return &r, nil
}

// LoadMeasuredRun reads a measured run from blis-catalog's measurements/<source>/. It
// does not validate; call ValidateWithSources with the registry beside it.
func LoadMeasuredRun(path string) (*measurement.MeasuredRun, error) {
	var r measurement.MeasuredRun
	if err := decodeStrict(path, &r); err != nil {
		return nil, err
	}
	return &r, nil
}

// LoadResult reads a Result document, JSON or YAML (result.Unmarshal), refusing an
// unknown key in either.
func LoadResult(path string) (*result.Result, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("opening %s: %w", path, err)
	}
	var r result.Result
	if err := result.Unmarshal(data, &r); err != nil {
		return nil, fmt.Errorf("decoding %s: %w", path, err)
	}
	return &r, nil
}

// LoadKernelImplTable reads and validates an engine release's kernel-implementation table
// (kernel_impls.json, package kernelimpls).
func LoadKernelImplTable(path string) (*kernelimpls.Table, error) { return kernelimpls.Load(path) }

// LoadPointRecord reads a per-point record, JSON or YAML, refusing an unknown key in
// either. It does not validate; call Validate.
func LoadPointRecord(path string) (*pointrecord.Record, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("opening %s: %w", path, err)
	}
	var r pointrecord.Record
	if err := result.UnmarshalStrict(data, &r); err != nil {
		return nil, fmt.Errorf("decoding %s: %w", path, err)
	}
	return &r, nil
}

// LoadMeasurementSources reads the licence registry, blis-catalog's
// measurements/sources.yaml.
func LoadMeasurementSources(path string) (*measurement.Registry, error) {
	return loadFile(path, ParseMeasurementSources)
}

// ParseMeasurementSources decodes the licence registry from data.
func ParseMeasurementSources(path string, data []byte) (*measurement.Registry, error) {
	var r measurement.Registry
	if err := decodeStrictBytes(path, data, &r); err != nil {
		return nil, err
	}
	return &r, nil
}

// LoadStorageDevices reads the offload-tier classes from blis-catalog's devices
// namespace.
//
// The file is a mapping of tier name to device facts rather than a list, because a tier
// is referred to by name from a deployment's offload block. So this loader is not a plain
// decodeStrict: it walks the mapping and stamps each device's Name from its key, which
// is the only place that key survives into the loaded value.
//
// Sorted by name on return, so two loads of one file yield the same order and a caller
// comparing kernels built from it is comparing configuration rather than map iteration.
func LoadStorageDevices(path string) ([]*hardware.StorageDevice, error) {
	return loadFile(path, ParseStorageDevices)
}

// ParseStorageDevices decodes the offload-tier classes from data, as LoadStorageDevices
// does.
func ParseStorageDevices(path string, data []byte) ([]*hardware.StorageDevice, error) {
	var byName map[string]*hardware.StorageDevice
	if err := decodeStrictBytes(path, data, &byName); err != nil {
		return nil, err
	}
	names := make([]string, 0, len(byName))
	for name := range byName {
		names = append(names, name)
	}
	sort.Strings(names)
	out := make([]*hardware.StorageDevice, 0, len(names))
	for _, name := range names {
		d := byName[name]
		if d == nil {
			return nil, fmt.Errorf("%s: tier %q has no device facts", path, name)
		}
		// The key is the tier's identity; a name inside the value would be a second
		// source of truth for it, so the type declares none and it is set here.
		d.Name = name
		out = append(out, d)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("%s: declares no storage tier", path)
	}
	return out, nil
}

// decodeStrict reads one YAML document into dst, rejecting any field the target type
// does not declare. The error names the file, because a caller loading a directory
// needs to know which one failed.
func decodeStrict(path string, dst any) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("opening %s: %w", path, err)
	}
	return decodeStrictBytes(path, data, dst)
}

// decodeStrictBytes is decodeStrict for a document already read. Every Parse function and
// every Load function that reads one document ends here, so a document read from a path and
// the same bytes read from the embedded copy decode alike (SUB-9).
//
// Before decoding, it refuses what SUB-12 lists and yaml.v3 accepts: a number that does not
// convert exactly to its field, a non-finite number, a repeated key and a recursive alias
// (validate.CheckNode).
func decodeStrictBytes(path string, data []byte, dst any) error {
	err := validate.DecodeStrict(path, data, dst)
	if d, ok := homes.DocumentOf(dst); ok {
		err = homes.Annotate(err, d)
	}
	return err
}

// loadFile reads path and decodes it with parse.
func loadFile[T any](path string, parse func(string, []byte) (T, error)) (T, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		var zero T
		return zero, fmt.Errorf("opening %s: %w", path, err)
	}
	return parse(path, data)
}

// stem returns a file's base name without its extension, which is how the catalog
// names a chip, a fabric or a workload.
func stem(path string) string {
	base := filepath.Base(path)
	return strings.TrimSuffix(base, filepath.Ext(base))
}
