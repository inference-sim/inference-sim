// Moved from blis-latency-kernel/loader_test.go at f556c19c1b1b7cb58c7f279a131c94b78a66b36b.

package latencykernel_test

import (
	"fmt"

	. "github.com/inference-sim/inference-sim/substrate/kernel"
	"github.com/inference-sim/inference-sim/substrate/load"

	"path/filepath"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/kernelmodel"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/substratedata"
	"github.com/inference-sim/inference-sim/engines/vllm/kerneltests/internal/artifacttest"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/lowering"
	vllmrules "github.com/inference-sim/inference-sim/engines/vllm/core/rulepack"
	"github.com/inference-sim/inference-sim/engines/vllm/core/rulepack/pack"
	schemas "github.com/inference-sim/inference-sim/substrate/contracts"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
)

// The catalog and registry are blis-substrate's catalog/ and registry/ at the release go.mod
// pins (internal/substratedata), so these tests read the data that release carries.
// BLIS_CATALOG and BLIS_REGISTRY override them, so a working copy can be tested against a
// candidate:
//
//	BLIS_REGISTRY=/path/to/candidate/registry go test ./kerneltests/...
//
// fixtureInputs reads its documents from those directories, the pinned module's own copy of the
// data the loader embeds, because tests edit the documents they get and the loader's Data shares
// its documents among readers. Everything that opens a kernel through Repos reads testData, the
// loader's Data for the same pin (kernelmodel.DefaultData: the embedded copy, or the directories
// BLIS_CATALOG and BLIS_REGISTRY name).
var catalogRoot, registryRoot = mustRoots()

var testData = mustData()

func mustData() *load.Data {
	d, err := kernelmodel.DefaultData()
	if err != nil {
		panic(err)
	}
	return d
}

func mustRoots() (catalog, registry string) {
	var err error
	if catalog, err = substratedata.Catalog(); err != nil {
		panic(err)
	}
	if registry, err = substratedata.Registry(); err != nil {
		panic(err)
	}
	return catalog, registry
}

// fixture builds a kernel from a committed scenario and the real catalog and registry.
//
// Deliberately not a hand-built Inputs struct. A kernel assembled from literals in a
// test proves the arithmetic and nothing about whether the committed artifacts can
// drive it, and the second is where the failures have been.
//
// A MISSING sibling checkout skips, because not every working copy has one. A checkout
// that is PRESENT but unreadable fails, because that is a real incompatibility and
// skipping it is how one hid: under the pseudo-version this repo was pinned to,
// blis-catalog's storage.yaml failed to decode (it already carried v0.2.0's field names),
// so every test here skipped on "catalog unavailable" and 41 of them were passing by not
// running — measured by `go test -v .` at 3cf1ef1: 41 top-level skips, 46 counting
// subtests, 0 failures, suite reporting ok. artifacttest.RequireArtifact draws that line.
func fixtureInputs(t testing.TB, scenario string) Inputs {
	t.Helper()
	return fixtureInputsAt(t, filepath.Join("testdata", scenario))
}

// fixtureInputsAt is fixtureInputs for a scenario file at path.
func fixtureInputsAt(t testing.TB, path string) Inputs {
	t.Helper()
	scenario := filepath.Base(path)
	// The fixture itself is committed beside this test, so it is never merely absent:
	// a failure to read one is a malformed fixture and always a real failure.
	sc, dep, err := schemas.LoadBundle(path)
	if err != nil {
		t.Fatalf("committed fixture %s: %v", scenario, err)
	}
	sc.Engine.Version = vllmrules.Versions()[0]
	graphPath := filepath.Join(catalogRoot, "models", sc.Model, "graph.yaml")
	graph, err := schemas.LoadModelGraph(graphPath)
	artifacttest.RequireArtifact(t, catalogRoot, graphPath, "catalog", err)
	chipPath := filepath.Join(catalogRoot, "hardware", sc.Cluster.Hardware+".yaml")
	chip, err := schemas.LoadChip(chipPath)
	artifacttest.RequireArtifact(t, catalogRoot, chipPath, "catalog", err)
	var fabric *hardware.Fabric
	if sc.Cluster.Fabric != "" {
		fabricPath := filepath.Join(catalogRoot, "networks", sc.Cluster.Fabric+".yaml")
		fabric, err = schemas.LoadFabric(fabricPath)
		artifacttest.RequireArtifact(t, catalogRoot, fabricPath, "catalog", err)
	}
	var sets []*coefficient.Set
	for _, name := range sc.Coefficients {
		setPath := filepath.Join(registryRoot, "coefficients", name+".yaml")
		set, err := schemas.LoadCoefficientSet(setPath)
		artifacttest.RequireArtifact(t, registryRoot, setPath, "registry", err)
		sets = append(sets, set)
	}
	devicesPath := filepath.Join(catalogRoot, "devices", "storage.yaml")
	devices, err := schemas.LoadStorageDevices(devicesPath)
	artifacttest.RequireArtifact(t, catalogRoot, devicesPath, "catalog", err)
	eng, err := vllmsettings.OfPool(dep, 0)
	if err != nil {
		t.Fatalf("committed fixture %s: decoding its engine block: %v", scenario, err)
	}
	resolveMemoryUtilization(&eng, sc.EngineRelease())
	// A drafter the deployment names by speculative.draft_model is a catalog model of its own.
	var draft *model.Graph
	if eng.Speculative != nil && eng.Speculative.DraftModel != "" {
		draftPath := filepath.Join(catalogRoot, "models", eng.Speculative.DraftModel, "graph.yaml")
		draft, err = schemas.LoadModelGraph(draftPath)
		artifacttest.RequireArtifact(t, catalogRoot, draftPath, "catalog", err)
	}
	in := Inputs{
		Scenario: sc, Deployment: dep, PoolIndex: 0,
		Model: graph, Draft: draft, Chip: chip, Fabric: fabric,
		Devices: devices, Coefficients: sets, Rules: rulesFor(sc.EngineRelease()), Check: rulesFor(sc.EngineRelease()),
	}
	in.DraftFirstPassRows, in.DraftPassRequests = draftPasses(dep, 0)
	return in
}

// draftPasses is how the pinned vLLM runs an autoregressive drafter's passes, from a pool's engine block:
// the engine states them (SUB-6) and the kernel prices what it is told.
func draftPasses(dep *deployment.Deployment, pool int) (plan.FirstPassRows, plan.PassRequests) {
	e, err := vllmsettings.Decode(dep.Pools[pool])
	if err != nil {
		return "", ""
	}
	return vllmsettings.DraftPasses(e)
}

// rulesFor is the vLLM rules pack for a fixture's declared release. The packs come from the
// engine model's rules module, as every caller's do: the kernel looks none up itself. A release
// with no pack is a malformed fixture, not a reason to price it with another release's pack.
func rulesFor(version string) *pack.Pack {
	p := vllmrules.Lookup(version)
	if p == nil {
		panic(fmt.Sprintf("no vLLM rules pack for engine release %q (known: %v)", version, vllmrules.Versions()))
	}
	return p
}

// withRules gives a Repos the vLLM rules packs and engine-block decoding, as a caller of Open
// does.
func withRules(r Repos) Repos {
	r.Rules = RulesFrom(vllmrules.Lookup)
	r.RulesVersions = vllmrules.Versions
	r.RulesKind = "vllm"
	r.DraftModel = kernelmodel.DraftModelOf
	r.Lower = kernelmodel.LowerPool
	return r
}

// withModel replaces a fixture's model graph with the catalog's graph for name, so one
// deployment can price several models.
func withModel(t testing.TB, in *Inputs, name string) {
	t.Helper()
	graphPath := filepath.Join(catalogRoot, "models", name, "graph.yaml")
	graph, err := schemas.LoadModelGraph(graphPath)
	artifacttest.RequireArtifact(t, catalogRoot, graphPath, "catalog", err)
	in.Scenario.Model = name
	in.Model = graph
}

// newKernel is New on inputs a test has edited, with the plan lowered from the edited pool's
// engine block, as a caller lowers the block it hands the kernel (package lowering): a test that
// rewrites in.Deployment.Pools[i].Engine prices what it wrote.
func newKernel(in Inputs) (*Kernel, error) { return newKernelEditing(in, nil) }

// newKernelEditing is newKernel with the lowered plan handed to edit before the kernel prices it,
// for a test that asks what a different plan would price (SUB-15: the plan, not the graph,
// carries how the engine divides the model).
func newKernelEditing(in Inputs, edit func(*plan.Lowered)) (*Kernel, error) {
	if in.Deployment != nil && in.PoolIndex >= 0 && in.PoolIndex < len(in.Deployment.Pools) {
		eng, err := vllmsettings.OfPool(in.Deployment, in.PoolIndex)
		if err != nil {
			return nil, err
		}
		resolveMemoryUtilization(&eng, in.Scenario.EngineRelease())
		if in.Lowered, err = lowering.Lower(lowering.Input{Scenario: in.Scenario, Deployment: in.Deployment,
			PoolIndex: in.PoolIndex, Model: in.Model, Draft: in.Draft, Chip: in.Chip, Rules: in.Rules,
			Settings: eng}); err != nil {
			return nil, err
		}
		if edit != nil {
			edit(in.Lowered)
		}
		in.Implementations = kernelmodel.PlanImplementations(in.Implementations, in.Lowered.Plan)
		// A test that edits the drafter states the passes itself; otherwise they are the engine block's.
		if rows, reqs := draftPasses(in.Deployment, in.PoolIndex); in.DraftFirstPassRows == "" && in.DraftPassRequests == "" {
			in.DraftFirstPassRows, in.DraftPassRequests = rows, reqs
		}
	}
	return NewGrouped(in, GroupWith(in.Rules))
}

// buildEditingPlan is build with the lowered plan edited before it is priced.
func buildEditingPlan(t testing.TB, in Inputs, edit func(*plan.Lowered)) *Kernel {
	t.Helper()
	k, err := newKernelEditing(in, edit)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return k
}

// build is New on inputs a test has edited, failing the test on a refusal.
func build(t testing.TB, in Inputs) *Kernel {
	t.Helper()
	k, err := newKernel(in)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return k
}

// fixture builds a kernel from the Inputs a committed scenario implies.
//
// Split from fixtureInputs so a test that needs to PERTURB one field before construction --
// to watch New refuse a deployment that does not fit its cluster, say -- can take the
// documents and assemble them itself, rather than reimplementing the loading.
func fixture(t testing.TB, scenario string) *Kernel {
	t.Helper()
	k, err := newKernel(fixtureInputs(t, scenario))
	if err != nil {
		t.Fatalf("New from committed artifacts: %v", err)
	}
	return k
}

// chipInputs loads one catalog chip.
func chipInputs(t testing.TB, name string) *hardware.Chip {
	t.Helper()
	p := filepath.Join(catalogRoot, "hardware", name+".yaml")
	c, err := schemas.LoadChip(p)
	artifacttest.RequireArtifact(t, catalogRoot, p, "catalog", err)
	return c
}

// editEngine changes the priced pool's engine block the way a caller changes a scenario: decoded
// as vLLM's engine configuration (vllmsettings.Decode), edited, and encoded back
// (engineconfig.Encode). The block is held unopened, so this is the only way a test edits it.
func editEngine(t testing.TB, in *Inputs, edit func(*engineconfig.Engine)) {
	t.Helper()
	editPoolEngine(t, &in.Deployment.Pools[in.PoolIndex], edit)
}

// editPoolEngine is editEngine for any pool.
func editPoolEngine(t testing.TB, pool *deployment.Pool, edit func(*engineconfig.Engine)) {
	t.Helper()
	e, err := vllmsettings.Decode(*pool)
	if err != nil {
		t.Fatal(err)
	}
	edit(&e)
	b, err := engineconfig.Encode(e)
	if err != nil {
		t.Fatal(err)
	}
	pool.Engine = b
}

// poolEngine is the priced pool's engine block, decoded, for a test that reads a stated setting.
func poolEngine(t testing.TB, in Inputs) engineconfig.Engine {
	t.Helper()
	e, err := vllmsettings.Decode(in.Deployment.Pools[in.PoolIndex])
	if err != nil {
		t.Fatal(err)
	}
	return e
}

// engineBlock encodes e as an engine block, for a test that builds a pool from scratch.
func engineBlock(t testing.TB, e engineconfig.Engine) deployment.EngineBlock {
	t.Helper()
	b, err := engineconfig.Encode(e)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// mustDecode is a pool's engine block decoded, for a test that edits several settings and then
// writes them back with setEngine.
func mustDecode(t testing.TB, pool deployment.Pool) engineconfig.Engine {
	t.Helper()
	e, err := vllmsettings.Decode(pool)
	if err != nil {
		t.Fatal(err)
	}
	return e
}

// setEngine writes e as the pool's engine block.
func setEngine(t testing.TB, pool *deployment.Pool, e engineconfig.Engine) {
	t.Helper()
	pool.Engine = engineBlock(t, e)
}

// editInputsEngine is editEngine for an Inputs edit applied without a test handle (a func(*Inputs)
// a table passes to a builder); a block that does not round-trip panics, which fails the test.
func editInputsEngine(in *Inputs, edit func(*engineconfig.Engine)) {
	pool := &in.Deployment.Pools[in.PoolIndex]
	e, err := vllmsettings.Decode(*pool)
	if err != nil {
		panic(err)
	}
	edit(&e)
	b, err := engineconfig.Encode(e)
	if err != nil {
		panic(err)
	}
	pool.Engine = b
}

// resolveMemoryUtilization gives a pool that states no gpu_memory_utilization vLLM's default for the
// release, as blis-vllm's resolver does before it builds the kernel; the cost model resolves none
// (SUB-6), and a fixture states only what its run stated (X19). The default is the one with the
// extensible KV cache off, 0.92: the kernel's own budget (pipeline stages) is vLLM's estimate rule,
// and the measured sizing at 1.0 is the engine's (core/kernelmodel KVMemory).
func resolveMemoryUtilization(eng *vllmsettings.Settings, release string) {
	if eng.GPUMemoryUtilization == 0 {
		if d, ok := vllm.DefaultMemoryUtilization(release, false); ok {
			eng.GPUMemoryUtilization = d.Value
		}
	}
}
