// Original to blis-vllm.

// Package vllmengine is how a simulator gets blis-vllm's vLLM engine (core/vllm) without
// naming any of its packages: Register makes Kind "vllm" available in blis-schemas' engine
// registry, built from nothing but an engine.Spec, and the simulator drives it through
// engine.Engine.
//
// The factory registered here is the production one. The simulator passes only the paths the
// engine reads (Roots) and which pool it is (Pool); the factory opens the scenario itself, so the
// simulator opens no vLLM configuration (inference-sim#2021 B2, B3).
//
// Host contract for the catalog and registry data (design §3.3, VAL-6). A run's selected-entry
// report lives on the load.Data it was opened as, and the engine keeps no data of its own
// between calls: there is no process-wide cache. A host that wants the engine's lookups in its
// run's report, or that opened its data with overlays, opens one load.Data per run and builds
// the engine with New(Input{Spec: ..., Data: data}); the engine then reads that Data as it is,
// and refuses a catalog, registry or overlay root in Roots, which it would otherwise ignore.
// A host that registers the factory and calls engine.New(Spec) hands the engine no Data, so
// each call opens one fresh Data for the whole build (not one for each of its steps) from
// Roots[RootCatalog] and Roots[RootRegistry] (the embedded copy when absent), whose report
// nobody reads, and an overlay is refused (RootCatalogOverlays,
// RootRegistryOverlays) until the engine reads overlays itself. inference-sim adopting
// Input{Data}, so that a whole run shares one report, is
// https://github.com/inference-sim/blis-vllm/issues/90. For that pool the factory:
//
//   - prices every step with blis-latency-kernel, the same kernel the compatibility engine's
//     core/kernelmodel opens. The kernel's lowering encodes the engine behaviour of
//     blisvllm.BehaviourVersion; where the scenario's release differs it records that as the
//     engine_version note (core/lowering), and the engine discloses its assumptions (Assumptions);
//   - sizes the KV cache from the kernel's memory model (core/kernelmodel KVBudget): the
//     compatibility engine's block count for a model of one full-attention group, and for a
//     hybrid model the memory left for KV over its widest KV cache group's bytes per block, as
//     vLLM sizes its shared pool (poolBlocks);
//   - fills in the facts the engine block does not carry: the KV block count, the pool's
//     pipeline_parallel_size, and the model runner, which vLLM picks from the image (see
//     modelRunner).
package vllmengine

import (
	"bytes"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"time"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/coefficient"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/load"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/kernelmodel"
	"github.com/inference-sim/inference-sim/engines/vllm/core/placement"
	vllm "github.com/inference-sim/inference-sim/engines/vllm/core/vllm"
)

// The Roots keys the factory reads.
const (
	// RootCatalog is a directory with blis-substrate's catalog layout that replaces the
	// embedded catalog; absent or empty means the embedded copy (design §3.3). The loader checks that the
	// data is well formed and does not require or judge a licence record (X12), so a released
	// blis-catalog loads here; the project's own catalog is checked for licences in CI.
	RootCatalog = "catalog"
	// RootRegistry is the same for the registry.
	RootRegistry = "registry"
	// RootCatalogOverlays and RootRegistryOverlays are overlay directories (load.Options) of
	// a host's data, joined by the OS path-list separator. The engine does not read overlays:
	// a non-empty value without Input.Data is refused, because the engine would price on base
	// data the run did not name. A host with overlays passes its opened Data instead.
	RootCatalogOverlays  = "catalog_overlays"
	RootRegistryOverlays = "registry_overlays"
	// RootScenario is the scenario file's path: its Scenario document and its Deployment.
	RootScenario = "scenario"
)

// Register makes Kind "vllm" available in blis-schemas' engine registry, built as this package's
// doc comment says. A spec of any release other than the pin (core/vllm.Version) is refused
// (core/vllm Factory.New). Later calls are no-ops.
func Register() { vllm.Register(Factory()) }

// Factory is the production factory Register registers. It is given no Data, so each call it
// serves opens a fresh one from the spec's Roots.
func Factory() vllm.Factory { return factoryFor(nil) }

// Input is what New builds an engine from: the spec, and optionally the run's opened data.
type Input struct {
	// Spec is the engine spec, with the Roots the engine reads.
	Spec engine.Spec
	// Data, when set, is the run's catalog and registry exactly as the host opened them,
	// overlays included. The engine reads it as it is, so its lookups land in the host's
	// selected-entry report, and Roots[RootCatalog], Roots[RootRegistry] and the overlay keys
	// are not consulted. When nil the engine opens a fresh Data from Roots for this call.
	Data *load.Data
}

// New builds the pinned release's engine (and refuses other releases, as the registered factory does)
// from in, reading in.Data when set.
func New(in Input) (engine.Engine, error) { return factoryFor(in.Data).New(in.Spec) }

// factoryFor builds the factory over the host's opened data, or none. A build opens its pool once,
// with the data once, and completes the engine block and makes the pricer from that one pool, so
// the build has one report and pays for one open (vllm.Factory.Open). Prepare and Pricer stay set
// for a caller that wants one step alone.
func factoryFor(data *load.Data) vllm.Factory {
	return vllm.Factory{
		Pricer:  func(s engine.Spec) (vllm.Pricer, error) { return pricerFor(s, data) },
		Prepare: func(s engine.Spec) (engine.Spec, error) { return prepare(s, data) },
		Open: func(s engine.Spec) (engine.Spec, func() (vllm.Pricer, error), error) {
			p, err := open(s, data)
			if err != nil {
				return s, nil, err
			}
			s.Config = p.complete(s.Config)
			return s, func() (vllm.Pricer, error) { return pricerOf(p), nil }, nil
		},
	}
}

// openData opens the catalog and registry a build with no host Data reads. A variable so a test
// can count the opens: one build opens its data once.
var openData = kernelmodel.OpenData

// pool is one opened pool: the kernel that prices it, its KV block count and its engine block.
// kvBytes is the memory a hybrid model's pool was sized from (poolBlocks), 0 for one sized as
// the compatibility engine sizes it.
type pool struct {
	model *kernelmodel.Model
	// resolved are the engine settings as the release resolves them (Model.Engine).
	resolved engineconfig.Engine
	blocks   int64
	kvBytes  int64
	// kvPage is the kernel's bytes for one block of every KV layer the pool was sized from
	// (stagePools.page), 0 for a pool sized without kv_layers.
	kvPage int64
	// maxModelLen is the window the pool serves as the kernel resolves it: the stated count, else
	// the model graph's context window (Settings.MaxModelLen), 0 when neither exists.
	maxModelLen int
	engine      yaml.Node
	pp, dp      int
	// dcp is the pool's parallel.dcp (decode_context_parallel_size), 1 when unstated: the engine
	// block does not carry it, so complete() restates it for the scheduler's block span.
	dcp int
	// externalLB is whether the pool's parallel.data_parallel_load_balancing resolves to external
	// (inference-sim#2699): the deployment states the mode under parallel, which the engine block
	// does not carry, so complete() translates it into the engine's data_parallel_external_lb. A
	// dp_local=1 hybrid resolves to external too.
	externalLB bool
	// role is the pool's role and connector the deployment's pd_transfer.connector, which a
	// prefill or decode pool runs as kv_producer or kv_consumer.
	role      deployment.Role
	connector string
	// offload is the deployment's offload block as the engine block's kv_offload, nil when it
	// states none (offloadOf).
	offload *yaml.Node
	// bufferedTiers is the set of secondary-tier device classes the deployment marked direct_io:
	// false, which the pricer routes through the kernel's buffered (page-cache) regime
	// (TierTimeBuffered; inference-sim#2462). nil or empty means every tier is O_DIRECT, the
	// default, so a scenario that states no direct_io prices exactly as before (INV-6).
	bufferedTiers map[string]bool
}

// open opens the spec's pool through core/kernelmodel, as the compatibility engine opens it.
// given is the host's opened Data, or nil to open a fresh one from the spec's Roots.
func open(s engine.Spec, given *load.Data) (pool, error) {
	path := s.Roots[RootScenario]
	if path == "" {
		return pool{}, fmt.Errorf("vllmengine: Roots[%q] must name the scenario file", RootScenario)
	}
	data := given
	if data != nil {
		// The host's Data is read as it is. A root that names other data would be ignored, and the
		// run would price on data it did not name, so it is refused.
		for _, k := range []string{RootCatalog, RootRegistry, RootCatalogOverlays, RootRegistryOverlays} {
			if s.Roots[k] != "" {
				return pool{}, fmt.Errorf("vllmengine: Roots[%q] is %q, and the host also passed its opened Data (Input.Data), "+
					"which the engine reads as it is, so the root would be ignored: open the Data with that root "+
					"(load.Options) and drop it from Roots", k, s.Roots[k])
			}
		}
	}
	if data == nil {
		for _, k := range []string{RootCatalogOverlays, RootRegistryOverlays} {
			if s.Roots[k] != "" {
				return pool{}, fmt.Errorf("vllmengine: Roots[%q] names overlays (%s), which the engine does not read: "+
					"the host must pass its opened Data (Input.Data) so the engine prices on the data the run named; "+
					"an overlay is refused for a run until the engine reads overlays", k, s.Roots[k])
			}
		}
		var err error
		data, err = openData(load.Options{Catalog: s.Roots[RootCatalog], Registry: s.Roots[RootRegistry]})
		if err != nil {
			return pool{}, fmt.Errorf("vllmengine: %w", err)
		}
	}
	repos := kernelmodel.Repos{Scenarios: filepath.Dir(path), Data: data}
	// The kernel refuses a kernel-facing setting it cannot price, naming the registry's issue. The
	// settings this engine does not model are refused first, naming this repository's, so the refusal
	// does not depend on the order of the two checks. A block that does not decode is left to the
	// checks below, which report it.
	if node, _, err := poolBlock(path, s.Pool); err == nil {
		if e, err := engineconfig.Decode(deployment.NewEngineBlock(&node)); err == nil {
			if err := vllm.RefuseUnreadSettings(e); err != nil {
				return pool{}, fmt.Errorf("vllmengine: %w", err)
			}
		}
	}
	m, err := kernelmodel.OpenPool(filepath.Base(path), repos, s.Pool)
	if err != nil {
		return pool{}, fmt.Errorf("vllmengine: %w", err)
	}
	if missing := m.V032Pieces(); len(missing) > 0 {
		// Refused rather than run without the piece: a run that dropped a sliding-window group,
		// a drafter's lookahead or a rank's wave would still produce numbers.
		return pool{}, fmt.Errorf("vllmengine: %s needs %s, which this vLLM engine does not build yet",
			filepath.Base(path), strings.Join(missing, ", "))
	}
	// The engine runs vLLM's start-up check over the KV cache groups (core/vllm checkKVLayersFit).
	st, err := m.SettingsCheckedByGroups()
	if err != nil {
		return pool{}, fmt.Errorf("vllmengine: %w", err)
	}
	node, par, err := poolBlock(path, s.Pool)
	if err != nil {
		return pool{}, err
	}
	shape, err := kernelmodel.ShapeOf(filepath.Base(path), repos)
	if err != nil {
		return pool{}, fmt.Errorf("vllmengine: %w", err)
	}
	if err := refuseDenseLocalCadence(filepath.Base(path), m.Deployment().MoE, par.DP, resolvedInterval(node)); err != nil {
		return pool{}, err
	}
	blocks, kvBytes, kvPage, err := poolBlocks(m, st)
	if err != nil {
		return pool{}, fmt.Errorf("vllmengine: %s: %w", filepath.Base(path), err)
	}
	// The pool's own offload and connector, else the deployment's (Shape.PoolOffloads): a prefill pool
	// can run NIXL beside a CPU tier while the decode pool runs NIXL alone.
	poolOffload, poolConnector := shape.Offload, shape.PDConnector
	if i := s.Pool; i >= 0 && i < len(shape.PoolOffloads) {
		poolOffload, poolConnector = shape.PoolOffloads[i], shape.PoolPDConnectors[i]
	}
	off, buffered, err := offloadOf(m, poolOffload)
	if err != nil {
		return pool{}, fmt.Errorf("vllmengine: %s: %w", filepath.Base(path), err)
	}
	if _, kt := mapGet(&node, "kv_transfer"); !kt && poolConnector == multiConnector && off == nil && m.Role() != deployment.RoleColocated {
		return pool{}, fmt.Errorf("vllmengine: %s: the %s pool (pools[%d]) runs pd_transfer.connector %s but offloads nothing, and a "+
			"MultiConnector over NIXL alone is not modelled; give the pool an offload block, or state pd_transfer: {connector: "+
			"NixlConnector} on this pool (a pool's own pd_transfer overrides the deployment's)",
			filepath.Base(path), m.Role(), s.Pool, multiConnector)
	}
	// The settings as the release resolves them (Model.Engine), which the kernel prices and the
	// engine block is completed with, so the scheduler and the cost model run one engine.
	resolved, err := m.Engine()
	if err != nil {
		return pool{}, fmt.Errorf("vllmengine: %s: %w", filepath.Base(path), err)
	}
	return pool{model: m, resolved: resolved, blocks: blocks, kvBytes: kvBytes, kvPage: kvPage, maxModelLen: st.MaxModelLen, engine: node, pp: max(par.PP, 1), dp: max(par.DP, 1), dcp: max(par.DCP, 1),
		externalLB: max(par.DP, 1) > 1 && m.ResolveDPLoadBalancing(par) == deployment.DPLBExternal,
		role:       m.Role(), connector: poolConnector, offload: off, bufferedTiers: buffered}, nil
}

// offloadIssue tracks the offload connectors and options the engine does not model (the tier-4
// connector and offload work); secondaryTierIssue the tiers below the CPU one; prefetchIssue the
// deployment's offload description, whose prefetch_depth is not a vLLM setting.
const (
	offloadIssue       = "https://github.com/inference-sim/inference-sim/issues/2596"
	secondaryTierIssue = "https://github.com/inference-sim/inference-sim/issues/2621"
	prefetchIssue      = "https://github.com/inference-sim/inference-sim/issues/1910"
)

// cpuTier is the catalog device class of host DRAM, the OffloadingConnector's CPU tier.
const cpuTier = "cpu_dram"

// simpleConnector is vLLM's SimpleCPUOffloadConnector (core/vllm simpleoffload.go, #2604/#3114): one
// host tier whose medium its single tier's device selects — cpu_dram is the cpu backend, a local
// disk device class the disk backend.
const simpleConnector = "SimpleCPUOffloadConnector"

// offloadOf maps a deployment's offload block onto the engine block's kv_offload, or refuses what
// the engine does not model. The OffloadingConnector's kv_connector_extra_config is its CPU tier:
// cpu_bytes_to_use is the tier's bytes, the engine's, which vLLM divides among its workers'
// copies, and for the replicated layout among its hosts' shared rows
// (vllm/v1/kv_offload/cpu/spec.py:179-211@3b3ffc97), as core/build KVOffloadBlockFromDeployment
// reads the same tier. eviction_policy and spec_name pass through, and blocks_per_chunk comes from the connector options. What vLLM derives at start-up
// the kernel states: one worker's KV bytes for one GPU block over the offloaded groups
// (worker_kv_bytes_per_block, offloading/config.py:160-186@3b3ffc97), the engine's world size
// and how many workers' copies of a block the tier holds (OffloadCopies: one for the replicated
// latent layout, offloading/config.py:187-198@3b3ffc97).
// The tier's bytes are not reduced by the host memory the model holds (DeepSeek-V4.1's engram
// tables), and the engram's PCIe reads are not charged: a documented deviation, issue 1924.
func offloadOf(m *kernelmodel.Model, o *deployment.Offload) (*yaml.Node, map[string]bool, error) {
	if o == nil {
		return nil, nil, nil
	}
	if o.Connector != "" && o.Connector != "OffloadingConnector" && o.Connector != simpleConnector {
		return nil, nil, fmt.Errorf("offload.connector %q is not built by this vLLM engine, which runs vLLM's "+
			"OffloadingConnector and SimpleCPUOffloadConnector (%s)", o.Connector, offloadIssue)
	}
	if o.PrefetchDepth != 0 {
		return nil, nil, fmt.Errorf("offload.prefetch_depth %d is not a vLLM setting: the OffloadingConnector loads a hit "+
			"when the scheduler admits the request (%s)", o.PrefetchDepth, prefetchIssue)
	}
	if o.Connector == simpleConnector {
		n, err := simpleOffloadNode(m, o)
		return n, nil, err
	}
	var cpu int64
	var secondary []map[string]any
	// buffered is the set of secondary-tier device classes stated direct_io: false, which the
	// pricer routes through TierTimeBuffered (inference-sim#2462); nil when every tier is O_DIRECT.
	var buffered map[string]bool
	for i, t := range o.Tiers {
		if i == 0 && t.Device == cpuTier {
			if t.DirectIO != nil {
				return nil, nil, fmt.Errorf("offload.tiers[%d] (%s): direct_io is a file-system secondary tier's O_DIRECT axis; "+
					"the %s primary tier is host DRAM and has no O_DIRECT probe, so drop it", i, cpuTier, cpuTier)
			}
			cpu = t.Bytes
			continue
		}
		if i == 0 || o.Spec != "TieringOffloadingSpec" {
			return nil, nil, fmt.Errorf("offload.tiers[%d] (%q): the first tier is the OffloadingConnector's %s tier, and a "+
				"tier below it is TieringOffloadingSpec's (%s)", i, t.Device, cpuTier, secondaryTierIssue)
		}
		isBuffered := t.DirectIO != nil && !*t.DirectIO
		tier, err := deviceTierOf(m, i, t, isBuffered)
		if err != nil {
			return nil, nil, err
		}
		if isBuffered {
			if buffered == nil {
				buffered = map[string]bool{}
			}
			buffered[t.Device] = true
		}
		secondary = append(secondary, tier)
	}
	if cpu <= 0 {
		return nil, nil, fmt.Errorf("offload states no %s tier: the OffloadingConnector's tier is host DRAM "+
			"(cpu_bytes_to_use, required by vLLM, cpu/spec.py:174-178@3b3ffc97)", cpuTier)
	}
	opts, err := engineconfig.DecodeConnectorOptions(o.ConnectorOptions)
	if err != nil {
		return nil, nil, fmt.Errorf("offload.connector_options: %w", err)
	}
	bpc := 0
	var promptOnly *bool
	if opts != nil {
		bpc = opts.BlocksPerChunk
		// A p2p tier sits on no device, so it is stated in the connector's own options, as vLLM states it
		// (kv_connector_extra_config.secondary_tiers), and passed through unchanged; the engine builds it
		// (core/vllm offloadtiers_p2p.go) and refuses what it cannot run.
		for i, t := range opts.SecondaryTiers {
			if t["type"] != "p2p" {
				return nil, nil, fmt.Errorf("offload.connector_options.secondary_tiers[%d]: %v is not a tier on no device: only "+
					"p2p is stated here, and a tier on a catalog device is one of offload.tiers (%s)", i, t["type"], secondaryTierIssue)
			}
			if o.Spec != "TieringOffloadingSpec" {
				return nil, nil, fmt.Errorf("offload.connector_options.secondary_tiers[%d]: a p2p tier is TieringOffloadingSpec's, "+
					"and the offload's spec is %q (%s)", i, o.Spec, secondaryTierIssue)
			}
			secondary = append(secondary, t)
		}
		promptOnly = opts.OffloadPromptOnly
		*opts = engineconfig.ConnectorOptions{BlocksPerChunk: opts.BlocksPerChunk, SecondaryTiers: opts.SecondaryTiers,
			OffloadPromptOnly: opts.OffloadPromptOnly}
		if again, _ := engineconfig.DecodeConnectorOptions(o.ConnectorOptions); again != nil && !reflect.DeepEqual(*again, *opts) {
			return nil, nil, fmt.Errorf("offload.connector_options: only blocks_per_chunk, secondary_tiers and offload_prompt_only are OffloadingConnector "+
				"options (%s)", offloadIssue)
		}
	}
	perBlock, err := offloadBytesPerBlock(m)
	if err != nil {
		return nil, nil, err
	}
	e, err := m.Engine()
	if err != nil {
		return nil, nil, err
	}
	c := map[string]any{
		"connector":       "OffloadingConnector",
		"cpu_bytes":       cpu,
		"bytes_per_block": perBlock,
		"workers":         m.WorldSize(),
		"mla":             m.UsesMLA(),
		"copies":          m.OffloadCopies(),
		// A GPU's device runtime maps the CPU tier as the shared region (CUDA's capabilities,
		// vllm/v1/kv_offload/cpu/platforms/cuda.py:171@3b3ffc97), which page-aligns each rank's slot.
		"shared_region": true,
	}
	if o.Spec != "" {
		c["spec"] = o.Spec
	}
	if o.EvictionPolicy != "" {
		c["eviction_policy"] = o.EvictionPolicy
	}
	if bpc > 0 {
		c["block_size"] = bpc * e.BlockSize
	}
	if promptOnly != nil {
		c["offload_prompt_only"] = *promptOnly
	}
	if len(secondary) > 0 {
		c["secondary_tiers"] = secondary
	}
	var n yaml.Node
	if err := n.Encode(c); err != nil {
		return nil, nil, err
	}
	return &n, buffered, nil
}

// simpleOffloadNode emits the engine block for vLLM's SimpleCPUOffloadConnector (#2604/#3114): one
// host tier, every block offloaded, LRU. Its single tier's device picks the backend — cpu_dram is
// the cpu backend (host DRAM), and a local disk device class (e.g. nvme_gen4_local) the disk
// backend, a file-backed pool whose CPU-mediated transfers the kernel prices at that device. An
// object-store tier is refused (the disk backend is a local file). lazy_offload is the connector's
// lazy mode, stated as offload.spec: "lazy" (eager, vLLM's default, when unstated). Mirrors
// core/build simpleOffloadBlock so run and emit agree.
func simpleOffloadNode(m *kernelmodel.Model, o *deployment.Offload) (*yaml.Node, error) {
	if o.Spec != "" && o.Spec != "lazy" && o.Spec != "eager" {
		return nil, fmt.Errorf("offload.spec %q: the SimpleCPUOffloadConnector has no offloading spec; state "+
			"\"lazy\" for lazy_offload, \"eager\" or nothing for its default (%s)", o.Spec, offloadIssue)
	}
	if o.EvictionPolicy != "" && o.EvictionPolicy != "lru" {
		return nil, fmt.Errorf("offload.eviction_policy %q: the SimpleCPUOffloadConnector's pool is LRU (%s)", o.EvictionPolicy, offloadIssue)
	}
	if opts, err := engineconfig.DecodeConnectorOptions(o.ConnectorOptions); err != nil {
		return nil, fmt.Errorf("offload.connector_options: %w", err)
	} else if opts != nil {
		return nil, fmt.Errorf("offload.connector_options is not a SimpleCPUOffloadConnector setting: it offloads "+
			"prompt and generated blocks alike and takes no OffloadingConnector options; drop it (%s)", offloadIssue)
	}
	if len(o.Tiers) != 1 {
		return nil, fmt.Errorf("offload: the SimpleCPUOffloadConnector has exactly one host tier (%s for the cpu "+
			"backend, or a local disk device for the disk backend), got %d (%s)", cpuTier, len(o.Tiers), offloadIssue)
	}
	t := o.Tiers[0]
	perBlock, err := offloadBytesPerBlock(m)
	if err != nil {
		return nil, err
	}
	c := map[string]any{
		"connector":       simpleConnector,
		"cpu_bytes":       t.Bytes,
		"bytes_per_block": perBlock,
		"workers":         m.WorldSize(),
	}
	if o.Spec == "lazy" {
		c["lazy_offload"] = true
	}
	if t.Device != cpuTier { // disk backend
		if objectStores[t.Device] {
			return nil, fmt.Errorf("offload.tiers[0] (%q): the SimpleCPUOffloadConnector's disk backend is a local "+
				"file-backed pool, not an object store; state %s (cpu backend) or a local disk device (%s)", t.Device, cpuTier, offloadIssue)
		}
		// The disk device must be one the kernel can price both ways, as a secondary tier must be.
		for _, toTier := range []bool{true, false} {
			dir := kernel.DirectionFromTier
			if toTier {
				dir = kernel.DirectionToTier
			}
			if d := m.Kernel().TierTime(t.Device, dir, 1<<20, 1); d >= time.Duration(math.MaxInt64/2) {
				return nil, fmt.Errorf("offload.tiers[0] (%q): the kernel cannot price a move %s the SimpleCPUOffloadConnector "+
					"disk backend's device: the catalog names no such device, or it has no offload_tier_%s_* coefficients "+
					"for the hardware (%s)", t.Device, map[bool]string{true: "to", false: "from"}[toTier], t.Device, secondaryTierIssue)
			}
		}
		c["kv_offload_backend"] = "disk"
		c["disk_capacity_bytes"] = t.Bytes
		c["disk_device_class"] = t.Device
	}
	var n yaml.Node
	if err := n.Encode(c); err != nil {
		return nil, err
	}
	return &n, nil
}

// objectStores are the catalog's storage classes that are object stores (catalog/devices/storage.yaml:
// s3, "an object store reached over the network"), which vLLM reaches through its obj tier; every
// other storage class is a file system, reached through its fs tier. core/build names the same set.
var objectStores = map[string]bool{"s3": true}

// deviceTierOf is a deployment's tier below the CPU tier as one of TieringOffloadingSpec's tiers on
// that catalog device (core/vllm offloadtiers.go), refused unless the kernel prices the device's
// moves both ways (its offload_tier_<device>_* coefficients), as core/build refuses an unpriced
// tier. The tier's bytes are the device's capacity, which neither tier bounds: neither evicts, and a
// block file or object is present until something outside vLLM removes it
// (vllm/v1/kv_offload/tiering/fs/manager.py:62-79@3b3ffc97, obj/manager.py@3b3ffc97).
//
// On a file system it is the fs tier. The deployment states no root_dir: the tier's files are under
// one named by the device, and which engines share them is the simulator's (core/vllm.TierStorage).
// buffered is the tier's direct_io: false, its buffered (page-cache) I/O regime: it changes no
// engine-config key (vLLM has no direct_io field, so the tier runs identically), only how the
// transfer is priced (the caller routes a buffered tier's jobs through TierTimeBuffered and probes
// it there up front, refusing a device the buffered regime cannot price; inference-sim#2462).
//
// On an object store it is the obj tier (ObjTierManager, vllm/v1/kv_offload/tiering/obj/manager.py:134-145@3b3ffc97), in a bucket named by the
// device, which the simulator shares between engines as it shares an fs tier's files
// (core/vllm.TierBuckets). ObjStoreConfig requires an endpoint_override (tiering/obj/config.py:43@3b3ffc97); a
// simulated bucket is reached at no address, so the engine is given the device's name as one, a
// value no simulated outcome depends on.
func deviceTierOf(m *kernelmodel.Model, i int, t deployment.Tier, buffered bool) (map[string]any, error) {
	if objectStores[t.Device] && t.DirectIO != nil {
		// direct_io is a file-system tier's O_DIRECT axis; an object store is reached through the obj
		// tier, which has no O_DIRECT probe, so a stated value is refused rather than ignored (R1).
		return nil, fmt.Errorf("offload.tiers[%d] (%q): direct_io is a file-system tier's O_DIRECT axis; this device is an "+
			"object store, reached through the obj tier, which has no O_DIRECT probe, so drop it (%s)", i, t.Device, secondaryTierIssue)
	}
	for _, toTier := range []bool{true, false} {
		dir := kernel.DirectionFromTier
		if toTier {
			dir = kernel.DirectionToTier
		}
		// A buffered tier (direct_io: false) is priced in the page-cache regime, so it is probed
		// there too: a scenario that carries no host_page_cache_copy_rate is then refused up front
		// (TierTimeBuffered's sentinel) rather than silently priced as O_DIRECT (inference-sim#2462).
		d := m.Kernel().TierTime(t.Device, dir, 1<<20, 1)
		if buffered {
			d = m.Kernel().TierTimeBuffered(t.Device, dir, 1<<20, 1)
		}
		if d >= time.Duration(math.MaxInt64/2) {
			if buffered {
				return nil, fmt.Errorf("offload.tiers[%d] (%q, direct_io: false): the kernel cannot price a buffered-I/O move %s it: "+
					"the catalog names no such device, or the coefficients carry no offload_tier_%s_* entries, or no %s, for the "+
					"hardware (the registry set cost-model-offload-tiers; %s)", i, t.Device,
					map[bool]string{true: "to", false: "from"}[toTier], t.Device, coefficient.HostPageCacheCopyRate, secondaryTierIssue)
			}
			return nil, fmt.Errorf("offload.tiers[%d] (%q): the kernel cannot price a move %s it: the catalog names no "+
				"such device, or the coefficients carry no offload_tier_%s_* entries for the hardware (%s)", i, t.Device,
				map[bool]string{true: "to", false: "from"}[toTier], t.Device, secondaryTierIssue)
		}
	}
	if objectStores[t.Device] {
		return map[string]any{"type": "obj", "device_class": t.Device,
			"store_config": map[string]any{"bucket": t.Device, "endpoint_override": t.Device}}, nil
	}
	return map[string]any{"type": "fs", "root_dir": "/" + t.Device, "device_class": t.Device}, nil
}

// offloadBytesPerBlock is one worker's KV bytes for one GPU block: the kernel's per-block KV bytes
// for a model of one full-attention group, and the pool's widest KV cache group's bytes for a
// hybrid model, as vLLM's KV tensor holds them (poolBlocks). Under pipeline parallelism it is the
// largest of the stages' bytes a block, not rank 0's nor the binding stage's: the engine core
// gives every KV cache config, the scheduler's included, each stage's pool bytes a block read off
// its first worker (get_pipeline_stages, vllm/v1/core/kv_cache_planning.py:1336-1352@3b3ffc97; set at
// vllm/v1/engine/core.py:401-408@3b3ffc97), and the OffloadingConnector sizes CPU chunks by the
// stage with the largest blocks "so their chunk counts and row layouts match"
// (worker_kv_bytes_per_block, offloading/config.py:160-177@3b3ffc97; vLLM b6fc215006, #69348).
func offloadBytesPerBlock(m *kernelmodel.Model) (int64, error) {
	runs, err := m.KVLayers()
	if err != nil {
		return 0, err
	}
	if len(runs) == 0 {
		b, err := m.KVBudget()
		return b.PerBlockBytes, err
	}
	p, err := stagePoolsOf(m, runs)
	if err != nil {
		return 0, err
	}
	var most int64
	for _, b := range p.perBlock {
		most = max(most, b)
	}
	if most <= 0 {
		return 0, fmt.Errorf("vllmengine: no pipeline stage holds a KV layer, so vLLM's scheduler sizes no CPU tier " +
			"(worker_kv_bytes_per_block 0, offloading/config.py:160-177@3b3ffc97)")
	}
	return most, nil
}

// offloadGroupBytes is, for each pipeline rank and each of the scheduler's KV cache groups, the
// bytes the rank's worker copies for one block of the group when it offloads it
// (vllm.KVStageGroupCopyBytes); nil for a model of one full-attention group, whose block is
// offloadBytesPerBlock whole.
func offloadGroupBytes(m *kernelmodel.Model) ([][]int64, error) {
	runs, err := m.KVLayers()
	if err != nil || len(runs) == 0 {
		return nil, err
	}
	p, err := stagePoolsOf(m, runs)
	if err != nil {
		return nil, err
	}
	e, err := m.Engine()
	if err != nil {
		return nil, err
	}
	disable := e.DisableHybridKVCacheManager != nil && *e.DisableHybridKVCacheManager
	return vllm.KVStageGroupCopyBytes(vllmRuns(runs), p.spans, disable, e.BlockSize, p.page)
}

// stagePools is a pool's KV cache groups sized per pipeline rank: each rank's bytes a block and
// the memory its pool may take, the rank whose pool binds, and its block count. At pp 1 it is
// the one rank's.
type stagePools struct {
	perBlock, avail []int64
	binding         int
	blocks          int64
	// spans are each rank's [lo, hi) of the model's KV layers, and page the bytes for one block
	// of every layer the element sizes are resolved from (KVStagePoolBytesPerBlock's kernelPerBlock).
	spans [][2]int
	page  int64
}

// stagePoolsOf sizes a pool over its KV cache groups. vLLM forms the groups once over every
// layer (get_kv_cache_groups) and sizes each worker's pool from its own memory over the groups
// projected onto its layers (_project_kv_cache_groups_to_worker), keeping the smallest
// (get_kv_cache_configs, vllm/v1/core/kv_cache_planning.py:1398-1401, 1449-1481@3b3ffc97).
// A rank's memory is the kernel's for that rank (kernelmodel StageBudgets): its own budget less
// its own fixed occupancy. The layers' element bytes come from the kernel's bytes for one block of
// every KV layer (KVLayerPageBytes), window layers included, not from SequenceVariableBytes,
// which is only the share that grows with context.
func stagePoolsOf(m *kernelmodel.Model, runs []kernelmodel.KVLayerRun) (stagePools, error) {
	// KVBudget's memory half: the pool is cut from the groups' pages below, so a model whose every
	// layer is bounded, whose growing-context page is zero, is still sized (KVMemory).
	b, err := m.KVMemory()
	if err != nil {
		return stagePools{}, err
	}
	e, err := m.Engine()
	if err != nil {
		return stagePools{}, err
	}
	page, err := m.KVLayerPageBytes()
	if err != nil {
		return stagePools{}, err
	}
	disable := e.DisableHybridKVCacheManager != nil && *e.DisableHybridKVCacheManager
	pp := m.PipelineStages()
	if pp == 1 {
		per, err := vllm.KVPoolBytesPerBlock(vllmRuns(runs), disable, e.BlockSize, page)
		if err != nil {
			return stagePools{}, err
		}
		n := 0
		for _, r := range runs {
			n += r.Count
		}
		return stagePools{perBlock: []int64{per}, avail: []int64{b.AllocatableBytes},
			blocks: b.AllocatableBytes / per, spans: [][2]int{{0, n}}, page: page}, nil
	}
	budgets, err := m.StageBudgets()
	if err != nil {
		return stagePools{}, err
	}
	// Every stage's span of the model's layers, in model order. The kernel's page bytes are the
	// binding rank's; they size the whole model's block of every layer (vllm.KVModelPageBytes),
	// the layers stating their own dtype at their own width.
	spans := make([][2]int, pp)
	avail := make([]int64, pp)
	at, bind := 0, -1
	stageRuns := make([][]kernelmodel.KVLayerRun, pp)
	for s := range pp {
		stage, err := m.KVLayersOfStage(s)
		if err != nil {
			return stagePools{}, err
		}
		n := 0
		for _, r := range stage {
			n += r.Count
		}
		spans[s], stageRuns[s] = [2]int{at, at + n}, stage
		at += n
		avail[s] = budgets[s].AllocatableBytes
		if budgets[s].PageBytes == page && bind < 0 && kvElems(stage) > 0 {
			bind = s
		}
	}
	whole := 0
	for _, r := range runs {
		whole += r.Count
	}
	if at != whole || bind < 0 {
		return stagePools{}, fmt.Errorf("vllmengine: the pipeline stages hold %d KV layers of the model's %d", at, whole)
	}
	// With every layer at one cache dtype, the binding rank's bytes over its elements is the bytes
	// an element; a layer stating its own dtype is counted at its own width.
	modelPage := page * kvElems(runs) / kvElems(stageRuns[bind])
	if vllm.StatesElemBytes(vllmRuns(runs)) {
		if modelPage, err = vllm.KVModelPageBytes(vllmRuns(runs), spans[bind], e.BlockSize, page); err != nil {
			return stagePools{}, err
		}
	}
	per, err := vllm.KVStagePoolBytesPerBlock(vllmRuns(runs), spans, disable, e.BlockSize, modelPage)
	if err != nil {
		return stagePools{}, err
	}
	blocks, binding, err := vllm.KVStagePoolBlocks(vllmRuns(runs), spans, disable, e.BlockSize, modelPage, avail)
	if err != nil {
		return stagePools{}, err
	}
	return stagePools{perBlock: per, avail: avail, binding: binding, blocks: blocks, spans: spans, page: modelPage}, nil
}

// poolBlocks is the KV pool's block count. vLLM sizes the pool over its KV cache groups: the
// memory left for KV over the widest group's bytes per block (get_kv_cache_configs over
// _pool_bytes_per_block_from_builder, vllm/v1/core/kv_cache_planning.py:436-454, 1455-1460@3b3ffc97),
// because every group draws its blocks from one shared pool. A model of one full-attention group
// is the kernel's allocatable bytes over its bytes for one block of every layer; a hybrid model's
// groups each hold a share of the layers, so its pool holds more blocks than that
// (gpt-oss-120b's two groups of 18 layers, twice as many).
//
// For a hybrid model it also returns the memory the pool was sized from, which the engine block
// states as kv_available_bytes so vLLM's start-up check reports its numbers in GiB.
//
// Under pipeline parallelism each stage's rank sizes its own pool from its own memory over the
// model's groups projected onto its layers, and the engine keeps the smallest (stagePoolsOf);
// the memory returned is the binding rank's.
func poolBlocks(m *kernelmodel.Model, st kernelmodel.Settings) (int64, int64, int64, error) {
	runs, err := m.KVLayers()
	if err != nil || len(runs) == 0 {
		return st.KVBlocks, 0, 0, err
	}
	p, err := stagePoolsOf(m, runs)
	if err != nil {
		return 0, 0, 0, err
	}
	return p.blocks, p.avail[p.binding], p.page, nil
}

// kvElems is the KV elements one token of these layers holds: what scales a block's bytes
// between layer sets at one cache dtype.
func kvElems(runs []kernelmodel.KVLayerRun) int64 {
	var n int64
	for _, r := range runs {
		n += int64(r.Count) * int64(r.NumKVHeads) * int64(r.HeadSize)
	}
	return n
}

// poolBlock reads the pool's engine block, as the document gave it, and its parallel block.
func poolBlock(path string, index int) (yaml.Node, deployment.Parallelism, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return yaml.Node{}, deployment.Parallelism{}, fmt.Errorf("vllmengine: %w", err)
	}
	dec := yaml.NewDecoder(bytes.NewReader(raw))
	for {
		var doc struct {
			Kind  string `yaml:"kind"`
			Pools []struct {
				Parallel deployment.Parallelism `yaml:"parallel"`
				Engine   yaml.Node              `yaml:"engine"`
			} `yaml:"pools"`
		}
		if err := dec.Decode(&doc); err == io.EOF {
			return yaml.Node{}, deployment.Parallelism{}, fmt.Errorf("vllmengine: %s has no Deployment document", path)
		} else if err != nil {
			return yaml.Node{}, deployment.Parallelism{}, fmt.Errorf("vllmengine: %s: %w", path, err)
		}
		if doc.Kind != "Deployment" {
			continue
		}
		if index < 0 || index >= len(doc.Pools) {
			return yaml.Node{}, deployment.Parallelism{}, fmt.Errorf("vllmengine: %s has %d pools, not a pool %d", path, len(doc.Pools), index)
		}
		// A yaml.Node field keeps an alias (`engine: *eng`) or a merge key as the parser left it.
		return *engineconfig.ResolveAliases(&doc.Pools[index].Engine), doc.Pools[index].Parallel, nil
	}
}

// prepare completes a spec's engine block with what the kernel and the deployment know: the KV
// block count, pipeline_parallel_size, the model runner and an MTP drafter's layer count. A block the spec carries is used as
// given; an empty one is the pool's own, read from the scenario, so a simulator need not open it.
func prepare(s engine.Spec, data *load.Data) (engine.Spec, error) {
	p, err := open(s, data)
	if err != nil {
		return s, err
	}
	s.Config = p.complete(s.Config)
	return s, nil
}

// complete is the engine block given, or the pool's own when none is, with what the pool knows
// added where the block does not state it.
func (p pool) complete(given yaml.Node) yaml.Node {
	block := given
	if block.Kind == 0 {
		block = p.engine
	}
	block = *engineconfig.ResolveAliases(&block)
	if block.Kind == yaml.DocumentNode && len(block.Content) == 1 {
		block = *block.Content[0]
	}
	if block.Kind != yaml.MappingNode {
		block = yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
	}
	block = *cloneNode(&block)
	// What the deployment left unstated, as the release resolves it (Model.Engine): the factory
	// (core/vllm resolve) refuses these when absent, for a caller that builds an engine with no
	// resolver. A value the block states is never replaced.
	if p.model.HasRecurrentLayers() {
		// A hybrid model's block size is vLLM's aligned one even over a stated size: the platform
		// raises the attention block until its page covers the recurrent state's
		// (update_block_size_for_backend, vllm/platforms/interface.py:806-847@3b3ffc97), which
		// resolved.BlockSize holds as the larger of that and the stated size.
		deleteKey(&block, "block_size")
	}
	if p.model.SkipLayersRaiseBlockSize() {
		// kv_cache_dtype_skip_layers raises CacheConfig.block_size itself, for every layer and the KV
		// manager (Platform._align_heterogeneous_kv_block_size, vllm/platforms/interface.py:951-975@3b3ffc97),
		// which resolved.BlockSize holds. A stated size kept here would count stated-size blocks
		// against the raised page.
		deleteKey(&block, "block_size")
	}
	setIfAbsent(&block, "block_size", fmt.Sprint(p.resolved.BlockSize))
	setIfAbsent(&block, "max_num_seqs", fmt.Sprint(p.resolved.MaxNumSeqs))
	setIfAbsent(&block, "max_num_batched_tokens", fmt.Sprint(p.resolved.MaxNumBatchedTokens))
	_, statedBlocks := mapGet(&block, "num_gpu_blocks")
	setIfAbsent(&block, "num_gpu_blocks", fmt.Sprint(p.blocks))
	if !statedBlocks && p.kvBytes > 0 && p.kvPage > 0 && p.resolved.DraftKVPool {
		// --draft-kv-pool (build pr-72024), as the block decodes (any spelling YAML reads as true):
		// the shared pool is re-planned in the memory the drafter's pool leaves (core/vllm
		// draftPool), from the same page the blocks above were cut from.
		setIfAbsent(&block, "kv_page_bytes", fmt.Sprint(p.kvPage))
	}
	if p.maxModelLen > 0 {
		// An unstated window is the model's own: vLLM derives it from the model configuration
		// (vllm/config/model.py _get_and_verify_max_len), which the graph states as its context
		// window. A stated count, and a stated auto, are never replaced.
		setIfAbsent(&block, "max_model_len", fmt.Sprint(p.maxModelLen))
	}
	if p.kvBytes > 0 && (!statedBlocks || !p.resolved.DraftKVPool) {
		// The memory the pool's blocks were sized from, for vLLM's start-up check's message. A
		// caller's own num_gpu_blocks beside --draft-kv-pool is the shared pool's as stated
		// (num_gpu_blocks_override), which no memory figure re-plans (core/vllm draftPool).
		setIfAbsent(&block, "kv_available_bytes", fmt.Sprint(p.kvBytes))
	}
	if p.model != nil {
		// What the start-up check's messages read (kernelmodel KVMemoryHint).
		h := p.model.KVMemoryHint()
		if h.Extensible {
			setIfAbsent(&block, "kv_extensible", "true")
		}
		setIfAbsent(&block, "kv_memory_utilization", fmt.Sprint(h.Utilization))
	}
	setIfAbsent(&block, "pipeline_parallel_size", fmt.Sprint(p.pp))
	if p.dcp > 1 {
		// The pool's parallel.dcp: each full-attention block spans block_size x dcp tokens (#2599).
		setIfAbsent(&block, "decode_context_parallel_size", fmt.Sprint(p.dcp))
	}
	if p.dp > 1 {
		// The pool's parallel.dp: the factory builds the data-parallel group behind one endpoint.
		setIfAbsent(&block, "data_parallel_size", fmt.Sprint(p.dp))
		if p.externalLB {
			// The deployment's parallel.data_parallel_load_balancing: external is stated under
			// parallel, which the engine block does not carry; translate it to the engine's flag so
			// the group is built with one router-visible endpoint per rank (inference-sim#2699). An
			// unstated data_parallel_size_local resolves to 1 (external = one rank per client).
			setIfAbsent(&block, "data_parallel_external_lb", "true")
		}
	}
	if p.model.HasRecurrentLayers() {
		// The model runs vLLM's Mamba hook, which resolves mamba_cache_mode (core/vllm checkMambaCache).
		setIfAbsent(&block, "mamba_model", "true")
	}
	// No runner is stated: Model Runner V1 is removed and V2 is the only runner (aac1b2a4f3).
	if n := p.model.MTPDraftLayers(); n > 0 {
		// An MTP drafter's prefill lookahead turns on its module count, n_predict, which vLLM's MTP
		// config conversions take from the checkpoint's num_nextn_predict_layers: the
		// MultiModuleMTPSpeculatorConfig's num_speculative_tokens, else the one token a hidden-state
		// drafter reads (vllm/config/vllm.py:733-748; vllm/config/speculative.py:2128-2146@3b3ffc97).
		// The catalog's model graph holds the layer count.
		setIfAbsent(&block, "mtp_nextn_predict_layers", fmt.Sprint(n))
	}
	// vLLM's P/D deployment over its p2p tier states the OffloadingConnector as its only KV connector
	// (docs/features/kv_offloading_usage.md:436-553@3b3ffc97, "P2P (Including P/D)"): the engine runs it
	// as kv_offload, whose p2p tier loads the decode's prompt, so the pool states no kv_transfer.
	p2pHandoff := p.connector == offloadChild && p.offload != nil
	if role := kvRoleOf(p.role); role != "" && p.connector != "" && !p2pHandoff {
		// A P/D pool's kv_transfer_config: the deployment's pd_transfer.connector, and the pool's
		// role as vLLM's kv_role (a prefill pool produces KV, a decode pool consumes it).
		kt := yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
		setIfAbsent(&kt, "connector", p.connector)
		setIfAbsent(&kt, "kv_role", role)
		if p.connector == multiConnector && p.offload != nil {
			setNodeIfAbsent(&kt, "kv_connector_extra_config", multiChildren(role))
		}
		setNodeIfAbsent(&block, "kv_transfer", &kt)
	}
	if p.offload != nil {
		// The deployment's offload block as the OffloadingConnector's configuration (offloadOf).
		off := cloneNode(p.offload)
		if kt, ok := mapGet(&block, "kv_transfer"); ok && connectorOf(kt) == multiConnector {
			// Beside a MultiConnector the offloading child states the tier under vLLM's names, in its own
			// kv_connector_extra_config, and kv_offload keeps what vLLM derives from the model.
			var tier *yaml.Node
			off, tier = splitOffload(off)
			fillOffloadChild(kt, tier)
		}
		setNodeIfAbsent(&block, "kv_offload", off)
	}
	if _, kt := mapGet(&block, "kv_transfer"); kt {
		// model_config.use_mla, which vLLM's NIXL worker reads for its pipeline-parallel refusals
		// (base_worker.py:839-848@3b3ffc97; core/vllm Config.UseMLA).
		setIfAbsent(&block, "use_mla", fmt.Sprint(p.model.UsesMLA()))
	}
	if _, kt := mapGet(&block, "kv_transfer"); kt || p.offload != nil {
		// A pool that can start a transfer states them against its placement and is priced against the plan
		// built from it (core/vllm Config.Placement; engine.Planned).
		if n, err := placementNode(p.model.EnginePlacement()); err == nil {
			setNodeIfAbsent(&block, "placement", n)
		}
	}
	if runs, err := p.model.KVLayers(); err == nil && len(runs) > 0 {
		// The model's attention layers by the KV cache spec vLLM builds for each, which the
		// factory groups as get_kv_cache_groups does (vllm/v1/core/kv_cache_planning.py:943@3b3ffc97).
		setNodeIfAbsent(&block, "kv_layers", kvLayersNode(runs))
	}
	return block
}

// kvRoleOf is a pool role's kv_role, "" for a pool that runs no P/D connector.
func kvRoleOf(r deployment.Role) string {
	switch r {
	case deployment.RolePrefill:
		return "kv_producer"
	case deployment.RoleDecode:
		return "kv_consumer"
	}
	return ""
}

// kvLayersNode is the kernel's KV layer runs as an engine block's kv_layers.
func kvLayersNode(runs []kernelmodel.KVLayerRun) *yaml.Node {
	var n yaml.Node
	if err := n.Encode(vllmRuns(runs)); err != nil {
		panic(err) // a slice of plain structs always encodes
	}
	return &n
}

// vllmRuns is the kernel's KV layer runs in core/vllm's terms.
func vllmRuns(runs []kernelmodel.KVLayerRun) []vllm.KVLayerRun {
	out := make([]vllm.KVLayerRun, len(runs))
	for i, r := range runs {
		out[i] = vllm.KVLayerRun{Count: r.Count, Spec: r.Spec, SlidingWindow: r.SlidingWindow,
			NumKVHeads: r.NumKVHeads, HeadSize: r.HeadSize, BlockSize: r.BlockSize, TokensPerState: r.TokensPerState,
			StateBytes: r.StateBytes, ElemBytes: r.ElemBytes, Alignment: r.Alignment,
			StrideAlignment: r.StrideAlignment, BoundedReplay: r.BoundedReplay, Draft: r.Draft,
			BlockOutermost: r.BlockOutermost, PageSizePadded: r.PageSizePadded, MambaCacheMode: r.MambaCacheMode,
			NumSpeculativeBlocks: r.NumSpeculativeBlocks, NumPrefillCheckpointBlocks: r.NumPrefillCheckpointBlocks,
			PrefillCheckpointAlignment: r.PrefillCheckpointAlignment}
	}
	return out
}

// pricerFor is the kernel's pricing for the spec's pool.
func pricerFor(s engine.Spec, data *load.Data) (vllm.Pricer, error) {
	p, err := open(s, data)
	if err != nil {
		return nil, err
	}
	return pricerOf(p), nil
}

// pricerOf is the kernel's pricing for an opened pool.
func pricerOf(p pool) vllm.Pricer {
	k := kernelPricer{m: p.model, bufferedTiers: p.bufferedTiers}
	if per, err := offloadBytesPerBlock(p.model); err == nil {
		k.blockBytes = per
	}
	if g, err := offloadGroupBytes(p.model); err == nil {
		k.groupBytes = g
	}
	return k
}

// kernelPricer prices an engine.Batch with the latency kernel, as core/kernelmodel prices the
// compatibility engine's batches (Model.StepTime): the kernel's StepTime of the batch, its
// NoOverlap figure, in microseconds, at least one.
type kernelPricer struct {
	m *kernelmodel.Model
	// blockBytes is a worker's KV bytes a GPU block, the pool's own (offloadBytesPerBlock), which
	// an offload transfer moves per block when its groups are not known; 0 prices at the kernel's
	// per-block bytes.
	blockBytes int64
	// groupBytes are, by pipeline rank and KV cache group, the bytes a worker copies for one
	// block of the group (offloadGroupBytes); nil prices every block at blockBytes.
	groupBytes [][]int64
	// bufferedTiers is the set of secondary-tier device classes the deployment marked direct_io:
	// false (offloadOf): TierTransferTime prices a job to or from one of them through the kernel's
	// buffered (page-cache) regime (TierTimeBuffered) instead of O_DIRECT (inference-sim#2462). nil
	// or empty means every tier is O_DIRECT, so pricing is byte-identical to before (INV-6).
	bufferedTiers map[string]bool
}

// StepTime implements core/vllm.Pricer.
func (k kernelPricer) StepTime(b engine.Batch) engine.Duration {
	return engine.Duration(k.m.StepTimeOfStep(shapes(b), b.SkipDrafts))
}

// VerifiedDrafts implements core/vllm.VerifyingPricer: how many of each request's scheduled
// drafts the verifier runs under DSpark adaptive verification, from the same kernel and the same
// shapes StepTime priced (core/kernelmodel.VerifiedDraftsOfShapes); nil when the pool does not
// verify adaptively, so the engine caps acceptance at the scheduled drafts as before.
func (k kernelPricer) VerifiedDrafts(b engine.Batch) []int {
	return k.m.VerifiedDraftsOfShapes(shapes(b))
}

// TransferTime implements core/vllm.TransferPricer: an offload transfer of t.Blocks GPU blocks
// to or from the CPU tier, as the kernel prices it (TierTime at cpu_dram, one at a time, as
// vLLM's offload handler runs its copies on one stream chain: kv_offload/cpu/gpu_worker.py).
func (k kernelPricer) TransferTime(t engine.Transfer) engine.Duration {
	return engine.Duration(k.m.TierTransferTicksOf("cpu_dram", t.Kind == engine.TransferStore, int64(t.Blocks)*k.blockBytes,
		int64(t.Blocks)))
}

// TierTransferTime implements core/vllm.TierPricer: a secondary tier's job of bytes between the CPU
// tier and its catalog device, t.Move.Tier, as the kernel prices that device (TierTime, one at a
// time). TierTime's contract is a GPU<->tier move; the job crosses the same device and host link,
// as core/build prices the compatibility engine's tier jobs. A tier the deployment marked direct_io:
// false is priced in the buffered (page-cache) regime instead -- the device transfer in series with
// a host page-cache copy (TierTimeBuffered; inference-sim#2462); every other tier is O_DIRECT.
func (k kernelPricer) TierTransferTime(t engine.Transfer, bytes int64) engine.Duration {
	if k.bufferedTiers[t.Move.Tier] {
		return engine.Duration(k.m.TierTransferTicksOfBuffered(t.Move.Tier, t.Kind == engine.TransferStore, bytes, int64(t.Blocks)))
	}
	return engine.Duration(k.m.TierTransferTicksOf(t.Move.Tier, t.Kind == engine.TransferStore, bytes, int64(t.Blocks)))
}

// GroupTransferTime implements core/vllm.GroupTransferPricer: an offload job of groupBlocks[g]
// GPU blocks of each KV cache group moves, on each worker, those blocks' pages of the group's
// layers on that worker (vLLM's CPU offload worker copies one (block, layer) page at a time,
// _fill_direct_ops, vllm/v1/kv_offload/cpu/worker.py:341-375@3b3ffc97), and the job ends
// when the worker moving the most bytes does. A group of fewer layers than the widest moves
// fewer bytes a block than the pool's stride.
func (k kernelPricer) GroupTransferTime(t engine.Transfer, groupBlocks []int) engine.Duration {
	if len(k.groupBytes) == 0 || len(groupBlocks) != len(k.groupBytes[0]) {
		return k.TransferTime(t)
	}
	var bytes int64
	for _, per := range k.groupBytes {
		var b int64
		for g, n := range groupBlocks {
			b += int64(n) * per[g]
		}
		bytes = max(bytes, b)
	}
	return engine.Duration(k.m.TierTransferTicksOf("cpu_dram", t.Kind == engine.TransferStore, bytes, int64(t.Blocks)))
}

// StageTimes implements core/vllm.StagePricer: the batch's price split by pipeline stage
// (core/kernelmodel.StageTimesOfStep), summing to StepTime.
func (k kernelPricer) StageTimes(b engine.Batch) []engine.Duration {
	got := k.m.StageTimesOfStep(shapes(b), b.SkipDrafts)
	out := make([]engine.Duration, len(got))
	for i, d := range got {
		out[i] = engine.Duration(d)
	}
	return out
}

// Assumptions are the kernel's recorded assumptions for this pool, each as "name = value:
// reason".
func (k kernelPricer) Assumptions() []string {
	var out []string
	for _, a := range k.m.Provenance().Assumptions {
		out = append(out, a.Name+" = "+a.Scope)
	}
	return append(out, k.m.EngineAssumptions()...)
}

// RecordSelected registers this pool's kernel with the host's Data (kernelmodel.Model.RecordSelected),
// for core/vllm's Engine.RecordSelected and DPGroup.RecordSelected.
func (k kernelPricer) RecordSelected(d *load.Data) { k.m.RecordSelected(d) }

// shapes is the batch in the kernel's request shapes. The mapping is core/kernelmodel's
// (shapeOf): Scheduled is the tokens the forward pass runs, which under speculation is the verify
// width, and the contract's Tokens already counts the drafts; Computed and PromptLen pass
// through; CachedTokens is zero because a prefix hit is already in Computed, and the kernel
// subtracts CachedTokens from Scheduled only for a caller that has not.
// StepTimesAcrossDP implements core/vllm.DPPricer: one lockstep step of a data-parallel group,
// each rank priced with the group's padding (core/kernelmodel.StepTimesAcrossDPOfStep, the
// rule the compatibility engine prices its lockstep with), an empty rank as vLLM's dummy batch.
func (k kernelPricer) StepTimesAcrossDP(ranks []engine.Batch) []engine.Duration {
	in := make([][]kernelmodel.ReqShape, len(ranks))
	for i, b := range ranks {
		in[i] = shapes(b)
	}
	// The group's skip_drafts is every rank's (core/vllm DPGroup states it on each).
	skip := len(ranks) > 0
	for _, b := range ranks {
		skip = skip && b.SkipDrafts
	}
	got := k.m.StepTimesAcrossDPOfStep(in, skip)
	out := make([]engine.Duration, len(got))
	for i, d := range got {
		out[i] = engine.Duration(d)
	}
	return out
}

func shapes(b engine.Batch) []kernelmodel.ReqShape {
	out := make([]kernelmodel.ReqShape, len(b.Reqs))
	for i, r := range b.Reqs {
		out[i] = kernelmodel.ReqShape{Scheduled: r.Tokens, Computed: r.Computed, PromptLen: r.PromptLen}
	}
	return out
}

// setIfAbsent adds key: value to a mapping node that does not state key.
func setIfAbsent(m *yaml.Node, key, value string) {
	setNodeIfAbsent(m, key, &yaml.Node{Kind: yaml.ScalarNode, Value: value})
}

// deleteKey removes key from a mapping node.
func deleteKey(m *yaml.Node, key string) {
	for i := 0; i+1 < len(m.Content); i += 2 {
		if m.Content[i].Value == key {
			m.Content = append(m.Content[:i], m.Content[i+2:]...)
			return
		}
	}
}

// setNodeIfAbsent adds key: value to a mapping node that does not state key.
func setNodeIfAbsent(m *yaml.Node, key string, value *yaml.Node) {
	for i := 0; i+1 < len(m.Content); i += 2 {
		if m.Content[i].Value == key {
			return
		}
	}
	m.Content = append(m.Content, &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: key}, value)
}

// cloneNode copies a node tree, so completing a block never edits the caller's.
func cloneNode(n *yaml.Node) *yaml.Node {
	c := *n
	c.Content = make([]*yaml.Node, len(n.Content))
	for i, ch := range n.Content {
		c.Content[i] = cloneNode(ch)
	}
	return &c
}

// mapGet is the value node of key in a mapping node, and whether it is there.
func mapGet(m *yaml.Node, key string) (*yaml.Node, bool) {
	for i := 0; i+1 < len(m.Content); i += 2 {
		if m.Content[i].Value == key {
			return m.Content[i+1], true
		}
	}
	return nil, false
}

// placementNode is a placement as the engine block's placement mapping.
func placementNode(p placement.Placement) (*yaml.Node, error) {
	var n yaml.Node
	if err := n.Encode(p); err != nil {
		return nil, err
	}
	return &n, nil
}

// multiConnector and offloadChild name the MultiConnector and its offloading child as core/vllm does.
const (
	multiConnector = "MultiConnector"
	offloadChild   = "OffloadingConnector"
)

// multiChildren is the kv_connector_extra_config a pool's MultiConnector takes from a deployment that
// states pd_transfer.connector: MultiConnector and an offload block: a NIXL child in the pool's
// kv_role, then the OffloadingConnector as kv_both. The schema does not state the children or their
// order (the startup warning says so), so llm-d's composition is assumed, NIXL first, the first
// connector that reports tokens loading them (multi_connector.py:527-549@3b3ffc97). A pool that
// states its own kv_transfer in its engine block states the order itself.
func multiChildren(role string) *yaml.Node {
	var n yaml.Node
	if err := n.Encode(map[string]any{"connectors": []map[string]any{
		{"kv_connector": "NixlConnector", "kv_role": role},
		{"kv_connector": offloadChild, "kv_role": "kv_both"},
	}}); err != nil {
		panic(err) // plain maps always encode
	}
	return &n
}

// connectorOf is a kv_transfer mapping's connector, "" when it states none.
func connectorOf(kt *yaml.Node) string {
	if v, ok := mapGet(kt, "connector"); ok {
		return v.Value
	}
	return ""
}

// splitOffload separates the deployment's offload block (offloadOf) into what stays in kv_offload (the
// connector and what vLLM derives from the model) and the tier the offloading child states under vLLM's
// names: cpu_bytes_to_use, block_size, eviction_policy, spec_name, and (unrenamed, vLLM already uses
// these names on both sides) blocks_per_chunk, offload_prompt_only, spec_module_path,
// cache_policy_module_path, secondary_tiers, backpressure and tier_poll_interval_s — a disaggregated
// (P/D) pool's secondary tiers (e.g. a p2p tier) move with the rest of the tier, rather than being left
// in kv_offload where checkConnectorPair refuses them beside a MultiConnector.
func splitOffload(off *yaml.Node) (derived, tier *yaml.Node) {
	rename := map[string]string{"cpu_bytes": "cpu_bytes_to_use", "block_size": "block_size",
		"eviction_policy": "eviction_policy", "spec": "spec_name",
		"blocks_per_chunk": "blocks_per_chunk", "offload_prompt_only": "offload_prompt_only",
		"spec_module_path": "spec_module_path", "cache_policy_module_path": "cache_policy_module_path",
		"secondary_tiers": "secondary_tiers", "backpressure": "backpressure",
		"tier_poll_interval_s": "tier_poll_interval_s"}
	derived = &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
	tier = &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
	for i := 0; i+1 < len(off.Content); i += 2 {
		k, v := off.Content[i], off.Content[i+1]
		if name, ok := rename[k.Value]; ok {
			tier.Content = append(tier.Content, &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: name}, v)
			continue
		}
		derived.Content = append(derived.Content, k, v)
	}
	return derived, tier
}

// fillOffloadChild adds the deployment's tier to the offloading child of a MultiConnector's kv_transfer
// wherever the child does not state a key: a value the engine block states is never replaced.
func fillOffloadChild(kt, tier *yaml.Node) {
	extra, ok := mapGet(kt, "kv_connector_extra_config")
	if !ok {
		return
	}
	kids, ok := mapGet(extra, "connectors")
	if !ok {
		return
	}
	for _, kid := range kids.Content {
		if kid.Kind != yaml.MappingNode {
			continue
		}
		if c, ok := mapGet(kid, "kv_connector"); !ok || c.Value != offloadChild {
			continue
		}
		cfg, ok := mapGet(kid, "kv_connector_extra_config")
		if !ok {
			cfg = &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
			setNodeIfAbsent(kid, "kv_connector_extra_config", cfg)
		}
		if cfg.Kind != yaml.MappingNode {
			continue
		}
		for i := 0; i+1 < len(tier.Content); i += 2 {
			setNodeIfAbsent(cfg, tier.Content[i].Value, tier.Content[i+1])
		}
	}
}

// Frontend and Frontender are the API-server settings a host gives an engine this package built
// (renderer_num_workers, api_server_count), which the engine resolves into the admission queue its
// plan states. See core/vllm.
type (
	Frontend   = vllm.Frontend
	Frontender = vllm.Frontender
)

// denseLocalCadenceIssue tracks the dense-model data-parallel ranks' own local prefill cadence.
const denseLocalCadenceIssue = "https://github.com/inference-sim/inference-sim/issues/2656"

// refuseDenseLocalCadence refuses a dense (non-MoE) model at data_parallel_size above 1 with
// prefill_schedule_interval above 1. vLLM reconfigures each rank of such a deployment to
// data_parallel_size 1 (reconfigure_for_independent_dp_rank, vllm/v1/engine/core.py:1793-1798@3b3ffc97),
// so the rank runs a plain EngineCoreProc, not DP-coordinated, and throttles prefills on its own
// executed-step count (EngineCore._should_throttle_prefills, core.py:706-710@3b3ffc97). DPGroup runs the ranks
// as one lockstep wave under the engine-core cadence, which is the MoE regime, so running the
// combination would price a different throttle without saying so.
func refuseDenseLocalCadence(scenario string, moe bool, dp, interval int) error {
	if moe || dp <= 1 || interval <= 1 {
		return nil
	}
	return fmt.Errorf("vllmengine: %s: dense_dp_local_prefill_cadence: prefill_schedule_interval %d on a dense model at "+
		"data_parallel_size %d gives each rank vLLM's own local cadence, which the data-parallel group does not "+
		"model (%s)", scenario, interval, dp, denseLocalCadenceIssue)
}

// resolvedInterval is the engine block's stated prefill_schedule_interval, 0 when unstated.
func resolvedInterval(node yaml.Node) int {
	var b struct {
		Interval int `yaml:"prefill_schedule_interval"`
	}
	if err := node.Decode(&b); err != nil {
		return 0
	}
	return b.Interval
}
