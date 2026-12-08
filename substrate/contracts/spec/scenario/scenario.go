// Package scenario describes the immutable problem a user is handed: which model, on
// which available hardware, measured against which workload (a distributional shape or a
// concrete captured trace), and fitted against which coefficient and engine-version
// references.
//
// A scenario is a file rather than a flag list so that an estimate is reproducible
// from committed artifacts. It names catalog and registry entries by identity. What it
// deliberately does NOT carry is the tunable configuration an optimizer sweeps —
// parallelism, how many prefill vs decode pods, engine knobs, offload layout, PD
// transfer; those are a separate Deployment (spec/deployment). The split keeps the
// immutable problem apart from the mutable choices made against it: one `blis run` is
// one Scenario and one Deployment, and the operating point (load level) is a run-level
// sweep axis that is neither.
package scenario

import (
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/acceptance"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/routing"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/workload"
)

// Scenario is the immutable problem: a model, the hardware it is available on, the
// workload it is measured against, and the references that identify what a prediction is
// fitted to.
type Scenario struct {
	Kind string `yaml:"kind"` // "Scenario"
	Name string `yaml:"name"`

	// Model names a catalog model graph.
	Model string `yaml:"model"`

	// Coefficients names blis-registry sets, applied in order. Sets fitted for a
	// different cost model do not belong here, however similar their entry names.
	Coefficients []string `yaml:"coefficients"`

	// Workload is the "what traffic" slot: a sum type binding either a catalog workload
	// shape (distributional) or a reference to an external captured trace (concrete) —
	// see workload.Binding. A scenario without one describes a problem but no traffic,
	// which is enough for a capacity question and not enough for a throughput one, so it
	// is a pointer and omitting it is valid. When present it must choose exactly one arm.
	Workload *workload.Binding `yaml:"workload,omitempty"`

	// Acceptance pins speculative acceptance for the run, above the workload's and the
	// registry's: by naming an acceptance profile set in the registry (as Coefficients
	// names coefficient sets) or by an inline value. To score against a run that forced
	// its acceptance, pin the value it forced. Omitted, the workload and the registry
	// decide (acceptance.Resolve).
	Acceptance *acceptance.Pin `yaml:"acceptance,omitempty"`

	// Routing pins expert-parallel routing imbalance for the run, above the workload's and
	// the registry's: by naming a routing profile set in the registry (a sensitivity set is
	// usable only this way) or by an inline value. Omitted, the workload and the registry's
	// default sets decide, and absent both the ranks are priced as evenly loaded
	// (routing.Resolve).
	Routing *routing.Pin `yaml:"routing,omitempty"`

	// Client states how the traffic reaches the server, a fact of the client that sent the run's requests
	// and of nothing the engine does. Omitted, the traffic arrives by the API path.
	Client *Client `yaml:"client,omitempty"`

	// Engine names the engine that runs the scenario, by kind (SIM-1). The simulator chooses
	// the engine by it. It is distinct from the per-pool engine settings a Deployment states.
	Engine *Engine `yaml:"engine,omitempty"`

	// Cluster is the available-hardware inventory: the accelerator every node carries,
	// the inter-node fabric, how many nodes there are and, where the chip's catalog entry
	// leaves it open, how many GPUs each holds, and the storage classes a deployment may
	// offload onto.
	Cluster Cluster `yaml:"cluster"`
}

// The client paths a scenario may state. The frontend's host cost is priced per path
// (coefficient.Scope.ClientPath).
const (
	// PathAPI is a request sent to the server's request API one at a time: the server validates it,
	// applies the chat template, tokenizes the text and streams the answer back.
	PathAPI = "api"
	// PathBatch is a whole batch of requests posted in one call as lists of ready token ids, answered
	// when the batch is done: the server has no template to apply, no text to tokenize and no stream.
	PathBatch = "batch"
)

// Client is how a scenario's client reaches the server.
type Client struct {
	// Path is PathAPI or PathBatch.
	Path string `yaml:"path"`
}

// ClientPath returns the scenario's client path, "" when it states none (the API path).
func (s *Scenario) ClientPath() string {
	if s == nil || s.Client == nil {
		return ""
	}
	return s.Client.Path
}

// Engine is the engine a scenario names: its kind. A scenario states no release of an
// engine (LIF-6, SIM-1): the build fixes it, and a document that states a version is refused
// as an unknown field.
type Engine struct {
	// Kind names the engine, as its engine repository registers it: vllm or sglang.
	Kind string `yaml:"kind"`
	// Version is the upstream release the build runs for Kind, for example "0.33.0". It is
	// never read from or written to a document: the code that opens the scenario sets it from
	// the build (stack.json).
	Version string `yaml:"-"`
}

// EngineRelease returns the upstream release the build runs for the scenario's engine, or ""
// when the scenario names no engine or the release has not been set.
func (s *Scenario) EngineRelease() string {
	if s.Engine != nil {
		return s.Engine.Version
	}
	return ""
}

// Cluster is the available-hardware inventory: the hardware a problem is handed and a
// deployment cannot change. Hardware and Fabric name catalog entries; Fabric is kept
// separate from Hardware because the inter-node bandwidth it carries is a cluster
// property, and the intra-to-inter ratio a collective pays is a property of the
// pairing. Storage completes the inventory — the device classes a deployment's offload
// layout may draw tiers from.
type Cluster struct {
	// Hardware names the catalog accelerator (GPU die) every node is populated with.
	// Folded in from the former loose top-level reference.
	Hardware string `yaml:"hardware"`
	// Fabric names the catalog inter-node network. Folded in from the former loose
	// top-level reference. Omitted for single-node clusters, where nothing crosses a
	// node boundary.
	Fabric string `yaml:"fabric,omitempty"`

	// Nodes is how many nodes the user provisions.
	Nodes int `yaml:"nodes"`
	// GPUsPerNode is how many GPUs each node holds, where the chip's catalog entry leaves
	// it open, as an HGX H100 entry does. Where the entry states it, as GB200 NVL72's four
	// GPUs per tray, the scenario omits it (zero) or restates it unchanged. Read the value
	// through Packaging, never from this field: zero here means "the catalog's".
	GPUsPerNode int `yaml:"gpus_per_node,omitempty"`
	// GPUsPerRack is the GPUs in one rack, an NVLink domain that spans nodes. Only a
	// chip's catalog entry states a rack, so the scenario omits it or restates the
	// entry's value unchanged; on a chip with no rack tier it is refused. Read the value
	// through Packaging.
	GPUsPerRack int `yaml:"gpus_per_rack,omitempty"`
	// HostMemoryGiB is the host (CPU) memory of one node, in GiB: the budget the CPU KV tier
	// and the model's host-resident tables share (SUB-14). The chip's catalog entry states it
	// where the product fixes it (a GB200 or GB300 compute tray); a chip that ships in several
	// node types states none, and the scenario states it here. A value stated here overrides
	// the entry's, for a node that differs. Omitted with no entry value, nothing is checked.
	// Read the value through HostMemory.
	HostMemoryGiB float64 `yaml:"host_memory_gib,omitempty"`

	// SwitchGroups partitions the nodes 0..Nodes-1 into the groups that hang under one
	// leaf switch: each entry lists the nodes of one group. Omitted, the fabric has no
	// stated grouping and every node pair is priced at the NIC rate. Read the groups
	// through Switching, never from this field (X15).
	SwitchGroups [][]int `yaml:"switch_groups,omitempty"`
	// UplinkOversubscription is the ratio r of a group's aggregate NIC rate to the rate of
	// its uplink to the rest of the fabric, at least 1. A group of n nodes with g GPUs
	// each has an uplink of n x g x NIC / r. Required with SwitchGroups, refused without.
	UplinkOversubscription float64 `yaml:"uplink_oversubscription,omitempty"`

	// Storage names the catalog storage-device classes provisioned in the cluster:
	// the inventory a deployment's offload layout may draw tiers from. Declaring it
	// here, rather than reaching it only through a deployment's offload block,
	// completes the available-hardware picture.
	Storage []string `yaml:"storage,omitempty"`

	// Pools names the cluster's node pools and the chip each carries, for a cluster built
	// from more than one chip (SIM-17). A pool that omits its hardware carries Hardware,
	// which stays the default for every pool. A bundle's node pool refers to a pool here
	// by name, and an engine prices an instance by the chip of the pool it is placed in.
	// Read a pool's chip through PoolHardware, never from this field.
	Pools []Pool `yaml:"pools,omitempty"`
}

// Pool is one named node pool of a cluster and the chip its nodes carry.
type Pool struct {
	// Name identifies the pool; a bundle's node pool of the same name sits in it.
	Name string `yaml:"name"`
	// Hardware names the catalog accelerator every node of the pool is populated with.
	// Omitted, the pool carries the cluster's Hardware.
	Hardware string `yaml:"hardware,omitempty"`
}

// PoolHardware returns the chip name of the pool called name: the pool's own Hardware, or
// the cluster's when the pool omits it. A cluster that declares no pools gives every name
// the cluster's Hardware. When the cluster declares pools, a name it does not list is not
// a pool of the cluster and ok is false.
func (c Cluster) PoolHardware(name string) (chip string, ok bool) {
	if len(c.Pools) == 0 {
		return c.Hardware, true
	}
	for _, p := range c.Pools {
		if p.Name == name {
			if p.Hardware == "" {
				return c.Hardware, true
			}
			return p.Hardware, true
		}
	}
	return "", false
}

// GPUs returns the cluster's total GPU count, its nodes times the GPUs per node that
// Packaging resolves against chip.
func (c Cluster) GPUs(chip *hardware.Chip) (int, error) {
	pk, err := c.Packaging(chip)
	if err != nil {
		return 0, err
	}
	return c.Nodes * pk.GPUsPerNode, nil
}
