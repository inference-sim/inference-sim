// Moved from inference-sim/sim/engine/kv_offload_config.go at ca532abca209af41425c007974a5f3ef336f5981.

package runconfig

import (
	"fmt"
	"math"
)

// KVOffloadConfig is the resolved, validated KV-cache offload configuration
// captured from vLLM's offload CLI/config surface (H5, issue #1587). It is a
// sub-config of KVCacheConfig (R16): grouped by module, independently validatable.
//
// SCOPE: this is the config *surface* only. In this PR the offload subsystem is
// INERT — no mechanism reads these fields (the consuming physics live in sibling
// holes #1588/#1589 and later). The zero value has Enabled=false, so a run without
// --kv-offload-config is byte-identical to a build without this feature (BC-G5,
// INV-6): sim/kv never reads Offload.
//
// The resolved struct carries fully-derived values (device classes already resolved
// to bandwidth/latency numbers, all defaults applied); it is what round-trips through
// the trace header (BC-G6). It is read-only after construction (BC-G4, never fitted):
// operator input, structurally separate from trained coefficients.
type KVOffloadConfig struct {
	// Enabled is true iff a kv_offload: block was supplied. The zero value (false)
	// is inert. All other fields are meaningful only when Enabled is true.
	Enabled bool

	// CPUBytesToUse is vLLM's cpu_bytes_to_use: CPU-tier capacity in bytes. Required
	// (>0) when Enabled — vLLM marks it required with no default. Interpreted as the
	// per-GPU (per-TP-rank) host CPU budget: the CPU-tier block capacity is
	// CPUBytesToUse / PerBlockBytes, both per-rank quantities.
	CPUBytesToUse int64

	// PerBlockBytes is the resolved KV-cache byte size of one GPU block on one TP
	// rank (H1, #1590). It is DERIVED from the model + block size, not a user knob: the
	// latency backend prices it (blis-latency-kernel's SequenceVariableBytes), and cmd
	// records it here so the tier-chain
	// mechanism can convert CPUBytesToUse into a block capacity and size transfer
	// jobs. Required (>0) when Enabled. Being derived, it is authoritative from the
	// trace header on replay and excluded from the flag-vs-header reconcile.
	PerBlockBytes int64

	// BlockSize is the offload block size in TOKENS. vLLM default = GPU block size.
	// It is an alternate encoding of BlocksPerChunk (BlockSize = BlocksPerChunk ×
	// gpu_block_size); the resolver keeps the two consistent, so both are always set.
	BlockSize int64

	// BlocksPerChunk is vLLM's blocks_per_chunk: GPU blocks coalesced into one offload
	// chunk (job batching width, #1588 BC-S5). vLLM default 1.
	BlocksPerChunk int64

	// TokensPerHash is vLLM's tokens_per_hash: the block-hash key stride (#1589 BC-K4).
	// vLLM makes it required with no default; BLIS defaults it to the GPU block size
	// (the natural one-hash-per-block stride).
	TokensPerHash int64

	// EvictionPolicy is vLLM's eviction_policy: which block is dropped. vLLM default
	// "lru"; "arc" also accepted.
	EvictionPolicy string

	// OffloadPromptOnly is vLLM's offload_prompt_only. vLLM DEFAULT TRUE (trap 1):
	// decode KV is NOT offloaded unless explicitly disabled.
	OffloadPromptOnly bool

	// SelfDescribingKVEvents is vLLM's self_describing_kv_events (observability only).
	// vLLM default false.
	SelfDescribingKVEvents bool

	// Tiers are the ordered secondary offload tiers (vLLM secondary_tiers). Tier 0 is
	// consulted before tier 1, etc. vLLM default empty (single CPU tier, no spill).
	// A slice (not a map, R8) so ordering is deterministic (INV-6).
	Tiers []KVOffloadTier

	// CPULoadTime, when set, prices one CPU->GPU load of bytes, in ticks (INV-K7): the
	// latency backend's host-tier price (blis-latency-kernel TierTime, cpu_dram), supplied at
	// run time and never serialized. Nil leaves a CPU-tier hit a same-step reload.
	CPULoadTime func(bytes int64) int64 `yaml:"-" json:"-"`

	// Simple selects vLLM's SimpleCPUOffloadConnector instead of the OffloadingConnector
	// (SimpleCPUOffloadScheduler, vllm/v1/simple_kv_offload/manager.py:143-153@3b3ffc97): a block-granular CPU cache whose stores
	// are asynchronous copies, readable once they land. LazyOffload is its lazy_offload (default
	// false): stores only GPU blocks near eviction instead of every computed block. A Simple
	// config has no secondary tiers and blocks_per_chunk 1.
	Simple      bool
	LazyOffload bool
	// KVOffloadBackend is the SimpleCPUOffloadConnector's kv_offload_backend: "cpu" (default) or
	// "disk" (simple_cpu_offload_connector.py:58, 136-178@3b3ffc97; #3114). The same scheduler code
	// path runs either way; the disk backend sizes the pool from DiskCapacityBytes and labels the
	// medium "storage" instead of "cpu". Empty (the inert zero value) means "cpu".
	KVOffloadBackend string `yaml:"kv_offload_backend,omitempty" json:"kv_offload_backend,omitempty"`
	// DiskCapacityBytes is disk_capacity_bytes: the disk pool's size when KVOffloadBackend is
	// "disk" (manager.py:160-163@3b3ffc97). 0 with the cpu backend.
	DiskCapacityBytes int64 `yaml:"disk_capacity_bytes,omitempty" json:"disk_capacity_bytes,omitempty"`
	// DiskDeviceClass is the catalog storage device class whose coefficients price the disk backend's
	// CPU-mediated transfers (#3114). It is recorded and reconciled (not a derived number like a
	// secondary tier's resolved bandwidths), so a replay whose scenario drifts the pricing device
	// from the one the run used is refused rather than silently repriced (INV-13). Empty for the cpu
	// backend; required when KVOffloadBackend is "disk".
	DiskDeviceClass string `yaml:"disk_device_class,omitempty" json:"disk_device_class,omitempty"`
	// LazyTargetFree is the lazy store window: how many blocks at the head of the GPU free
	// queue are offered each step, 2 x ceil(max_num_batched_tokens / block_size) for one
	// full-attention group (simple_kv_offload/manager.py:331-352@3b3ffc97). Set by the caller from the engine config.
	LazyTargetFree int64
	// CPUStoreTime prices one GPU->CPU store of bytes, in ticks (the Simple connector's stores
	// run on their own stream, simple_kv_offload/worker.py:182-185@3b3ffc97); nil makes a store readable at once.
	// Supplied at run time and never serialized.
	CPUStoreTime func(bytes int64) int64 `yaml:"-" json:"-"`

	// CPUCopies is how many copies of each block the CPU tier holds: vLLM sizes the tier as
	// cpu_bytes_to_use // (worker bytes per block x num_copies), num_copies = world_size =
	// PP x TP x PCP, or, under the replicated layout (an MLA cache that every TP rank holds alike),
	// num_copies 1 with the budget divided by the engine's hosts, region_copies
	// (vllm/v1/kv_offload/cpu/spec.py:184-196, 272-273@3b3ffc97; d619466567), so CPUCopies is the
	// hosts there (kernelmodel OffloadCopies);
	// offloading/config.py:187-198@3b3ffc97; the Simple connector divides the same way,
	// simple_cpu_offload_connector.py:85-137@3b3ffc97). 0 is 1. Set from the engine layout; never
	// serialized (it is derived).
	CPUCopies int64 `yaml:"-" json:"-"`

	// Sharing, when set, places each engine's secondary tiers on its node: the engines it maps
	// to one node share each tier (OffloadTierSharing). Nil gives every engine private tiers.
	// Supplied at run time and never serialized.
	Sharing *OffloadTierSharing `yaml:"-" json:"-"`
}

// OffloadTierSharing places engines' secondary tiers by node. vLLM's fs tier names a chunk's
// file from the model, the layout and the chunk hash, with no data-parallel rank
// (vllm/v1/kv_offload/file_mapper.py:21-144@3b3ffc97; the scheduler-side rank is 0,
// config/parallel.py:545@3b3ffc97), and block hashes agree across processes by default
// (tiering/fs/manager.py:72-80@3b3ffc97): the engines of a node that name one root_dir read and write
// the same files on the same device.
type OffloadTierSharing struct {
	// NodeOf is the node an engine (its instance ID) runs on.
	NodeOf func(instanceID string) int
	groups map[[2]int]*OffloadTierGroup
}

// OffloadTierGroup is the one tier the engines of a node share, built by the first engine
// (sim/kv) and joined by the rest.
type OffloadTierGroup struct {
	Tier any
}

// ForInstance is c with each secondary tier bound to the group of the node instanceID runs on.
// c itself is unchanged; without Sharing it is c.
func (c KVOffloadConfig) ForInstance(instanceID string) KVOffloadConfig {
	if c.Sharing == nil || c.Sharing.NodeOf == nil || len(c.Tiers) == 0 {
		return c
	}
	s := c.Sharing
	if s.groups == nil {
		s.groups = make(map[[2]int]*OffloadTierGroup)
	}
	node := s.NodeOf(instanceID)
	c.Tiers = append([]KVOffloadTier(nil), c.Tiers...)
	for i := range c.Tiers {
		k := [2]int{node, i}
		g, ok := s.groups[k]
		if !ok {
			g = &OffloadTierGroup{}
			s.groups[k] = g
		}
		c.Tiers[i].Group = g
	}
	return c
}

// KVOffloadTier is one resolved secondary offload tier. Only the filesystem ("fs")
// tier type is representable in BLIS today; the resolver rejects obj/p2p/example
// loudly (BC-G1). Bandwidths are per-(tier, direction) — never a single number
// (#1588 BC-S3).
type KVOffloadTier struct {
	// Type is the tier kind. Only "fs" is accepted; obj/p2p/example are rejected at
	// resolution (BC-G1 fails-loudly branch).
	Type string

	// RootDir is the fs tier's device directory (vLLM root_dir), required for "fs".
	RootDir string

	// NReadThreads / NWriteThreads are vLLM's per-tier read/write server counts
	// (#1588 BC-S1/S2). vLLM default 16 each.
	NReadThreads  int64
	NWriteThreads int64

	// Locality is vLLM's locality: "" (unset), "LOCAL", or "REMOTE". Latency class.
	Locality string

	// EnableKVEvents is vLLM's per-tier enable_kv_events. vLLM default false.
	EnableKVEvents bool

	// DirectIO makes vLLM's runtime O_DIRECT probe an EXPLICIT config axis: vLLM
	// discovers O_DIRECT support at startup and silently falls back to buffered I/O,
	// but a simulator cannot probe the operator's disk and the two modes have
	// substantially different physics. BLIS requires it to be declared per fs tier
	// (enforced in the resolver) and records it, since a buffered-I/O trace is not
	// comparable to a direct-I/O one. Both regimes are priced (#2462): true on the
	// device's O_DIRECT rates (TierTime), false on the buffered page-cache regime
	// (TierTimeBuffered). BLIS-only; no vLLM knob.
	DirectIO bool

	// DeviceClass is a BLIS-only informational echo of the device_class that resolved
	// the bandwidth/latency triple. The resolved numbers below are authoritative on
	// replay (never re-resolved against the replay host's defaults.yaml — cross-host
	// INV-13).
	DeviceClass string

	// ReadBandwidth / WriteBandwidth are the resolved per-direction bandwidths in
	// bytes per microsecond. With a queue-depth ramp (below) they are the SATURATED
	// (peak) bandwidths. BaseLatency is the fixed per-access latency in
	// microseconds. These reflect the regime selected by DirectIO (#1581 BC-D3):
	// the O_DIRECT triple when DirectIO, else the buffered triple (each falling back
	// to the O_DIRECT value when unspecified).
	ReadBandwidth  float64
	WriteBandwidth float64
	BaseLatency    float64

	// SaturationQueueDepth (Qsat) and SingleTransferFraction (f₁) parameterize the
	// device's queue-depth bandwidth curve (#1581 BC-D1). Effective per-transfer
	// bandwidth ramps from f₁·bw at in-service depth q=1 up to bw (peak) at q=Qsat,
	// flat beyond. Resolved from the selected regime's device-class fields; default
	// Qsat=1 / f₁=1.0 disables the ramp (byte-identical to the linear model, BC-D2).
	SaturationQueueDepth   int64
	SingleTransferFraction float64

	// LatencyJitterStddev (σ) is the relative standard deviation of an optional
	// multiplicative latency distribution (#1581 BC-D5). σ=0 (default) disables
	// jitter — no RNG draw, byte-identical (INV-6). When σ>0 the OffloadCache draws
	// a per-transfer factor from the seeded kv-offload RNG partition; the station
	// itself stays deterministic.
	LatencyJitterStddev float64

	// ServiceTime, when set, prices one transfer on this tier -- write reports the direction
	// (to the tier), inService the depth -- replacing the bandwidth/latency/ramp physics
	// above. Supplied by the latency backend (blis-latency-kernel's TierTime) at run time
	// and never serialized: a trace header records the tier, not the pricer.
	ServiceTime func(write bool, bytes int64, inService int) int64 `yaml:"-" json:"-"`

	// CapacityBytes is the tier's size, in bytes of the device under root_dir (shared by the
	// engines on it). vLLM's fs tier has no eviction: a chunk is written until the filesystem
	// is full, after which a write fails and stores nothing. 0 is unbounded.
	CapacityBytes int64

	// Group, when set, is the tier this engine shares with the other engines of its node
	// (KVOffloadConfig.ForInstance). Never serialized.
	Group *OffloadTierGroup `yaml:"-" json:"-"`
}

// Valid enumerations for the offload config surface.
const (
	kvOffloadEvictionLRU = "lru"
	kvOffloadEvictionARC = "arc"

	kvOffloadTierFS = "fs"

	kvOffloadLocalityLocal  = "LOCAL"
	kvOffloadLocalityRemote = "REMOTE"
)

// IsEnabled reports whether the offload subsystem is configured. A zero-value
// KVOffloadConfig is inert (BC-G5).
func (c KVOffloadConfig) IsEnabled() bool { return c.Enabled }

// Validate checks the invariants of a RESOLVED KVOffloadConfig (BC-G3). It is a
// no-op when the config is inert. It returns an error (never panics — R6) naming the
// offending field; the CLI boundary turns that into logrus.Fatalf.
//
// Validate operates on the already-resolved struct: it does NOT re-check the
// block_size / blocks_per_chunk mutual-exclusion (that is a user-input check in the
// resolver — both fields are always present and consistent here), and it does NOT
// check that direct_io was explicitly supplied (a resolved bool has no "unset" state;
// the resolver enforces the explicit-declaration requirement). Float fields are
// guarded against NaN/Inf, mirroring NewKVCacheConfig and sim/kv/tiered.go.
func (c KVOffloadConfig) Validate() error {
	if !c.Enabled {
		return nil
	}
	if c.CPUBytesToUse <= 0 {
		return fmt.Errorf("kv_offload: cpu_bytes_to_use must be > 0 when offload is enabled, got %d", c.CPUBytesToUse)
	}
	// NOTE: PerBlockBytes is NOT checked here. It is a model-derived value resolved
	// downstream (cmd, where the model + TP are known), so it is legitimately 0 at
	// config-surface validation time. The tier-chain factory (NewOffloadCache)
	// enforces PerBlockBytes > 0 at the point the mechanism consumes it (#1590).
	if c.BlockSize <= 0 {
		return fmt.Errorf("kv_offload: block_size must be > 0, got %d", c.BlockSize)
	}
	if c.BlocksPerChunk <= 0 {
		return fmt.Errorf("kv_offload: blocks_per_chunk must be > 0, got %d", c.BlocksPerChunk)
	}
	if c.TokensPerHash <= 0 {
		return fmt.Errorf("kv_offload: tokens_per_hash must be > 0, got %d", c.TokensPerHash)
	}
	if c.EvictionPolicy != kvOffloadEvictionLRU && c.EvictionPolicy != kvOffloadEvictionARC {
		return fmt.Errorf("kv_offload: eviction_policy must be %q or %q, got %q", kvOffloadEvictionLRU, kvOffloadEvictionARC, c.EvictionPolicy)
	}
	for i, t := range c.Tiers {
		if err := t.validate(i); err != nil {
			return err
		}
	}
	if c.Simple && (len(c.Tiers) > 0 || c.BlocksPerChunk != 1) {
		return fmt.Errorf("kv_offload: the SimpleCPUOffloadConnector is one block-granular CPU tier: no secondary_tiers and blocks_per_chunk 1, got %d tiers, blocks_per_chunk %d", len(c.Tiers), c.BlocksPerChunk)
	}
	if !c.Simple && c.LazyOffload {
		return fmt.Errorf("kv_offload: lazy_offload is a SimpleCPUOffloadConnector setting")
	}
	if c.KVOffloadBackend == "disk" && c.DiskDeviceClass == "" {
		return fmt.Errorf("kv_offload: disk_device_class is required with the disk backend: the catalog device " +
			"class that prices its CPU-mediated transfers (#3114)")
	}
	return nil
}

// validate checks one resolved tier. index is used only for error messages.
func (t KVOffloadTier) validate(index int) error {
	if t.Type != kvOffloadTierFS {
		return fmt.Errorf("kv_offload: secondary_tiers[%d].type must be %q (only the filesystem tier is representable in BLIS; obj (https://github.com/inference-sim/inference-sim/issues/2621), p2p (https://github.com/inference-sim/inference-sim/issues/2484) and example are not yet supported), got %q", index, kvOffloadTierFS, t.Type)
	}
	if t.RootDir == "" {
		return fmt.Errorf("kv_offload: secondary_tiers[%d].root_dir is required for an %q tier", index, kvOffloadTierFS)
	}
	if t.Locality != "" && t.Locality != kvOffloadLocalityLocal && t.Locality != kvOffloadLocalityRemote {
		return fmt.Errorf("kv_offload: secondary_tiers[%d].locality must be %q or %q (or unset), got %q", index, kvOffloadLocalityLocal, kvOffloadLocalityRemote, t.Locality)
	}
	if t.NReadThreads <= 0 {
		return fmt.Errorf("kv_offload: secondary_tiers[%d].n_read_threads must be > 0, got %d", index, t.NReadThreads)
	}
	if t.NWriteThreads <= 0 {
		return fmt.Errorf("kv_offload: secondary_tiers[%d].n_write_threads must be > 0, got %d", index, t.NWriteThreads)
	}
	// A tier that names a catalog device_class carries no rate of its own: the kernel prices it
	// from registry coefficients, so zero means "priced elsewhere". A tier with no class states
	// its rates, and they must be positive.
	for _, bw := range []struct {
		v     float64
		field string
	}{{t.ReadBandwidth, "read_bandwidth"}, {t.WriteBandwidth, "write_bandwidth"}} {
		if t.DeviceClass != "" && bw.v == 0 {
			continue
		}
		if err := validatePositiveFinite(bw.v, index, bw.field); err != nil {
			return err
		}
	}
	if math.IsNaN(t.BaseLatency) || math.IsInf(t.BaseLatency, 0) || t.BaseLatency < 0 {
		return fmt.Errorf("kv_offload: secondary_tiers[%d].base_latency must be a finite value >= 0, got %v", index, t.BaseLatency)
	}
	// Queue-depth ramp (#1581 BC-D7). Qsat >= 0 (0 or 1 disables the ramp). When
	// the ramp is active (Qsat >= 2) the single-transfer fraction must be finite
	// and in (0,1]; otherwise it is ignored but must still be finite.
	if t.SaturationQueueDepth < 0 {
		return fmt.Errorf("kv_offload: secondary_tiers[%d].saturation_queue_depth must be >= 0, got %d", index, t.SaturationQueueDepth)
	}
	if math.IsNaN(t.SingleTransferFraction) || math.IsInf(t.SingleTransferFraction, 0) {
		return fmt.Errorf("kv_offload: secondary_tiers[%d].single_transfer_fraction must be a finite value, got %v", index, t.SingleTransferFraction)
	}
	if t.SaturationQueueDepth >= 2 && !(t.SingleTransferFraction > 0 && t.SingleTransferFraction <= 1) {
		return fmt.Errorf("kv_offload: secondary_tiers[%d].single_transfer_fraction must be in (0,1] when saturation_queue_depth >= 2, got %v", index, t.SingleTransferFraction)
	}
	if t.CapacityBytes < 0 {
		return fmt.Errorf("kv_offload: secondary_tiers[%d] capacity must be >= 0 bytes, got %d", index, t.CapacityBytes)
	}
	if math.IsNaN(t.LatencyJitterStddev) || math.IsInf(t.LatencyJitterStddev, 0) || t.LatencyJitterStddev < 0 {
		return fmt.Errorf("kv_offload: secondary_tiers[%d].latency_jitter_stddev must be a finite value >= 0, got %v", index, t.LatencyJitterStddev)
	}
	return nil
}

// validatePositiveFinite rejects a non-finite or non-positive bandwidth, naming the field.
func validatePositiveFinite(v float64, index int, field string) error {
	if math.IsNaN(v) || math.IsInf(v, 0) || v <= 0 {
		return fmt.Errorf("kv_offload: secondary_tiers[%d].%s must be a finite value > 0, got %v", index, field, v)
	}
	return nil
}

// CPUOffloadPageBytes is the CPU spec's BLOCK_SIZE_ALIGNMENT, the shared offload region's
// mmap.PAGESIZE (vllm/v1/kv_offload/cpu/shared_offload_region.py:176@3b3ffc97, cpu/spec.py:53@3b3ffc97):
// 4096 on the x86-64 Linux hosts BLIS models, as core/vllm's offload PageSize defaults to.
const CPUOffloadPageBytes = 4096

// CPUChunkCapacity is the CPU tier's size in offload chunks, as vLLM's CPU spec sizes it on a
// device runtime with the shared region (CUDA, cpu/platforms/cuda.py:171@3b3ffc97): each worker's
// slot of a chunk, kv_bytes_per_block x blocks_per_chunk, is rounded up to BLOCK_SIZE_ALIGNMENT,
// and a chunk holds one slot for each of the CPUCopies workers, so num_chunks is
// cpu_bytes_to_use // (copies x round_up(slot, page)) (cpu/spec.py:190-211@3b3ffc97: the
// per-rank region at :203-210, and round_up(kv_bytes_per_chunk, page) at :199-201 when one copy is
// kept). The Simple connector sizes its pool without the rounding. 0 until PerBlockBytes is resolved.
func (c KVOffloadConfig) CPUChunkCapacity() int64 {
	if c.PerBlockBytes <= 0 || c.BlocksPerChunk <= 0 {
		return 0
	}
	// Check the budget per copy before multiplying. A chunk's token count
	// can fit in int64 even when its byte count would overflow.
	budget := c.CPUBytesToUse / max(1, c.CPUCopies)
	if c.BlocksPerChunk > budget/c.PerBlockBytes {
		return 0
	}
	slot := c.PerBlockBytes * c.BlocksPerChunk
	if c.Simple {
		return budget / slot
	}
	// Count whole pages so rounding up cannot overflow either.
	pagesPerSlot := (slot-1)/CPUOffloadPageBytes + 1
	return (budget / CPUOffloadPageBytes) / pagesPerSlot
}

// CheckFitsOneChunk refuses an enabled config, PerBlockBytes resolved, whose CPU budget holds
// no whole chunk: vLLM would size a zero-chunk tier. A non-positive width is Validate's to refuse.
func (c KVOffloadConfig) CheckFitsOneChunk() error {
	if !c.Enabled || c.BlocksPerChunk <= 0 || c.PerBlockBytes <= 0 || c.CPUChunkCapacity() >= 1 {
		return nil
	}
	return fmt.Errorf("kv_offload: cpu_bytes_to_use (%d) is smaller than one offload chunk "+
		"(blocks_per_chunk %d x %d bytes per block)", c.CPUBytesToUse, c.BlocksPerChunk, c.PerBlockBytes)
}
