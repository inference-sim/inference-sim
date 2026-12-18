// Moved from inference-sim/sim/engine/kv_offload_config_test.go at ca532abca209af41425c007974a5f3ef336f5981.

package runconfig

import (
	"go/ast"
	"go/parser"
	"go/token"
	"math"
	"os"
	"strings"
	"testing"
)

// validFSTier returns a fully-resolved, valid fs tier for use as a test baseline.
func validFSTier() KVOffloadTier {
	return KVOffloadTier{
		Type:           "fs",
		RootDir:        "/mnt/kv",
		NReadThreads:   16,
		NWriteThreads:  16,
		Locality:       "LOCAL",
		EnableKVEvents: false,
		DirectIO:       true,
		DeviceClass:    "nvme_gen4",
		ReadBandwidth:  7000,
		WriteBandwidth: 5000,
		BaseLatency:    80,
	}
}

// validEnabledConfig returns a valid resolved multi-tier config.
func validEnabledConfig() KVOffloadConfig {
	return KVOffloadConfig{
		Enabled:                true,
		CPUBytesToUse:          17179869184,
		BlockSize:              16,
		BlocksPerChunk:         1,
		TokensPerHash:          16,
		EvictionPolicy:         "lru",
		OffloadPromptOnly:      true,
		SelfDescribingKVEvents: false,
		Tiers:                  []KVOffloadTier{validFSTier()},
	}
}

// T1: zero value is inert.
func TestKVOffloadConfig_ZeroValueInert(t *testing.T) {
	var c KVOffloadConfig
	if c.IsEnabled() {
		t.Fatalf("zero-value KVOffloadConfig must be inert (IsEnabled()==false)")
	}
	if err := c.Validate(); err != nil {
		t.Fatalf("inert config must validate as a no-op, got %v", err)
	}
}

// T2: Validate accepts a valid config and rejects each invariant violation, naming the field.
func TestKVOffloadConfig_Validate(t *testing.T) {
	if err := validEnabledConfig().Validate(); err != nil {
		t.Fatalf("valid config must pass Validate, got %v", err)
	}

	tests := []struct {
		name     string
		mutate   func(*KVOffloadConfig)
		wantFrag string
	}{
		{"cpu_bytes zero", func(c *KVOffloadConfig) { c.CPUBytesToUse = 0 }, "cpu_bytes_to_use"},
		{"cpu_bytes negative", func(c *KVOffloadConfig) { c.CPUBytesToUse = -1 }, "cpu_bytes_to_use"},
		{"block_size zero", func(c *KVOffloadConfig) { c.BlockSize = 0 }, "block_size"},
		{"blocks_per_chunk zero", func(c *KVOffloadConfig) { c.BlocksPerChunk = 0 }, "blocks_per_chunk"},
		{"tokens_per_hash zero", func(c *KVOffloadConfig) { c.TokensPerHash = 0 }, "tokens_per_hash"},
		{"unknown eviction policy", func(c *KVOffloadConfig) { c.EvictionPolicy = "fifo" }, "eviction_policy"},
		{"tier type obj", func(c *KVOffloadConfig) { c.Tiers[0].Type = "obj" }, "type"},
		{"tier type p2p", func(c *KVOffloadConfig) { c.Tiers[0].Type = "p2p" }, "type"},
		{"tier type example", func(c *KVOffloadConfig) { c.Tiers[0].Type = "example" }, "type"},
		{"missing root_dir", func(c *KVOffloadConfig) { c.Tiers[0].RootDir = "" }, "root_dir"},
		{"bad locality", func(c *KVOffloadConfig) { c.Tiers[0].Locality = "somewhere" }, "locality"},
		{"read threads zero", func(c *KVOffloadConfig) { c.Tiers[0].NReadThreads = 0 }, "n_read_threads"},
		{"write threads zero", func(c *KVOffloadConfig) { c.Tiers[0].NWriteThreads = 0 }, "n_write_threads"},
		{"read bw zero without a device class", func(c *KVOffloadConfig) {
			c.Tiers[0].DeviceClass, c.Tiers[0].ReadBandwidth = "", 0
		}, "read_bandwidth"},
		{"write bw zero without a device class", func(c *KVOffloadConfig) {
			c.Tiers[0].DeviceClass, c.Tiers[0].WriteBandwidth = "", 0
		}, "write_bandwidth"},
		{"read bw negative with a device class", func(c *KVOffloadConfig) { c.Tiers[0].ReadBandwidth = -1 }, "read_bandwidth"},
		{"read bw NaN", func(c *KVOffloadConfig) { c.Tiers[0].ReadBandwidth = math.NaN() }, "read_bandwidth"},
		{"read bw Inf", func(c *KVOffloadConfig) { c.Tiers[0].ReadBandwidth = math.Inf(1) }, "read_bandwidth"},
		{"write bw negative", func(c *KVOffloadConfig) { c.Tiers[0].WriteBandwidth = -5 }, "write_bandwidth"},
		{"write bw NaN", func(c *KVOffloadConfig) { c.Tiers[0].WriteBandwidth = math.NaN() }, "write_bandwidth"},
		{"base latency negative", func(c *KVOffloadConfig) { c.Tiers[0].BaseLatency = -1 }, "base_latency"},
		{"base latency NaN", func(c *KVOffloadConfig) { c.Tiers[0].BaseLatency = math.NaN() }, "base_latency"},
		{"base latency Inf", func(c *KVOffloadConfig) { c.Tiers[0].BaseLatency = math.Inf(1) }, "base_latency"},
		// #1581 device-model fields (BC-D7).
		{"negative qsat", func(c *KVOffloadConfig) { c.Tiers[0].SaturationQueueDepth = -1 }, "saturation_queue_depth"},
		{"f1 zero with ramp", func(c *KVOffloadConfig) {
			c.Tiers[0].SaturationQueueDepth = 4
			c.Tiers[0].SingleTransferFraction = 0
		}, "single_transfer_fraction"},
		{"f1 above one with ramp", func(c *KVOffloadConfig) {
			c.Tiers[0].SaturationQueueDepth = 4
			c.Tiers[0].SingleTransferFraction = 1.5
		}, "single_transfer_fraction"},
		{"f1 negative with ramp", func(c *KVOffloadConfig) {
			c.Tiers[0].SaturationQueueDepth = 4
			c.Tiers[0].SingleTransferFraction = -0.1
		}, "single_transfer_fraction"},
		{"f1 NaN", func(c *KVOffloadConfig) { c.Tiers[0].SingleTransferFraction = math.NaN() }, "single_transfer_fraction"},
		{"jitter negative", func(c *KVOffloadConfig) { c.Tiers[0].LatencyJitterStddev = -0.1 }, "latency_jitter_stddev"},
		{"jitter NaN", func(c *KVOffloadConfig) { c.Tiers[0].LatencyJitterStddev = math.NaN() }, "latency_jitter_stddev"},
		{"jitter Inf", func(c *KVOffloadConfig) { c.Tiers[0].LatencyJitterStddev = math.Inf(1) }, "latency_jitter_stddev"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			c := validEnabledConfig()
			tc.mutate(&c)
			err := c.Validate()
			if err == nil {
				t.Fatalf("expected Validate error for %q, got nil", tc.name)
			}
			if !strings.Contains(err.Error(), tc.wantFrag) {
				t.Fatalf("error %q must name the offending field %q", err.Error(), tc.wantFrag)
			}
		})
	}
}

// A tier that names a catalog device_class states no rate: the kernel prices it from registry
// coefficients, so zero rates are valid for it and only for it.
func TestKVOffloadConfig_Validate_ADeviceClassCarriesNoRate(t *testing.T) {
	c := validEnabledConfig()
	c.Tiers[0].ReadBandwidth, c.Tiers[0].WriteBandwidth, c.Tiers[0].BaseLatency = 0, 0, 0
	if err := c.Validate(); err != nil {
		t.Fatalf("a tier naming device_class %q with no rates must be valid: %v", c.Tiers[0].DeviceClass, err)
	}
}

// T2: a valid config with zero secondary tiers (CPU-only offload) is valid.
func TestKVOffloadConfig_Validate_NoSecondaryTiers(t *testing.T) {
	c := validEnabledConfig()
	c.Tiers = nil
	if err := c.Validate(); err != nil {
		t.Fatalf("enabled config with no secondary tiers (CPU-only) must validate, got %v", err)
	}
}

// T2: base_latency == 0 is allowed (finite, >= 0).
func TestKVOffloadConfig_Validate_ZeroBaseLatencyOK(t *testing.T) {
	c := validEnabledConfig()
	c.Tiers[0].BaseLatency = 0
	if err := c.Validate(); err != nil {
		t.Fatalf("zero base_latency must be allowed, got %v", err)
	}
}

// #1581: valid device-model parameterizations pass Validate (BC-D7).
func TestKVOffloadConfig_Validate_DeviceModelOK(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*KVOffloadConfig)
	}{
		{"active ramp", func(c *KVOffloadConfig) {
			c.Tiers[0].SaturationQueueDepth = 8
			c.Tiers[0].SingleTransferFraction = 0.4
		}},
		{"f1 exactly 1 (no-op ramp)", func(c *KVOffloadConfig) {
			c.Tiers[0].SaturationQueueDepth = 8
			c.Tiers[0].SingleTransferFraction = 1.0
		}},
		{"qsat 1 ignores f1", func(c *KVOffloadConfig) {
			c.Tiers[0].SaturationQueueDepth = 1
			c.Tiers[0].SingleTransferFraction = 0 // ignored when ramp off
		}},
		{"jitter enabled", func(c *KVOffloadConfig) { c.Tiers[0].LatencyJitterStddev = 0.15 }},
		{"zero jitter", func(c *KVOffloadConfig) { c.Tiers[0].LatencyJitterStddev = 0 }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			c := validEnabledConfig()
			tc.mutate(&c)
			if err := c.Validate(); err != nil {
				t.Fatalf("%s must validate, got %v", tc.name, err)
			}
		})
	}
}

// T3: NewKVCacheConfig without options yields an inert Offload (byte-identical behavior).
func TestNewKVCacheConfig_NoOffloadOption_Inert(t *testing.T) {
	cfg := NewKVCacheConfig(1000, 16, 0, 0, 0, 0)
	if cfg.Offload.IsEnabled() {
		t.Fatalf("NewKVCacheConfig without WithKVOffload must leave Offload inert")
	}
	if cfg.Offload.CPUBytesToUse != 0 || cfg.Offload.BlockSize != 0 || len(cfg.Offload.Tiers) != 0 {
		t.Fatalf("Offload must be the zero value, got %+v", cfg.Offload)
	}
}

// T3: WithKVOffload threads the resolved sub-config through the constructor.
func TestNewKVCacheConfig_WithKVOffload(t *testing.T) {
	want := validEnabledConfig()
	cfg := NewKVCacheConfig(1000, 16, 0, 0, 0, 0, WithKVOffload(want))
	if !cfg.Offload.IsEnabled() {
		t.Fatalf("WithKVOffload must set Offload enabled")
	}
	if cfg.Offload.CPUBytesToUse != want.CPUBytesToUse || len(cfg.Offload.Tiers) != 1 {
		t.Fatalf("Offload not threaded through: got %+v", cfg.Offload)
	}
}

// T3: an invalid enabled offload triggers factory validation (panic), matching the
// constructor's panic-on-invalid contract.
func TestNewKVCacheConfig_WithInvalidOffload_Panics(t *testing.T) {
	bad := validEnabledConfig()
	bad.CPUBytesToUse = 0 // invalid
	defer func() {
		if r := recover(); r == nil {
			t.Fatalf("NewKVCacheConfig must panic on an invalid enabled offload config")
		}
	}()
	_ = NewKVCacheConfig(1000, 16, 0, 0, 0, 0, WithKVOffload(bad))
}

// TestKVOffloadConfig_ReadOnly_BC_G4 is the BC-G4 static-analysis guard: no code in
// the sim package (outside the type definition in kv_offload_config.go and the
// constructor in config.go) may WRITE KVOffloadConfig/KVOffloadTier fields — the
// config is operator input, resolved and validated once in cmd/, never fitted at
// runtime.
//
// SCOPE (honest): this scans the sim package only. The single legitimate write site
// is cmd/kv_offload.go (resolution/construction); the sim-side write sites are the
// KVCacheConfig.Offload assignment inside WithKVOffload (config.go) and the type
// definitions (kv_offload_config.go), both allow-listed. Because the offload
// subsystem is INERT in this PR (no sim/ consumer reads the field yet), a sim-only
// scan is sufficient; when consumers land they will be added to this package and this
// guard extends to them automatically.
func TestKVOffloadConfig_ReadOnly_BC_G4(t *testing.T) {
	allow := map[string]bool{
		"kv_offload_config.go": true, // type definitions
		"config.go":            true, // WithKVOffload option (the sole write of the run's .Offload)
		// NewEngine's per-instance copy: the engine's own KVCacheConfig copy takes the
		// instance's view of the shared tiers (ForInstance); the run's config is untouched.
		"engine_build.go": true,
	}
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatal(err)
	}
	fset := token.NewFileSet()
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") || allow[name] {
			continue
		}
		f, err := parser.ParseFile(fset, name, nil, 0)
		if err != nil {
			t.Fatalf("parse %s: %v", name, err)
		}
		ast.Inspect(f, func(n ast.Node) bool {
			switch node := n.(type) {
			case *ast.CompositeLit:
				if id, ok := node.Type.(*ast.Ident); ok {
					if id.Name == "KVOffloadConfig" || id.Name == "KVOffloadTier" {
						t.Errorf("%s: %s{...} composite literal outside the allow-list — offload config must be constructed only in cmd/ (BC-G4)", name, id.Name)
					}
				}
			case *ast.AssignStmt:
				for _, lhs := range node.Lhs {
					sel, ok := lhs.(*ast.SelectorExpr)
					if !ok {
						continue
					}
					// Whole-field write: x.Offload = ...
					if sel.Sel.Name == "Offload" {
						pos := fset.Position(sel.Pos())
						t.Errorf("%s:%d: assignment to .Offload outside the allow-list — the offload sub-config is read-only after construction (BC-G4)", name, pos.Line)
					}
					// Deep write into the sub-config: x.Offload.Field = ... (the LHS
					// receiver is itself a selector whose leaf is "Offload").
					if inner, ok := sel.X.(*ast.SelectorExpr); ok && inner.Sel.Name == "Offload" {
						pos := fset.Position(sel.Pos())
						t.Errorf("%s:%d: assignment into .Offload.%s outside the allow-list — the offload sub-config is read-only after construction (BC-G4)", name, pos.Line, sel.Sel.Name)
					}
				}
			}
			return true
		})
	}
}

// The CPU tier holds whole chunks, cpu_bytes // (per_block_bytes x blocks_per_chunk) as
// vLLM's CPU spec sizes it, and a budget under one chunk is refused cleanly (an error the
// CLI reports, never the cache constructor's panic).
func TestKVOffloadConfig_CPUTierHoldsWholeChunks(t *testing.T) {
	c := KVOffloadConfig{Enabled: true, CPUBytesToUse: 10 * 4096, PerBlockBytes: 4096, BlocksPerChunk: 4}
	if got := c.CPUChunkCapacity(); got != 2 {
		t.Errorf("capacity %d chunks, want 10 blocks // 4 = 2", got)
	}
	if err := c.CheckFitsOneChunk(); err != nil {
		t.Errorf("a two-chunk budget was refused: %v", err)
	}
	c.CPUBytesToUse = 3 * 4096
	if err := c.CheckFitsOneChunk(); err == nil || !strings.Contains(err.Error(), "smaller than one offload chunk") {
		t.Errorf("a three-block budget at blocks_per_chunk 4 was not refused: %v", err)
	}
}

// A chunk can fit in int64 tokens while its bytes overflow. It still cannot
// fit in the CPU budget, even if the product would wrap to zero or one block.
func TestKVOffloadConfig_OversizedChunksDoNotFit(t *testing.T) {
	c := KVOffloadConfig{Enabled: true, CPUBytesToUse: 1 << 30, PerBlockBytes: 1 << 20, BlocksPerChunk: 1024}
	if got := c.CPUChunkCapacity(); got != 1 {
		t.Fatalf("exact fit: got %d chunks, want 1", got)
	}
	for _, blocks := range []int64{1025, 1<<44 + 1, 1 << 44} {
		c.BlocksPerChunk = blocks
		if err := c.CheckFitsOneChunk(); err == nil || !strings.Contains(err.Error(), "blocks_per_chunk") {
			t.Errorf("%d blocks: got %v, want a refusal naming blocks_per_chunk", blocks, err)
		}
	}
}

// Each worker's slot of a CPU chunk is rounded up to the page, BLOCK_SIZE_ALIGNMENT, before the
// budget is divided (vllm/v1/kv_offload/cpu/spec.py:199-211@3b3ffc97): a 5000-byte block at one
// block a chunk takes 8192 bytes per worker, so 4 workers' copies take 32768 a chunk and 100000
// bytes hold 3 chunks, not the 5 of the unrounded 20000. The Simple connector does not round.
func TestKVOffloadConfig_CPUChunkSlotsArePageAligned(t *testing.T) {
	c := KVOffloadConfig{Enabled: true, CPUBytesToUse: 100000, PerBlockBytes: 5000, BlocksPerChunk: 1, CPUCopies: 4}
	if got := c.CPUChunkCapacity(); got != 3 {
		t.Errorf("capacity %d chunks, want 100000 // (4 x 8192) = 3", got)
	}
	c.CPUCopies = 1
	if got := c.CPUChunkCapacity(); got != 12 {
		t.Errorf("one copy: capacity %d chunks, want 100000 // 8192 = 12", got)
	}
	c.CPUBytesToUse = 8191
	if err := c.CheckFitsOneChunk(); err == nil {
		t.Error("a budget under one page-aligned chunk was not refused")
	}
	c.Simple, c.CPUBytesToUse = true, 100000
	if got := c.CPUChunkCapacity(); got != 20 {
		t.Errorf("Simple: capacity %d blocks, want 100000 // 5000 = 20", got)
	}
}
