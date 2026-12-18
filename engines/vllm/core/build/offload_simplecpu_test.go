// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

package build

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
)

// TestSimpleOffload_CPUBackend: a SimpleCPUOffloadConnector with a cpu_dram tier resolves to the
// cpu backend, eager by default and lazy when the spec says so, block-granular (blocks_per_chunk 1)
// with prompt-and-generated offload (offload_prompt_only false).
func TestSimpleOffload_CPUBackend(t *testing.T) {
	const n = int64(1) << 30
	for _, tc := range []struct {
		name     string
		spec     string
		wantLazy bool
	}{
		{"eager default", "", false},
		{"explicit eager", "eager", false},
		{"lazy", "lazy", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			o := deployment.Offload{Connector: SimpleConnector, Spec: tc.spec,
				Tiers: []deployment.Tier{{Device: "cpu_dram", Bytes: n}}}
			cfg, err := ResolveKVOffload(mustBlock(t, &o), nil, 64)
			if err != nil {
				t.Fatal(err)
			}
			// The cpu backend leaves KVOffloadBackend empty (empty == cpu), to stay byte-identical.
			if !cfg.Simple || cfg.KVOffloadBackend != "" || cfg.OffloadPromptOnly || cfg.BlocksPerChunk != 1 {
				t.Fatalf("cfg = %+v, want Simple cpu backend (empty), prompt+gen, bpc 1", cfg)
			}
			if cfg.LazyOffload != tc.wantLazy {
				t.Fatalf("lazy = %v, want %v", cfg.LazyOffload, tc.wantLazy)
			}
			if cfg.DiskCapacityBytes != 0 {
				t.Fatalf("cpu backend must not set disk_capacity_bytes, got %d", cfg.DiskCapacityBytes)
			}
		})
	}
}

// TestSimpleOffload_DiskBackend: a SimpleCPUOffloadConnector with a local disk device resolves to
// the disk backend sized from the tier's bytes (#3114 — formerly refused).
func TestSimpleOffload_DiskBackend(t *testing.T) {
	const n = int64(100) << 30
	o := deployment.Offload{Connector: SimpleConnector, Spec: "lazy",
		Tiers: []deployment.Tier{{Device: "nvme_gen4", Bytes: n}}}
	cfg, err := ResolveKVOffload(mustBlock(t, &o), nil, 64)
	if err != nil {
		t.Fatalf("disk backend should resolve (#3114): %v", err)
	}
	if !cfg.Simple || cfg.KVOffloadBackend != "disk" {
		t.Fatalf("cfg = %+v, want Simple disk backend", cfg)
	}
	if cfg.DiskCapacityBytes != n {
		t.Fatalf("disk_capacity_bytes = %d, want %d (the tier's bytes)", cfg.DiskCapacityBytes, n)
	}
	if !cfg.LazyOffload {
		t.Fatalf("lazy spec should set lazy_offload")
	}
}

// TestSimpleOffload_ObjectStoreRefused: the disk backend is a local file-backed pool, so an
// object-store tier (s3) is refused by name.
func TestSimpleOffload_ObjectStoreRefused(t *testing.T) {
	o := deployment.Offload{Connector: SimpleConnector,
		Tiers: []deployment.Tier{{Device: "s3", Bytes: 1 << 40}}}
	if _, err := KVOffloadBlockFromDeployment(&o); err == nil || !strings.Contains(err.Error(), "object store") {
		t.Fatalf("err = %v, want an object-store refusal", err)
	}
}

// TestSimpleOffload_DiskBackendRequiresSimple: kv_offload_backend=disk is a SimpleCPUOffloadConnector
// backend; the OffloadingConnector has none.
func TestSimpleOffload_DiskBackendRequiresSimple(t *testing.T) {
	disk := "disk"
	block := &KVOffloadBlock{CPUBytesToUse: ptrInt64(1 << 30), KVOffloadBackend: &disk}
	if _, err := ResolveKVOffload(block, nil, 64); err == nil || !strings.Contains(err.Error(), "SimpleCPUOffloadConnector backend") {
		t.Fatalf("err = %v, want the disk-requires-simple refusal", err)
	}
}

func mustBlock(t *testing.T, o *deployment.Offload) *KVOffloadBlock {
	t.Helper()
	b, err := KVOffloadBlockFromDeployment(o)
	if err != nil {
		t.Fatalf("KVOffloadBlockFromDeployment(%+v): %v", o, err)
	}
	return b
}
