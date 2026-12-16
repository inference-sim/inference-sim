package vllm

import (
	"strings"
	"testing"
)

// TestSimpleCPUOffload_ConfigValidation drives the engine build path for a SimpleCPUOffloadConnector
// block through buildOffload -> buildSimpleCPUOffload. A malformed config is refused by name; a
// valid one validates and then reports the gated engine-wiring boundary (#2604 / #3114) rather than
// a flat "not modelled" refusal.
func TestSimpleCPUOffload_ConfigValidation(t *testing.T) {
	const ok = "kv_offload: {connector: SimpleCPUOffloadConnector, cpu_bytes: 819200, bytes_per_block: 4096}\n"
	cases := []struct {
		name  string
		block string
		want  string
	}{
		{"valid cpu backend reaches the gated boundary", ok, "not yet wired"},
		{"missing cpu_bytes refused", "kv_offload: {connector: SimpleCPUOffloadConnector, bytes_per_block: 4096}\n", "cpu_bytes must be stated"},
		{"missing bytes_per_block refused", "kv_offload: {connector: SimpleCPUOffloadConnector, cpu_bytes: 819200}\n", "bytes_per_block must be stated"},
		{"unknown backend refused", "kv_offload: {connector: SimpleCPUOffloadConnector, cpu_bytes: 819200, bytes_per_block: 4096, kv_offload_backend: bogus}\n", "want cpu or disk"},
		{"disk without capacity refused", "kv_offload: {connector: SimpleCPUOffloadConnector, cpu_bytes: 819200, bytes_per_block: 4096, kv_offload_backend: disk}\n", "disk_capacity_bytes > 0"},
		{"disk with capacity reaches the gated boundary", "kv_offload: {connector: SimpleCPUOffloadConnector, cpu_bytes: 819200, bytes_per_block: 4096, kv_offload_backend: disk, disk_capacity_bytes: 107374182400}\n", "not yet wired"},
		{"all simple extras parse", "kv_offload: {connector: SimpleCPUOffloadConnector, cpu_bytes: 819200, bytes_per_block: 4096, lazy_offload: true, canonical_kv: true, cpu_bytes_to_use_per_rank: 819200, num_cpu_blocks: 50}\n", "not yet wired"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := buildErr(t, tc.block)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err = %v, want one containing %q", err, tc.want)
			}
		})
	}
}
