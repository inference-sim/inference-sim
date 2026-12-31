package vllm

import (
	"strings"
	"testing"
)

// TestSimpleCPUOffload_ConfigValidation drives the engine build path for a SimpleCPUOffloadConnector
// block through buildConnectors -> buildSimpleOffload (#2604 / #3114). The connector is now wired
// through the engine (simpleoffloadworker.go): a valid config BUILDS (no error, the live run is no
// longer refused); a malformed one is refused by name.
func TestSimpleCPUOffload_ConfigValidation(t *testing.T) {
	const ok = "kv_offload: {connector: SimpleCPUOffloadConnector, cpu_bytes: 819200, bytes_per_block: 4096}\n"
	cases := []struct {
		name  string
		block string
		want  string // "" means the config must build without error
	}{
		{"valid cpu backend builds", ok, ""},
		// cpu_bytes_to_use is OPTIONAL (vLLM defaults it to 8 GiB), so an unstated cpu_bytes builds.
		{"unstated cpu_bytes defaults", "kv_offload: {connector: SimpleCPUOffloadConnector, bytes_per_block: 4096}\n", ""},
		{"missing bytes_per_block refused", "kv_offload: {connector: SimpleCPUOffloadConnector, cpu_bytes: 819200}\n", "bytes_per_block must be stated"},
		{"unknown backend refused", "kv_offload: {connector: SimpleCPUOffloadConnector, cpu_bytes: 819200, bytes_per_block: 4096, kv_offload_backend: bogus}\n", "want cpu or disk"},
		// The disk backend needs a device class to price its transfers; an engine block stating the
		// backend without disk_device_class is refused by name (a scenario supplies it via offloadOf).
		{"disk without device class refused", "kv_offload: {connector: SimpleCPUOffloadConnector, cpu_bytes: 819200, bytes_per_block: 4096, kv_offload_backend: disk, disk_capacity_bytes: 107374182400}\n", "disk_device_class must be stated"},
		{"disk with device class builds", "kv_offload: {connector: SimpleCPUOffloadConnector, cpu_bytes: 819200, bytes_per_block: 4096, kv_offload_backend: disk, disk_capacity_bytes: 107374182400, disk_device_class: nvme_gen4_local}\n", ""},
		{"all simple extras build", "kv_offload: {connector: SimpleCPUOffloadConnector, cpu_bytes: 819200, bytes_per_block: 4096, lazy_offload: true, cpu_bytes_to_use_per_rank: 819200, num_cpu_blocks: 50}\n", ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := buildErr(t, tc.block)
			if tc.want == "" {
				if err != nil {
					t.Fatalf("err = %v, want build to succeed", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err = %v, want one containing %q", err, tc.want)
			}
		})
	}
}
