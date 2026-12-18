// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

package simplecpu

import "testing"

// TestNumOffloadBlocks replays vllm/v1/simple_kv_offload/sizing.py:num_offload_blocks@3b3ffc97:
// the largest pipeline stage's bytes_per_block fits capacity, or, with no stages, bytes_per_block;
// never fewer than one.
func TestNumOffloadBlocks(t *testing.T) {
	cases := []struct {
		name     string
		capacity int64
		stages   []int64
		perBlock int64
		want     int
	}{
		{"no stages uses per-block", 1000, nil, 100, 10},
		{"largest stage wins", 1000, []int64{100, 250, 50}, 999, 4}, // 1000//250
		{"floor division", 1050, []int64{100}, 100, 10},             // 1050//100
		{"never below one", 10, []int64{100}, 100, 1},               // capacity < block => 1
		{"zero capacity clamps to one", 0, nil, 100, 1},
		{"stage smaller than default still used", 1000, []int64{50}, 100, 20}, // stages override default
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := NumOffloadBlocks(tc.capacity, tc.stages, tc.perBlock); got != tc.want {
				t.Fatalf("NumOffloadBlocks(%d,%v,%d) = %d, want %d", tc.capacity, tc.stages, tc.perBlock, got, tc.want)
			}
		})
	}
}

// TestDeriveNumCPUBlocks replays _derive_cpu_config (manager.py:280-328@3b3ffc97): automatic sizing
// from num_offload_blocks when num_cpu_blocks is unset, and the 1..local_capacity bound when set.
func TestDeriveNumCPUBlocks(t *testing.T) {
	ten := 10
	huge := 1 << 20
	zero := 0
	neg := -1
	cases := []struct {
		name        string
		numGPU      int
		gpuTotal    int64
		cpuCapacity int64
		stages      []int64
		override    *int
		want        int
		wantErr     bool
	}{
		// gpu_total//num_gpu = 100 bytes/block; cpu 1000 // max(stage?,100).
		{"auto, no stages", 16, 1600, 1000, nil, nil, 10, false},
		{"auto, stage larger", 16, 1600, 1000, []int64{200}, nil, 5, false},
		// local_capacity = num_gpu * cpu_cap // gpu_total = 16*1000//1600 = 10.
		{"override within capacity", 16, 1600, 1000, nil, &ten, 10, false},
		{"override above capacity refused", 16, 1600, 1000, nil, &huge, 0, true},
		{"override zero refused", 16, 1600, 1000, nil, &zero, 0, true},
		{"override negative refused", 16, 1600, 1000, nil, &neg, 0, true},
		{"bad gpu config refused", 0, 1600, 1000, nil, nil, 0, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := DeriveNumCPUBlocks(tc.numGPU, tc.gpuTotal, tc.cpuCapacity, tc.stages, tc.override)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got %d", got)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got != tc.want {
				t.Fatalf("DeriveNumCPUBlocks = %d, want %d", got, tc.want)
			}
		})
	}
}

// TestEstimateLazyTargetBlocks replays _estimate_lazy_target_blocks (manager.py:330-352@3b3ffc97):
// per-group reservations summed and doubled (WATERMARK_RATIO = 1.0).
func TestEstimateLazyTargetBlocks(t *testing.T) {
	cases := []struct {
		name    string
		groups  []LazyGroup
		batched int
		want    int
	}{
		{
			"full attention only",
			[]LazyGroup{{PrefixCacheable: true, BlockSize: 16}},
			64, // cdiv(64,16)=4 -> *2 = 8
			8,
		},
		{
			"mamba group reserves two",
			[]LazyGroup{{PrefixCacheable: true, Mamba: true, BlockSize: 16}},
			64, // 2 -> *2 = 4
			4,
		},
		{
			"sliding window prefix-cacheable",
			[]LazyGroup{{PrefixCacheable: true, SlidingWindow: 48, BlockSize: 16}},
			64, // cdiv(48,16)+1 = 4 -> *2 = 8
			8,
		},
		{
			"non-prefix-cacheable bounded-replay SWA still draws free blocks",
			[]LazyGroup{{PrefixCacheable: false, SlidingWindow: 48, BlockSize: 16}},
			64, // cdiv(64,16)=4 -> *2 = 8
			8,
		},
		{
			"non-prefix-cacheable non-SWA reserves nothing",
			[]LazyGroup{{PrefixCacheable: false, BlockSize: 16}},
			64,
			0,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := EstimateLazyTargetBlocks(tc.groups, tc.batched); got != tc.want {
				t.Fatalf("EstimateLazyTargetBlocks = %d, want %d", got, tc.want)
			}
		})
	}
}
