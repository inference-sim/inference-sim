// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2023-2024 SGLang Team
// Derived from python/sglang/srt/managers/scheduler.py at SGLang v1.0.0+c4af57ff93f3 (c4af57ff93f301846fa1da4c31f8523c08c7510d).
// Also derived from, at the same release: python/sglang/srt/managers/schedule_policy.py and python/sglang/srt/mem_cache/unified_radix_cache.py.

package sched

import (
	"fmt"

	"github.com/inference-sim/inference-sim/engines/sglang/core/cache"
)

// HostCache is what the scheduler calls on a tree cache with a host tier (HiCache): the four
// entries SGLang's loop makes at it, besides the BasePrefixCache calls every tree answers.
//   - CheckHicacheEvents is _process_hicache_events (scheduler.py:4348-4362@c4af57ff), at the start
//     of every get_next_batch_to_run.
//   - ReadyToLoadHostCache is ready_to_load_host_cache (unified_radix_cache.py:4722@c4af57ff), called
//     as a prefill batch is built (scheduler.py:5013-5020); -1 when no load-back is queued.
//   - InitLoadBackFor is init_load_back (unified_radix_cache.py:4549-4600@c4af57ff), called at
//     admission (schedule_policy.py:2208-2214): the tokens loaded and the device anchor after it.
//   - FlushPendingBackups is BasePrefixCache's, called after a result is processed
//     (scheduler.py:5982).
type HostCache interface {
	CheckHicacheEvents()
	ReadyToLoadHostCache() (int, error)
	InitLoadBackFor(bestMatch cache.NodeID, hostHit int, req *cache.Req) (loaded int, anchor cache.NodeID)
}

// hostCache is the scheduler's host tier, or nil for a device-only tree.
func (s *Scheduler) hostCache() HostCache { return s.host }

// checkHicacheEvents polls the host tier's transfers: one per get_next_batch_to_run.
func (s *Scheduler) checkHicacheEvents() {
	if s.host != nil {
		s.host.CheckHicacheEvents()
	}
}

// readyToLoadHostCache starts the load-backs the batch's admissions queued and records the layer
// counter index the batch's forward pass consumes them from (new_batch.hicache_consumer_index).
func (s *Scheduler) readyToLoadHostCache(b *Batch) {
	if s.host == nil {
		return
	}
	idx, err := s.host.ReadyToLoadHostCache()
	if err != nil {
		panic(fmt.Errorf("sched: ready_to_load_host_cache: %w", err))
	}
	if idx >= 0 {
		b.HostLoadIndex = &idx
	}
}
