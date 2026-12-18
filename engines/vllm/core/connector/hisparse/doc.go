// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/distributed/kv_transfer/kv_connector/v1/hisparse/connector.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also vllm/v1/hisparse/ (the HiSparseCoordinator and its managers).

// Package hisparse is the scheduler side of vLLM's HiSparseConnector
// (vllm/distributed/kv_transfer/kv_connector/v1/hisparse/connector.py:247@3b3ffc97, registered at
// vllm/distributed/kv_transfer/kv_connector/factory.py:233@3b3ffc97): vLLM's hierarchical
// sparse-MLA local KV offload (GLM-5.3 / DeepSeek-V3.2-class, long-context agentic serving). Only
// the indexer-selected top-K tokens stay GPU-resident; the rest are offloaded to a per-data-parallel-
// replica host pool, with hot-buffer fills on selection.
//
// The modelled, scheduler-side part is the HiSparseCoordinator, "a plain scheduler component"
// (vLLM HiSparse design, docs.vllm.ai/en/latest/design/hisparse) that owns host allocation, host
// prefixes, device leases and the page-transfer state machine. Its three KV-cache managers extend
// vLLM's own: HiSparseSourceManager over FullAttentionManager
// (vllm/v1/core/single_type_kv_cache_manager.py:2910@3b3ffc97) publishes host prefixes, and
// HiSparseHotManager (:3106) and HiSparseResidentManager (:3232) over _HiSparseAuxiliaryManager
// lease hot buffers from the shared HMA GPU pool. Detached host blocks are published through
// HiSparseCoordinator._publish_detached_blocks (vllm/v1/hisparse/coordinator.py@3b3ffc97) and the
// block pool is SharedEventQueueBlockPool (vllm/v1/hisparse/block_pool.py:8-27@3b3ffc97).
//
// What this package does NOT do: the worker/kernel side. vLLM's design is explicit that "No CPU
// decision is added to the decode path" — top-K resolve_residency, hot-lookup, victim selection
// and the GPU LRU all stay inside the attention invocation and remain graph-capturable
// (HiSparseConnectorWorker, HiSparseRuntime, HiSparseCacheHandle). Pricing the indexer scan and the
// GPU<->host byte movement is the latency kernel's (inference-sim/inference-sim#2554) with fitted
// coefficients (inference-sim/inference-sim#2557); this package moves page counts and page state,
// not time.
//
// Issue is inference-sim/inference-sim#2610, the HiSparse scheduler-side model.
package hisparse

// Issue tracks the HiSparse scheduler-side model, and the configurations not yet covered.
const Issue = "https://github.com/inference-sim/inference-sim/issues/2610"
