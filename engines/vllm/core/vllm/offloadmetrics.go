// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from vllm/distributed/kv_transfer/kv_connector/v1/offloading/metrics.py at vLLM v0.35.0+3b3ffc977c2a (3b3ffc977c2acdaebfd3b02ac61ad88584266408).
// Also offloading/scheduler.py (_update_connector_output, get_kv_connector_stats) and
// vllm/v1/kv_offload/cpu/worker.py (the bytes a transfer copies).

package vllm

import (
	"fmt"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"

	"github.com/inference-sim/inference-sim/engines/vllm/core/connector/offloading"
	kvtier "github.com/inference-sim/inference-sim/engines/vllm/core/connector/tiering"
)

// cpuInfoKeys are CPUOffloadingInfo's fields, the label names CPUOffloadingSpec.config_info_keys
// declares, in field order (vllm/v1/kv_offload/cpu/common.py:41-54@3b3ffc97, cpu/spec.py:244-247@3b3ffc97).
var cpuInfoKeys = []string{"cpu_num_chunks", "cpu_blocks_per_chunk", "cpu_kv_cache_size_bytes", "cpu_kv_cache_size_tokens"}

// offloadStats are two series the OffloadingConnector's Prometheus logger (OffloadPromMetrics)
// publishes, which the llm-d router reads: vllm:kv_offload_config_info, the CPU tier's static facts,
// and the deprecated vllm:kv_offload_total_bytes counter, the bytes moved in each direction.
type offloadStats struct {
	// infoKeys are the config_info label names the spec declares (OffloadPromMetrics._info_keys,
	// offloading/metrics.py:396-397@3b3ffc97), and info the manager's series
	// (OffloadingManager.config_info), each with a value for every key.
	infoKeys []string
	info     []map[string]string
	// stepped is set once the engine's first step has run: the scheduler sends the info with the
	// stats of that step (get_kv_connector_stats, offloading/scheduler.py:1897-1903@3b3ffc97), so
	// the series appears from the first scheduler step (_INFO_METRIC_HELP, metrics.py:29-36@3b3ffc97).
	stepped bool
	// loadBytes and storeBytes are the counter's CPU_to_GPU and GPU_to_CPU values.
	loadBytes, storeBytes int64
	// bytesPerBlock, groups, workers and copies give a job's bytes (jobBytes); inFlight are the
	// jobs started, by job, with their bytes and direction.
	bytesPerBlock int64
	groups        int
	workers       int
	copies        int
	inFlight      map[int]offloadJobBytes
}

type offloadJobBytes struct {
	bytes int64
	load  bool
}

// newOffloadStats states the config_info series from the CPU tier's sizing, as CPUOffloadingSpec
// does (CPUOffloadingInfo.from_config with num_chunks and kv_bytes_per_chunk * region_copies,
// cpu/spec.py:228-230@3b3ffc97; offloading.CPUSizing's third value is the latter). With
// TieringOffloadingSpec the series are TieringOffloadingManager.config_info's: the CPU tier's with
// tier "0:primary", then one per secondary tier (tiering/manager.py:1873-1891@3b3ffc97), and the
// spec declares the tier label after the CPU keys (tiering/spec.py:551-565@3b3ffc97); no in-tree
// secondary tier declares a key of its own (tiering/base.py:553-571@3b3ffc97).
func newOffloadStats(c *offloadConfig, conn *offloading.Scheduler, tiers *tierSet, chunks, blocksPerChunk int, infoBytesPerChunk int64,
	maxModelLen, workers, copies int) (offloadStats, error) {
	groups := conn.OffloadGroups()
	cpu := offloading.ConfigInfo(chunks, blocksPerChunk, infoBytesPerChunk, maxModelLen, groups)
	st := offloadStats{bytesPerBlock: c.BytesPerBlock, groups: len(groups), workers: workers, copies: copies,
		inFlight: map[int]offloadJobBytes{}}
	var series []map[string]any
	st.infoKeys = cpuInfoKeys
	switch {
	case c.Spec != "TieringOffloadingSpec":
		series = []map[string]any{cpu}
	case tiers != nil:
		tiers.cpu.SetConfigInfo(cpu)
		series = tiers.mgr.ConfigInfo()
		st.infoKeys = append(append([]string(nil), cpuInfoKeys...), kvtier.TierLabelKey)
	default:
		// TieringOffloadingSpec with no secondary tier: the primary tier's series alone.
		withTier := map[string]any{kvtier.TierLabelKey: kvtier.PrimaryLabel}
		for k, v := range cpu {
			withTier[k] = v
		}
		series = []map[string]any{withTier}
		st.infoKeys = append(append([]string(nil), cpuInfoKeys...), kvtier.TierLabelKey)
	}
	declared := map[string]bool{}
	for _, k := range st.infoKeys {
		declared[k] = true
	}
	for _, s := range series {
		// _observe_info: a declared key the series does not fill reads empty, and a value is
		// str(value) (offloading/metrics.py:347-361, 574-579@3b3ffc97). An undeclared key would be
		// dropped there; none is filled here, so one is refused as a modelling error.
		labels := make(map[string]string, len(st.infoKeys))
		for _, k := range st.infoKeys {
			labels[k] = ""
			if v, ok := s[k]; ok {
				labels[k] = fmt.Sprint(v)
			}
		}
		for k := range s {
			if !declared[k] {
				return offloadStats{}, fmt.Errorf("vllm: kv_offload config_info label %q is not declared by the spec", k)
			}
		}
		st.info = append(st.info, labels)
	}
	return st, nil
}

// started notes a job's bytes when its transfer starts. vLLM's CPU worker counts, per worker, each
// group's blocks times the group's page bytes (_fill_direct_ops and _fill_canonical_ops,
// vllm/v1/kv_offload/cpu/worker.py:341-379, 440-467@3b3ffc97); bytes_per_block is one worker's
// bytes for a block over the offloaded groups (worker_kv_bytes_per_block,
// offloading/config.py:160-186@3b3ffc97), which the hybrid allocator splits evenly over groups of
// one page size. The workers' stats are summed (DirectionalTransferStats.aggregate,
// offloading/common.py:20-27@3b3ffc97; KVOutputAggregator, kv_connector/utils.py:226-235@3b3ffc97):
// every worker loads its blocks, and a store is written once a copy (the replicated layout's
// writer rotation, cpu/worker.py:469-488@3b3ffc97).
func (st *offloadStats) started(j offloading.Job, load bool) {
	if st.inFlight == nil || st.groups == 0 {
		return
	}
	blocks := int64(0)
	for _, n := range j.GroupSizes {
		blocks += int64(n)
	}
	perWorker := blocks * st.bytesPerBlock / int64(st.groups)
	writers := st.copies
	if load {
		writers = st.workers
	}
	st.inFlight[j.ID] = offloadJobBytes{bytes: perWorker * int64(writers), load: load}
}

// completed adds a job's bytes when the workers report it complete: the scheduler increases the
// load_bytes or store_bytes counter by the step's bytes (_update_connector_output,
// offloading/scheduler.py:1755-1782@3b3ffc97), and the logger mirrors each unlabelled increase into
// the deprecated counter's CPU_to_GPU or GPU_to_CPU series (_increase_counter,
// offloading/metrics.py:502-521@3b3ffc97).
func (st *offloadStats) completed(job int) {
	b, ok := st.inFlight[job]
	if !ok {
		return
	}
	delete(st.inFlight, job)
	if b.load {
		st.loadBytes += b.bytes
	} else {
		st.storeBytes += b.bytes
	}
}

// OffloadMetrics is what this engine's OffloadingConnector logger publishes for the llm-d router:
// the config_info label names (nil without KV offload) and series (nil before the first step), and
// the vllm:kv_offload_total_bytes counter's CPU_to_GPU and GPU_to_CPU values. vLLM registers the
// counter's two series at zero when the logger starts (offloading/metrics.py:441-453@3b3ffc97), for
// any spec derived from CPUOffloadingSpec (:405-407@3b3ffc97), which both modelled specs are
// (tiering/spec.py:94@3b3ffc97).
func (e *Engine) OffloadMetrics() (infoKeys []string, info []map[string]string, loadBytes, storeBytes int64) {
	if e.off == nil {
		return nil, nil, 0, 0
	}
	st := &e.off.stats
	if st.stepped {
		info = st.info
	}
	return st.infoKeys, info, st.loadBytes, st.storeBytes
}

// OffloadTieringMetrics is the tiering manager's own series the engine publishes on its /metrics,
// beside OffloadMetrics' config_info and total_bytes: the TieringOffloadingMetrics families the
// manager accumulates (tiering/metrics.py@3b3ffc97), by family with vLLM's label names. It is empty
// without a TieringOffloadingSpec secondary tier (a plain CPU offload runs no tiering manager), and
// before the first step that folds a payload in. A clock counter (read_time, write_time) is dropped
// and a clock histogram publishes only its observation count, because the port runs on virtual time
// (PublishedSamples applies the rule Values does).
func (e *Engine) OffloadTieringMetrics() []engine.Family {
	if e.off == nil || e.off.tiers == nil || e.off.tiers.published == nil {
		return nil
	}
	var out []engine.Family
	byName := map[string]int{}
	for _, s := range e.off.tiers.published.PublishedSamples() {
		i, ok := byName[s.Family]
		if !ok {
			i = len(out)
			byName[s.Family] = i
			out = append(out, engine.Family{Name: s.Family, Kind: engine.MetricKind(s.Kind)})
		}
		out[i].Samples = append(out[i].Samples, engine.Sample{Name: s.Family + s.Suffix, Labels: s.Labels, Value: s.Value})
	}
	return out
}
