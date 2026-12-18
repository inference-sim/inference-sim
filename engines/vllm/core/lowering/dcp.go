// Original to blis-vllm.
// Moved from blis-substrate's kernel/internal/resolve/dcp.go at 00817b10798cbc00f560e51921c30c7084fa5e0c,
// when the engine-settings resolution left the cost model (inference-sim/inference-sim#2479), and
// re-derived from vLLM for #2599 B4. At the pin the hooks (vllm/model_executor/models/config.py:149-206@3b3ffc97),
// set_dcp_defaults and the CUDA connectors' interleave rule (vllm/config/vllm.py:3777-3840@3b3ffc97) are
// those it was derived from; the pin adds only a MoRIIO (ROCm) branch, which is not modelled.

package lowering

import (
	"fmt"
	"sort"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
)

// The decode-context-parallel combine backends the engine release accepts: its DCPCommBackend
// literal (vllm/config/parallel.py:48@3b3ffc97). Each launches a different set of collectives
// per decode layer; see dcpDecodeCollectives.
const (
	// DCPAllGatherReduceScatter is the engine default: a log-sum-exp all-gather, then an
	// output reduce-scatter (_cp_lse_common, cp_lse_ag_out_rs, vllm/v1/attention/ops/dcp.py:443-507@3b3ffc97).
	DCPAllGatherReduceScatter = "ag_rs"
	// DCPAllToAll packs the partial output and its log-sum-exp into one buffer and
	// exchanges it with a single all-to-all (dcp_a2a_lse_reduce, dcp.py:1027-1133@3b3ffc97).
	DCPAllToAll = "a2a"
)

// DecodeContext is how a decode-context-parallel group will run, after resolution.
type DecodeContext struct {
	// CommBackend is the combine that runs: DCPAllGatherReduceScatter or DCPAllToAll.
	CommBackend string
	// QReplicate is dcp_q_replicate as it runs: the MLA query projection replicated within the
	// DCP group, which skips the query all-gather and computes the projection on every rank.
	QReplicate bool
	// Interleave is how many consecutive tokens one rank holds before the next takes
	// over (cp_kv_cache_interleave_size), as it will run.
	Interleave int
}

// decodeContextInput is what the resolution reads: the pool, its engine settings, and the facts of
// the model and connectors that the engine's own resolution reads.
type decodeContextInput struct {
	pool      deployment.Pool
	settings  vllmsettings.Settings
	dep       *deployment.Deployment
	poolIndex int
	// blockSize is the KV block size the kernel resolved, and blockFinal whether it is the size the
	// engine will run. A stated interleave that does not fit the block is refused either way:
	// against a final block because the engine refuses it, and against one the kernel assumed
	// because it cannot tell whether the engine would, so the deployment must state the block.
	blockSize  int
	blockFinal bool
	// accepted is the set of backend names the engine release accepts, from its rules pack; nil
	// means the caller has no pack to consult, and only the names the kernel can price are checked.
	accepted map[string]bool
	// architecture is the model class the engine serves the checkpoint with (the graph's
	// Global.Architecture) and latentText whether the graph's attention is latent (MLA): the engine's
	// per-model hook for a wrapper architecture reads the wrapped text model's type.
	architecture string
	latentText   bool
}

// dcpModelDefaults is what a model's configuration hook passes to ParallelConfig.set_dcp_defaults
// before the stock call (vllm/config/vllm.py:1724-1730@3b3ffc97), by the architecture the
// engine serves the checkpoint with (MODELS_CONFIG_MAP, vllm/model_executor/models/config.py): the
// hooks and what they pass are listed by oracle/dcp/oracle.py, whose answers
// (core/lowering/testdata/vllm_dcp.json) this table is held to.
//
//   - GlmMoeDsaForCausalLM: a2a, with the query projection replicated (models/config.py:190-208@3b3ffc97);
//   - MistralLarge4ForCausalLM: a2a when prefill context parallelism is off (models/config.py:149-179@3b3ffc97),
//     and through PixtralForConditionalGeneration when its text model is mistral_large_4
//     (models/config.py:182-188@3b3ffc97). The graph carries no text model_type; a Pixtral graph whose attention
//     is latent is that model, as no other Pixtral checkpoint has latent attention.
//
// A stated value is never replaced (set_dcp_defaults fills only what is None).
func dcpModelDefaults(architecture string, latentText bool, pcp int) (backend string, qReplicate bool) {
	backend = DCPAllGatherReduceScatter
	switch architecture {
	case "GlmMoeDsaForCausalLM":
		return DCPAllToAll, true
	case "MistralLarge4ForCausalLM":
		if pcp <= 1 {
			return DCPAllToAll, false
		}
	case "PixtralForConditionalGeneration":
		if latentText && pcp <= 1 {
			return DCPAllToAll, false
		}
	}
	return backend, false
}

// resolveDecodeContext settles the decode-context-parallel engine knobs the way vLLM
// settles them: the combine backend and the query replication (a model's
// hook, then the stock defaults, under what the deployment states), the interleave (stated, else
// the NIXL pull connector's pin to the local block size).
//
// A replicated query projection is not priced by the kernel: stated true is refused where it
// takes effect (dcp > 1, pcp <= 1, a latent layer), and one a model's hook turns on is recorded
// as an approximation by the caller (QReplicate), since refusing it would refuse every
// deployment of such a model that states nothing.
func resolveDecodeContext(in decodeContextInput) (DecodeContext, []plan.Override, error) {
	dcp, pcp := in.pool.Parallel.DCP, in.pool.Parallel.PCP
	e := in.settings
	defBackend, defQRep := dcpModelDefaults(in.architecture, in.latentText, pcp)
	out := DecodeContext{CommBackend: defBackend, QReplicate: defQRep, Interleave: 1}

	// The backend is a closed literal the engine validates whatever the DCP width, so an
	// unknown name is refused even where it would have no effect.
	if b := e.DCPCommBackend; b != "" {
		if in.accepted != nil && !in.accepted[b] {
			return DecodeContext{}, nil, fmt.Errorf(
				"dcp_comm_backend %q is not one this engine release accepts (%s)",
				b, strings.Join(sortedNames(in.accepted), ", "))
		}
		if b != DCPAllGatherReduceScatter && b != DCPAllToAll {
			return DecodeContext{}, nil, fmt.Errorf(
				"dcp_comm_backend %q is not one this kernel prices; add its collectives "+
					"to the DCP combine rather than letting it fall through", b)
		}
		out.CommBackend = b
	}
	if q := e.DCPQReplicate; q != nil {
		out.QReplicate = *q
	}
	if dcp <= 1 {
		// Nothing is sharded, so neither the combine nor the stripe exists.
		return DecodeContext{CommBackend: out.CommBackend, QReplicate: out.QReplicate, Interleave: 1}, nil, nil
	}
	// Where PCP with DCP runs at all (the DSA layers that opt in; New refuses the rest), the
	// combine is an all-gather and an all-reduce, and the engine refuses the all-to-all
	// there outright: "MRV2 PCP + DCP requires dcp_comm_backend='ag_rs'"
	// (vllm/v1/worker/gpu/pcp_manager.py:217-222@3b3ffc97).
	if pcp > 1 && out.CommBackend == DCPAllToAll {
		return DecodeContext{}, nil, fmt.Errorf(
			"dcp_comm_backend a2a with pcp %d: the engine requires ag_rs when prefill- "+
				"and decode-context parallelism are combined", pcp)
	}

	var overrides []plan.Override
	conn := connectorFacts(in.dep, in.poolIndex, in.pool.Role)
	// A stated size stands unless the deprecated name overrides it, and then only on a KV-transfer
	// instance (VllmConfig.adjust_dcp_kv_cache_interleave_size, vllm/config/vllm.py:3777-3840@3b3ffc97).
	stated := e.CPKVCacheInterleaveSize
	if stated > 0 {
		out.Interleave = stated
	}
	if conn.instance && e.DCPKVCacheInterleaveSize > 1 && out.Interleave != e.DCPKVCacheInterleaveSize {
		overrides = append(overrides, plan.Override{
			Field:     "cp_kv_cache_interleave_size",
			Requested: fmt.Sprint(out.Interleave),
			Resolved:  fmt.Sprint(e.DCPKVCacheInterleaveSize),
			Reason: "dcp_kv_cache_interleave_size, the deprecated name, overrides it on a KV-transfer " +
				"instance (adjust_dcp_kv_cache_interleave_size, vllm/config/vllm.py:3672-3683)",
		})
		out.Interleave = e.DCPKVCacheInterleaveSize
	}
	// Only an unstated size is auto-resolved (_allow_auto_resolve_cp_interleave_size is set exactly
	// when the flag is omitted, vllm/engine/arg_utils.py:2678-2680@3b3ffc97): with a NIXL pull connector on a
	// KV-transfer instance, to the local block size, deliberately not the DCP-scaled one, for
	// block-level alignment across the transfer (vllm/config/vllm.py:3821-3840@3b3ffc97).
	if conn.instance && stated == 0 {
		if conn.unknown {
			return DecodeContext{}, nil, fmt.Errorf(
				"cp_kv_cache_interleave_size is unstated under a MultiConnector, whose " +
					"children a deployment cannot name; the engine pins the size to the " +
					"block size only if one of them is a NIXL pull connector, so state the size")
		}
		if conn.nixlPull && in.blockSize > 1 && out.Interleave != in.blockSize {
			overrides = append(overrides, plan.Override{
				Field:     "cp_kv_cache_interleave_size",
				Requested: "unstated (engine default 1)",
				Resolved:  fmt.Sprint(in.blockSize),
				Reason: "with a NIXL pull connector configured and the size unstated, the " +
					"engine aligns the decode-context stripe to the KV block so " +
					"transferred blocks stay whole (adjust_dcp_kv_cache_interleave_size, " +
					"vllm/config/vllm.py:3685-3704)",
			})
			out.Interleave = in.blockSize
		}
	}
	// The size must then fit the block: no larger, and dividing it, with or without a connector
	// (VllmConfig.validate_block_size, vllm/config/vllm.py:3842-3860@3b3ffc97, which runs after
	// the resolution above).
	if fits := out.Interleave <= in.blockSize && in.blockSize%out.Interleave == 0; !fits {
		switch {
		case in.blockFinal:
			return DecodeContext{}, nil, fmt.Errorf(
				"cp_kv_cache_interleave_size %d must be no larger than block_size %d "+
					"and divide it; the engine refuses this layout at startup",
				out.Interleave, in.blockSize)
		default:
			return DecodeContext{}, nil, fmt.Errorf(
				"cp_kv_cache_interleave_size %d does not fit block_size %d; the engine "+
					"refuses it if that is the block it runs, which the kernel cannot "+
					"confirm -- an unstated block is assumed, and a hybrid model's may be "+
					"re-aligned by the platform -- so the layout is refused rather than "+
					"priced", out.Interleave, in.blockSize)
		}
	}
	return out, overrides, nil
}

// connectorKV is what the engine's KV-transfer configuration says about a pool.
type connectorKV struct {
	// instance is whether the pool's kv_transfer_config names a connector and a role
	// (KVTransferConfig.is_kv_transfer_instance, vllm/config/kv_transfer.py:147-149).
	instance bool
	// nixlPull is whether it names a NIXL pull connector, directly or as a MultiConnector child
	// (has_connector("NixlPullConnector"), which counts NixlConnector too, kv_transfer.py:208-219).
	nixlPull bool
	// unknown is whether a MultiConnector's children are not known.
	unknown bool
}

// connectorFacts reads the pool's own connector, as the engine's kv_transfer_config for that pool
// states it: the deployment's pd_transfer connector with the role of a prefill (kv_producer) or
// decode (kv_consumer) pool, and an offload connector with kv_both. Only the pool's own settings
// reach its engine, so another pool's connector does not.
func connectorFacts(dep *deployment.Deployment, poolIndex int, role deployment.Role) connectorKV {
	var out connectorKV
	if dep == nil {
		return out
	}
	if t := dep.PoolPDTransfer(poolIndex); t != nil {
		switch role {
		case deployment.RolePrefill, deployment.RoleDecode:
			out.instance = true
		}
		switch t.Connector {
		case "NixlConnector", "NixlPullConnector":
			out.nixlPull = true
		case "MultiConnector":
			// A MultiConnector's children are not expressible in a deployment, except the pairing a
			// pool with an offload tier states, which is a NIXL child beside the offloading one.
			if dep.PoolOffload(poolIndex) != nil {
				out.nixlPull = true
			} else {
				out.unknown = true
			}
		}
	}
	if dep.PoolOffload(poolIndex) != nil {
		out.instance = true
	}
	return out
}

func sortedNames(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}
