// Moved from inference-sim/blis-schemas/spec/deployment/deployment.go at 2c38342bcf3489b567befceebab05a7515babb40:
// vLLM's KV connector options, and their checks from spec/deployment/validate.go at the same
// commit, which blis-schemas now holds unopened (deployment.Offload.ConnectorOptions, a
// deployment.EngineBlock).

package engineconfig

import (
	"fmt"
	"github.com/inference-sim/inference-sim/substrate/contracts/check"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
)

// ConnectorOptions are the KV connector options a deployment states, from vLLM's
// kv_transfer_config (KVTransferConfig, vllm/config/kv_transfer.py:85-219@3b3ffc97) and its kv_connector_extra_config,
// each read by the connector named. Typed rather than a free map, so a misspelled option fails
// to load instead of being dropped. Every one is a tri-state request: nil is the connector's
// default.
type ConnectorOptions struct {
	// LoadAsync loads a hit asynchronously (MooncakeStoreConnector, default true:
	// vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/worker.py:1723@3b3ffc97).
	LoadAsync *bool `yaml:"load_async,omitempty"`
	// LookupAsync looks a prefix up without blocking the scheduler (MooncakeStoreConnector,
	// default false: .../mooncake_store/scheduler.py:128@3b3ffc97).
	LookupAsync *bool `yaml:"lookup_async,omitempty"`
	// EnableOffload writes KV to the store as well as reading it (Mooncake's store config,
	// default false: vllm/distributed/mooncake_store.py:37,81@3b3ffc97).
	EnableOffload *bool `yaml:"enable_offload,omitempty"`
	// EnableCrossLayersBlocks stores one block across all layers rather than per layer
	// (MooncakeStoreConnector's layout check, where it is a fallback reason,
	// .../mooncake_store/worker.py:1969-1972@3b3ffc97).
	EnableCrossLayersBlocks *bool `yaml:"enable_cross_layers_blocks,omitempty"`
	// LazyOffload defers a CPU write until a block is evicted (SimpleCPUOffloadConnector,
	// default false: .../simple_cpu_offload_connector.py:134@3b3ffc97).
	LazyOffload *bool `yaml:"lazy_offload,omitempty"`
	// BlocksPerChunk groups GPU blocks into one offload chunk (OffloadingConnector,
	// .../offloading/config.py:108-121@3b3ffc97). Zero means unset; a stated one is positive.
	BlocksPerChunk int `yaml:"blocks_per_chunk,omitempty"`
	// KVLoadFailurePolicy is what a failed KV load does: "recompute" the failed blocks, or
	// "fail" the request, the default (vllm/config/kv_transfer.py:117@3b3ffc97).
	KVLoadFailurePolicy string `yaml:"kv_load_failure_policy,omitempty"`
	// SecondaryTiers are TieringOffloadingSpec's tiers that sit on no catalog device, stated as vLLM
	// states them in kv_connector_extra_config.secondary_tiers (tiering/spec.py:367-369@3b3ffc97): a
	// p2p tier, the host memory of a peer instance (P2PSecondaryTierManager, tiering/p2p/manager.py:226-244@3b3ffc97). A tier on a
	// device (fs, obj) is one of the offload block's tiers instead.
	SecondaryTiers []map[string]any `yaml:"secondary_tiers,omitempty"`
	// OffloadPromptOnly is the OffloadingConnector's offload_prompt_only: whether only a request's
	// prompt blocks are offloaded, or its generated blocks too (vllm/v1/kv_offload/base.py:877-883
	// @3b3ffc97). Nil is unstated, vLLM's default true.
	OffloadPromptOnly *bool `yaml:"offload_prompt_only,omitempty"`
}

// kvLoadFailurePolicies is vLLM's closed literal (vllm/config/kv_transfer.py:117@3b3ffc97).
var kvLoadFailurePolicies = map[string]bool{"recompute": true, "fail": true}

// DecodeConnectorOptions opens an offload's connector options strictly, as Decode opens an
// engine block. Absent options are nil.
func DecodeConnectorOptions(b deployment.EngineBlock) (*ConnectorOptions, error) {
	if b.IsZero() {
		return nil, nil
	}
	var c ConnectorOptions
	if err := b.Decode(&c); err != nil {
		return nil, err
	}
	return &c, nil
}

// EncodeConnectorOptions is DecodeConnectorOptions' inverse; nil is absent options.
func EncodeConnectorOptions(c *ConnectorOptions) (deployment.EngineBlock, error) {
	if c == nil {
		return deployment.EngineBlock{}, nil
	}
	return encodeBlock(*c)
}

// ValidateConnectorOptions is the checks blis-schemas ran on an offload's connector options,
// with the same messages and paths. at is the offload block's path, "offload".
func ValidateConnectorOptions(p *validate.Problems, at string, c *ConnectorOptions) {
	if c == nil {
		return
	}
	if c.BlocksPerChunk < 0 {
		p.Field(at+".connector_options.blocks_per_chunk", "must not be negative; omit it, or 0, for the connector's default")
	}
	if f := c.KVLoadFailurePolicy; f != "" && !kvLoadFailurePolicies[f] {
		p.Field(at+".connector_options.kv_load_failure_policy", "%q is not recompute or fail", f)
	}
	for i, t := range c.SecondaryTiers {
		if t["type"] != "p2p" {
			p.Field(fmt.Sprintf("%s.connector_options.secondary_tiers[%d].type", at, i),
				"%v is not a tier on no device: only p2p is stated here; a tier on a catalog device is one of the offload block's tiers", t["type"])
		}
	}
}
