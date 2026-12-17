// Original to blis-vllm.

package blisvllm

import "github.com/inference-sim/inference-sim/engines/vllm/internal/upstream"

// BehaviourVersion is the vLLM release whose engine behaviour this build's lowering encodes, and
// the cost model prices from its plans; `blis version` reports it beside Upstream, the tree the
// rules were ported from. It is the pin itself: every rule, table and recording models
// upstream.Commit, so the two cannot differ.
const BehaviourVersion = upstream.Version

// BehaviourCommit is the commit of BehaviourVersion. A comment citing vllm/<path>:<lines>@3b3ffc97
// means those lines at this commit.
const BehaviourCommit = upstream.Commit
