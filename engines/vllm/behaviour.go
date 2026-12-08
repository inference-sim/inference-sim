// Original to blis-vllm.

package blisvllm

// BehaviourVersion is the vLLM release whose engine behaviour this build's lowering encodes, and
// the cost model prices from its plans; `blis version` reports it beside Upstream, the tree the
// rules were ported from.
const BehaviourVersion = "0.31.0"

// BehaviourCommit is the commit of vLLM's BehaviourVersion tag. A comment citing
// vllm/<path>:<lines> means those lines at this commit.
const BehaviourCommit = "db9527a46873454610df6dbedf79a36d6bf1a7f6"
