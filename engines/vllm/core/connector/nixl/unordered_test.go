// Original to blis-vllm.

package nixl

import (
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
)

// A bidirectional NIXL connector also pulls KV back from the decoder, so its loads are unordered
// whatever its role (NixlConnector.has_unordered_loads,
// vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py:206-213@3b3ffc97).
func TestBidirectionalNIXLHasUnorderedLoads(t *testing.T) {
	var _ sched.UnorderedLoads = (*Scheduler)(nil)
	for _, bidi := range []bool{false, true} {
		if got := New(Config{Bidirectional: bidi}).HasUnorderedLoads(); got != bidi {
			t.Errorf("bidirectional_kv_xfer %t: has_unordered_loads %t", bidi, got)
		}
	}
}
