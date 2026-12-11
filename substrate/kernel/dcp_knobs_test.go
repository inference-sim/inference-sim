package latencykernel

import (
	"path/filepath"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts"
)

// The three decode-context-parallel engine knobs blis-schemas v0.2.2 made expressible --
// dcp_comm_backend, dcp_q_replicate, cp_kv_cache_interleave_size -- priced the way vLLM at
// 3b3ffc97 runs them. blis-vllm's lowering resolves them into the plan, and
// dcpDecodeCollectives prices what the plan states; these pin the behaviour.

// The fabric pcpInputs adds must be loadable from the same catalog the fixtures read; this
// keeps dcpVariant's multi-node layouts honest if the catalog moves.
func TestTheFabricDCPLayoutsDeclareIsInTheCatalog(t *testing.T) {
	path := filepath.Join(catalogRoot, "networks", "ib-400g.yaml")
	if _, err := contracts.LoadFabric(path); err != nil {
		t.Fatal(err)
	}
}
