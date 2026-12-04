package lowering

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
)

// The engine reads its own pool's kv_transfer_config, so the connector facts DCP resolution reads
// are the pool's own: another pool's connector does not reach it. A prefill or decode pool with a
// P/D connector is a KV-transfer instance (kv_producer or kv_consumer), as is a pool with an offload
// tier (kv_both); a NIXL connector, or a MultiConnector paired with an offload tier (whose children
// the engine block states: NIXL and the offloading connector), is the NIXL pull connector that
// pins the interleave; a MultiConnector with no offload tier has children a deployment cannot name.
func TestConnectorFactsArePerPool(t *testing.T) {
	pool := func(role deployment.Role, pd string, off *deployment.Offload) deployment.Pool {
		p := deployment.Pool{Role: role, Offload: off}
		if pd != "" {
			p.PDTransfer = &deployment.PDTransfer{Connector: pd}
		}
		return p
	}
	cpu := &deployment.Offload{Connector: "OffloadingConnector", Tiers: []deployment.Tier{{Device: "cpu_dram", Bytes: 1}}}
	d := &deployment.Deployment{Pools: []deployment.Pool{
		pool(deployment.RolePrefill, "MultiConnector", cpu),
		pool(deployment.RoleDecode, "NixlConnector", nil),
		pool(deployment.RoleColocated, "", cpu),
		pool(deployment.RoleColocated, "", nil),
		pool(deployment.RolePrefill, "MultiConnector", nil),
	}}
	for i, want := range []connectorKV{
		{instance: true, nixlPull: true},
		{instance: true, nixlPull: true},
		{instance: true},
		{},
		{instance: true, unknown: true},
	} {
		if got := connectorFacts(d, i, d.Pools[i].Role); got != want {
			t.Errorf("pool %d: connector facts %+v, want %+v", i, got, want)
		}
	}
	if got := connectorFacts(nil, 0, deployment.RolePrefill); got != (connectorKV{}) {
		t.Errorf("no deployment: %+v, want none", got)
	}
}
