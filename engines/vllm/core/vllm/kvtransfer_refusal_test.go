// Original to blis-vllm.

package vllm

import (
	"strings"
	"testing"
)

// The two non-inert kv_transfer_config fields of inference-sim/inference-sim#2642 are refused by
// name: a deployment that states one is not silently ignored.
//
//   - kv_buffer_device selects the device a connector buffers KV on, cuda / cpu / xpu
//     (vllm/config/kv_transfer.py:95-96@3b3ffc97) — a real behaviour knob the engine does not model.
//   - enable_permute_local_kv permutes the NIXL transfer buffer's physical layout HND<->NHD when set
//     (vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py:1271-1292@3b3ffc97) — also
//     not inert, so not ignorable.
//
// The engine block's kv_transfer has the keys connectorConfig declares, decoded with
// KnownFields(true), so either field is refused as an unknown key, with the field in the message
// (the same mechanism that keeps NIXL's backends from naming MOONCAKE, TestTheConnectorBlockCannotStateWhichBackendNixlLoads).
// fields.json records both as not_modelled under #2642.
func TestNonInertKVTransferFieldsAreRefused(t *testing.T) {
	for _, f := range []struct{ key, val string }{
		{"kv_buffer_device", "cpu"},
		{"enable_permute_local_kv", "true"},
	} {
		_, err := build(t, "kv_transfer: {connector: NixlConnector, kv_role: kv_producer, "+f.key+": "+f.val+"}\n")()
		if err == nil {
			t.Errorf("%s: engine block accepted it, want refused (it is not inert)", f.key)
			continue
		}
		if !strings.Contains(err.Error(), f.key) {
			t.Errorf("%s: refused for another reason, message does not name the field: %v", f.key, err)
		}
	}
}

// kv_transfer_config.kv_port is proven inert (oracle/inertness/kv_transfer_config.kv_port.json:
// the pinned vLLM names kv_port only at its declaration and never reads it), so the engine ACCEPTS
// a deployment that states it and ignores the value — it does not refuse it (connectorConfig.KVPort,
// never read). A stated kv_port, at any value, builds exactly as the same block without it. This is
// the accepted-and-ignored contract behind the proven_inert status (#2642).
func TestInertKVPortIsAcceptedAndIgnored(t *testing.T) {
	// Baseline (no kv_port) builds — pd_test.go runs this same producer block.
	if _, err := build(t, producer)(); err != nil {
		t.Fatalf("baseline NIXL producer did not build: %v", err)
	}
	for _, val := range []string{"14579", "1", "65535"} {
		_, err := build(t, "kv_transfer: {connector: NixlConnector, kv_role: kv_producer, kv_port: "+val+"}\n")()
		if err != nil {
			t.Errorf("kv_port: %s was refused, want accepted-and-ignored (it is proven inert): %v", val, err)
		}
	}
}
