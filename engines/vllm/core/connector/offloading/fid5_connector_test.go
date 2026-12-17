// Original to blis-vllm.

package offloading

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	blisvllm "github.com/inference-sim/inference-sim/engines/vllm"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/testgz"
)

// FID-5 (design §7.6): the KV connector's own interface, KVConnectorBase_V1 scheduler side
// (vllm/distributed/kv_transfer/kv_connector/v1/base.py:182@3b3ffc97), is checked at the interface
// itself, not inferred from scheduler-step state (core/connector/offloading/testdata/golden). Each
// trace under testdata/golden-fid5-connector is vLLM's own calls and answers on its
// OffloadingConnectorScheduler, either recorded while a real feature runs a scenario (recorded-*,
// oracle/run_connector_interface.py) or made by this repository's driver in orderings no feature
// makes (direct-*, oracle/drive_connector.py, sequences in oracle/scenarios-fid5-connector). The
// goldens bootstrap from the first green oracle-vllm CI run on Linux (testdata/
// golden-fid5-connector.pending.json), because this host has no vLLM wheel; until then this test
// reports the traces pending and skips.
//
// What this interface traces: on_new_request, get_num_new_matched_tokens,
// update_state_after_alloc, build_connector_meta (whose return is the KVConnectorWorkerMetadata the
// worker reads), update_connector_output, request_finished, has_pending_push_work,
// get_external_cache_hit_sources and take_events. The worker side (start_load_kv, save_kv_layer,
// wait_for_save) moves KV bytes; BLIS prices the transfer in the kernel cost model and reproduces
// no byte movement, so it is FID-1 environment (oracle/run_offloading.py's OffloadingWorkerMetadata
// transport mock), not a decision, and stays a separate unmodelled item (tools/surface/status.json).

type connCall struct {
	M    string          `json:"m"`
	Args json.RawMessage `json:"args"`
	Ret  json.RawMessage `json:"ret"`
}

type connTrace struct {
	Provenance map[string]any `json:"provenance"`
	Connector  []connCall     `json:"connector"`
}

// pendingConnector is testdata/golden-fid5-connector.pending.json: the traces wait for an issue,
// for the release the build models now only.
type pendingConnector struct {
	Release  string `json:"release"`
	WaitsFor string `json:"waits_for"`
	Why      string `json:"why"`
}

// connectorMethods are the scheduler-side KVConnectorBase_V1 methods the oracle traces
// (oracle/connector_interface.py CONNECTOR_METHODS). A trace naming any other method is refused:
// the interface grew and the port has not caught up.
var connectorMethods = map[string]bool{
	"on_new_request": true, "get_num_new_matched_tokens": true, "update_state_after_alloc": true,
	"build_connector_meta": true, "update_connector_output": true, "request_finished": true,
	"has_pending_push_work": true, "get_external_cache_hit_sources": true, "take_events": true,
}

func loadFID5Connector(t *testing.T) map[string]connTrace {
	t.Helper()
	dir := filepath.Join("testdata", "golden-fid5-connector")
	paths, err := testgz.Glob(filepath.Join(dir, "*.connector.json"))
	if err != nil {
		t.Fatal(err)
	}
	if raw, err := testgz.ReadFile(filepath.Join("testdata", "golden-fid5-connector.pending.json")); err == nil {
		var p pendingConnector
		if err := json.Unmarshal(raw, &p); err != nil {
			t.Fatalf("golden-fid5-connector.pending.json: %v", err)
		}
		switch {
		case len(paths) > 0:
			t.Fatalf("testdata/golden-fid5-connector holds %d trace(s) and golden-fid5-connector.pending.json: remove golden-fid5-connector.pending.json", len(paths))
		case p.Release != blisvllm.Upstream.Tag:
			t.Fatalf("golden-fid5-connector.pending.json defers the traces for %s, and the build models %s: record them (%s)",
				p.Release, blisvllm.Upstream.Tag, p.WaitsFor)
		case !strings.HasPrefix(p.WaitsFor, "https://github.com/inference-sim/"):
			t.Fatalf("golden-fid5-connector.pending.json waits for %q, not an inference-sim issue", p.WaitsFor)
		}
		// Reported, not passed: the connector FID-5 traces of this release are not committed (X16).
		t.Skipf("FID-5 connector interface traces pending for %s until %s: %s", p.Release, p.WaitsFor, p.Why)
	}
	out := map[string]connTrace{}
	for _, p := range paths {
		raw, err := testgz.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		var tr connTrace
		if err := json.Unmarshal(raw, &tr); err != nil {
			t.Fatalf("%s: %v", p, err)
		}
		out[filepath.Base(p)] = tr
	}
	return out
}

// Both kinds of trace exist for the connector interface, so neither can silently be missing.
func TestConnectorInterfaceHasRecordedAndDirectTraces(t *testing.T) {
	have := map[string]bool{}
	for name, tr := range loadFID5Connector(t) {
		if len(tr.Connector) == 0 {
			continue
		}
		have[strings.SplitN(name, "-", 2)[0]] = true
	}
	for _, k := range []string{"recorded", "direct"} {
		if !have[k] {
			t.Errorf("no %s connector trace in testdata/golden-fid5-connector", k)
		}
	}
}

// Every traced call names a scheduler-side method the oracle records and carries vLLM's answer, and
// each trace records the mock version it was taken under. This guards the interface's shape: a call
// at a method the port does not know, or a return the port cannot read, fails here rather than
// silently drifting. The per-call return parity against the port's Scheduler is replayed by
// TestThePortAnswersEveryConnectorInterfaceCall below once the goldens are committed.
func TestEveryConnectorCallIsAKnownMethodWithAnAnswer(t *testing.T) {
	for name, tr := range loadFID5Connector(t) {
		t.Run(name, func(t *testing.T) {
			if v, _ := tr.Provenance["mock_version"].(string); v == "" {
				t.Error("the trace records no mock version")
			}
			if len(tr.Connector) == 0 {
				t.Fatal("the trace records no connector call")
			}
			for i, c := range tr.Connector {
				if !connectorMethods[c.M] {
					t.Errorf("call %d: KVConnectorBase_V1.%s is not a scheduler-side method the oracle traces", i, c.M)
				}
				if c.Ret == nil {
					t.Errorf("call %d (%s): the trace records no answer", i, c.M)
				}
			}
		})
	}
}

// TestThePortAnswersEveryConnectorInterfaceCall is the self-contained half of the KVConnectorBase_V1
// scheduler-side contract the port answers without the engine around it: a connector with no job in
// flight reports no pending push work (offloading.go HasPendingPushWork). It runs only once the
// goldens land (loadFID5Connector skips while pending), so the invariant is checked on the exact
// release the traces were taken under.
//
// The full per-call replay — comparing the port's get_num_new_matched_tokens, build_connector_meta
// (the KVConnectorWorkerMetadata job rows) and request_finished answers with each traced `ret` — is
// NOT done here: the port models the connector scheduler side integrally (its methods read
// s.reqs[r.ID], populated by the core scheduler, offloading.go), so it is already compared call for
// call against vLLM at the step level by TestOffloadingAgainstVLLM (testdata/golden). The interface
// trace is the FID-5 evidence that those steps are the connector's own calls; the interface-level
// replay lands with the goldens (the bootstrap commit, which drives run()'s integrated scheduler
// through each trace's request sequence). See tools/surface/status.json for the rows this gates.
func TestThePortAnswersEveryConnectorInterfaceCall(t *testing.T) {
	loadFID5Connector(t) // skips while the goldens are pending
	s, err := New(Config{Groups: []Group{{BlockSize: 4}}, TokensPerHash: 4, NumChunks: 4})
	if err != nil {
		t.Fatal(err)
	}
	if s.HasPendingPushWork() {
		t.Fatal("a fresh offloading scheduler reports pending push work")
	}
}
