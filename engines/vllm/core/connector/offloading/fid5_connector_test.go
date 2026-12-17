// Original to blis-vllm.

package offloading

import (
	"encoding/json"
	"fmt"
	"path/filepath"
	"strings"
	"testing"

	blisvllm "github.com/inference-sim/inference-sim/engines/vllm"
	"github.com/inference-sim/inference-sim/engines/vllm/core/sched"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/testgz"
)

// FID-5 (design §7.6): the KV connector's own interface, KVConnectorBase_V1 scheduler side
// (vllm/distributed/kv_transfer/kv_connector/v1/base.py:182@3b3ffc97), checked at the interface
// itself, not inferred from scheduler-step state (core/connector/offloading/testdata/golden). Each
// trace under testdata/golden-fid5-connector is vLLM's own calls and answers on its
// OffloadingConnectorScheduler, either recorded while a real feature runs a scenario (recorded-*,
// oracle/run_connector_interface.py) or made by this repository's driver in orderings no feature
// makes (direct-*, oracle/drive_connector.py, sequences in oracle/scenarios-fid5-connector).
//
// Recorded vs direct, and what the port replays. The port models the connector scheduler side
// INTEGRALLY: its methods read request state the core scheduler builds (s.reqs[r.ID], offloading.go),
// so a recorded trace — the engine's full call mix over a running scenario — is replayed against the
// port at the step level by TestOffloadingAgainstVLLM (testdata/golden), which compares the exact
// Meta (build_connector_meta), the matched-token loads and the finished-driven stores call for call
// against vLLM. The recorded interface traces here are the FID-5 evidence that those steps are the
// connector's OWN interface calls; this file checks their shape (TestEveryConnectorCallIsAKnownMethod...).
// The direct traces are the diff-test proper: their cold per-request sequences (on_new_request,
// get_num_new_matched_tokens, request_finished, has_pending_push_work) need no engine around them, so
// TestThePortAnswersEveryDirectConnectorCall replays each against a fresh port and compares every
// answer with vLLM's. update_state_after_alloc and build_connector_meta (which need real GPU blocks
// and a SchedulerOutput) are the step-level test's and the recorded evidence's; the direct replay
// skips them, advancing only the state a cold sequence needs.
//
// The worker side (start_load_kv, save_kv_layer, wait_for_save) moves KV bytes; BLIS prices the
// transfer in the kernel cost model and reproduces no byte movement, so it is FID-1 environment
// (oracle/run_offloading.py's OffloadingWorkerMetadata transport mock), not a decision to trace, and
// stays a separate unmodelled item (tools/surface/status.json).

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
// each trace records the mock version it was taken under. This guards the shape of every trace,
// recorded and direct: a call at a method the port does not know, or a return the port cannot read,
// fails here rather than silently drifting.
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

// connScenario is a direct sequence (oracle/scenarios-fid5-connector/*.json): just the fields the
// port replay reads. The requests give each id its prompt; the config sizes the port's CPU tier.
type connScenario struct {
	Config struct {
		BlockSize           int  `json:"block_size"`
		EnablePrefixCaching bool `json:"enable_prefix_caching"`
		TensorParallelSize  int  `json:"tensor_parallel_size"`
		KVPage              struct {
			NumKVHeads int `json:"num_kv_heads"`
			HeadSize   int `json:"head_size"`
		} `json:"kv_page"`
		Connector struct {
			ExtraConfig map[string]any `json:"extra_config"`
		} `json:"connector"`
	} `json:"config"`
	Requests []struct {
		ID     string  `json:"id"`
		Prompt []int64 `json:"prompt"`
	} `json:"requests"`
}

// buildPort is the port's Scheduler for a direct sequence, sized from its config exactly as
// configure() in diff_test.go sizes it from an offloading scenario: one full-attention group of the
// scenario's block size, the CPU tier sized from cpu_bytes_to_use.
func buildPort(t *testing.T, sc connScenario) (*Scheduler, map[string][]int64) {
	t.Helper()
	c := sc.Config
	bpc := 1
	if v, ok := c.Connector.ExtraConfig["blocks_per_chunk"].(float64); ok {
		bpc = int(v)
	}
	promptOnly := true
	if v, ok := c.Connector.ExtraConfig["offload_prompt_only"].(bool); ok {
		promptOnly = v
	}
	cpuBytes, _ := c.Connector.ExtraConfig["cpu_bytes_to_use"].(float64)
	heads, head := max(c.KVPage.NumKVHeads, 1), max(c.KVPage.HeadSize, 1)
	perBlock := int64(2 * c.BlockSize * heads * head * 4) // K and V, float32, one layer (AttentionSpec.page_size_bytes)
	workers := max(c.TensorParallelSize, 1)
	chunks := NumChunks(int64(cpuBytes), perBlock, workers, bpc, pageSize)
	s, err := New(Config{Groups: []Group{{BlockSize: c.BlockSize}}, BlocksPerChunk: bpc, TokensPerHash: c.BlockSize,
		NumChunks: chunks, OffloadPromptOnly: promptOnly, PrefixCaching: c.EnablePrefixCaching, Workers: workers})
	if err != nil {
		t.Fatal(err)
	}
	prompts := map[string][]int64{}
	for _, r := range sc.Requests {
		prompts[r.ID] = r.Prompt
	}
	return s, prompts
}

// TestThePortAnswersEveryDirectConnectorCall replays each direct sequence against a fresh port and
// compares every answer the port gives with vLLM's. The direct sequences are cold (no prior store,
// empty CPU tier), so on_new_request, get_num_new_matched_tokens, request_finished and
// has_pending_push_work decide on request state alone and need no engine; update_state_after_alloc
// and build_connector_meta need real GPU blocks and a SchedulerOutput and are the step-level test's
// (TestOffloadingAgainstVLLM), so the replay advances past them without calling the port.
func TestThePortAnswersEveryDirectConnectorCall(t *testing.T) {
	for name, tr := range loadFID5Connector(t) {
		if !strings.HasPrefix(name, "direct-") {
			continue
		}
		t.Run(name, func(t *testing.T) {
			scName := strings.TrimSuffix(strings.TrimPrefix(name, "direct-"), ".connector.json")
			var sc connScenario
			readJSON(t, filepath.Join("..", "..", "..", "oracle", "scenarios-fid5-connector", scName+".json"), &sc)
			s, prompts := buildPort(t, sc)
			reqs := map[string]*sched.Request{}
			req := func(id string) *sched.Request {
				if reqs[id] == nil {
					reqs[id] = &sched.Request{ID: id, Prompt: prompts[id], MaxTokens: 1 << 20, EOS: eosToken}
				}
				return reqs[id]
			}
			for i, c := range tr.Connector {
				switch c.M {
				case "on_new_request":
					s.OnNewRequest(req(reqArg(t, c)))
				case "get_num_new_matched_tokens":
					var a struct {
						Req         string `json:"req"`
						NumComputed int    `json:"num_computed_tokens"`
					}
					unmarshalArgs(t, c, &a)
					n, async, deferred := s.MatchedTokensOrDefer(req(a.Req), a.NumComputed)
					if deferred {
						sameJSON(t, i, c, []any{nil, async})
					} else {
						sameJSON(t, i, c, []any{n, async})
					}
				case "request_finished":
					delayFree := s.Finished(req(reqArg(t, c)), nil)
					// request_finished returns (delay_free, kv_transfer_params); the CPU tier hands
					// nothing to a remote side, so the params are always null.
					sameJSON(t, i, c, []any{delayFree, nil})
				case "has_pending_push_work":
					sameJSON(t, i, c, s.HasPendingPushWork())
				case "update_state_after_alloc", "build_connector_meta", "update_connector_output",
					"get_external_cache_hit_sources", "take_events":
					// Needs real blocks / a SchedulerOutput / the engine around it: covered by the
					// step-level TestOffloadingAgainstVLLM and the recorded evidence, not replayed here.
				default:
					t.Fatalf("call %d: KVConnectorBase_V1.%s has no direct replay", i, c.M)
				}
			}
		})
	}
}

func reqArg(t *testing.T, c connCall) string {
	t.Helper()
	var a struct {
		Req string `json:"req"`
	}
	unmarshalArgs(t, c, &a)
	return a.Req
}

func unmarshalArgs(t *testing.T, c connCall, v any) {
	t.Helper()
	if err := json.Unmarshal(c.Args, v); err != nil {
		t.Fatalf("%s args %s: %v", c.M, c.Args, err)
	}
}

// sameJSON compares the port's answer, as JSON, with vLLM's recorded return.
func sameJSON(t *testing.T, i int, c connCall, got any) {
	t.Helper()
	g, err := json.Marshal(got)
	if err != nil {
		t.Fatal(err)
	}
	var a, b any
	if err := json.Unmarshal(g, &a); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(c.Ret, &b); err != nil {
		t.Fatal(err)
	}
	if fmt.Sprintf("%v", a) != fmt.Sprintf("%v", b) {
		t.Fatalf("call %d %s: the port answers %s, vLLM %s", i, c.M, g, c.Ret)
	}
}
