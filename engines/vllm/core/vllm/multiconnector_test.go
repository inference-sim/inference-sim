package vllm

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/enginetest"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// multiBlock states vLLM's MultiConnector over the named children, in the order vLLM tries them: the
// first that reports matched tokens loads a request's KV (vllm/distributed/kv_transfer/kv_connector/v1/
// multi_connector.py:527-549@3b3ffc97). Each child is a KVTransferConfig object under
// kv_connector_extra_config.connectors (:317-321), the offloading child with its CPU tier as
// cpu_bytes_to_use; kv_offload carries only what vLLM derives from the model.
func multiBlock(order string) string {
	var kids []string
	for _, name := range strings.Split(order, ", ") {
		k := "{kv_connector: " + name + ", kv_role: kv_both"
		if name == "OffloadingConnector" {
			k += ", kv_connector_extra_config: {cpu_bytes_to_use: 819200}"
		}
		kids = append(kids, k+"}")
	}
	return "kv_transfer: {connector: MultiConnector, kv_role: kv_both, kv_connector_extra_config: {connectors: [" +
		strings.Join(kids, ", ") + "]}}\n" + derivedTier
}

// derivedTier is the part of the offloading child vLLM derives from the model, not its config.
const derivedTier = "kv_offload: {connector: OffloadingConnector, bytes_per_block: 4096}\n"

const (
	nixlFirst    = "NixlConnector, OffloadingConnector"
	offloadFirst = "OffloadingConnector, NixlConnector"
)

// A deployment that runs a NIXL handoff and a CPU tier together is the MultiConnector llm-d
// builds, and it used to be refused. A prefill leg on it keeps its blocks for the decoder as
// NIXL's producer does, and stores its prompt to the CPU tier as the offloading connector does;
// ending the hold frees the blocks, whichever transfer ID it carries.
func TestMultiConnectorPrefillHoldsForTheDecoderAndStoresToTheTier(t *testing.T) {
	for _, order := range []string{nixlFirst, offloadFirst} {
		t.Run(order, func(t *testing.T) {
			e := mustEngine(t, multiBlock(order))
			r := req("a", 80, 6)
			r.RemoteDecode, r.MaxOutputTokens = true, 1
			if err := e.Add(r, 0); err != nil {
				t.Fatal(err)
			}
			results, started, _ := runOne(t, e, 10)
			var h []engine.Handoff
			for _, res := range results {
				h = append(h, res.Handoffs...)
			}
			if len(h) != 1 || h[0].ID != "a" || len(h[0].Blocks) == 0 {
				t.Fatalf("handoffs %+v, want a's blocks held for the decoder", h)
			}
			stores := 0
			for _, tr := range started {
				if tr.Kind == engine.TransferStore && tr.Tier == "cpu" {
					stores++
				}
			}
			if stores == 0 {
				t.Fatalf("transfers %+v: the prompt was not stored to the CPU tier", started)
			}
			// The hold is a transfer of its own: no store's ID is it, and it is the only one that frees blocks.
			for _, tr := range started {
				if tr.ID == h[0].Transfer {
					t.Fatalf("the hold's transfer ID %d is also the ID of %+v", tr.ID, tr)
				}
			}
			free := e.s.KV.Pool.NumFree()
			if err := e.TransferDone(h[0].Transfer, true, 1_000_000); err != nil {
				t.Fatal(err)
			}
			runOne(t, e, 0)
			if got := e.s.KV.Pool.NumFree(); got <= free {
				t.Fatalf("free blocks %d after the hold ended, %d before: the held blocks were not freed", got, free)
			}
		})
	}
}

// decodeAfterEviction runs a request that stores its prompt to the CPU tier, evicts it from the
// GPU's prefix cache with another, and then sends a decode leg (RemotePrefill) whose prompt
// repeats the first one's and four more tokens. It returns the transfers that leg started, the
// tokens it emitted, and the engine.
func decodeAfterEviction(t *testing.T, order string) (leg []engine.Transfer, emitted int, e *Engine) {
	t.Helper()
	e = mustEngine(t, multiBlock(order)+tightGPU)
	a := req("a", 96, 2)
	if err := e.Add(a, 0); err != nil {
		t.Fatal(err)
	}
	_, _, now := runOne(t, e, 5000)
	if err := e.Add(req("xx", 140, 2), now); err != nil {
		t.Fatal(err)
	}
	_, _, now = runOne(t, e, 10)
	d := req("d", 0, 6)
	d.Prompt = append(append([]int32(nil), a.Prompt...), 7, 8, 9, 10)
	d.RemotePrefill, d.Peer = true, peer
	if err := e.Add(d, now); err != nil {
		t.Fatal(err)
	}
	results, started, _ := runOne(t, e, 500)
	for _, tr := range started {
		if tr.Request == "d" {
			leg = append(leg, tr)
		}
	}
	for _, res := range results {
		emitted += res.Emitted["d"]
	}
	return leg, emitted, e
}

// Which child loads a decode leg's KV is the first in the configured order that reports tokens.
// Listed first, NIXL pulls the prompt from the prefiller, and the CPU tier loads nothing; listed
// second, the offloading connector reports its hit first and loads it from the CPU tier, and
// NIXL, given no external tokens, only tells the prefiller to release its blocks: a pull of
// nothing, whose end does not stand for the load landing.
func TestMultiConnectorLoadsFromTheFirstChildThatMatches(t *testing.T) {
	var cpuLoads = func(ts []engine.Transfer) (n, tokens int) {
		for _, tr := range ts {
			if tr.Kind == engine.TransferLoad && tr.Tier == "cpu" {
				n, tokens = n+1, tokens+tr.Tokens
			}
		}
		return
	}
	pulls := func(ts []engine.Transfer) (n, tokens int) {
		for _, tr := range ts {
			if tr.Kind == engine.TransferLoad && tr.Tier == "" {
				n, tokens = n+1, tokens+tr.Tokens
			}
		}
		return
	}

	leg, emitted, _ := decodeAfterEviction(t, nixlFirst)
	if n, _ := cpuLoads(leg); n != 0 {
		t.Errorf("NIXL listed first: the CPU tier loaded for the decode leg: %+v", leg)
	}
	if n, tok := pulls(leg); n != 1 || tok == 0 || (100-tok)%16 != 0 {
		t.Errorf("NIXL listed first: pulls %+v, want one pull of the 100-token prompt past its block-aligned local hit", leg)
	}
	if emitted != 6 {
		t.Errorf("NIXL listed first: the decode leg emitted %d tokens, want 6", emitted)
	}

	leg, emitted, e := decodeAfterEviction(t, offloadFirst)
	if n, tok := cpuLoads(leg); n != 1 || tok == 0 || tok%16 != 0 {
		t.Errorf("offload listed first: transfers %+v, want one CPU load of the stored prompt blocks", leg)
	} else {
		const bySource = "vllm:prompt_tokens_cached_by_source_total{source="
		counts := e.metrics.Series()
		if host, peer := counts[bySource+"host}"], counts[bySource+"p2p}"]; host != float64(tok) || peer != 0 {
			t.Errorf("offload chosen: host hits %v, peer hits %v, want %d and 0", host, peer, tok)
		}
	}
	if n, tok := pulls(leg); n != 1 || tok != 0 {
		t.Errorf("offload listed first: transfers %+v, want one pull of no tokens (the prefiller's release)", leg)
	}
	if emitted != 6 {
		t.Errorf("offload listed first: the decode leg emitted %d tokens, want 6", emitted)
	}
}

// Every transfer the MultiConnector's engine starts is one the cost model can price: it validates,
// its move is against a device of the pool's plan (the CPU tier's) or between pools, and no two
// transfers share an ID, so a TransferDone finds the right connector's.
func TestMultiConnectorTransfersPriceAgainstThePlan(t *testing.T) {
	for _, order := range []string{nixlFirst, offloadFirst} {
		leg, _, e := decodeAfterEviction(t, order)
		seen := map[engine.TransferID]bool{}
		for _, tr := range leg {
			if err := tr.Validate(); err != nil {
				t.Errorf("%s: %+v: %v", order, tr, err)
			}
			if err := e.Plan().CheckTransfer(tr.Move); err != nil {
				t.Errorf("%s: %+v is not priced by the plan: %v", order, tr, err)
			}
			if seen[tr.ID] {
				t.Errorf("%s: transfer ID %d started twice", order, tr.ID)
			}
			seen[tr.ID] = true
		}
		if len(leg) == 0 {
			t.Errorf("%s: the decode leg started no transfer", order)
		}
	}
}

// The engine contract's laws hold with both connectors behind one: the same requests as the
// offloading engine's conformance run, a tight GPU cache so the CPU tier serves prompts back, one
// full-attention group, a hybrid model's full and sliding-window groups, and the batch queue
// (async scheduling).
func TestMultiConnectorConformance(t *testing.T) {
	shapes := map[string]string{
		"one group": tightGPU,
		"hybrid": "num_gpu_blocks: 24\nmax_model_len: 160\nkv_layers:\n" +
			"- {count: 1, spec: full, num_kv_heads: 1, head_size: 64}\n" +
			"- {count: 1, spec: sliding_window, sliding_window: 32, num_kv_heads: 1, head_size: 64}\n",
		"async": tightGPU + "async_scheduling: true\n",
	}
	for _, order := range []string{nixlFirst, offloadFirst} {
		for shape, extra := range shapes {
			t.Run(order+"/"+shape, func(t *testing.T) { conformance(t, multiBlock(order)+extra) })
		}
	}
}

func conformance(t *testing.T, extra string) {
	t.Helper()
	var arr []enginetest.Arrival
	at := engine.Time(0)
	for i, id := range []string{"a", "b", "a2", "c", "a3"} {
		base, n := 100000*(i+1), 100+4*i
		if id[0] == 'a' {
			base, n = 1000, 96
		}
		r := req(id, 0, 3)
		for k := 0; k < n; k++ {
			r.Prompt = append(r.Prompt, int32(base+k))
		}
		r.Prompt = append(r.Prompt, int32(i))
		arr = append(arr, enginetest.Arrival{At: at, Req: r})
		at += 3000
	}
	kinds := map[engine.TransferKind]int{}
	enginetest.TestEngine(t, build(t, extra), arr, enginetest.Options{
		Boundary: boundary,
		TransferTime: func(tr engine.Transfer) engine.Duration {
			kinds[tr.Kind]++
			return engine.Duration(50 + 10*tr.Blocks)
		},
	})
	if kinds[engine.TransferStore] == 0 || kinds[engine.TransferLoad] == 0 {
		t.Errorf("transfers %v: the CPU tier was not exercised", kinds)
	}
}

// A connector combination vLLM refuses, or that is not modelled, stays a named refusal.
func TestMultiConnectorRefusals(t *testing.T) {
	for _, c := range []struct{ name, extra, want string }{
		{"NIXL beside an offload tier without MultiConnector", producer + cpuTier, "MultiConnector"},
		{"children on a connector that has none", "kv_transfer: {connector: NixlConnector, kv_role: kv_both, kv_connector_extra_config: {connectors: [{kv_connector: NixlConnector, kv_role: kv_both}]}}\n", "connectors"},
		{"MultiConnector without the derived kv_offload", strings.Split(multiBlock(nixlFirst), "kv_offload")[0], "without kv_offload"},
		{"the flat name list this block once took", "kv_transfer: {connector: MultiConnector, kv_role: kv_both, connectors: [NixlConnector, OffloadingConnector]}\n" + cpuTier, "connectors"},
		{"a child without its kv_role", strings.Replace(multiBlock(nixlFirst), "{kv_connector: NixlConnector, kv_role: kv_both}", "{kv_connector: NixlConnector}", 1), "kv_role"},
		{"an offloading child that is not kv_both", strings.Replace(multiBlock(nixlFirst), "OffloadingConnector, kv_role: kv_both", "OffloadingConnector, kv_role: kv_producer", 1), "kv_both"},
		{"an engine_id on a child", strings.Replace(multiBlock(nixlFirst), "NixlConnector, kv_role", "NixlConnector, engine_id: x, kv_role", 1), "engine_id"},
		{"NIXL extra config", strings.Replace(multiBlock(nixlFirst), "{kv_connector: NixlConnector, kv_role: kv_both}", "{kv_connector: NixlConnector, kv_role: kv_both, kv_connector_extra_config: {cpu_bytes_to_use: 1}}", 1), "NIXL child"},
		{"NIXL backends naming MOONCAKE", strings.Replace(multiBlock(nixlFirst), "{kv_connector: NixlConnector, kv_role: kv_both}", "{kv_connector: NixlConnector, kv_role: kv_both, kv_connector_extra_config: {backends: [MOONCAKE]}}", 1), "backends"},
		{"cpu bytes missing on the child", strings.Replace(multiBlock(nixlFirst), "cpu_bytes_to_use: 819200", "block_size: 16", 1), "cpu_bytes_to_use"},
		{"cpu bytes stated twice", strings.Replace(multiBlock(nixlFirst), "bytes_per_block: 4096", "bytes_per_block: 4096, cpu_bytes: 1", 1), "once"},
		{"a child that is not modelled", multiBlock("NixlConnector, MooncakeConnector"), "MooncakeConnector"},
		{"the same child twice", multiBlock("NixlConnector, NixlConnector"), "OffloadingConnector"},
		{"no children listed", "kv_transfer: {connector: MultiConnector, kv_role: kv_both}\n" + derivedTier, "connectors"},
		{"three children", multiBlock("NixlConnector, OffloadingConnector, NixlPullConnector"), "connectors"},
	} {
		_, err := build(t, c.extra)()
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, want a refusal naming %q", c.name, err, c.want)
		}
	}
}

// A user hands this engine the MultiConnector config they hand vLLM: kv_transfer_config's
// kv_connector_extra_config.connectors, a list of child KVTransferConfig objects. Every connector
// the MultiConnector oracle runs on vLLM's real MultiConnector (oracle/scenarios/multiconnector) is
// taken verbatim, only its top-level key spelling (connector for kv_connector) changed, and must
// reach the children and order vLLM builds from it (multi_connector.py:308-330@3b3ffc97), each
// child under its own kv_role.
func TestMultiConnectorTakesVLLMsNestedChildConfigs(t *testing.T) {
	files, err := filepath.Glob("../../oracle/scenarios/multiconnector/*.json")
	if err != nil || len(files) == 0 {
		t.Fatalf("no oracle scenarios found: %v", err)
	}
	for _, f := range files {
		raw, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		var sc struct {
			Config struct {
				Connector map[string]any `json:"connector"`
			} `json:"config"`
		}
		if err := json.Unmarshal(raw, &sc); err != nil {
			t.Fatal(err)
		}
		conn := sc.Config.Connector
		kt := map[string]any{"connector": conn["name"], "kv_role": conn["kv_role"],
			"kv_connector_extra_config": conn["extra_config"]}
		if p, ok := conn["kv_load_failure_policy"]; ok {
			kt["kv_load_failure_policy"] = p
		}
		blk, _ := json.Marshal(kt) // JSON is YAML
		kids := conn["extra_config"].(map[string]any)["connectors"].([]any)
		t.Run(filepath.Base(f), func(t *testing.T) {
			e := mustEngine(t, "kv_transfer: "+string(blk)+"\n"+derivedTier)
			for i, k := range kids {
				c := k.(map[string]any)
				switch c["kv_connector"] {
				case "NixlConnector":
					if e.pd.child != i || string(e.pd.role) != c["kv_role"] {
						t.Errorf("NIXL child: index %d role %q, vLLM's config has index %d role %v", e.pd.child, e.pd.role, i, c["kv_role"])
					}
				case "OffloadingConnector":
					if e.off.child != i {
						t.Errorf("offloading child at index %d, vLLM's config has %d", e.off.child, i)
					}
				}
			}
		})
	}
}

// The NIXL child's own kv_role decides which leg it serves, as its KVTransferConfig does in vLLM, not
// the wrapper's: a kv_consumer child under a kv_both wrapper cannot take a disaggregated prefill.
func TestMultiConnectorNIXLChildKeepsItsOwnRole(t *testing.T) {
	blk := strings.Replace(multiBlock(nixlFirst), "{kv_connector: NixlConnector, kv_role: kv_both}", "{kv_connector: NixlConnector, kv_role: kv_consumer}", 1)
	e := mustEngine(t, blk)
	r := req("a", 80, 6)
	r.RemoteDecode, r.MaxOutputTokens = true, 1
	if err := e.Add(r, 0); err == nil || !strings.Contains(err.Error(), "kv_producer") {
		t.Fatalf("a prefill leg on a kv_consumer NIXL child: %v, want a refusal naming kv_producer", err)
	}
}

// A MultiConnector is a KV consumer when one of its children is: its own kv_role is not passed on,
// so only its children's count (KVTransferConfig._connector_roles, vllm/config/kv_transfer.py:151-168
// @3b3ffc97). The offloading child is kv_both, so with async scheduling the scheduler defers
// freeing a finished request's blocks (defer_block_free, vllm/v1/core/sched/scheduler.py:208-216)
// even when the wrapper and the NIXL child are kv_producer. The fuzz case that found it:
// mfuzz-40030 (seed 40030 of oracle/gen_multiconnector_fuzz.py), step 1.
func TestMultiConnectorConsumerRoleIsItsChildrens(t *testing.T) {
	for _, order := range []string{nixlFirst, offloadFirst} {
		for _, async := range []bool{true, false} {
			blk := strings.Replace(multiBlock(order), "{kv_connector: NixlConnector, kv_role: kv_both}",
				"{kv_connector: NixlConnector, kv_role: kv_producer}", 1)
			blk = strings.Replace(blk, "connector: MultiConnector, kv_role: kv_both", "connector: MultiConnector, kv_role: kv_producer", 1)
			if async {
				blk += "async_scheduling: true\n"
			}
			if got := mustEngine(t, blk).s.DefersBlockFree(); got != async {
				t.Errorf("%s, async scheduling %t: defer_block_free %t, want %t", order, async, got, async)
			}
		}
	}
}
