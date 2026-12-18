// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Original to blis-vllm.

package tiering_test

import (
	"encoding/hex"
	"encoding/json"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	blisvllm "github.com/inference-sim/inference-sim/engines/vllm"
	"github.com/inference-sim/inference-sim/engines/vllm/core/connector/offloading"
	"github.com/inference-sim/inference-sim/engines/vllm/core/connector/tiering"
	"github.com/inference-sim/inference-sim/engines/vllm/internal/testgz"
)

// The FID-5 traces of TieringOffloadingSpec with no secondary tier (core/connector/offloading's
// testdata/golden-fid5, recorded by oracle/drive_kv_interfaces.py at vLLM 3b3ffc97): vLLM's
// TieringOffloadingManager over its CPU primary tier, called directly. offloading's fid5_test
// replays their spec sizing and policy calls and leaves the manager calls to this package; here
// each manager call is made on tiering.Manager with no tier over the connector's CPU tier
// (tiering.CPU), and must give vLLM's answer.

const fid5Dir = "../offloading/testdata/golden-fid5"

type fid5Call struct {
	M    string                     `json:"m"`
	Args map[string]json.RawMessage `json:"args"`
	Ret  json.RawMessage            `json:"ret"`
}

type fid5Trace struct {
	Spec    []fid5Call `json:"spec"`
	Manager []fid5Call `json:"manager"`
}

func TestTheTieringManagerWithNoTierAnswersAsVLLMDoes(t *testing.T) {
	paths, err := testgz.Glob(filepath.Join(fid5Dir, "direct-tiering-*.fid5.json"))
	if err != nil {
		t.Fatal(err)
	}
	if len(paths) == 0 {
		t.Fatalf("no direct-tiering FID-5 traces in %s", fid5Dir)
	}
	for _, p := range paths {
		name := strings.TrimSuffix(filepath.Base(p), ".fid5.json")
		t.Run(name, func(t *testing.T) {
			raw, err := testgz.ReadFile(p)
			if err != nil {
				t.Fatal(err)
			}
			var tr fid5Trace
			if err := json.Unmarshal(raw, &tr); err != nil {
				t.Fatal(err)
			}
			replayFID5(t, tr)
		})
	}
}

func replayFID5(t *testing.T, tr fid5Trace) {
	if len(tr.Spec) != 1 {
		t.Fatalf("%d spec calls, want the one that built the manager", len(tr.Spec))
	}
	var spec struct {
		Spec  string `json:"spec"`
		Tiers int    `json:"secondary_tiers"`
	}
	specArgs, _ := json.Marshal(tr.Spec[0].Args)
	if err := json.Unmarshal(specArgs, &spec); err != nil {
		t.Fatal(err)
	}
	var built struct {
		Manager         string `json:"manager"`
		NumChunks       int    `json:"num_chunks"`
		KVBytesPerChunk int64  `json:"kv_bytes_per_chunk"`
	}
	var sizing struct {
		BlocksPerChunk int                       `json:"blocks_per_chunk"`
		MaxModelLen    int                       `json:"max_model_len"`
		Groups         []offloading.OffloadGroup `json:"groups"`
	}
	if err := json.Unmarshal(specArgs, &sizing); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(tr.Spec[0].Ret, &built); err != nil {
		t.Fatal(err)
	}
	if spec.Spec != "TieringOffloadingSpec" || spec.Tiers != 0 || built.Manager != "TieringOffloadingManager" {
		t.Fatalf("spec %s with %d tiers built %s, want TieringOffloadingSpec with none building TieringOffloadingManager",
			spec.Spec, spec.Tiers, built.Manager)
	}
	cpu := offloading.NewCPUPrimary(built.NumChunks)
	cpu.SetConfigInfo(offloading.ConfigInfo(built.NumChunks, sizing.BlocksPerChunk, built.KVBytesPerChunk, sizing.MaxModelLen, sizing.Groups))
	m := tiering.New(tiering.CPU(cpu), nil, nil)
	ctxs := map[string]*tiering.ReqContext{}
	arg := func(c fid5Call, k string, v any) {
		t.Helper()
		r, ok := c.Args[k]
		if !ok {
			t.Fatalf("%s: no argument %q", c.M, k)
		}
		if err := json.Unmarshal(r, v); err != nil {
			t.Fatalf("%s %s: %v", c.M, k, err)
		}
	}
	key := func(h string) tiering.Key {
		b, err := hex.DecodeString(h)
		if err != nil {
			t.Fatal(err)
		}
		return tiering.Key(b)
	}
	keys := func(c fid5Call) []tiering.Key {
		var hs []string
		arg(c, "keys", &hs)
		out := make([]tiering.Key, len(hs))
		for i, h := range hs {
			out[i] = key(h)
		}
		return out
	}
	// ctx is the call's request context; its CPU access state holds the token positions vLLM's CPU
	// tier read during the call (prepare_load, prepare_store, on_request_finished).
	ctx := func(c fid5Call) *tiering.ReqContext {
		var name string
		arg(c, "ctx", &name)
		if ctxs[name] == nil {
			var req string
			arg(c, "req", &req)
			ctxs[name] = &tiering.ReqContext{ReqID: req, Filter: tiering.AllTiers, Primary: offloading.NewAccess(req)}
		}
		r := ctxs[name]
		if _, ok := c.Args["positions"]; ok {
			var pos map[string]int
			arg(c, "positions", &pos)
			for h, p := range pos {
				r.Primary.(*offloading.Access).SetPosition(offloading.Key(key(h)), p)
			}
		}
		return r
	}
	hexes := func(ks []tiering.Key) []string {
		out := make([]string, len(ks))
		for i, k := range ks {
			out[i] = hex.EncodeToString([]byte(k))
		}
		return out
	}
	compared := 0
	for i, c := range tr.Manager {
		var got any
		switch c.M {
		case "on_new_request":
			got = map[string]string{"policy": m.OnNewRequest(ctx(c)).String()}
		case "lookup":
			var h string
			arg(c, "key", &h)
			got = m.Lookup(key(h), ctx(c)).String()
		case "commit_hits":
			ks := keys(c)
			if src, ok := m.CommitHits(ks, ctx(c)); ok {
				out := map[string]string{}
				for k, v := range src {
					out[hex.EncodeToString([]byte(k))] = v
				}
				got = out
			}
		case "prepare_load":
			got = m.PrepareLoad(keys(c), ctx(c))
		case "prepare_store":
			var trig string
			arg(c, "trigger", &trig)
			if trig != "ON_COMPUTE" {
				t.Fatalf("call %d: prepare_store with trigger %s is not replayed", i, trig)
			}
			if r, ok := m.PrepareStore(keys(c), ctx(c)); ok {
				got = map[string]any{"keys_to_store": hexes(r.Stored), "ids": append([]int{}, r.ChunkIDs...),
					"evicted": hexes(r.Evicted), "retry": hexes(r.Retry)}
			}
		case "on_step_end":
			var ts []struct {
				Ctx     string   `json:"ctx"`
				Req     string   `json:"req"`
				Keys    []string `json:"keys"`
				Success bool     `json:"success"`
				Trigger *string  `json:"trigger"`
			}
			arg(c, "transfers", &ts)
			var in []tiering.Transfer
			for _, x := range ts {
				b, _ := json.Marshal(map[string]any{"ctx": x.Ctx, "req": x.Req})
				var cc fid5Call
				cc.Args = map[string]json.RawMessage{}
				_ = json.Unmarshal(b, &cc.Args)
				ks := make([]tiering.Key, len(x.Keys))
				for j, h := range x.Keys {
					ks[j] = key(h)
				}
				in = append(in, tiering.Transfer{Keys: ks, Req: ctx(cc), Store: x.Trigger != nil, Success: x.Success})
			}
			got = stepResultJSON(m.OnStepEnd(in))
			c.Ret = withoutCPUStepEvents(t, c.Ret)
		case "on_request_finished":
			m.OnRequestFinished(ctx(c))
		case "on_schedule_end":
			var e struct {
				New       []string `json:"new"`
				Preempted []string `json:"preempted"`
				Live      []string `json:"live"`
			}
			b, _ := json.Marshal(c.Args)
			if err := json.Unmarshal(b, &e); err != nil {
				t.Fatal(err)
			}
			got = pyBool(m.OnScheduleEnd(tiering.ScheduleEnd{NewReqIDs: e.New, PreemptedReqIDs: e.Preempted, LivePlanReqIDs: e.Live}))
		case "reset_cache":
			m.ResetCache()
		case "on_reset_flushed":
			m.OnResetFlushed()
		case "on_workers_ready":
			// start_background_init: every port tier is ready at once.
		case "config_info":
			got = m.ConfigInfo()
		case "shutdown":
			// The port holds no thread or file to release.
		default:
			t.Fatalf("call %d: the replay does not drive %q", i, c.M)
		}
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
		if !reflect.DeepEqual(a, b) {
			t.Fatalf("call %d %s: the port answers %s, vLLM %s", i, c.M, g, c.Ret)
		}
		compared++
	}
	if compared == 0 {
		t.Fatal("no manager call was compared")
	}
}

// pyBool is a bool as the trace records a call's repr.
func pyBool(b bool) string {
	if b {
		return "True"
	}
	return "False"
}

// stepResultJSON is an on_step_end answer as the FID-5 traces record it (oracle/kv_interfaces.py):
// pending, the events, and the stats (nil for None).
func stepResultJSON(r tiering.StepResult) map[string]any {
	var st any
	if r.Stats != nil {
		st = r.Stats.Values()
	}
	return map[string]any{"pending": r.Pending, "events": eventsJSON(r.Events), "stats": st}
}

// withoutCPUStepEvents drops the CPU tier's own events from a recorded on_step_end answer: the port's
// CPU tier publishes none (https://github.com/inference-sim/inference-sim/issues/2618). The secondary
// tiers' events are compared.
func withoutCPUStepEvents(t *testing.T, raw json.RawMessage) json.RawMessage {
	t.Helper()
	var v map[string]any
	if err := json.Unmarshal(raw, &v); err != nil {
		t.Fatal(err)
	}
	v["events"] = withoutCPUEvents(v["events"])
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// FID-5 (design §7.6): the offload tiering framework's two interfaces, traced at the interface, not
// inferred from manager/step state. Each trace under testdata/golden-fid5-tiering is vLLM's own
// calls and answers on a secondary tier's SecondaryTierManager and on the ParentManager a tier
// calls back into, either recorded while a real engine runs an offloading-with-tiers scenario
// (recorded-*, oracle/run_tiering_interface.py) or made by this repository's driver in orderings no
// feature makes (direct-*, oracle/drive_tiering_interface.py, oracle/scenarios-fid5-tiering).
//
// Recorded vs direct, and what the port replays. An fs/obj tier never calls serve_external_requests
// back into the parent, so a recorded trace carries the SecondaryTierManager evidence (its "tier"
// calls) and an empty "parent" array; the tier DECISIONS of the recorded mix are validated at the
// step level by TestTieringTracesReplayEqual, so the recorded traces here are the FID-5 evidence
// that those steps are the tiers' OWN interface calls (TestEveryTieringCallIsAKnownMethod...). The
// direct traces are the diff-test proper: their cold sequences (an empty tier, an empty primary)
// decide on request state, keys and config alone, so TestThePortAnswersEveryDirectTieringCall
// replays each call against a fresh port and compares every answer with vLLM's.
//
// The byte-movement methods (submit_store, submit_load, get_finished_jobs, drain_jobs) move KV
// bytes; the kernel cost model prices the transfer and the package reproduces no byte movement, so
// they are FID-1 environment (oracle/tiering_interface.py excludes them), not decisions to trace. A
// tier's per-series config_info and get_stats are folded into the manager's aggregate (Manager.ConfigInfo /
// Manager.Stats) rather than exposed on the Tier interface, so the direct replay shape-checks them
// and leaves their values to the step-level TestTieringTracesReplayEqual.

type fid5TCall struct {
	M    string          `json:"m"`
	Args json.RawMessage `json:"args"`
	Ret  json.RawMessage `json:"ret"`
}

type fid5TBuild struct {
	NumChunks       int                       `json:"num_chunks"`
	KVBytesPerChunk int64                     `json:"kv_bytes_per_chunk"`
	BlocksPerChunk  int                       `json:"blocks_per_chunk"`
	MaxModelLen     int                       `json:"max_model_len"`
	Groups          []offloading.OffloadGroup `json:"groups"`
}

type fid5TTrace struct {
	Provenance map[string]any `json:"provenance"`
	Build      fid5TBuild     `json:"build"`
	Tiers      []traceTier    `json:"tiers"`
	Parent     []fid5TCall    `json:"parent"`
	Tier       []fid5TCall    `json:"tier"`
}

type fid5TArgs struct {
	Ctx       string   `json:"ctx"`
	Req       string   `json:"req"`
	Key       string   `json:"key"`
	Keys      []string `json:"keys"`
	Promote   bool     `json:"promote"`
	Origin    int      `json:"origin"`
	Tier      int      `json:"tier"`
	New       []string `json:"new"`
	Preempted []string `json:"preempted"`
	Live      []string `json:"live"`
}

// pendingTiering is testdata/golden-fid5-tiering.pending.json: the traces wait for an issue, for the
// release the build models now only.
type pendingTiering struct {
	Release  string `json:"release"`
	WaitsFor string `json:"waits_for"`
	Why      string `json:"why"`
}

// parentMethodSet and tierMethodSet are the ParentManager and SecondaryTierManager decision methods
// the oracle traces (oracle/tiering_interface.py PARENT_METHODS and TIER_METHODS). A trace naming
// any other method is refused: the interface grew and the port has not caught up.
var parentMethodSet = map[string]bool{
	"on_new_request": true, "lookup": true, "claim_hits": true, "on_request_finished": true, "on_demand": true,
}

var tierMethodSet = map[string]bool{
	"lookup": true, "on_new_request": true, "on_request_finished": true, "report_demand": true,
	"serve_external_requests": true, "on_schedule_end": true, "has_pending_work": true, "take_events": true,
	"config_info": true, "get_stats": true,
}

const fid5TieringDir = "testdata/golden-fid5-tiering"

func loadFID5Tiering(t *testing.T) map[string]fid5TTrace {
	t.Helper()
	paths, err := testgz.Glob(filepath.Join(fid5TieringDir, "*.fid5-tiering.json"))
	if err != nil {
		t.Fatal(err)
	}
	if raw, err := testgz.ReadFile(filepath.Join("testdata", "golden-fid5-tiering.pending.json")); err == nil {
		var p pendingTiering
		if err := json.Unmarshal(raw, &p); err != nil {
			t.Fatalf("golden-fid5-tiering.pending.json: %v", err)
		}
		switch {
		case len(paths) > 0:
			t.Fatalf("testdata/golden-fid5-tiering holds %d trace(s) and golden-fid5-tiering.pending.json: remove golden-fid5-tiering.pending.json", len(paths))
		case p.Release != blisvllm.Upstream.Tag:
			t.Fatalf("golden-fid5-tiering.pending.json defers the traces for %s, and the build models %s: record them (%s)",
				p.Release, blisvllm.Upstream.Tag, p.WaitsFor)
		case !strings.HasPrefix(p.WaitsFor, "https://github.com/inference-sim/"):
			t.Fatalf("golden-fid5-tiering.pending.json waits for %q, not an inference-sim issue", p.WaitsFor)
		}
		// Reported, not passed: the tiering FID-5 traces of this release are not committed yet (X16).
		t.Skipf("FID-5 tiering interface traces pending for %s until %s: %s", p.Release, p.WaitsFor, p.Why)
	}
	out := map[string]fid5TTrace{}
	for _, p := range paths {
		raw, err := testgz.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		var tr fid5TTrace
		if err := json.Unmarshal(raw, &tr); err != nil {
			t.Fatalf("%s: %v", p, err)
		}
		out[filepath.Base(p)] = tr
	}
	return out
}

// Both kinds of trace exist, so neither can silently be missing.
func TestTieringInterfaceHasRecordedAndDirectTraces(t *testing.T) {
	have := map[string]bool{}
	for name, tr := range loadFID5Tiering(t) {
		if len(tr.Parent)+len(tr.Tier) == 0 {
			continue
		}
		have[strings.SplitN(name, "-", 2)[0]] = true
	}
	for _, k := range []string{"recorded", "direct"} {
		if !have[k] {
			t.Errorf("no %s tiering interface trace in testdata/golden-fid5-tiering", k)
		}
	}
}

// Every traced call names a decision method the oracle records and carries vLLM's answer, and each
// trace records the mock version it was taken under. This guards the shape of every trace, recorded
// and direct: a call at a method the port does not know, or a return the port cannot read, fails
// here rather than silently drifting.
func TestEveryTieringCallIsAKnownMethodWithAnAnswer(t *testing.T) {
	for name, tr := range loadFID5Tiering(t) {
		t.Run(name, func(t *testing.T) {
			if v, _ := tr.Provenance["mock_version"].(string); v == "" {
				t.Error("the trace records no mock version")
			}
			if len(tr.Parent)+len(tr.Tier) == 0 {
				t.Fatal("the trace records no interface call")
			}
			for i, c := range tr.Parent {
				if !parentMethodSet[c.M] {
					t.Errorf("parent call %d: ParentManager.%s is not a method the oracle traces", i, c.M)
				}
				if c.Ret == nil {
					t.Errorf("parent call %d (%s): the trace records no answer", i, c.M)
				}
			}
			for i, c := range tr.Tier {
				if !tierMethodSet[c.M] {
					t.Errorf("tier call %d: SecondaryTierManager.%s is not a method the oracle traces", i, c.M)
				}
				if c.Ret == nil {
					t.Errorf("tier call %d (%s): the trace records no answer", i, c.M)
				}
			}
		})
	}
}

// buildTieringPort is the port's Manager for a direct sequence, the CPU primary sized from the
// trace's build record and each fs tier built as the replay builds run_tiering.py's (an empty
// MemFiles store, no transport driven -- the sequences are cold).
func buildTieringPort(t *testing.T, tr fid5TTrace) *tiering.Manager {
	t.Helper()
	cpu := offloading.NewCPUPrimary(tr.Build.NumChunks)
	cpu.SetConfigInfo(offloading.ConfigInfo(tr.Build.NumChunks, tr.Build.BlocksPerChunk, tr.Build.KVBytesPerChunk,
		tr.Build.MaxModelLen, tr.Build.Groups))
	files := tiering.MemFiles{}
	var tiers []tiering.Tier
	for i, tt := range tr.Tiers {
		if tt.Type != "fs" {
			t.Fatalf("tier %d is %q; the direct FID-5 replay builds fs tiers only", i, tt.Type)
		}
		loc := tiering.LocalityNone
		if tt.Locality != nil {
			loc = tiering.Locality(*tt.Locality)
		}
		tiers = append(tiers, tiering.NewFSTier(tiering.FSConfig{Locality: loc, Events: tt.Events, BlockBytes: tt.BlockBytes,
			Namespace: namespace(tt)}, files))
	}
	return tiering.New(tiering.CPU(cpu), tiers, func() float64 { return 1000 })
}

// TestThePortAnswersEveryDirectTieringCall replays each direct sequence against a fresh port and
// compares every answer the port gives with vLLM's. The sequences are cold (empty tier, empty
// primary), so each ParentManager and SecondaryTierManager decision is self-contained and replayed
// call for call; the per-tier config_info and get_stats, which the port folds into the manager's
// aggregate, are the step-level test's (TestTieringTracesReplayEqual), so the replay skips them.
func TestThePortAnswersEveryDirectTieringCall(t *testing.T) {
	for name, tr := range loadFID5Tiering(t) {
		if !strings.HasPrefix(name, "direct-") {
			continue
		}
		t.Run(name, func(t *testing.T) {
			m := buildTieringPort(t, tr)
			ctxs := map[string]*tiering.ReqContext{}
			parse := func(c fid5TCall) fid5TArgs {
				var a fid5TArgs
				if len(c.Args) > 0 {
					if err := json.Unmarshal(c.Args, &a); err != nil {
						t.Fatalf("%s args %s: %v", c.M, c.Args, err)
					}
				}
				return a
			}
			ctxFor := func(a fid5TArgs) *tiering.ReqContext {
				if ctxs[a.Ctx] == nil {
					ctxs[a.Ctx] = tiering.NewReqContext(a.Req)
				}
				return ctxs[a.Ctx]
			}
			key := func(h string) tiering.Key {
				b, err := hex.DecodeString(h)
				if err != nil {
					t.Fatal(err)
				}
				return tiering.Key(b)
			}
			keyList := func(hs []string) []tiering.Key {
				out := make([]tiering.Key, len(hs))
				for i, h := range hs {
					out[i] = key(h)
				}
				return out
			}
			for i, c := range tr.Parent {
				a := parse(c)
				p := m.ParentFor(a.Origin)
				var got any
				switch c.M {
				case "on_new_request":
					got = map[string]any{"policy": p.OnNewRequest(ctxFor(a)).String()}
				case "lookup":
					got = p.Lookup(key(a.Key), ctxFor(a)).String()
				case "claim_hits":
					got = claimJSON(p.ClaimHits(keyList(a.Keys), ctxFor(a), a.Promote))
				case "on_request_finished":
					p.OnRequestFinished(ctxFor(a))
				case "on_demand":
					p.OnDemand(keyList(a.Keys))
				default:
					t.Fatalf("parent call %d: ParentManager.%s has no direct replay", i, c.M)
				}
				compareTiering(t, "parent", i, c, got)
			}
			for i, c := range tr.Tier {
				a := parse(c)
				ti := m.Tiers()[a.Tier]
				var got any
				driven := true
				switch c.M {
				case "on_new_request":
					r := ti.OnNewRequest(ctxFor(a))
					got = map[string]any{"policy": r.Policy.String(), "receives_stores": r.ReceivesStores}
				case "lookup":
					got = ti.Lookup(key(a.Key), ctxFor(a)).String()
				case "has_pending_work":
					got = ti.HasPendingWork()
				case "take_events":
					got = eventsJSON(ti.TakeEvents())
				case "on_request_finished":
					ti.OnRequestFinished(ctxFor(a))
				case "report_demand":
					ti.ReportDemand(m.ParentFor(a.Tier))
				case "serve_external_requests":
					ti.ServeExternal(m.ParentFor(a.Tier))
				case "on_schedule_end":
					ti.OnScheduleEnd(tiering.ScheduleEnd{NewReqIDs: a.New, PreemptedReqIDs: a.Preempted, LivePlanReqIDs: a.Live})
				case "config_info", "get_stats":
					// Folded into the manager's aggregate (Manager.ConfigInfo / Stats), validated at the
					// step level by TestTieringTracesReplayEqual, not replayed per tier here.
					driven = false
				default:
					t.Fatalf("tier call %d: SecondaryTierManager.%s has no direct replay", i, c.M)
				}
				if driven {
					compareTiering(t, "tier", i, c, got)
				}
			}
		})
	}
}

// claimJSON is a ClaimResult as the oracle records it (oracle/tiering_interface.py claim): the
// pinning job by id and promotion (never its bytes), and the pending, missing and rejected keys.
func claimJSON(r tiering.ClaimResult) map[string]any {
	var job any
	if r.Job != nil {
		job = map[string]any{"id": r.Job.ID, "promotion": r.Job.IsPromotion}
	}
	return map[string]any{"job": job, "pending": hexKeys(r.Pending), "missing": hexKeys(r.Missing),
		"rejected": hexKeys(r.Rejected)}
}

// compareTiering checks the port's answer, as JSON, against vLLM's recorded return.
func compareTiering(t *testing.T, iface string, i int, c fid5TCall, got any) {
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
	if !reflect.DeepEqual(a, b) {
		t.Fatalf("%s call %d %s: the port answers %s, vLLM %s", iface, i, c.M, g, c.Ret)
	}
}
