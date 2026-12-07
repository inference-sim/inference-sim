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
