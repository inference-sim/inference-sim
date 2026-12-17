// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

package hisparse

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"testing"
)

// This is a STATE-TRAJECTORY INTERFACE ORACLE, not a method-level port. The golden under
// testdata/golden-direct is produced by oracle/drive_hisparse.py, which drives the REAL vLLM
// HiSparseCoordinator and its three managers directly on CPU (bypassing VllmConfig/Scheduler, which
// refuse HiSparse on CPU) and records, per op, the coordinator-visible state. This test replays the
// SAME op sequence against the Go Coordinator and asserts the per-op state matches — so a green run
// means the Go model reproduces the real coordinator's observable decisions.
//
// Compared surface (oracle/drive_hisparse.py documents why): host_usage, the in-flight and
// planned-this-step transfers [id, dir, host_block_id, req, page], cumulative host-to-device bytes,
// per-request hot-buffer leases, and per-page residency. Deliberately not compared: resident block
// ids (the GPU pool's allocation, not this model's decision) and hot_required (precursor bookkeeping
// with no observable transfer consequence).

type goldenTrace struct {
	Config struct {
		BlockSize             int   `json:"block_size"`
		NumBlocks             int   `json:"num_blocks"`
		HiSparseHostNumBlocks int   `json:"hisparse_host_num_blocks"`
		PageBytes             int64 `json:"page_bytes"`
		Watermark             int   `json:"watermark"`
	} `json:"config"`
	Steps []struct {
		Op      string         `json:"op"`
		Detail  map[string]any `json:"detail"`
		State   map[string]any `json:"state"`
		Reused  [][]any        `json:"reused"`
		Capture *struct {
			Upfront      int  `json:"upfront"`
			Available    int  `json:"available"`
			Reclaimable  int  `json:"reclaimable"`
			EffShortfall int  `json:"eff_shortfall"`
			Result       bool `json:"result"`
		} `json:"capture"`
	} `json:"steps"`
	Drive struct {
		Traceback string `json:"traceback"`
	} `json:"drive"`
}

// goState builds the comparison surface from a Snapshot as the same JSON shape drive_hisparse.py
// emits: pending/planned as [id, dir, host, req, page] arrays, residency keyed by page string.
func goState(s Snapshot) map[string]any {
	rows := func(ts []TransferView) []any {
		out := make([]any, 0, len(ts))
		for _, t := range ts {
			out = append(out, []any{t.ID, t.Dir, t.HostID, t.Req, t.Page})
		}
		return out
	}
	leases := map[string]any{}
	for r, n := range s.HotLeases {
		leases[r] = n
	}
	residency := map[string]any{}
	for req, pages := range s.Residency {
		m := map[string]any{}
		for p, st := range pages {
			m[fmt.Sprintf("%d", p)] = st
		}
		residency[req] = m
	}
	return map[string]any{
		"host_usage": round9(s.HostUsage),
		"pending":    rows(s.Pending),
		"planned":    rows(s.Planned),
		"h2d_bytes":  int(s.H2DBytes),
		"hot_leases": leases,
		"residency":  residency,
	}
}

func round9(f float64) float64 { return math.Round(f*1e9) / 1e9 }

// normalize round-trips a value through JSON so an int produced in Go compares equal to the number
// the golden was parsed to (float64), and key order never matters.
func normalize(t *testing.T, v any) any {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	var out any
	if err := json.Unmarshal(b, &out); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	return out
}

// replay drives the golden's op sequence against a fresh Go Coordinator, taking a Snapshot after
// each op (the "init" op snapshots the empty initial state), and returns the per-op Go states. For a
// try_hot op it feeds HotBuffer.Lease the inputs vLLM's try_preallocate_hot decided on (captured in
// the golden) and asserts the same admit/refuse, then — mirroring vLLM, which runs update_residency
// on a successful admission — releases the request's clean resident pages.
func replay(t *testing.T, g goldenTrace) []map[string]any {
	t.Helper()
	c := NewCoordinatorBlocks(g.Config.HiSparseHostNumBlocks, g.Config.PageBytes, g.Config.NumBlocks, g.Config.Watermark)
	computed := map[string]int{} // request -> computed tokens so far
	states := make([]map[string]any, 0, len(g.Steps))
	for i, step := range g.Steps {
		switch step.Op {
		case "init":
			// no action; snapshot the initial state
		case "prefill":
			req := step.Detail["req"].(string)
			tokens := int(step.Detail["tokens"].(float64))
			start := computed[req] / g.Config.BlockSize
			computed[req] += tokens
			end := computed[req] / g.Config.BlockSize // full pages only (vLLM: num_computed // block_size)
			for p := start; p < end; p++ {
				c.SealPage(req, p)
				c.PlanWriteBack(req, p)
			}
		case "complete":
			for _, j := range c.transfers.Inflight() {
				c.CompleteTransfer(j.ID)
			}
		case "try_hot":
			req := step.Detail["req"].(string)
			capt := step.Capture
			if capt == nil {
				t.Fatalf("step %d try_hot has no capture", i)
			}
			ok := c.TryPreallocateHot(req, capt.Upfront, capt.Available, capt.Reclaimable, capt.EffShortfall)
			if ok != capt.Result {
				t.Fatalf("step %d try_hot(%s up=%d avail=%d recl=%d short=%d): Go admitted=%v, vLLM=%v",
					i, req, capt.Upfront, capt.Available, capt.Reclaimable, capt.EffShortfall, ok, capt.Result)
			}
			if ok {
				// vLLM's update_residency releases exactly the clean resident blocks it counted
				// reclaimable; the hot region (the tail pages the hot buffer backs) stays resident
				// (non-reclaimable). So release the first `reclaimable` pages and keep the rest.
				pages := make([]int, 0, capt.Reclaimable)
				for p := 0; p < capt.Reclaimable; p++ {
					pages = append(pages, p)
				}
				c.UpdateResidency(req, pages)
			}
		case "step":
			// no new tokens; residency/transfer progress only
		default:
			t.Fatalf("unknown op %q", step.Op)
		}
		// Replay the block-reuse events vLLM recorded this step: each closes a cold page's revive
		// window (Coordinator.ReuseBlock), so a later read of it must restore rather than revive.
		for _, ru := range step.Reused {
			if len(ru) == 2 {
				c.ReuseBlock(ru[0].(string), int(ru[1].(float64)))
			}
		}
		states = append(states, goState(c.Snapshot()))
	}
	return states
}

func TestHiSparseAgainstVLLM(t *testing.T) {
	dir := filepath.Join("testdata", "golden-direct")
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Skipf("no golden-direct dir yet (%v); bootstrap it from the oracle CI run", err)
	}
	var files []string
	for _, e := range entries {
		if filepath.Ext(e.Name()) == ".json" {
			files = append(files, e.Name())
		}
	}
	sort.Strings(files)
	if len(files) == 0 {
		t.Skip("golden-direct dir is empty; bootstrap it from the oracle CI run")
	}
	for _, name := range files {
		t.Run(name, func(t *testing.T) {
			var g goldenTrace
			b, err := os.ReadFile(filepath.Join(dir, name))
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(b, &g); err != nil {
				t.Fatal(err)
			}
			if g.Drive.Traceback != "" {
				t.Fatalf("golden %s recorded a drive traceback (the vLLM drive failed):\n%s", name, g.Drive.Traceback)
			}
			got := replay(t, g)
			if len(got) != len(g.Steps) {
				t.Fatalf("replayed %d states, golden has %d steps", len(got), len(g.Steps))
			}
			for i, step := range g.Steps {
				want := normalize(t, step.State)
				have := normalize(t, got[i])
				if !reflect.DeepEqual(want, have) {
					wb, _ := json.MarshalIndent(want, "", " ")
					hb, _ := json.MarshalIndent(have, "", " ")
					t.Fatalf("step %d (op %q) diverged.\n--- vLLM (golden) ---\n%s\n--- Go model ---\n%s", i, step.Op, wb, hb)
				}
			}
		})
	}
}
