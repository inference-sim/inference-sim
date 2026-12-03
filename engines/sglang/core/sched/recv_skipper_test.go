// Original to blis-sglang.

package sched

import (
	"encoding/json"
	"os"
	"reflect"
	"testing"
)

// --scheduler-recv-interval N above 1 lets the scheduler poll for new requests only when the recv skipper
// sums N (scheduler_components/recv_skipper.py@c4af57ff): a decode iteration adds 1, an extend or mixed
// iteration adds 1000, so a decode-only stretch polls every N-th iteration and an extend is followed by a
// poll at once. The rules are the source's, stated as laws of the mode sequence.

func recvModes(t *testing.T, interval int, arrivals []string, steps int) []Mode {
	t.Helper()
	cfg := baseConfig(t)
	cfg.EnableOverlap = false
	cfg.MaxTotalNumTokens, cfg.MaxReqLen, cfg.MaxReqInputLen = 8192, 4000, 3900
	cfg.SchedulerRecvInterval = interval
	s, err := build(cfg, 13)
	if err != nil {
		t.Fatal(err)
	}
	var modes []Mode
	for i := 0; i < steps; i++ {
		var arr []Arrival
		if i < len(arrivals) && arrivals[i] != "" {
			arr = []Arrival{{RID: arrivals[i], Prompt: []int64{1, 2, 3, int64(10 + i)}, MaxNewTokens: 100, IgnoreEOS: true}}
		}
		rec := mustStep(t, s, arr...)
		if len(rec.Forwards) == 0 {
			modes = append(modes, "-")
			continue
		}
		modes = append(modes, rec.Forwards[0].Mode)
	}
	return modes
}

func TestRecvIntervalOneAdmitsAnArrivalDuringDecodeAtOnce(t *testing.T) {
	got := recvModes(t, 1, []string{"a", "", "b"}, 4)
	want := []Mode{Extend, Decode, Extend, Decode}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("modes %v, want %v", got, want)
	}
}

// An arrival during a decode-only stretch waits for the N-th iteration.
func TestRecvIntervalHoldsAnArrivalForNDecodeIterations(t *testing.T) {
	got := recvModes(t, 3, []string{"a", "", "b"}, 6)
	want := []Mode{Extend, Decode, Decode, Decode, Extend, Decode}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("modes %v, want %v", got, want)
	}
}

// After an extend the poll comes at once: a second arrival right behind the first is not held.
func TestRecvIntervalPollsAtOnceAfterAnExtend(t *testing.T) {
	got := recvModes(t, 30, []string{"a", "b"}, 3)
	want := []Mode{Extend, Extend, Decode}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("modes %v, want %v", got, want)
	}
}

// An idle scheduler spins, so a request that arrives to nothing is received at once, not after N loops.
func TestRecvIntervalReceivesAtOnceWhenIdle(t *testing.T) {
	got := recvModes(t, 30, []string{"", "", "a"}, 3)
	want := []Mode{"-", "-", Extend}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("modes %v, want %v", got, want)
	}
}

// The committed trace that is the field's evidence (fields/status.json) is the sequence the port produces.
func TestRecvIntervalTraceIsWhatThePortProduces(t *testing.T) {
	raw, err := os.ReadFile("testdata/golden-recv/recv-interval.trace.json")
	if err != nil {
		t.Fatal(err)
	}
	var tr struct {
		ServerArgs map[string]int `json:"server_args"`
		Arrivals   []string       `json:"arrivals"`
		Modes      []Mode         `json:"modes"`
	}
	if err := json.Unmarshal(raw, &tr); err != nil {
		t.Fatal(err)
	}
	got := recvModes(t, tr.ServerArgs["scheduler_recv_interval"], tr.Arrivals, len(tr.Modes))
	if !reflect.DeepEqual(got, tr.Modes) {
		t.Fatalf("the committed trace has %v, the port produces %v", tr.Modes, got)
	}
}
