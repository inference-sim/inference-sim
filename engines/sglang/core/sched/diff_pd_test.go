// Original to blis-sglang.

package sched

import (
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/sglang/core/cache"
	"github.com/inference-sim/inference-sim/engines/sglang/core/disagg"
	"github.com/inference-sim/inference-sim/engines/sglang/internal/testgz"
)

// The P/D replay (T2/T4, FID-4): the scenario's requests arrive at the rounds it names, the prefill
// node and the decode node run in lock-step rounds over the scenario backend, and every round of each
// equals the iteration of SGLang's own Scheduler that oracle/run_pd.py recorded: the forward passes,
// the requests that finished, the state the loop left (the scheduler's and the P/D queues'), the KV
// sends, the destinations and the polls. The traces are in ../disagg/testdata/golden-pd, one per
// scenario of oracle/scenarios-pd.

const (
	PDGoldenDir   = "../disagg/testdata/golden-pd"
	PDScenarioDir = "../../oracle/scenarios-pd"
)

type pdSide struct {
	Arrivals []string  `json:"arrivals"`
	Forwards []Forward `json:"forwards"`
	Outputs  []struct {
		Finished []string `json:"finished"`
	} `json:"outputs"`
	After    json.RawMessage  `json:"after"`
	Sends    []SendRecord     `json:"sends"`
	Metadata []MetadataRecord `json:"metadata"`
	Polls    []PollRecord     `json:"polls"`
}

type pdTrace struct {
	Config struct {
		Prefill Config `json:"prefill"`
		Decode  Config `json:"decode"`
	} `json:"config"`
	Steps []struct {
		Step    int     `json:"step"`
		Prefill *pdSide `json:"prefill"`
		Decode  *pdSide `json:"decode"`
	} `json:"steps"`
}

type pdScenario struct {
	SampledToken int64 `json:"sampled_token"`
	Requests     []struct {
		RID                string          `json:"rid"`
		ArrivalStep        int             `json:"arrival_step"`
		DecodeArrivalStep  json.RawMessage `json:"decode_arrival_step"`
		Prompt             []int64         `json:"prompt"`
		MaxNewTokens       int             `json:"max_new_tokens"`
		PrefillMaxNewToken *int            `json:"prefill_max_new_tokens"`
		IgnoreEOS          *bool           `json:"ignore_eos"`
		BootstrapRoom      *int64          `json:"bootstrap_room"`
		Backend            struct {
			Connect  *int `json:"connect_delay"`
			Dest     *int `json:"dest_delay"`
			Transfer *int `json:"transfer_delay"`
		} `json:"backend"`
	} `json:"requests"`
}

// rooms are the scenario's bootstrap rooms: a request without one gets 1000 plus its index, as
// oracle/run_pd.py gives them.
func (sc pdScenario) rooms() []int64 {
	out := make([]int64, len(sc.Requests))
	for i, r := range sc.Requests {
		out[i] = int64(1000 + i)
		if r.BootstrapRoom != nil {
			out[i] = *r.BootstrapRoom
		}
	}
	return out
}

func (sc pdScenario) delays() map[int64]disagg.Delays {
	out := map[int64]disagg.Delays{}
	pick := func(p *int) int {
		if p == nil {
			return 1
		}
		return *p
	}
	for i, room := range sc.rooms() {
		b := sc.Requests[i].Backend
		out[room] = disagg.Delays{Connect: pick(b.Connect), Dest: pick(b.Dest), Transfer: pick(b.Transfer)}
	}
	return out
}

func (sc pdScenario) arrivals(side string, round int) []Arrival {
	var out []Arrival
	rooms := sc.rooms()
	for i, r := range sc.Requests {
		at := r.ArrivalStep
		if side == "decode" && len(r.DecodeArrivalStep) > 0 {
			if string(r.DecodeArrivalStep) == "null" {
				// The router never sent the request to the decode node: the prefill node refused it.
				continue
			}
			if err := json.Unmarshal(r.DecodeArrivalStep, &at); err != nil {
				panic(err)
			}
		}
		if at != round {
			continue
		}
		ignore := true
		if r.IgnoreEOS != nil {
			ignore = *r.IgnoreEOS
		}
		room := rooms[i]
		maxNew := r.MaxNewTokens
		if side == "prefill" && r.PrefillMaxNewToken != nil {
			maxNew = *r.PrefillMaxNewToken
		}
		out = append(out, Arrival{RID: r.RID, Prompt: r.Prompt, MaxNewTokens: maxNew, IgnoreEOS: ignore, BootstrapRoom: &room})
	}
	return out
}

// buildPD makes one node of a trace's configuration over the cache framework's allocator and
// radix cache; a decode node's request pool is the decode pool.
func buildPD(cfg Config, sampled int64, be disagg.Backend) (*Scheduler, error) {
	var alloc cache.Allocator
	if cfg.PageSize == 1 {
		alloc = cache.NewTokenAllocator(cfg.MaxTotalNumTokens, nil, cfg.NeedSort)
	} else {
		alloc = cache.NewPagedAllocator(cfg.MaxTotalNumTokens, cfg.PageSize, nil, cfg.NeedSort)
	}
	var pool cache.ReqToTokenPool
	if cfg.pdMode() == "decode" && cfg.PD != nil {
		pool = disagg.NewDecodeRequestPool(cfg.ReqPoolSize, cfg.MaxContextLen, cfg.PD.ExtraSlots)
	} else {
		pool = cache.NewRequestPool(cfg.ReqPoolSize, cfg.MaxContextLen)
	}
	tree, err := cache.NewRadixCache(cache.RadixConfig{PageSize: cfg.PageSize, Disable: cfg.Disable, EvictionPolicy: cfg.radixEvictionPolicy()}, alloc, pool)
	if err != nil {
		return nil, err
	}
	return New(cfg, tree, alloc, pool, sampled, WithBackend(be))
}

// pollTransitions keeps, of the polls of a round, those whose value differs from the last poll of
// the same request in the same queue: SGLang polls every queued request every iteration, and the
// port only those whose state can have changed, so they agree on the changes.
func pollTransitions(last map[string]int, polls []PollRecord) []PollRecord {
	var out []PollRecord
	for _, p := range polls {
		key := p.Side + "/" + p.Queue + "/" + p.RID
		if v, ok := last[key]; ok && v == p.Poll {
			continue
		}
		last[key] = p.Poll
		out = append(out, p)
	}
	return out
}

func nonNil[T any](x []T) []T {
	if x == nil {
		return []T{}
	}
	return x
}

// comparePD returns the first way a round of the port differs from the trace's, or "".
func comparePD(want *pdSide, got StepRecord, lastPoll map[string]int) string {
	for i := range want.Forwards {
		if i >= len(got.Forwards) {
			break
		}
		w, g := want.Forwards[i], got.Forwards[i]
		w.Decoding, g.Decoding = normalize(w.Decoding), normalize(g.Decoding)
		if !reflect.DeepEqual(w, g) {
			return fmt.Sprintf("forward %d: SGLang %s, port %s", i, asJSON(w), asJSON(g))
		}
	}
	if len(want.Forwards) != len(got.Forwards) {
		return fmt.Sprintf("forwards: SGLang launched %d, the port %d", len(want.Forwards), len(got.Forwards))
	}
	var wf []string
	for _, o := range want.Outputs {
		wf = append(wf, o.Finished...)
	}
	if !slices.Equal(nonNil(wf), nonNil(got.Finished)) {
		return fmt.Sprintf("finished: SGLang %v, port %v", wf, got.Finished)
	}
	var ws State
	if err := json.Unmarshal(want.After, &ws); err != nil {
		return "after: " + err.Error()
	}
	var wpd PDState
	if err := json.Unmarshal(want.After, &wpd); err != nil {
		return "after (P/D): " + err.Error()
	}
	gs := got.After
	gpd := gs.PD
	gs.PD = nil
	ws.PD = nil
	if !reflect.DeepEqual(ws, gs) {
		return fmt.Sprintf("state after the round:\nSGLang %s\nport   %s", asJSON(ws), asJSON(gs))
	}
	if gpd == nil {
		return "no P/D state"
	}
	for _, p := range []*PDState{&wpd, gpd} {
		p.BootstrapQueue, p.TransferQueue, p.PreallocQueue = nonNil(p.BootstrapQueue), nonNil(p.TransferQueue), nonNil(p.PreallocQueue)
		p.RetractedQueue = nonNil(p.RetractedQueue)
		if len(p.PendingBootstrap) == 0 {
			p.PendingBootstrap = nil
		}
	}
	if !reflect.DeepEqual(wpd, *gpd) {
		return fmt.Sprintf("P/D state after the round:\nSGLang %s\nport   %s", asJSON(wpd), asJSON(*gpd))
	}
	if !slices.Equal(nonNilSend(want.Sends), nonNilSend(got.Sends)) {
		return fmt.Sprintf("sends: SGLang %s, port %s", asJSON(want.Sends), asJSON(got.Sends))
	}
	if !slices.Equal(nonNilMeta(want.Metadata), nonNilMeta(got.Metadata)) {
		return fmt.Sprintf("metadata: SGLang %s, port %s", asJSON(want.Metadata), asJSON(got.Metadata))
	}
	// The poll changes of the round. lastPoll is per side; the trace's polls are every poll, the port's
	// only those that could change, and both are reduced to the changes.
	return ""
}

func nonNilSend(x []SendRecord) []SendRecord {
	if x == nil {
		return []SendRecord{}
	}
	return x
}

func nonNilMeta(x []MetadataRecord) []MetadataRecord {
	if x == nil {
		return []MetadataRecord{}
	}
	return x
}

// replayPD runs a scenario on a prefill node and a decode node, round by round, and returns the
// first difference from the trace, or "".
func replayPD(tr *pdTrace, sc pdScenario) (string, error) {
	fab := disagg.NewFabric(sc.delays())
	p, err := buildPD(tr.Config.Prefill, sc.SampledToken, fab.Prefill())
	if err != nil {
		return "", err
	}
	d, err := buildPD(tr.Config.Decode, sc.SampledToken, fab.Decode())
	if err != nil {
		return "", err
	}
	wantPoll, gotPoll := map[string]int{}, map[string]int{}
	for k, st := range tr.Steps {
		pr, err := p.StepPrefill(sc.arrivals("prefill", k), k)
		if err != nil {
			return "", fmt.Errorf("round %d prefill: %w", k, err)
		}
		dr, err := d.StepDecode(sc.arrivals("decode", k), k)
		if err != nil {
			return "", fmt.Errorf("round %d decode: %w", k, err)
		}
		for _, side := range []struct {
			name string
			want *pdSide
			got  StepRecord
		}{{"prefill", st.Prefill, pr}, {"decode", st.Decode, dr}} {
			if side.want == nil {
				continue
			}
			if diff := comparePD(side.want, side.got, nil); diff != "" {
				return fmt.Sprintf("round %d, %s: %s", k, side.name, diff), nil
			}
			w := pollTransitions(wantPoll, side.want.Polls)
			g := pollTransitions(gotPoll, side.got.Polls)
			if !slices.Equal(nonNilPoll(w), nonNilPoll(g)) {
				return fmt.Sprintf("round %d, %s: poll changes: SGLang %s, port %s", k, side.name, asJSON(w), asJSON(g)), nil
			}
		}
	}
	return "", nil
}

func nonNilPoll(x []PollRecord) []PollRecord {
	if x == nil {
		return []PollRecord{}
	}
	return x
}

// retractionGoldens are the traces in which the decode node retracts: the port refuses retraction
// by name (#2352), so each is replayed up to the round of the refusal and then skipped.
var retractionGoldens = map[string]bool{"decode-retract": true, "ov-decode-retract": true}

func TestPDStepsEqualSGLangs(t *testing.T) {
	files, err := testgz.Glob(filepath.Join(PDGoldenDir, "*.trace.json"))
	if err != nil {
		t.Fatal(err)
	}
	if len(files) == 0 {
		t.Skipf("no trace under %s: the lane lead records them with oracle/run_pd.py", PDGoldenDir)
	}
	for _, f := range files {
		name := strings.TrimSuffix(filepath.Base(f), ".trace.json")
		t.Run(name, func(t *testing.T) {
			var tr pdTrace
			readJSON(t, f, &tr)
			var sc pdScenario
			readJSON(t, filepath.Join(PDScenarioDir, name+".json"), &sc)
			diff, err := replayPD(&tr, sc)
			if err != nil && retractionGoldens[name] && errors.Is(err, ErrRefused) && strings.Contains(err.Error(), "decode KV exhaustion needs retraction") {
				// Every round before the retraction equals SGLang's (replayPD compares as it goes).
				t.Skipf("%v: decode retraction restores from a KV backup backend, refused by name", err)
			}
			if err != nil {
				t.Fatal(err)
			}
			if diff != "" {
				t.Fatal(diff)
			}
			forwards := 0
			for _, st := range tr.Steps {
				for _, s := range []*pdSide{st.Prefill, st.Decode} {
					if s != nil {
						forwards += len(s.Forwards)
					}
				}
			}
			if forwards == 0 {
				t.Fatal("the trace launched no forward pass")
			}
		})
	}
}

// The loader and the comparison accept a trace in the contract's schema and see a difference in it:
// a trace written from the port's own run replays equal, and one with a changed send does not. This
// tests the replay's mechanics, not SGLang's decisions, which only a recorded trace tests.
func TestPDReplayMechanics(t *testing.T) {
	sc := pdScenario{SampledToken: testSampled}
	sc.Requests = make([]struct {
		RID                string          `json:"rid"`
		ArrivalStep        int             `json:"arrival_step"`
		DecodeArrivalStep  json.RawMessage `json:"decode_arrival_step"`
		Prompt             []int64         `json:"prompt"`
		MaxNewTokens       int             `json:"max_new_tokens"`
		PrefillMaxNewToken *int            `json:"prefill_max_new_tokens"`
		IgnoreEOS          *bool           `json:"ignore_eos"`
		BootstrapRoom      *int64          `json:"bootstrap_room"`
		Backend            struct {
			Connect  *int `json:"connect_delay"`
			Dest     *int `json:"dest_delay"`
			Transfer *int `json:"transfer_delay"`
		} `json:"backend"`
	}, 1)
	sc.Requests[0].RID, sc.Requests[0].Prompt, sc.Requests[0].MaxNewTokens = "a", pdPrompt(1, 150), 3

	// Write the trace from a run.
	fab := disagg.NewFabric(sc.delays())
	pc, dc := pdBase("prefill"), pdBase("decode")
	p, err := buildPD(pc, testSampled, fab.Prefill())
	if err != nil {
		t.Fatal(err)
	}
	d, err := buildPD(dc, testSampled, fab.Decode())
	if err != nil {
		t.Fatal(err)
	}
	var steps []map[string]any
	for k := 0; k < 12; k++ {
		pr, _ := p.StepPrefill(sc.arrivals("prefill", k), k)
		dr, _ := d.StepDecode(sc.arrivals("decode", k), k)
		steps = append(steps, map[string]any{"step": k, "prefill": sideJSON(t, pr), "decode": sideJSON(t, dr)})
	}
	doc, _ := json.Marshal(map[string]any{"config": map[string]any{"prefill": pc, "decode": dc}, "steps": steps})
	var tr pdTrace
	if err := json.Unmarshal(doc, &tr); err != nil {
		t.Fatal(err)
	}
	if diff, err := replayPD(&tr, sc); err != nil || diff != "" {
		t.Fatalf("a trace of the port's own run: diff %q err %v", diff, err)
	}
	for k, st := range tr.Steps {
		if len(st.Prefill.Sends) > 0 {
			tr.Steps[k].Prefill.Sends[0].EndIdx++
			break
		}
	}
	if diff, _ := replayPD(&tr, sc); !strings.Contains(diff, "sends") {
		t.Fatalf("a changed send was not seen: %q", diff)
	}
}

// sideJSON writes a round as the oracle's trace does: the state's fields and the P/D state flat in
// "after", the finished requests under "outputs".
func sideJSON(t *testing.T, r StepRecord) map[string]any {
	t.Helper()
	after := map[string]any{}
	for _, v := range []any{r.After, r.After.PD} {
		b, _ := json.Marshal(v)
		if err := json.Unmarshal(b, &after); err != nil {
			t.Fatal(err)
		}
	}
	delete(after, "pd")
	return map[string]any{"forwards": r.Forwards, "outputs": []map[string]any{{"finished": nonNil(r.Finished)}}, "after": after,
		"sends": r.Sends, "metadata": r.Metadata, "polls": r.Polls}
}
