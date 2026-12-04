// Original to blis-sglang.

package sglangengine

import (
	"slices"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/contracts/units"

	"github.com/inference-sim/inference-sim/engines/sglang/config"
)

func adopt(t *testing.T, block string) engine.Adopted {
	t.Helper()
	e, err := FactoryFor(newHost()).New(specOf(t, block))
	if err != nil {
		t.Fatal(err)
	}
	a, err := engine.Adopt(e)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

// The host adopts what SGLang resolved, not what the block states: a setting the block states
// reaches the plan as stated, and one it leaves out reaches it as SGLang resolves it.
func TestTheAdoptedPlanCarriesTheLimitsSGLangResolved(t *testing.T) {
	a := adopt(t, "model_path: m\nmax_running_requests: 48\nchunked_prefill_size: 512\npage_size: 16\n")
	if a.Plan.Batch.Requests != 48 {
		t.Errorf("batch requests %d, want the stated 48", a.Plan.Batch.Requests)
	}
	if a.Plan.Batch.Tokens != 512 {
		t.Errorf("batch tokens %d, want the 512-token chunk", a.Plan.Batch.Tokens)
	}
	if a.Plan.PageTokens != 16 {
		t.Errorf("page %d, want the stated 16", a.Plan.PageTokens)
	}
	if a.Plan.MaxContext != 32768 {
		t.Errorf("max context %d, want the pool's 32768", a.Plan.MaxContext)
	}
	// Left to SGLang: the page is SGLang's default for the chip and model, never a number the host picks.
	b := adopt(t, "model_path: m\nmax_running_requests: 8\n")
	if b.Plan.PageTokens != 1 {
		t.Errorf("an unstated page resolves to %d, want SGLang's default of 1 on this chip", b.Plan.PageTokens)
	}
}

func TestTheAdoptedHostFactsCarryTheStreamIntervalAndTheRoles(t *testing.T) {
	a := adopt(t, "model_path: m\nmax_running_requests: 8\nstream_interval: 10\n")
	s, ok := a.Facts.Stream.Get()
	if !ok || s.Interval != 10 || s.Layer != engine.LayerScheduler || s.PerRequest != engine.PerRequestIgnore {
		t.Errorf("stream %+v (set %v), want interval 10 at the scheduler, ignoring a per-request value", s, ok)
	}
	if got := adopt(t, "model_path: m\nmax_running_requests: 8\n"); func() int { s, _ := got.Facts.Stream.Get(); return s.Interval }() != 1 {
		t.Errorf("an unstated stream interval is SGLang's default of 1")
	}
	want := []engine.Role{engine.RoleColocated, engine.RolePrefill, engine.RoleDecode}
	if !slices.Equal(a.Facts.Roles, want) {
		t.Errorf("roles %v: SGLang serves a colocated pool and the prefill and decode pools of a pair (want %v)", a.Facts.Roles, want)
	}
}

// A request over the bound is aborted, or cut under allow_auto_truncate: the fact says which, and
// the engine does it.
func TestTheRequestBoundTheEngineStatesIsTheOneItEnforces(t *testing.T) {
	for _, tc := range []struct {
		block string
		over  engine.OverBound
	}{
		{"model_path: m\nmax_running_requests: 8\n", engine.OverBoundRefuse},
		{"model_path: m\nmax_running_requests: 8\nallow_auto_truncate: true\n", engine.OverBoundTruncate},
	} {
		e, err := FactoryFor(newHost()).New(specOf(t, tc.block))
		if err != nil {
			t.Fatal(err)
		}
		a, err := engine.Adopt(e)
		if err != nil {
			t.Fatal(err)
		}
		if a.Facts.Admission.OverBound != tc.over {
			t.Errorf("%q: over-bound rule %q, want %q", tc.block, a.Facts.Admission.OverBound, tc.over)
		}
		in, _ := a.Facts.Admission.MaxInput.Get()
		if in <= 0 || in >= a.Plan.MaxContext {
			t.Fatalf("input bound %d against context %d", in, a.Plan.MaxContext)
		}
		if err := e.Add(engine.Request{ID: "r", Prompt: make([]int32, int(in)+1), Output: []int32{1, 2}}, 0); err != nil {
			t.Fatal(err)
		}
		b, err := e.Schedule(0)
		if err != nil {
			t.Fatal(err)
		}
		got := b.Tokens()
		if tc.over == engine.OverBoundTruncate && units.Tokens(got) != min(in, a.Plan.Batch.Tokens) {
			t.Errorf("a prompt over the bound is cut to %d and run in chunks of at most %d; the first pass runs %d", in, a.Plan.Batch.Tokens, got)
		}
		if tc.over == engine.OverBoundRefuse && got != 1 {
			t.Errorf("a prompt over the bound is aborted as a one-token request; the first pass runs %d tokens", got)
		}
	}
}

func TestThePriorityLabelSelectsThePoolsTotal(t *testing.T) {
	a := adopt(t, "model_path: m\nmax_running_requests: 8\nenable_priority_scheduling: true\n")
	l := a.Facts.Series.Queued.Labels
	if len(l) != 1 || l[0].Name != "priority" || l[0].Value != "" {
		t.Errorf("queued selector labels %v, want priority=\"\" (the total)", l)
	}
	if got := adopt(t, "model_path: m\nmax_running_requests: 8\n").Facts.Series.Queued.Labels; len(got) != 0 {
		t.Errorf("without priority scheduling no label is needed, got %v", got)
	}
	if !strings.HasPrefix(a.Facts.Series.Running.Series, "sglang:") {
		t.Errorf("series %q", a.Facts.Series.Running.Series)
	}
}

func TestASpeculatingEngineStatesItsDraftWidthAndHowItDrafts(t *testing.T) {
	h := newHost()
	h.oracleCase = "glm53-h100-tp8-mtp"
	e, err := FactoryFor(h).New(specOf(t, "model_path: m\nspeculative_algorithm: EAGLE\nspeculative_num_steps: 3\n"+
		"speculative_eagle_topk: 1\nspeculative_num_draft_tokens: 4\n"))
	if err != nil {
		t.Fatal(err)
	}
	a, err := engine.Adopt(e)
	if err != nil {
		t.Fatal(err)
	}
	if a.Plan.Drafts.Chain != 3 {
		t.Errorf("drafted tokens %d, want 3 (the verify width of 4 less the verified token)", a.Plan.Drafts.Chain)
	}
	d, ok := e.(engine.Drafting)
	if !ok {
		t.Fatal("a speculating engine implements engine.Drafting")
	}
	s := d.Drafting()
	if err := s.Validate(); err != nil {
		t.Fatal(err)
	}
	if s.Engine != "sglang" || s.Method == "" || s.Drafter != "" {
		t.Errorf("drafting %+v: want engine sglang, the graph's method and no separate drafter", s)
	}
	if got := adopt(t, "model_path: m\nmax_running_requests: 8\n").Plan.Drafts.Chain; got != 0 {
		t.Errorf("an engine that does not speculate drafts %d tokens", got)
	}
}

// A DSPARK or DFLASH block drafts with a separate drafter checkpoint, and the registry's lookup is
// keyed by that drafter and by the method the algorithm names (#2489): the engine states both, the
// drafter as the catalog names a checkpoint, the repository its speculative_draft_model_path ends in,
// lower-cased. An algorithm the model's own speculator serves takes the method the graph states for
// it and names no drafter, whatever path the block carries.
func TestTheDraftingStatementNamesTheDrafterABlockDrafts(t *testing.T) {
	str := func(s string) *string { return &s }
	graph := &model.Graph{Speculator: &model.Speculator{Method: "eagle3"}}
	for _, tc := range []struct {
		name    string
		alg     *string
		path    *string
		graph   *model.Graph
		method  string
		drafter string
	}{
		{"DSPARK names its drafter", str("DSPARK"), str("deepseek-ai/DeepSeek-V4.1-Flash-DSpark"), nil, "dspark", "deepseek-v4.1-flash-dspark"},
		{"DFLASH names its drafter", str("DFLASH"), str("z-lab/Kimi-K3-DFlash"), nil, "dflash", "kimi-k3-dflash"},
		{"DFLASH2 is DFLASH", str("DFLASH2"), str("z-lab/Muse-DFlash2"), nil, "dflash", "muse-dflash2"},
		{"the algorithm's case does not matter", str("dspark"), str("a/b/DS-Drafter"), nil, "dspark", "ds-drafter"},
		{"a block drafting with no path names no drafter", str("DSPARK"), nil, nil, "dspark", ""},
		{"EAGLE takes the graph's method and names no drafter", str("EAGLE"), str("some/draft-checkpoint"), graph, "eagle3", ""},
		{"EAGLE on a graph with no speculator is mtp", str("EAGLE"), nil, &model.Graph{}, "mtp", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := draftingOf(&config.ServerArgs{SpeculativeAlgorithm: tc.alg, SpeculativeDraftModelPath: tc.path}, tc.graph)
			if d.Method != tc.method || d.Drafter != tc.drafter {
				t.Errorf("drafting method %q, drafter %q; want %q, %q", d.Method, d.Drafter, tc.method, tc.drafter)
			}
			if err := d.Validate(); err != nil {
				t.Errorf("the statement does not validate: %v", err)
			}
		})
	}
}
