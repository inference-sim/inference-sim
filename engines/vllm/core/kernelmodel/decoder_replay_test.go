// Original to blis-vllm.

package kernelmodel

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/substrate/contracts/kernel"
)

// DeepSeek-V4.1 at the pinned vLLM (3b3ffc97) runs the layers after the last KV layer on each
// request's last 128 scheduled tokens in steps with no graph (decoder_replay.go). These tests read the price the
// pool's batch gets, so the rows the engine states show up only as time.

const replayScenario = `kind: Scenario
name: replay
engine: {kind: vllm}
model: deepseek-v4.1-flash
coefficients: [cost-model-primitives, cost-model-collectives, cost-model-host-overheads, cost-model-attention, cost-model-recurrent, cost-model-memory]
cluster:
  hardware: h200
  nodes: 1
  gpus_per_node: 8
---
kind: Deployment
name: replay
pools:
  - role: colocated
    nodes: 1
    parallel:
      tp: %d
      pp: 1
      dp: %d
      enable_expert_parallel: false
    engine:
      block_size: 64
      kv_cache_dtype: fp8
      max_num_seqs: 256
      max_num_batched_tokens: 8192
      max_model_len: 1048576
      gpu_memory_utilization: 0.8
      engram_config:
        cpu_offload: true
      speculative_config: {method: dspark, num_speculative_tokens: 5}
%s`

// openReplay opens DeepSeek-V4.1-Flash on H200 at tensor parallel 8 with
// extra lines in its engine block.
func openReplay(t testing.TB, extra string) (*Model, error) {
	t.Helper()
	return openReplayAt(t, 8, 1, extra)
}

func openReplayAt(t testing.TB, tp, dp int, extra string) (*Model, error) {
	t.Helper()
	dir := t.TempDir()
	body := fmt.Sprintf(replayScenario, tp, dp, extra)
	if err := os.WriteFile(filepath.Join(dir, "replay.yaml"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	r := repos()
	r.Scenarios = dir
	return OpenPool("replay.yaml", r, 0)
}

func mustReplay(t testing.TB, extra string) *Model {
	t.Helper()
	m, err := openReplay(t, extra)
	if err != nil {
		t.Fatalf("%q: %v", extra, err)
	}
	return m
}

func replayChunk(scheduled, computed int) ReqShape {
	return ReqShape{Scheduled: scheduled, Computed: computed, PromptLen: scheduled + computed}
}

func replayDecodes(n int) []ReqShape {
	out := make([]ReqShape, n)
	for i := range out {
		// Under DSpark at K=5 a decode verifies six tokens.
		out[i] = ReqShape{Scheduled: 6, Computed: 100_000 + i, PromptLen: 90_000}
	}
	return out
}

// replayOff is the same pool with bounded replay switched off: every layer on every scheduled token.
const replayOff = "      swa_bounded_replay: false\n"

// A prefill chunk is cheaper than the same chunk on the pool that runs every layer on every token,
// by the layers after the last KV layer on the rows they do not run.
func TestAPrefillChunkIsPricedOnTheTrailingRowsOfTheLayersAfterTheLastKVLayer(t *testing.T) {
	trimmed, full := mustReplay(t, ""), mustReplay(t, replayOff)
	big := []ReqShape{replayChunk(8192, 0)}
	a, b := trimmed.StepTimeOfShapes(big), full.StepTimeOfShapes(big)
	if a >= b || float64(a) > 0.85*float64(b) {
		t.Errorf("an 8192-token chunk prices %d us with the decoder replay and %d us without; the 19 later layers are half the stack", a, b)
	}
}

// The layers after the last KV layer cost 128 rows a request, not the chunk: the saving grows with
// the chunk, and a long context behind the chunk costs the kept rows far less than it costs the
// layers run on every row.
func TestTheSavingGrowsWithTheChunkAndTheContextBehindIt(t *testing.T) {
	trimmed, full := mustReplay(t, ""), mustReplay(t, replayOff)
	price := func(m *Model, c ReqShape) int64 { return m.StepTimeOfShapes([]ReqShape{c}) }
	saved := func(c ReqShape) float64 { return float64(price(full, c) - price(trimmed, c)) }
	s2k, s8k := saved(replayChunk(2048, 0)), saved(replayChunk(8192, 0))
	if s2k <= 0 || s8k/s2k < 2.5 || s8k/s2k > 5 {
		t.Errorf("the saving is %.0f us for 2048 tokens and %.0f us for 8192; it should grow about 4x with the rows skipped", s2k, s8k)
	}
	// Behind a 300 thousand token prefix every row the full pool runs scores that context; the kept
	// rows score it for 128 rows only, so the context adds much less to the trimmed price.
	near, far := replayChunk(8192, 0), replayChunk(8192, 300_000)
	addedTrimmed := price(trimmed, far) - price(trimmed, near)
	addedFull := price(full, far) - price(full, near)
	if addedTrimmed <= 0 || float64(addedTrimmed) > 0.8*float64(addedFull) {
		t.Errorf("a 300000-token context adds %d us to the trimmed chunk and %d us to the full one", addedTrimmed, addedFull)
	}
}

// A request that has a cached prefix schedules the hit's 128-token rewind and the tokens after it,
// and keeps the last 128 of those; each request in a step keeps its own.
func TestACachedPrefixRequestKeepsItsOwnLastRows(t *testing.T) {
	trimmed, full := mustReplay(t, ""), mustReplay(t, replayOff)
	hit := replayChunk(128+3000, 300_000-128)
	small := replayChunk(90, 0)
	step := []ReqShape{hit, small}
	if a, b := trimmed.StepTimeOfShapes(step), full.StepTimeOfShapes(step); a >= b {
		t.Errorf("a step of a cached-prefix chunk and a 90-token request prices %d us with the replay and %d us without", a, b)
	}
	// The 90-token request keeps all 90 rows: a step of it alone is not changed.
	if a, b := trimmed.StepTimeOfShapes([]ReqShape{small}), full.StepTimeOfShapes([]ReqShape{small}); a != b {
		t.Errorf("a 90-token request alone prices %d us with the replay and %d us without; it trims no row", a, b)
	}
	// Two requests of 4096 keep 256 rows between them where one of 8192 keeps 128: the same
	// scheduled tokens, and the replay saves less on the two.
	saved := func(step []ReqShape) int64 { return full.StepTimeOfShapes(step) - trimmed.StepTimeOfShapes(step) }
	two, one := []ReqShape{replayChunk(4096, 0), replayChunk(4096, 0)}, []ReqShape{replayChunk(8192, 0)}
	if saved(two) >= saved(one) {
		t.Errorf("two 4096-token requests save %d us, one 8192-token request %d us; the two keep twice the rows", saved(two), saved(one))
	}
}

// A decode step keeps every row of every request, so the replay changes nothing for it. A small
// chunk that a piecewise graph covers, below the trim threshold, keeps the whole batch too.
func TestADecodeStepAndASmallGraphedStepAreNotTrimmed(t *testing.T) {
	trimmed, full := mustReplay(t, ""), mustReplay(t, replayOff)
	for name, step := range map[string][]ReqShape{
		"sixteen decodes":                   replayDecodes(16),
		"a 300-token chunk (graphed)":       {replayChunk(300, 0)},
		"a chunk and decodes under the cap": append(replayDecodes(8), replayChunk(400, 0)),
	} {
		if a, b := trimmed.StepTimeOfShapes(step), full.StepTimeOfShapes(step); a != b {
			t.Errorf("%s: %d us with the replay, %d us without", name, a, b)
		}
	}
	// The same decodes beside a chunk that makes the step eager do trim the chunk, not the decodes.
	mixed := append(replayDecodes(8), replayChunk(4096, 0))
	if a, b := trimmed.StepTimeOfShapes(mixed), full.StepTimeOfShapes(mixed); a >= b {
		t.Errorf("a 4096-token chunk with eight decodes prices %d us with the replay and %d us without", a, b)
	}
}

// decoder_replay_cudagraph_capture_sizes are the sizes the trimmed batch is padded to: a pool with
// one large size launches the 128 kept rows at that size, which costs more than the default
// sizes' 128, and a size above max_num_batched_tokens is refused as vLLM refuses it.
func TestTheStatedReplayGraphSizesPadTheTrimmedBatch(t *testing.T) {
	def := mustReplay(t, "")
	padded := mustReplay(t, "      compilation_config: {decoder_replay_cudagraph_capture_sizes: [4096]}\n")
	step := []ReqShape{replayChunk(8192, 0)}
	if a, b := padded.StepTimeOfShapes(step), def.StepTimeOfShapes(step); a <= b {
		t.Errorf("rows padded to a 4096-row graph price %d us, to the default 128 %d us", a, b)
	}
	// Rows beyond the largest size run eager, at their own size: a size no batch fits prices as
	// the default sizes' largest does not.
	small := mustReplay(t, "      compilation_config: {decoder_replay_cudagraph_capture_sizes: [64]}\n")
	if a, b := small.StepTimeOfShapes(step), def.StepTimeOfShapes(step); a != b {
		t.Errorf("128 kept rows with only a 64-row graph price %d us, in a 128-row graph %d us; both launch 128 rows", a, b)
	}
	_, err := openReplay(t, "      compilation_config: {decoder_replay_cudagraph_capture_sizes: [16384]}\n")
	if err == nil || !strings.Contains(err.Error(), "decoder_replay_cudagraph_capture_sizes") {
		t.Errorf("a size above max_num_batched_tokens: %v", err)
	}
}

// Unstated, the replay graph sizes are vLLM's default: the powers of two below the window, the
// window's multiples up to min(max_cudagraph_capture_size, max_num_seqs x window), coarser past
// 16 windows, and that bound (decoder_replay_cudagraph.py:29-44@3b3ffc97). A bound below the
// window keeps only the powers of two below the bound.
func TestTheDefaultReplayGraphSizesAreVLLMs(t *testing.T) {
	for _, c := range []struct {
		window, ceiling, seqs int
		want                  []int
	}{
		{128, 512, 256, []int{1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512}},
		{128, 4096, 2, []int{1, 2, 4, 8, 16, 32, 64, 128, 256}},
		{128, 100, 256, []int{1, 2, 4, 8, 16, 32, 64, 100}},
		{4, 4096, 64, []int{1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 80, 88, 96, 104,
			112, 120, 128, 144, 160, 176, 192, 208, 224, 240, 256}},
	} {
		got, err := replayGraphSizes(engineconfig.Engine{}, c.window, c.ceiling, c.seqs)
		if err != nil || !slices.Equal(got, c.want) {
			t.Errorf("window %d, ceiling %d, max_num_seqs %d: sizes %v, %v; want %v", c.window, c.ceiling, c.seqs, got, err, c.want)
		}
	}
	stated, _ := replayGraphSizes(engineconfig.Engine{DecoderReplayCUDAGraphCaptureSizes: []int{512, 64, 512}}, 128, 4096, 256)
	if !slices.Equal(stated, []int{64, 512}) {
		t.Errorf("stated sizes %v, want [64 512]: vLLM adds nothing to stated sizes", stated)
	}
}

// What stops the replay is disclosed, with the reason, and prices every layer on every token: a
// pool that turns SWA bounded replay off. (Data parallelism no longer stops it: vLLM runs the
// replay on every rank if any does, so BLIS prices it too -- see TestADataParallelPoolPricesTheReplay.)
func TestAPoolThatCannotReplayDisclosesWhy(t *testing.T) {
	on := mustReplay(t, "")
	if got := strings.Join(on.EngineAssumptions(), "\n"); !strings.Contains(got, "decoder_replay = on") {
		t.Errorf("a pool that replays does not say so: %s", got)
	}
	no := mustReplay(t, replayOff)
	if got := strings.Join(no.EngineAssumptions(), "\n"); !strings.Contains(got, "decoder_replay = off: SWA bounded replay is off") {
		t.Errorf("a pool with bounded replay off does not say why: %s", got)
	}
}

// A data-parallel pool prices the decoder replay: it resolves on at dp > 1 (vLLM 3b3ffc97 runs the
// replay on every rank if any does, model_state.py:539-542@3b3ffc97), and the DP step pricer trims
// each rank's tail so a loaded prefill rank is priced below the same rank with the replay off
// (#2681). The two assertions kill each half of the fix: the first fails if the dp > 1 off-case is
// restored, the second if StepTimesAcrossDPOfStep stops applying m.replay.tail.
func TestADataParallelPoolPricesTheReplay(t *testing.T) {
	trimmed, err := openReplayAt(t, 1, 8, "")
	if err != nil {
		t.Skipf("a data-parallel V4.1 pool does not open here: %v", err)
	}
	if got := strings.Join(trimmed.EngineAssumptions(), "\n"); !strings.Contains(got, "decoder_replay = on") {
		t.Fatalf("a data-parallel pool does not price the replay: %s", got)
	}
	full, err := openReplayAt(t, 1, 8, replayOff)
	if err != nil {
		t.Fatalf("the replay-off baseline does not open: %v", err)
	}
	// One loaded prefill rank (8192 tokens, above the 128 window so it trims), the rest idle.
	ranks := make([][]ReqShape, 8)
	ranks[0] = []ReqShape{replayChunk(8192, 0)}
	a := trimmed.StepTimesAcrossDPOfStep(ranks, false)
	b := full.StepTimesAcrossDPOfStep(ranks, false)
	t.Logf("TP1xDP8 8192-token prefill rank: replay on %d ticks, off %d ticks (%.0f%% lower)",
		a[0], b[0], 100*float64(b[0]-a[0])/float64(b[0]))
	if a[0] >= b[0] {
		t.Errorf("the decoder replay does not reduce the data-parallel prefill price: with replay %d ticks, with it off %d", a[0], b[0])
	}
}

// Pricing a step leaves the caller's requests as they were: the model states the rows on a batch of
// its own.
func TestPricingAStepDoesNotChangeTheCallersRequests(t *testing.T) {
	m := mustReplay(t, "")
	step := []ReqShape{replayChunk(4096, 0), replayChunk(60, 0)}
	want := append([]ReqShape(nil), step...)
	first := m.StepTimeOfShapes(step)
	for i := range step {
		if step[i] != want[i] {
			t.Fatalf("request %d became %+v", i, step[i])
		}
	}
	if again := m.StepTimeOfShapes(step); again != first {
		t.Errorf("the same step priced %d us, then %d us", first, again)
	}
}

// A step a piecewise graph covers trims when the graph it is padded to has decoder_replay_trim_threshold
// (768) tokens or more, not when the step itself does: with captures up to 2048, a 752-token chunk
// replays the 752 graph and keeps the whole batch, and one more token replays the 768 graph and trims
// (model_state.py:546-551@3b3ffc97).
func TestAPiecewiseStepTrimsByTheSizeOfTheGraphItIsPaddedTo(t *testing.T) {
	trimmed := mustReplay(t, "      max_cudagraph_capture_size: 2048\n")
	full := mustReplay(t, "      max_cudagraph_capture_size: 2048\n"+replayOff)
	for _, c := range []struct {
		tokens int
		trims  bool
	}{{600, false}, {752, false}, {753, true}, {1000, true}, {2048, true}} {
		step := []ReqShape{replayChunk(c.tokens, 0)}
		a, b := trimmed.StepTimeOfShapes(step), full.StepTimeOfShapes(step)
		if c.trims != (a < b) || (!c.trims && a != b) {
			t.Errorf("a %d-token chunk prices %d us with the replay and %d us without; trims %v, want %v", c.tokens, a, b, a < b, c.trims)
		}
	}
	// Past the largest graph the step is eager and trims.
	step := []ReqShape{replayChunk(4096, 0)}
	if a, b := trimmed.StepTimeOfShapes(step), full.StepTimeOfShapes(step); a >= b {
		t.Errorf("a 4096-token chunk past the 2048 graph prices %d us with the replay and %d us without", a, b)
	}
}

// A prefill chunk far from its prompt's end replays one row (vLLM b389f03ff6, vLLM PR 65524;
// model_state.py:580-599@3b3ffc97): its KV floor is raised to the prompt's last
// max_cudagraph_capture_size + 2 x window tokens, and at most to its own last row. The same chunk
// as its prompt's last keeps 128 rows, so the far one prices less; with the replay off the two
// price the same, so the difference is the rows the replay keeps.
func TestAFarPrefillChunkReplaysOneRow(t *testing.T) {
	trimmed, full := mustReplay(t, ""), mustReplay(t, replayOff)
	if trimmed.replay == nil || trimmed.replay.tailRemain != trimmed.replay.ceiling+2*trimmed.replay.window {
		t.Fatalf("the far-chunk rule is off on the default pool: %+v", trimmed.replay)
	}
	far := ReqShape{Scheduled: 4096, Computed: 0, PromptLen: 200_000}
	last := replayChunk(4096, 0)
	if a, b := full.StepTimeOfShapes([]ReqShape{far}), full.StepTimeOfShapes([]ReqShape{last}); a != b {
		t.Fatalf("with the replay off a far chunk prices %d us and a last chunk %d us; the control needs them equal", a, b)
	}
	if a, b := trimmed.StepTimeOfShapes([]ReqShape{far}), trimmed.StepTimeOfShapes([]ReqShape{last}); a >= b {
		t.Errorf("a far 4096-token chunk prices %d us and the prompt's last 4096-token chunk %d us; the far one replays 1 row, not 128", a, b)
	}
}

// Each request's replay rows, by vLLM's KV-floor rule (model_state.py:580-609@3b3ffc97), with a
// 128-token window and a 768-token prompt tail.
func TestTheReplayBatchKeepsEachRequestsRowsFromItsKVFloor(t *testing.T) {
	d := &decoderReplay{window: 128, tailRemain: 768}
	for _, c := range []struct {
		name  string
		r     ReqShape
		kept  int
		needs bool
	}{
		{"a far chunk", ReqShape{Scheduled: 4096, Computed: 0, PromptLen: 100_000}, 1, true},
		{"a small far chunk", ReqShape{Scheduled: 50, Computed: 1000, PromptLen: 100_000}, 1, true},
		{"a chunk ending 100 tokens into the tail", ReqShape{Scheduled: 4096, Computed: 0, PromptLen: 4096 + 668}, 100, true},
		{"the prompt's last chunk", ReqShape{Scheduled: 4096, Computed: 0, PromptLen: 4096}, 128, true},
		{"a small last chunk", ReqShape{Scheduled: 90, Computed: 0, PromptLen: 90}, 90, false},
		{"a decode", ReqShape{Scheduled: 6, Computed: 100_000, PromptLen: 90_000}, 6, false},
	} {
		kept, needs := d.keptRows(kernelBatch(c.r))
		if kept[0] != c.kept || needs != c.needs {
			t.Errorf("%s: keeps %d rows (needs a batch %v), want %d (%v)", c.name, kept[0], needs, c.kept, c.needs)
		}
	}
	// With the rule off a far chunk keeps its last window.
	off := &decoderReplay{window: 128}
	if kept, _ := off.keptRows(kernelBatch(ReqShape{Scheduled: 4096, PromptLen: 100_000})); kept[0] != 128 {
		t.Errorf("with the far-chunk rule off a far chunk keeps %d rows, want 128", kept[0])
	}
}

// _skip_tail_min_remaining (model_state.py:169-208@3b3ffc97): max_cudagraph_capture_size + 2 x window,
// or off under the priority policy or when the smallest step that cuts a chunk is no larger than
// max_cudagraph_capture_size + window.
func TestTheFarChunkTailIsVLLMs(t *testing.T) {
	on := true
	for _, c := range []struct {
		name string
		e    engineconfig.Engine
		want int
	}{
		{"default", engineconfig.Engine{}, 512 + 256},
		{"priority", engineconfig.Engine{SchedulingPolicy: "priority"}, 0},
		{"a small long-prefill cap", engineconfig.Engine{LongPrefillTokenThreshold: 640}, 0},
		{"a long-prefill cap above the bound", engineconfig.Engine{LongPrefillTokenThreshold: 641}, 768},
		{"a small max_num_scheduled_tokens", engineconfig.Engine{MaxNumScheduledTokens: 600}, 0},
		{"a draft model takes a slot a request", engineconfig.Engine{Speculative: &engineconfig.Speculative{Method: "draft_model", NumSpecTokens: 3}}, 0},
		{"adaptive verification drops every draft", engineconfig.Engine{Speculative: &engineconfig.Speculative{Method: "dspark", NumSpecTokens: 5, EnableAdaptiveVerification: &on}}, 0},
		{"dspark", engineconfig.Engine{Speculative: &engineconfig.Speculative{Method: "dspark", NumSpecTokens: 5}}, 768},
	} {
		// 256 requests of 8192 batched tokens: a draft slot each leaves 7936, every dropped draft
		// of five 6656; both still exceed 640, so cap them to make the bound bind.
		mnbt := 8192
		if c.e.Speculative != nil && c.e.Speculative.NumSpecTokens > 0 && c.want == 0 {
			mnbt = 256 + 640
			if c.e.Speculative.Method == "dspark" {
				mnbt = 256*5 + 640
			}
		}
		if got := skipTailMinRemaining(c.e, 128, 512, 256, mnbt); got != c.want {
			t.Errorf("%s: %d, want %d", c.name, got, c.want)
		}
	}
	if got := skipTailMinRemaining(engineconfig.Engine{}, 128, 0, 256, 8192); got != 256 {
		t.Errorf("cudagraph_mode NONE: %d, want 2 x window", got)
	}
}

// A pool with LoRA builds no decoder replay (model.py:1083@3b3ffc97, vLLM a5d8174ea0), and says why.
func TestAPoolWithLoRADoesNotReplay(t *testing.T) {
	m, err := openReplay(t, "      max_loras: 1\n")
	if err != nil {
		t.Skipf("a V4.1 pool with LoRA does not open: %v", err)
	}
	if got := strings.Join(m.EngineAssumptions(), "\n"); !strings.Contains(got, "decoder_replay = off: LoRA is enabled") || m.replay != nil {
		t.Errorf("a pool with max_loras 1 does not switch the replay off: %s", got)
	}
}

func kernelBatch(reqs ...ReqShape) kernel.Batch { return kernel.Batch{Reqs: reqs} }

// The PCP replay batch follows the global rule (model_state.py:561-578,610-636@3b3ffc97): a trimmed
// request keeps its last window of the whole query, with no far-chunk rule, the busiest rank runs
// num_padded rows (its kernel share of the kept rows plus the pad), and an eager step builds no
// batch when num_padded is not below the rank's own tokens.
func TestThePCPReplayBatchIsVLLMs(t *testing.T) {
	d := &decoderReplay{from: 20, window: 128, tailRemain: 768, pcp: 2, dcp: 1, otherMode: "NONE"}
	far := kernel.Batch{DecodeThreshold: 6, Reqs: []ReqShape{{Scheduled: 8192, PromptLen: 100_000}}}
	got := d.tail(far)
	if got.TailFrom != 20 || got.Reqs[0].TailRows != 128 || got.TailPadTokens != 64 {
		t.Errorf("an 8192-token far chunk at pcp 2: TailFrom %d, TailRows %d, pad %d; want 20, 128 (no far-chunk rule), 64",
			got.TailFrom, got.Reqs[0].TailRows, got.TailPadTokens)
	}
	// 200 tokens put 100 on each rank; the 128 kept rows are not fewer, so no replay batch.
	small := kernel.Batch{DecodeThreshold: 6, Reqs: []ReqShape{{Scheduled: 200, PromptLen: 200}}}
	if got := d.tail(small); got.TailFrom != 0 {
		t.Errorf("a 200-token chunk at pcp 2 builds a replay batch (TailFrom %d); num_padded 128 is not below the rank's 100", got.TailFrom)
	}
	// A decode beside the chunk is not split and keeps its rows; it joins num_padded.
	mixed := kernel.Batch{DecodeThreshold: 6, Reqs: []ReqShape{{Scheduled: 8192, PromptLen: 8192}, {Scheduled: 6, Computed: 9000, PromptLen: 8000}}}
	if got := d.tail(mixed); got.Reqs[1].TailRows != 0 || got.TailPadTokens != 128+6-(64+6) {
		t.Errorf("a chunk and a decode at pcp 2: decode TailRows %d, pad %d; want 0, %d", got.Reqs[1].TailRows, got.TailPadTokens, 128+6-(64+6))
	}
	if pcpReplayWindow(128, 64) != nil || pcpReplayWindow(128, 65) == nil {
		t.Error("vLLM refuses a window under 2 x pcp and accepts 2 x pcp")
	}
}

// openReplayPCP opens the replay pool at tensor parallel tp and prefill context parallel pcp.
func openReplayPCP(t testing.TB, tp, pcp int, extra string) (*Model, error) {
	t.Helper()
	dir := t.TempDir()
	body := strings.Replace(fmt.Sprintf(replayScenario, tp, 1, extra), "      dp: 1\n", fmt.Sprintf("      dp: 1\n      pcp: %d\n", pcp), 1)
	if err := os.WriteFile(filepath.Join(dir, "replay.yaml"), []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	r := repos()
	r.Scenarios = dir
	return OpenPool("replay.yaml", r, 0)
}

// DeepSeek-V4.1 serves prefill context parallelism at the pin (vLLM fa75d3456d;
// nvidia/model.py:249-259@3b3ffc97), and runs the decoder replay there: a long chunk on a pcp 2
// pool prices less with the replay on. With prefix caching on, bounded replay off is refused
// (model.py:874-885@3b3ffc97).
func TestAPrefillContextParallelPoolPricesTheReplay(t *testing.T) {
	on, err := openReplayPCP(t, 4, 2, "")
	if err != nil {
		t.Fatalf("a V4.1 pool at pcp 2 does not open: %v", err)
	}
	if got := strings.Join(on.EngineAssumptions(), "\n"); !strings.Contains(got, "decoder_replay = on") {
		t.Fatalf("a pcp 2 pool does not run the replay: %s", got)
	}
	if _, err := openReplayPCP(t, 4, 2, replayOff); err == nil || !strings.Contains(err.Error(), "requires SWA bounded replay") {
		t.Fatalf("bounded replay off with prefix caching at pcp 2: %v, want vLLM's refusal", err)
	}
	step := []ReqShape{replayChunk(8192, 0)}
	d := *on.replay
	on.replay = nil
	untrimmed := on.StepTimeOfShapes(step)
	on.replay = &d
	if a := on.StepTimeOfShapes(step); a >= untrimmed {
		t.Errorf("an 8192-token chunk at pcp 2 prices %d us with the replay and %d us without", a, untrimmed)
	}
}
