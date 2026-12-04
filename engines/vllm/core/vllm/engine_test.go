package vllm

import (
	"fmt"
	"github.com/inference-sim/inference-sim/substrate/contracts/check"
	"reflect"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
	"github.com/inference-sim/inference-sim/engines/vllm/core/rulepack/pack"
	"github.com/inference-sim/inference-sim/substrate/contracts/conformance/enginetest"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
)

// base is the engine block every test starts from.
const base = "block_size: 16\nmax_num_seqs: 4\nmax_num_batched_tokens: 64\nmax_model_len: 512\n" +
	"num_gpu_blocks: 64\nuse_v2_model_runner: false\nasync_scheduling: false\npipeline_parallel_size: 1\n"

// block is the base engine block with extra's top-level keys added or replacing the base's.
func block(t testing.TB, extra string) yaml.Node {
	t.Helper()
	keyOf := func(l string) string { k, _, _ := strings.Cut(l, ":"); return k }
	over := map[string]bool{}
	for _, l := range strings.Split(strings.TrimSpace(extra), "\n") {
		if l != "" {
			over[keyOf(l)] = true
		}
	}
	var lines []string
	for _, l := range strings.Split(strings.TrimSpace(base), "\n") {
		if !over[keyOf(l)] {
			lines = append(lines, l)
		}
	}
	// A pool that can start a transfer states where it sits (Config.Placement): two nodes of one rack, the
	// engine on the first, and a prefill on the second.
	if (strings.Contains(extra, "kv_transfer:") || strings.Contains(extra, "kv_offload:")) && !strings.Contains(extra, "placement:") {
		extra += "placement: {hardware: h100, fabric: ib-400g, tensor: 1, nodes: 2, ranks_per_node: 8, node: 0, node_racks: [0, 0]}\n"
	}
	src := strings.Join(lines, "\n") + "\n" + extra
	var n yaml.Node
	if err := yaml.Unmarshal([]byte(src), &n); err != nil {
		t.Fatal(err)
	}
	return *n.Content[0]
}

func spec(t testing.TB, extra string) engine.Spec {
	return engine.Spec{Kind: Kind, UpstreamVersion: Version, Config: block(t, extra)}
}

func fixed(engine.Spec) (Pricer, error) { return FixedPricer(100), nil }

// peer is the prefill a decode engine's request reads from in these tests: node 1 of rack 0.
var peer = &plan.Endpoint{Node: 1, Rack: 0}

func build(t testing.TB, extra string) func() (engine.Engine, error) {
	t.Helper()
	s := spec(t, extra)
	return func() (engine.Engine, error) { return Factory{Pricer: fixed}.New(s) }
}

func req(id string, prompt, output int) engine.Request {
	r := engine.Request{ID: id, Prompt: make([]int32, prompt), Output: make([]int32, output)}
	for i := range r.Prompt {
		r.Prompt[i] = int32(len(id)*1000 + i + 1)
	}
	for i := range r.Output {
		r.Output[i] = int32(9000 + i)
	}
	return r
}

func arrivals(rs ...engine.Request) []enginetest.Arrival {
	out := make([]enginetest.Arrival, len(rs))
	for i, r := range rs {
		out[i] = enginetest.Arrival{At: engine.Time(i * 10), Req: r}
	}
	return out
}

// The v0.32.0 engine keeps every law of the engine contract (blis-schemas enginetest): no
// request is lost or finished twice, batch IDs increase, batches complete in order, no more
// are in flight than max_concurrent_batches, a step always takes time, a batch emits only for
// its own requests and at most one token plus its accepted drafts each, and the same inputs
// give the same run. Every assigned output is emitted in full and stops the request.
func TestConformance(t *testing.T) {
	for _, c := range []struct {
		name     string
		extra    string
		opt      enginetest.Options
		preempts bool
	}{
		{"sync", "", enginetest.Options{}, false},
		// Nine blocks hold one 128-token sequence beside the null block, the least vLLM starts with.
		{"preemption under tight KV", "num_gpu_blocks: 9\nmax_model_len: 128\n", enginetest.Options{}, true},
		{"priority preemption", "num_gpu_blocks: 9\nmax_model_len: 128\nscheduling_policy: priority\n", enginetest.Options{}, true},
		{"eagle3 drafts accepted", "speculative_config: {method: eagle3, num_speculative_tokens: 3}\n",
			enginetest.Options{Accepted: func(engine.Batch, engine.Scheduled) int { return 2 }}, false},
		{"long prefill cap", "long_prefill_token_threshold: 8\n", enginetest.Options{}, false},
		{"no prefix caching", "enable_prefix_caching: false\n", enginetest.Options{}, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			reqs := []engine.Request{req("a", 40, 6), req("b", 70, 3), req("c", 20, 9), req("d", 90, 1), req("e", 33, 5)}
			if c.preempts {
				// Four requests whose decodes outgrow nine blocks, so the scheduler preempts.
				reqs = []engine.Request{req("a", 40, 30), req("b", 40, 30), req("c", 40, 30), req("d", 40, 30)}
			}
			tr := enginetest.TestEngine(t, build(t, c.extra), arrivals(reqs...), c.opt)
			for id, f := range tr.Finished {
				if f.Reason != engine.FinishStop {
					t.Errorf("%s finished %+v, want stop", id, f)
				}
			}
			preempted, drafts, overlapped := 0, 0, false
			for i, s := range tr.Steps {
				preempted += len(s.Batch.Preempted)
				for _, r := range s.Batch.Reqs {
					drafts += r.Drafts
				}
				overlapped = overlapped || i > 0 && s.Batch.ID != tr.Steps[i-1].Batch.ID+1
			}
			// Each case reaches the behaviour it names, so passing is not vacuous.
			if c.preempts && preempted == 0 {
				t.Error("the tight-KV case never preempted")
			}
			if c.opt.Accepted != nil && drafts == 0 {
				t.Error("the drafting case verified no drafts")
			}
		})
	}
}

// The protocol errors a simulator relies on: completing an unknown batch, finishing an unknown
// request (a no-op) and an unknown transfer. The factory builds one batch in flight (see
// TestFactoryRefuses), so completing out of order is checked on an engine built with two slots
// directly, the queue the batch-queue work will open (https://github.com/inference-sim/inference-sim/issues/2605).
func TestProtocolErrors(t *testing.T) {
	if err := enginetest.CheckProtocolErrors(build(t, "max_num_batched_tokens: 32\n"),
		req("a", 40, 3), req("b", 40, 3)); err != nil {
		t.Fatal(err)
	}
	twoSlots := func() (engine.Engine, error) {
		cfg, err := decodeConfig(block(t, "max_num_batched_tokens: 32\n"))
		if err != nil {
			return nil, err
		}
		st, err := resolve(cfg)
		if err != nil {
			return nil, err
		}
		st.queueSize = 2
		return newEngine(st, FixedPricer(100))
	}
	if e, err := twoSlots(); err != nil || e.InFlightLimit() != 2 {
		t.Fatalf("two-slot engine: %v, %v", e, err)
	}
	if err := enginetest.CheckProtocolErrors(twoSlots, req("a", 40, 3), req("b", 40, 3)); err != nil {
		t.Fatal(err)
	}
}

// An unstated async_scheduling resolves as VllmConfig resolves it
// (vllm/config/vllm.py:1585-1644@5df63a72): on, so the batch queue holds two batches, unless the
// draft method is not one async scheduling supports or PP runs on the V1 runner; a stated value
// stands.
func TestUnstatedAsyncSchedulingResolvesAsVLLMDoes(t *testing.T) {
	unstated := func(extra string) engine.Spec {
		s := spec(t, extra)
		for i := 0; i+1 < len(s.Config.Content); i += 2 {
			if s.Config.Content[i].Value == "async_scheduling" {
				s.Config.Content = append(s.Config.Content[:i], s.Config.Content[i+2:]...)
				break
			}
		}
		return s
	}
	for _, c := range []struct {
		name  string
		s     engine.Spec
		limit int
	}{
		{"unstated", unstated(""), 2},
		{"unstated with an EAGLE drafter", unstated("speculative_config: {method: eagle, num_speculative_tokens: 2}\n"), 2},
		{"unstated with PP on the V2 runner", unstated("use_v2_model_runner: true\npipeline_parallel_size: 2\n"), 3},
		{"stated off", spec(t, ""), 1},
		{"stated on", spec(t, "async_scheduling: true\n"), 2},
	} {
		e, err := Factory{Pricer: fixed}.New(c.s)
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		if got := e.InFlightLimit(); got != c.limit {
			t.Errorf("%s: InFlightLimit %d, want %d", c.name, got, c.limit)
		}
	}
	// With PP on the V1 runner it resolves off, so the engine would run synchronous PP, which the
	// factory refuses by name (not as async scheduling on the V1 runner, which vLLM refuses).
	_, err := Factory{Pricer: fixed}.New(unstated("pipeline_parallel_size: 2\n"))
	if err == nil || !strings.Contains(err.Error(), "synchronous pipeline parallelism") {
		t.Errorf("unstated with PP on the V1 runner: err %v, want the synchronous-PP refusal", err)
	}
}

// The engine is built through blis-schemas' registry from an opaque spec, as a simulator
// builds any engine; Register is idempotent.
func TestBuildsThroughTheRegistry(t *testing.T) {
	Register(Factory{Pricer: fixed})
	Register(Factory{Pricer: fixed})
	s := spec(t, "")
	enginetest.TestEngine(t, func() (engine.Engine, error) { return engine.New(s) },
		arrivals(req("a", 40, 6), req("b", 70, 3)), enginetest.Options{})
}

// InFlightLimit is vLLM's max_concurrent_batches (vllm/config/vllm.py:588-599@4ba787ec): 1 for a
// synchronous engine on one pipeline stage, 2 with async scheduling on the V1 runner, and pp + 1
// with it on the V2 runner. Synchronous PP, pp batches, is refused (TestFactoryRefuses).
func TestInFlightLimitIsMaxConcurrentBatches(t *testing.T) {
	for _, c := range []struct {
		extra string
		want  int
	}{
		{"", 1},
		{"async_scheduling: true\n", 2},
		{"async_scheduling: true\nuse_v2_model_runner: true\npipeline_parallel_size: 2\n", 3},
	} {
		e, err := build(t, c.extra)()
		if err != nil {
			t.Fatalf("%q: %v", c.extra, err)
		}
		if got := e.InFlightLimit(); got != c.want {
			t.Errorf("%q: InFlightLimit %d, want %d", c.extra, got, c.want)
		}
	}
}

// The factory refuses what it does not model or what vLLM refuses, each with its reason, and
// never builds a v0.32.0 engine for another release (#2021 B6).
// n-gram speculation builds, runs to completion and keeps every law of the engine contract
// (design VLM-1; the tier-2 scenarios spec-ngram and spec-ngram-prefix-hit show its scheduling
// against vLLM's own Scheduler). Its accepted drafts are the simulator's input, as the EAGLE
// family's are.
func TestNgramSpeculationBuildsAndKeepsTheContractsLaws(t *testing.T) {
	tr := enginetest.TestEngine(t, build(t, "speculative_config: {method: ngram, num_speculative_tokens: 3}\n"),
		arrivals(req("a", 40, 12), req("b", 70, 7), req("c", 20, 9)),
		enginetest.Options{Accepted: func(engine.Batch, engine.Scheduled) int { return 2 }})
	for id, f := range tr.Finished {
		if f.Reason != engine.FinishStop {
			t.Errorf("%s finished %+v, want stop", id, f)
		}
	}
	if len(tr.Finished) != 3 {
		t.Errorf("%d requests finished, want 3", len(tr.Finished))
	}
}

func TestFactoryRefuses(t *testing.T) {
	f := Factory{Pricer: fixed}
	for _, c := range []struct {
		name, version, extra, want string
	}{
		{"another release", "0.32.0", "", "this build models vLLM " + Version},
		{"an unknown key", Version, "max_num_seqz: 3\n", "max_num_seqz"},
		{"no KV blocks", Version, "num_gpu_blocks: 1\n", "num_gpu_blocks"},
		{"an unknown policy", Version, "scheduling_policy: sjf\n", "fcfs and priority"},
		// vLLM refuses a stated async_scheduling beside ngram (vllm/config/vllm.py:1566-1576@5df63a72);
		// stated off, or unstated (which resolves to synchronous), it builds (TestFactoryAccepts).
		{"async scheduling stated with ngram", Version, "async_scheduling: true\nspeculative_config: {method: ngram, num_speculative_tokens: 3}\n", "only supported with"},
		{"an unmodelled draft method", Version, "speculative_config: {method: medusa, num_speculative_tokens: 3}\n", "not built"},
		{"a drafter whose slots the deployment cannot state", Version, "speculative_config: {method: draft_model, num_speculative_tokens: 3}\n", "not built"},
		{"dspark on the V1 runner", Version, "speculative_config: {method: dspark, num_speculative_tokens: 3}\n", "V2 model runner"},
		// The resolved runner decides, not either statement alone (vllm/config/vllm.py:2976-2979@5df63a72):
		// an env key saying V1 refuses DSpark, and a field saying V1 beside an env key saying V2
		// is refused as the contradiction it is, before DSpark could be built on either.
		{"the V1 runner as its env key", Version, "use_v2_model_runner: null\n" +
			"env: {VLLM_USE_V2_MODEL_RUNNER: \"0\"}\nspeculative_config: {method: dspark, num_speculative_tokens: 3}\n", "no longer supported"},
		{"dspark on the V1 runner, the env saying V2", Version, "speculative_config: {method: dspark, num_speculative_tokens: 3}\n" +
			"env: {VLLM_USE_V2_MODEL_RUNNER: \"1\"}\n", "disagree"},
		// use_v2_model_runner restates the env key, so the two must agree (the case above); a stated 0 is
		// refused before they are compared.
		{"the runner field true and its env key 0", Version, "use_v2_model_runner: true\n" +
			"env: {VLLM_USE_V2_MODEL_RUNNER: \"0\"}\n", "no longer supported"},
		{"an mtp drafter without its layer count", Version, "speculative_config: {method: mtp, num_speculative_tokens: 2}\n", "mtp_nextn_predict_layers"},
		{"V1 runner with PP and async", Version, "async_scheduling: true\npipeline_parallel_size: 2\n", "V1 model runner"},
		{"prefix_match_unit", Version, "prefix_match_unit: 8\n", "prefix_match_unit"},
		{"max_cpu_loras", Version, "max_cpu_loras: 4\n", "max_cpu_loras"},
		{"active seqs above max_num_seqs", Version, "max_num_active_seqs: 9\n", "max_num_active_seqs"},
		// What vLLM v0.32.0 refuses at startup (review I1, S10, S11).
		{"a KV pool below one max_model_len sequence", Version, "num_gpu_blocks: 32\n", "cannot hold one max_model_len"},
		{"a budget below max_num_seqs", Version, "max_num_seqs: 8\nmax_num_batched_tokens: 7\n", "below max_num_seqs"},
		{"a negative max_num_scheduled_tokens", Version, "max_num_scheduled_tokens: -1\n", "max_num_scheduled_tokens -1 is negative"},
		{"a negative long-prefill threshold", Version, "long_prefill_token_threshold: -1\n", "long_prefill_token_threshold -1 is negative"},
		{"a negative max_num_active_seqs", Version, "max_num_active_seqs: -1\n", "max_num_active_seqs -1 is negative"},
		{"a negative max_loras", Version, "max_loras: -1\n", "max_loras -1 is negative"},
		{"a NaN watermark", Version, "watermark: .nan\n", "watermark NaN is outside"},
		{"mamba_cache_mode on a model with no Mamba hook", Version, "mamba_cache_mode: align\n", "mamba_cache_mode \"align\" runs as \"align\", away from the default \"none\""},
		{"swa_bounded_replay false beside a bounded-replay layer", Version, "swa_bounded_replay: false\nkv_layers:\n- {count: 1, spec: sliding_window_mla, sliding_window: 128, num_kv_heads: 1, head_size: 512, block_size: 32, state_bytes: 584, bounded_replay: true}\n- {count: 1, spec: mla, num_kv_heads: 1, head_size: 512, block_size: 128, tokens_per_state: 4, state_bytes: 584}\n", "swa_bounded_replay is false but"},
		{"a pipeline_parallel_size of 0", Version, "pipeline_parallel_size: 0\n", "pipeline_parallel_size must be stated"},
		// A DP rank's batch queue is diff-tested on one pipeline stage (oracle/run_dp.py).
		{"DP with pipeline parallelism", Version, "data_parallel_size: 2\npipeline_parallel_size: 2\n", "data parallelism with pipeline parallelism"},
		// The adapter's batch queue diverges from vLLM's without async scheduling under PP.
		{"synchronous pipeline parallelism", Version, "pipeline_parallel_size: 2\n", "synchronous pipeline parallelism"},
		// An env key the engine does not read is refused, naming it (blis-schemas' Env rule).
		{"an env key the engine does not read", Version, "env: {VLLM_MARLIN_USE_ATOMIC_ADD: \"1\"}\n", "VLLM_MARLIN_USE_ATOMIC_ADD"},
		{"env keys are named in order", Version, "env: {VLLM_B: \"1\", VLLM_A: \"1\"}\n", "VLLM_A, VLLM_B"},
		// Adaptive verification: vLLM's own refusals the factory can see
		// (vllm/config/vllm.py:2980-2981, 3001-3032@5df63a72).
		{"adaptive verification on the V1 runner", Version, "speculative_config: {method: eagle3, num_speculative_tokens: 3, enable_adaptive_verification: true}\nuse_v2_model_runner: false\n", "adaptive draft verification runs only on the V2 model runner"},
		{"adaptive verification with LoRA", Version, "use_v2_model_runner: true\nmax_loras: 2\nspeculative_config: {method: dspark, num_speculative_tokens: 3, enable_adaptive_verification: true}\n", "not currently compatible with LoRA"},
		{"adaptive verification without full CUDA graphs", Version, "use_v2_model_runner: true\nspeculative_config: {method: dspark, num_speculative_tokens: 3, enable_adaptive_verification: true}\ncompilation_config: {cudagraph_mode: PIECEWISE}\n", "requires full CUDA graphs"},
		{"adaptive verification with a lowercase piecewise mode", Version, "use_v2_model_runner: true\nspeculative_config: {method: dspark, num_speculative_tokens: 3, enable_adaptive_verification: true}\ncompilation_config: {cudagraph_mode: piecewise}\n", "requires full CUDA graphs"},
		{"adaptive verification with PP", Version, "use_v2_model_runner: true\npipeline_parallel_size: 2\nspeculative_config: {method: dspark, num_speculative_tokens: 3, enable_adaptive_verification: true}\n", "pipeline parallelism"},
		// What core/rulepack/v0_33 refuses in an engine block (inference-sim issue 2021 B11 step 2).
		{"a cache dtype v0.32.0 does not accept", Version, "kv_cache_dtype: fp9\n", "enum-values-known"},
		{"an all2all backend v0.32.0 does not accept", Version, "all2all_backend: carrier_pigeon\n", "all2all-backend-known"},
		{"a moe backend v0.32.0 does not accept", Version, "moe_backend: flashinfer_moe_ep_mega_cutedsl\n", "moe_backend"},
		// No plugin can register an MLA prefill backend that is not a Python identifier
		// (vllm/v1/attention/backends/mla/prefill/registry.py:85-86@5df63a72), so vLLM refuses it
		// at startup whatever plugins are loaded, and so does the factory.
		{"an MLA prefill backend no plugin can register", Version, "attention_config: {mla_prefill_backend: flash-attn}\n", "mla-prefill-backend-known"},
	} {
		s := spec(t, c.extra)
		s.UpstreamVersion = c.version
		_, err := f.New(s)
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: err %v, want one naming %q", c.name, err, c.want)
		}
	}
	// BLIS's older host schedulers have no vLLM counterpart: the refusal names the policy and
	// cites the issue that tracks it (X28).
	for _, policy := range []string{"sjf", "reverse-priority"} {
		_, err := f.New(spec(t, "scheduling_policy: "+policy+"\n"))
		for _, want := range []string{fmt.Sprintf("scheduling_policy %q", policy), "inference-sim/inference-sim#2158"} {
			if err == nil || !strings.Contains(err.Error(), want) {
				t.Errorf("scheduling_policy %s: err %v, want one naming %q", policy, err, want)
			}
		}
	}
	// Settings vLLM resolves from facts the deployment cannot state must be stated.
	// max_num_seqs and max_num_batched_tokens: vllm serve sizes them from the GPU, and
	// SchedulerConfig's own values are test defaults (review I7). An unstated async_scheduling
	// resolves as vLLM resolves it (resolveAsync), so it is not among these.
	for _, missing := range []string{"block_size", "max_model_len", "use_v2_model_runner", "max_num_seqs",
		"max_num_batched_tokens", "pipeline_parallel_size"} {
		var kept []string
		for _, l := range strings.Split(strings.TrimSpace(base), "\n") {
			if !strings.HasPrefix(l, missing+":") {
				kept = append(kept, l)
			}
		}
		var n yaml.Node
		if err := yaml.Unmarshal([]byte(strings.Join(kept, "\n")), &n); err != nil {
			t.Fatal(err)
		}
		_, err := f.New(engine.Spec{Kind: Kind, UpstreamVersion: Version, Config: *n.Content[0]})
		if err == nil || !strings.Contains(err.Error(), missing) {
			t.Errorf("unstated %s: err %v, want one naming it", missing, err)
		}
	}
	if _, err := (Factory{}).New(spec(t, "")); err == nil || !strings.Contains(err.Error(), "Pricer") {
		t.Errorf("no pricer: err %v", err)
	}
}

// The settings the factory accepts beside its refusals: the one env key it reads, adaptive
// verification where vLLM v0.32.0 starts with it, and the rules pack's warnings, which are not
// refusals.
func TestFactoryAccepts(t *testing.T) {
	for _, c := range []struct{ name, extra string }{
		{"the V2 runner as its env key", "use_v2_model_runner: null\nenv: {VLLM_USE_V2_MODEL_RUNNER: \"1\"}\n"},
		// The AsyncScheduler's placeholder drafts are diff-tested (core/engine t3-async-mtp*, t3-async-dspark).
		{"async with drafts", "async_scheduling: true\nspeculative_config: {method: eagle3, num_speculative_tokens: 3}\n"},
		// The closest neighbours of the ngram refusal: async stated off, and async left to resolve
		// (which falls back to synchronous for ngram, vllm/config/vllm.py:1598-1606@5df63a72).
		{"ngram with async stated off", "async_scheduling: false\nspeculative_config: {method: ngram, num_speculative_tokens: 3}\n"},
		{"ngram with async unstated", "speculative_config: {method: ngram, num_speculative_tokens: 3}\n"},
		{"the runner field and its env key agreeing", "use_v2_model_runner: true\nenv: {VLLM_USE_V2_MODEL_RUNNER: \"1\"}\n" +
			"speculative_config: {method: dspark, num_speculative_tokens: 3}\n"},
		{"dspark on V2 by its env key", "use_v2_model_runner: null\nenv: {VLLM_USE_V2_MODEL_RUNNER: \"1\"}\n" +
			"speculative_config: {method: dspark, num_speculative_tokens: 3}\n"},
		{"adaptive verification on V2 with full graphs", "use_v2_model_runner: true\ncompilation_config: {cudagraph_mode: FULL_DECODE_ONLY}\n" +
			"speculative_config: {method: dspark, num_speculative_tokens: 3, enable_adaptive_verification: true}\n"},
		// vLLM upper-cases the mode before it parses it (vllm/config/compilation.py:873-879@5df63a72).
		{"adaptive verification with a lowercase full mode", "use_v2_model_runner: true\ncompilation_config: {cudagraph_mode: full_decode_only}\n" +
			"speculative_config: {method: dspark, num_speculative_tokens: 3, enable_adaptive_verification: true}\n"},
		// The factory sees one engine block and not the pool's parallel block, so EPLB beside
		// expert parallelism is a shape the block can have; eplb-needs-expert-parallelism is the
		// whole-document validator's (core/rulepack/v0_33 TestEPLBNeedsExpertParallelism).
		{"EPLB stated in the block alone", "enable_eplb: true\n"},
		{"adaptive verification at vLLM's default graph mode", "use_v2_model_runner: true\n" +
			"speculative_config: {method: dspark, num_speculative_tokens: 3, enable_adaptive_verification: true}\n"},
		{"adaptive verification stated off, on the V1 runner", "speculative_config: {method: eagle3, num_speculative_tokens: 3, " +
			"enable_adaptive_verification: false}\n"},
		// quantization-known is a warning: vLLM admits out-of-tree methods the pack cannot list.
		{"an out-of-tree quantization method", "quantization: my_out_of_tree_method\n"},
		// mla-prefill-backend-known is a warning too (vllm serve loads plugins before it parses the
		// flag, and a plugin can register a new backend name: vllm/engine/arg_utils.py:3202,
		// vllm/v1/attention/backends/mla/prefill/registry.py:190@5df63a72), which the rules pack's
		// own tests cover. The factory then refuses any stated mla_prefill_backend as unmodelled
		// (TestEveryNotModelledFieldIsRefusedOrExplained).
	} {
		if _, err := build(t, c.extra)(); err != nil {
			t.Errorf("%s: refused: %v", c.name, err)
		}
	}
}

// The factory checks core/rulepack/v0_33 over the engine block alone, so it refuses only what the block
// decides. The pool's other parallel widths are not in the block: a rule clause that turns on
// them is the caller's, which validates the whole document set. dp_shared_memory "requires dp
// above 1" (engram-config-valid), which the block cannot state, and it requires cpu_offload,
// which the block does state (vllm/config/engram.py@5df63a72).
func TestFactoryRulesRefuseOnlyWhatTheBlockStates(t *testing.T) {
	if _, err := build(t, "engram_config: {dp_shared_memory: true}\n")(); err != nil {
		t.Errorf("dp_shared_memory with its defaults: refused: %v", err)
	}
	_, err := build(t, "engram_config: {dp_shared_memory: true, cpu_offload: false}\n")()
	switch {
	case err == nil || !strings.Contains(err.Error(), "dp_shared_memory requires cpu_offload"):
		t.Errorf("dp_shared_memory without cpu_offload: err %v, want the block's own refusal", err)
	case strings.Contains(err.Error(), "dp above 1"):
		t.Errorf("dp_shared_memory without cpu_offload: err %v names the data-parallel width, which the block "+
			"does not state", err)
	}
	if _, err := build(t, "engram_config: {use_thp: true, dp_shared_memory: true}\n")(); err == nil ||
		!strings.Contains(err.Error(), "use_thp requires cpu_offload and not dp_shared_memory") {
		t.Errorf("use_thp with dp_shared_memory: err %v, want the block's own refusal", err)
	}
	if _, err := build(t, "kv_cache_dtype: fp9\n")(); err == nil || !strings.Contains(err.Error(), "enum-values-known") {
		t.Errorf("a cache dtype v0.32.0 does not accept: err %v, want the value-list refusal", err)
	}
}

// A rule clause that turns on the tensor-parallel width, which the engine block does not state,
// refuses nothing in the factory, whichever width it asks for; one the block decides refuses.
func TestFactoryRulesIgnoreClausesOnUnstatedWidths(t *testing.T) {
	var e engineconfig.Engine
	for _, c := range []struct {
		name   string
		pp     int
		fires  func(deployment.Parallelism) bool
		refuse bool
	}{
		{"needs tp above 1", 1, func(pl deployment.Parallelism) bool { return pl.TP <= 1 }, false},
		{"needs tp of 1", 1, func(pl deployment.Parallelism) bool { return pl.TP > 1 }, false},
		{"needs dp above 1", 1, func(pl deployment.Parallelism) bool { return pl.DP <= 1 }, false},
		{"needs dp of 1", 1, func(pl deployment.Parallelism) bool { return pl.DP > 1 }, false},
		{"refused but at tp 1 and dp 2", 1, func(pl deployment.Parallelism) bool { return pl.TP != 1 || pl.DP != 2 }, false},
		{"refused but at tp 2 and dp 1", 1, func(pl deployment.Parallelism) bool { return pl.TP != 2 || pl.DP != 1 }, false},
		{"refused whatever the widths", 1, func(deployment.Parallelism) bool { return true }, true},
		// pipeline_parallel_size is stated, so a clause on it decides (ModelSequenceParallel
		// reads it): the stated pp is what the pack sees.
		{"refused at the stated pp", 2, func(pl deployment.Parallelism) bool { return pl.PP == 2 }, true},
		{"refused only at another pp", 2, func(pl deployment.Parallelism) bool { return pl.PP != 2 }, false},
		{"refused at pp 1, stated 1", 1, func(pl deployment.Parallelism) bool { return pl.PP == 1 }, true},
	} {
		fires := c.fires
		probe := &pack.Pack{Version: "0.32.0", Rules: []pack.Rule{{Name: "probe", Check: func(in pack.Input, out *validate.Problems) {
			if fires(in.Deployment.Pools[0].Parallel) {
				out.RuleErrorf("probe", "pools[0].engine: refused")
			}
		}}}}
		if err := checkRulesWith(probe, e, c.pp); (err != nil) != c.refuse {
			t.Errorf("%s: err %v, want refused=%v", c.name, err, c.refuse)
		}
	}
}

// The smallest KV pool vLLM starts with, one max_model_len sequence beside the null block, is
// built, and a request that fills the window on it is admitted and finishes: the startup check
// refuses exactly the pools vLLM refuses, so no built engine leaves a request waiting for ever
// behind the idle poll (review I1, S12).
func TestTheSmallestPoolVLLMStartsServesAFullWindow(t *testing.T) {
	// max_model_len 128 in 16-token blocks needs 8 blocks, plus the null block.
	tr := enginetest.TestEngine(t, build(t, "num_gpu_blocks: 9\nmax_model_len: 128\n"),
		arrivals(req("full", 100, 28)), enginetest.Options{})
	if f := tr.Finished["full"]; f.Reason != engine.FinishStop || f.OutputTokens != 28 {
		t.Errorf("full-window request finished %+v, want stop after 28 tokens", f)
	}
	if _, err := build(t, "num_gpu_blocks: 8\nmax_model_len: 128\n")(); err == nil ||
		!strings.Contains(err.Error(), "cannot hold one max_model_len") {
		t.Errorf("one block fewer: err %v, want the startup refusal", err)
	}
}

// Under decode context parallelism a block spans block_size x dcp tokens, so the smallest pool vLLM
// starts with holds a window dcp times longer, and the engine-core start-up check and the scheduler's
// pool agree on it: the check admits exactly the pools whose spans hold one max_model_len request
// (FullAttentionSpec.max_memory_usage_bytes divides the length by dcp,
// vllm/v1/kv_cache_interface.py:643-648@4ba787ec), and a request that fills the window on such a pool
// is served, where a check that ignored dcp refused the pool and one that divided without the pool
// holding spans would start an engine a long request waits behind for ever (#2599).
func TestUnderDecodeContextParallelismTheSmallestPoolHoldsADCPTimesLongerWindow(t *testing.T) {
	// max_model_len 1024 in 16-token blocks at dcp 8 needs 1024 / 128 = 8 spans, plus the null block.
	tr := enginetest.TestEngine(t, build(t, "num_gpu_blocks: 9\nmax_model_len: 1024\ndecode_context_parallel_size: 8\n"),
		arrivals(req("full", 1000, 24)), enginetest.Options{})
	if f := tr.Finished["full"]; f.Reason != engine.FinishStop || f.OutputTokens != 24 {
		t.Errorf("full-window request finished %+v, want stop after 24 tokens", f)
	}
	if _, err := build(t, "num_gpu_blocks: 8\nmax_model_len: 1024\ndecode_context_parallel_size: 8\n")(); err == nil ||
		!strings.Contains(err.Error(), "cannot hold one max_model_len") || !strings.Contains(err.Error(), "blocks of 128") {
		t.Errorf("one span fewer: err %v, want the startup refusal at the 128-token span", err)
	}
	// Without DCP the same pool is far too small for the same window.
	if _, err := build(t, "num_gpu_blocks: 9\nmax_model_len: 1024\n")(); err == nil {
		t.Error("nine 16-token blocks started a 1024-token window without DCP")
	}
}

// One build models one release: any other the spec states is refused, naming both.
func TestAnotherReleaseIsRefused(t *testing.T) {
	for _, v := range []string{"0.29.0", "0.31.0", "0.32.0", "0.34.0", ""} {
		s := spec(t, "")
		s.UpstreamVersion = v
		_, err := Factory{Pricer: fixed}.New(s)
		if err == nil || !strings.Contains(err.Error(), "models vLLM "+Version) ||
			!strings.Contains(err.Error(), fmt.Sprintf("%q is refused", v)) {
			t.Errorf("release %q: err %v, want a refusal naming %s and the stated release", v, err, Version)
		}
	}
}

// Input checks are the input processor's (vllm/v1/engine/input_processor.py:565-602@4ba787ec):
// an empty prompt, a prompt that fills the window, an adapter while LoRA is off, and a
// duplicate ID are refused.
func TestAddRefuses(t *testing.T) {
	e, err := build(t, "")()
	if err != nil {
		t.Fatal(err)
	}
	if err := e.Add(req("ok", 10, 2), 0); err != nil {
		t.Fatal(err)
	}
	lora := req("lora", 10, 2)
	lora.Adapter = "a1"
	for name, r := range map[string]engine.Request{
		"empty prompt": req("empty", 0, 2), "prompt fills the window": req("long", 512, 2),
		"no output": req("none", 10, 0), "duplicate": req("ok", 10, 2), "adapter with LoRA off": lora,
	} {
		if err := e.Add(r, 0); err == nil {
			t.Errorf("%s was accepted", name)
		}
	}
}

// A client abort finishes a request through Finish, frees its blocks, and its batch's later
// output is not emitted; finishing it again, or an unknown request, is a no-op.
func TestFinishAbortsAndFrees(t *testing.T) {
	e, err := build(t, "")()
	if err != nil {
		t.Fatal(err)
	}
	if err := e.Add(req("a", 40, 20), 0); err != nil {
		t.Fatal(err)
	}
	b, err := e.Schedule(0)
	if err != nil || b.Empty() {
		t.Fatalf("schedule: %v %v", b, err)
	}
	if err := e.Finish("a", engine.FinishAbort, 5); err != nil {
		t.Fatal(err)
	}
	if err := e.Finish("a", engine.FinishAbort, 6); err != nil {
		t.Fatal(err)
	}
	res, err := e.Complete(b.ID, engine.Outcome{}, 100)
	if err != nil {
		t.Fatal(err)
	}
	if res.Emitted["a"] != 0 || len(res.Finished) != 0 {
		t.Errorf("an aborted request emitted %v, finished %v", res.Emitted, res.Finished)
	}
	if s := e.Snapshot(); s.KVBlocksUsed != 0 || s.Running != 0 || s.Waiting != 0 {
		t.Errorf("after the abort: %+v, want nothing held", s)
	}
}

// A request's prefix shared with an earlier one is a prefix-cache hit at admission, reported
// on the batch as CachedTokens and in the prefix-cache counters.
func TestPrefixHitIsReported(t *testing.T) {
	e, err := build(t, "")()
	if err != nil {
		t.Fatal(err)
	}
	a, b := req("x", 48, 1), req("x", 48, 1)
	a.ID, b.ID = "first", "second"
	run := func(r engine.Request) engine.Batch {
		if err := e.Add(r, 0); err != nil {
			t.Fatal(err)
		}
		bt, err := e.Schedule(0)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := e.Complete(bt.ID, engine.Outcome{}, 1); err != nil {
			t.Fatal(err)
		}
		return bt
	}
	first := run(a)
	second := run(b)
	if second.Reqs[0].CachedTokens != 32 {
		t.Errorf("the second request's cached tokens: %d, want 32 (two full blocks; the last is recomputed)", second.Reqs[0].CachedTokens)
	}
	// Both admissions looked the prompt up, the first missing: a simulator's hit rate counts
	// each over its whole prompt, as vLLM's prefix-cache stats do.
	if !first.Reqs[0].PrefixLookup || !second.Reqs[0].PrefixLookup {
		t.Errorf("PrefixLookup = %v, %v; want both admissions reported as lookups",
			first.Reqs[0].PrefixLookup, second.Reqs[0].PrefixLookup)
	}
	m := e.Metrics(2)
	hits, err := m.Value("vllm:prefix_cache_hits")
	if err != nil || hits != 32 {
		t.Errorf("vllm:prefix_cache_hits = %v (%v), want 32", hits, err)
	}
}

// With prefix caching off the engine looks nothing up, so no admission is reported as a lookup
// (record_prefix_cache_stats counts only a lookup that ran, kv_cache_manager.py:251-264@4ba787ec).
func TestNoPrefixLookupWithoutPrefixCaching(t *testing.T) {
	e, err := build(t, "enable_prefix_caching: false\n")()
	if err != nil {
		t.Fatal(err)
	}
	if err := e.Add(req("x", 48, 1), 0); err != nil {
		t.Fatal(err)
	}
	b, err := e.Schedule(0)
	if err != nil || b.Empty() {
		t.Fatalf("the request did not run: %v", err)
	}
	if b.Reqs[0].PrefixLookup {
		t.Error("an engine without prefix caching reported a prefix-cache lookup")
	}
}

// Metrics exposes the exact families as Prometheus names them: counters without _total in the
// family name, histograms with their buckets, and the scheduler gauges after the last step.
func TestMetricsFamilies(t *testing.T) {
	var last engine.Engine
	newE := func() (engine.Engine, error) {
		e, err := build(t, "")()
		last = e
		return e, err
	}
	tr := enginetest.TestEngine(t, newE, arrivals(req("a", 40, 6), req("b", 70, 3)), enginetest.Options{})
	m := last.Metrics(tr.End)
	for name, want := range map[string]float64{
		"vllm:num_requests_running": 0, "vllm:num_requests_waiting": 0, "vllm:generation_tokens": 9,
		"vllm:prompt_tokens": 110,
	} {
		got, err := m.Value(name)
		if err != nil || got != want {
			t.Errorf("%s = %v (%v), want %v", name, got, err, want)
		}
	}
	h, ok := m.Family("vllm:request_generation_tokens")
	if !ok || h.Kind != engine.Histogram {
		t.Fatalf("vllm:request_generation_tokens: %+v", h)
	}
	var count float64
	for _, s := range h.Samples {
		if s.Name == "vllm:request_generation_tokens_count" {
			count = s.Value
		}
	}
	if count != 2 {
		t.Errorf("request_generation_tokens_count %v, want 2", count)
	}
	succ, ok := m.Family("vllm:request_success")
	if !ok || succ.Kind != engine.Counter {
		t.Fatalf("vllm:request_success: %+v", succ)
	}
	for _, s := range succ.Samples {
		if s.Labels["finished_reason"] == "stop" && s.Value != 2 {
			t.Errorf("request_success{stop} %v, want 2", s.Value)
		}
	}
}

func ExampleFactory() {
	var n yaml.Node
	_ = yaml.Unmarshal([]byte("block_size: 16\nmax_num_seqs: 8\nmax_num_batched_tokens: 256\nmax_model_len: 4096\n"+
		"num_gpu_blocks: 1024\nuse_v2_model_runner: true\nasync_scheduling: false\npipeline_parallel_size: 1\n"), &n)
	e, err := Factory{Pricer: func(engine.Spec) (Pricer, error) { return FixedPricer(1000), nil }}.New(
		engine.Spec{Kind: Kind, UpstreamVersion: Version, Config: *n.Content[0]})
	if err != nil {
		panic(err)
	}
	fmt.Println(e.InFlightLimit())
	// Output: 1
}

// Acceptance is the outcome's (#2021 B3): a decode that verifies K drafts emits one sampled
// token plus the drafts the outcome accepted, never more than it verified, so with EAGLE3 K=3
// and two accepted each verify step, an output of 9 tokens takes the prefill's first token
// and then three per decode.
func TestAcceptanceIsTheOutcomes(t *testing.T) {
	for _, c := range []struct {
		accepted, wantMax int
	}{{0, 1}, {2, 3}, {7, 4}} {
		tr := enginetest.TestEngine(t, build(t, "speculative_config: {method: eagle3, num_speculative_tokens: 3}\n"),
			arrivals(req("a", 20, 13)), enginetest.Options{
				Accepted: func(engine.Batch, engine.Scheduled) int { return c.accepted }})
		most := 0
		for _, s := range tr.Steps {
			most = max(most, s.Result.Emitted["a"])
		}
		if most != c.wantMax {
			t.Errorf("accepted %d: at most %d tokens a step, want %d", c.accepted, most, c.wantMax)
		}
		if f := tr.Finished["a"]; f.OutputTokens != 13 {
			t.Errorf("accepted %d: finished %+v, want all 13 tokens", c.accepted, f)
		}
	}
}

// The batch queue keeps the contract's laws (enginetest): with async scheduling two batches may
// be in flight, each completes in order, and every request finishes.
func TestBatchQueueKeepsTheContract(t *testing.T) {
	for _, extra := range []string{"async_scheduling: true\n",
		"async_scheduling: true\nuse_v2_model_runner: true\npipeline_parallel_size: 2\n"} {
		enginetest.TestEngine(t, build(t, extra),
			arrivals(req("a", 40, 6), req("b", 70, 3), req("c", 300, 9), req("d", 12, 1)), enginetest.Options{})
	}
}

// stagedPricer prices a step as one stage per pipeline rank, the later stages heavier, so a
// pipelined driver's overlap is visible.
type stagedPricer struct{ stages int }

func (p stagedPricer) StepTime(b engine.Batch) engine.Duration {
	var sum engine.Duration
	for _, d := range p.StageTimes(b) {
		sum += d
	}
	return sum
}

func (p stagedPricer) StageTimes(b engine.Batch) []engine.Duration {
	out := make([]engine.Duration, p.stages)
	for i := range out {
		out[i] = engine.Duration(50*(i+1)) + engine.Duration(b.Tokens())
	}
	return out
}

// Under pipeline parallelism the engine reports its batches' stages (engine.Pipelined), one
// per pipeline_parallel_size and summing to StepTime, and keeps every contract law when a
// driver overlaps its in-flight batches one per stage. A pricer that does not split gives one
// stage, the whole step.
func TestAPipelinedEngineReportsItsStages(t *testing.T) {
	const extra = "pipeline_parallel_size: 2\nuse_v2_model_runner: true\nasync_scheduling: true\n"
	s := spec(t, extra)
	newEngine := func() (engine.Engine, error) {
		return Factory{Pricer: func(engine.Spec) (Pricer, error) { return stagedPricer{2}, nil }}.New(s)
	}
	tr := enginetest.TestEngine(t, newEngine, arrivals(req("a", 40, 4), req("b", 40, 4), req("c", 40, 4)),
		enginetest.Options{})
	e, err := newEngine()
	if err != nil {
		t.Fatal(err)
	}
	p, ok := e.(engine.Pipelined)
	if !ok {
		t.Fatal("the engine is not engine.Pipelined")
	}
	overlapped := false
	for i, st := range tr.Steps {
		stages := p.StageTimes(st.Batch)
		if len(stages) != 2 {
			t.Fatalf("step %d: %d stages under pp 2", i, len(stages))
		}
		if stages[0]+stages[1] != e.StepTime(st.Batch) {
			t.Errorf("step %d: stages %v do not sum to %d", i, stages, e.StepTime(st.Batch))
		}
		if i > 0 && st.Start < tr.Steps[i-1].End {
			overlapped = true
		}
	}
	if !overlapped {
		t.Error("no batch started before the one ahead of it ended: the stages did not overlap")
	}
	single, err := build(t, "")()
	if err != nil {
		t.Fatal(err)
	}
	b := engine.Batch{Reqs: []engine.Scheduled{{ID: "x", Tokens: 3}}}
	if st := single.(engine.Pipelined).StageTimes(b); len(st) != 1 || st[0] != single.StepTime(b) {
		t.Errorf("a one-stage engine reports %v", st)
	}
}

// Every schedule is one execute_model call, which advances a pipeline rank's sampled-token ring
// even when it ran no tokens (model_runner.py:1729-1747, pp_utils.py:125-137@5df63a72), so the
// engine counts its runner steps with the empty schedules the contract does not put in flight.
// One request at pp 2 under async scheduling alternates a decode with an empty schedule (the
// AsyncScheduler holds a decode back until its previous token is in, async_scheduler.py:
// 52-57@5df63a72): its batches are runner steps 0, 2, 4.
func TestRunnerStepsCountEmptySchedules(t *testing.T) {
	e, err := build(t, "async_scheduling: true\nuse_v2_model_runner: true\npipeline_parallel_size: 2\n")()
	if err != nil {
		t.Fatal(err)
	}
	if err := e.Add(req("a", 8, 4), 0); err != nil {
		t.Fatal(err)
	}
	rs, ok := e.(interface{ RunnerSteps() int })
	if !ok {
		t.Fatal("the engine reports no runner steps")
	}
	var steps []int
	var inFlight []engine.Batch
	for now := engine.Time(0); len(steps) < 3 && now < 40; now++ {
		b, err := e.Schedule(now)
		if err == nil && !b.Empty() {
			steps = append(steps, rs.RunnerSteps()-1)
			inFlight = append(inFlight, b)
		}
		if len(inFlight) > 0 && (e.(*Engine).blocked || err != nil) {
			if _, err := e.Complete(inFlight[0].ID, engine.Outcome{}, now); err != nil {
				t.Fatal(err)
			}
			inFlight = inFlight[1:]
		}
	}
	if !reflect.DeepEqual(steps, []int{0, 2, 4}) {
		t.Fatalf("batches at runner steps %v, want [0 2 4]: an empty schedule is a runner step", steps)
	}
}

// Add applies engine.Request.Validate first, as the contract requires: a request with an adapter
// path and no adapter name is refused with that error, on a single engine and on a data-parallel
// group, and leaves no trace, so the same ID can be added once the request is valid.
func TestAddRefusesWhatRequestValidateRefuses(t *testing.T) {
	bad := req("a", 40, 3)
	bad.AdapterPath = "/adapters/x"
	good := req("a", 40, 3)
	want := bad.Validate()
	if want == nil {
		t.Fatal("the substrate's Request.Validate accepts an adapter path with no adapter name")
	}
	for name, src := range map[string]string{
		"engine":   "max_num_batched_tokens: 32\n",
		"dp group": "max_num_batched_tokens: 32\ndata_parallel_size: 2\n",
	} {
		t.Run(name, func(t *testing.T) {
			cfg, err := decodeConfig(block(t, src))
			if err != nil {
				t.Fatal(err)
			}
			st, err := resolve(cfg)
			if err != nil {
				t.Fatal(err)
			}
			var add func(engine.Request) error
			if name == "engine" {
				e, err := newEngine(st, FixedPricer(100))
				if err != nil {
					t.Fatal(err)
				}
				add = func(r engine.Request) error { return e.Add(r, 0) }
			} else {
				g, err := newDPGroup(st, FixedPricer(100))
				if err != nil {
					t.Fatal(err)
				}
				add = func(r engine.Request) error { return g.Add(r, 0) }
			}
			if got := add(bad); got == nil || got.Error() != want.Error() {
				t.Fatalf("Add of an adapter path with no adapter name returned %v, want %v", got, want)
			}
			if err := add(good); err != nil {
				t.Fatalf("the refused request left a trace: adding the same ID, valid, returned %v", err)
			}
		})
	}
}
