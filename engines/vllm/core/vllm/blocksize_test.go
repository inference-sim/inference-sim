package vllm

import (
	"strings"
	"sync"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/internal/upstream"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// embeddedData is the embedded catalog, opened once.
var embeddedData = sync.OnceValues(load.Embedded)

// in is the input of a catalog model on a chip and KV dtype, as the kernel model builds it: the model's
// name, its graph's architecture and the shape BlockSizeShapeOf derives from the graph. A name the
// catalog does not hold has no architecture and no shape.
func in(t testing.TB, model, cap, kv string) BlockSizeInput {
	t.Helper()
	out := BlockSizeInput{Model: model, Capability: cap, KVCacheDType: kv}
	d, err := embeddedData()
	if err != nil {
		t.Fatal(err)
	}
	if g, err := d.Model(model); err == nil {
		out.Architecture = g.Global.Architecture
		out.Shape = BlockSizeShapeOf(g, out.Architecture)
	}
	return out
}

// withDrafter is in speculating with the catalog drafter by method, its layers built non-causal or not
// (core/lowering knownDrafterCausality).
func withDrafter(t testing.TB, in BlockSizeInput, method, drafter string, nonCausal bool) BlockSizeInput {
	t.Helper()
	d, err := embeddedData()
	if err != nil {
		t.Fatal(err)
	}
	g, err := d.Model(drafter)
	if err != nil {
		t.Fatal(err)
	}
	in.Speculative, in.SpeculativeMethod, in.DraftModel = true, method, drafter
	in.DraftShape = BlockSizeDraftShapeOf(g, nonCausal)
	return in
}

// The committed table is the block-size oracle's output (oracle/blocksize/oracle.py): a
// combination is resolved exactly when vLLM's size is the same under every setting of the facts a
// CPU cannot discover that agrees with what the oracle assumes for the capability
// (blockSizes.Assumptions), and that size is the one the resolver returns. A resolved combination
// carries the assumed facts exactly when its size is not the same under all 16 settings.
func TestBlockSizeTableIsInternallyConsistent(t *testing.T) {
	// Each table is the oracle's output at the commit it records, and records the default block size
	// that commit starts the selection from (CacheConfig.DEFAULT_BLOCK_SIZE, vllm/config/cache.py:185).
	// The embedded pin table is the one for the commit this build models; the recorded one is for the
	// release the committed run logs come from.
	t.Run("pin", func(t *testing.T) { checkTableConsistency(t, blockSizes(), true, upstream.Commit, 64) })
	t.Run("recorded", func(t *testing.T) { checkTableConsistency(t, recordedBlockSizes(), true, recordedRunsCommit, 16) })
}

func checkTableConsistency(t *testing.T, blockSizes blockSizeFile, wantAssumed bool, commit string, defaultBlock int) {
	t.Helper()
	if blockSizes.VLLM != commit || blockSizes.DefaultBlockSize != defaultBlock {
		t.Errorf("table records vLLM %s default %d; want %s default %d", blockSizes.VLLM, blockSizes.DefaultBlockSize, commit, defaultBlock)
	}
	if len(blockSizes.Facts) < 3 {
		t.Errorf("the table names %d facts, want the ones the oracle toggles", len(blockSizes.Facts))
	}
	for cap, facts := range blockSizes.Assumptions {
		for f, a := range facts {
			if _, ok := blockSizes.Facts[f]; !ok || a.Evidence == "" {
				t.Errorf("capability %s assumes %q (%+v), which is not a fact of the table or has no evidence", cap, f, a)
			}
		}
	}
	resolved, assumed := 0, 0
	for _, c := range blockSizes.Combinations {
		// sameOver is whether every setting that passes keep has one nonzero size.
		sameOver := func(keep func(setting string) bool) bool {
			first, same := 0, true
			for setting, s := range c.ByFacts {
				if !keep(setting) {
					continue
				}
				if first == 0 {
					first = s
				}
				if s != first || s == 0 {
					same = false
				}
			}
			return same && first != 0
		}
		agrees := func(setting string) bool {
			for f, a := range blockSizes.Assumptions[c.Capability] {
				want := "0"
				if a.Value {
					want = "1"
				}
				if !strings.Contains(","+setting+",", ","+f+"="+want+",") {
					return false
				}
			}
			return true
		}
		same, sameEverywhere := sameOver(agrees), sameOver(func(string) bool { return true })
		switch {
		case c.Status == "resolved" && (!same || c.BlockSize == 0 || len(c.Backends) == 0):
			t.Errorf("%s %s %s resolved to %d but the sizes under the facts are %v", shapeKey(c.Shape), c.GPU, c.KVCacheDType, c.BlockSize, c.ByFacts)
		case c.Status == "refused" && same:
			t.Errorf("%s %s %s is refused although the size is the same under every setting that agrees with the assumptions: %v", shapeKey(c.Shape), c.GPU, c.KVCacheDType, c.ByFacts)
		case c.Status == "resolved" && sameEverywhere && len(c.AssumedFacts) != 0:
			t.Errorf("%s %s %s is the same under all 16 settings but states assumed facts %v", shapeKey(c.Shape), c.GPU, c.KVCacheDType, c.AssumedFacts)
		case c.Status == "resolved" && !sameEverywhere && len(c.AssumedFacts) == 0:
			t.Errorf("%s %s %s rests on an assumption but states none: %v", shapeKey(c.Shape), c.GPU, c.KVCacheDType, c.ByFacts)
		case c.Status == "refused" && len(c.AssumedFacts) != 0:
			t.Errorf("%s %s %s is refused but states assumed facts %v", shapeKey(c.Shape), c.GPU, c.KVCacheDType, c.AssumedFacts)
		case c.Status == "resolved":
			resolved++
			if len(c.AssumedFacts) != 0 {
				assumed++
			}
		}
	}
	if resolved == 0 || (assumed == 0) == wantAssumed {
		t.Errorf("%d combinations resolve, %d of them by assumption; want assumptions: %t", resolved, assumed, wantAssumed)
	}
}

// What one table is expected to answer for an input: nothing stated (the other table's case), a
// size (resolved with a cited source, resting on the named assumed fact when one is given), or a
// refusal naming a fragment.
type blockSizeWant struct {
	size    int
	assumes string // the assumed fact a resolved size rests on
	refuses string // a fragment of the refusal
	via     string // a fragment of how the size was reached: the backend a selector chose, or the layers' backends
	stated  bool
}

func resolves(size int) blockSizeWant { return blockSizeWant{size: size, stated: true} }
func resolvesAssuming(size int, fact string) blockSizeWant {
	return blockSizeWant{size: size, assumes: fact, stated: true}
}
func resolvesVia(size int, via string) blockSizeWant {
	return blockSizeWant{size: size, via: via, stated: true}
}
func refusedFor(why string) blockSizeWant { return blockSizeWant{refuses: why, stated: true} }

// One case per branch of the resolver, against both tables: the recorded one (the oracle at the
// release the committed run logs come from, default block size 16) and the pin's (default 64). A
// resolved combination returns the oracle's size with a source citing vLLM's selection; everything
// else is refused naming the issue. The recorded table's sizes that rest on a fact a CPU cannot
// discover say so; the pin's rows of a model alone need none.
func TestResolveBlockSizeBothTables(t *testing.T) {
	llama := in(t, "llama-3.1-70b-instruct", "9.0", "auto")
	with := func(f func(*BlockSizeInput)) BlockSizeInput { in := llama; f(&in); return in }
	in := func(model, cap, kv string) BlockSizeInput { return in(t, model, cap, kv) }
	textOnly := func(model, cap, kv string) BlockSizeInput {
		i := in(model, cap, kv)
		i.LanguageModelOnly = true
		return i
	}
	none := blockSizeWant{}
	for _, c := range []struct {
		name     string
		in       BlockSizeInput
		rec, pin blockSizeWant
	}{
		{"dense on Hopper, by the backend the selector chooses", llama, resolvesVia(16, "from the attention backend it selects"), resolvesVia(64, "from the attention backend it selects")},
		{"dense on Blackwell", with(func(i *BlockSizeInput) { i.Capability = "10.0" }), resolves(16), none},
		{"dense on Blackwell with fp8 KV", in("llama-3.1-70b-instruct", "10.0", "fp8"), none, resolves(64)},
		{"gpt-oss, which has sinks", in("gpt-oss-120b", "10.3", "fp8"), resolves(16), resolves(64)},
		{"MLA on Blackwell is FlashInfer MLA's 32 as recorded", in("deepseek-v3", "10.0", "auto"), resolves(32), resolves(64)},
		{"MLA on Hopper with fp8 KV depends on FlashMLA as recorded, on no fact at the pin", in("deepseek-v3", "9.0", "fp8"), refusedFor("flashmla_built"), resolves(64)},
		{"Kimi-K2.5 on Hopper with fp8 KV still depends on FlashMLA", in("kimi-k2.5", "9.0", "fp8"), refusedFor("flashmla_built"), none},
		{"MLA on Hopper with auto KV is FlashAttention MLA's 16, by the FA3 assumption", in("deepseek-v3", "9.0", "auto"), resolvesAssuming(16, "fa3_available"), none},
		{"Kimi-K2.5 on Hopper with auto KV", in("kimi-k2.5", "9.0", "auto"), resolvesAssuming(16, "fa3_available"), resolves(64)},
		{"Kimi-K2.5 on Hopper with bfloat16 KV", in("kimi-k2.5", "9.0", "bfloat16"), resolvesAssuming(16, "fa3_available"), none},
		{"Kimi-K2.5 on Blackwell needs no assumption", in("kimi-k2.5", "10.0", "auto"), resolves(32), none},
		// Gemma-4 mixes sliding layers (head 256) and full layers (head 512): FlashAttention or FlashInfer
		// takes both at 16, on Hopper and Blackwell (#2425). Llama-3.3-70B (FP8 and FP4 checkpoints) is
		// Llama-3.1's attention shape.
		{"Llama-3.3-70B FP8 on Hopper with fp8 KV", in("llama-3.3-70b-instruct-fp8", "9.0", "fp8"), resolves(16), none},
		{"Llama-3.3-70B FP4 on Blackwell", in("llama-3.3-70b-instruct-fp4", "10.0", "fp8"), resolves(16), none},
		{"Gemma-4 31B on Hopper", in("gemma-4-31b-it", "9.0", "auto"), resolves(16), resolves(64)},
		// The FP8-dynamic checkpoint is a separate catalog model with the same attention layers, so it
		// resolves as the BF16 one does (#2425).
		{"Gemma-4 26B-A4B FP8-dynamic on Hopper with fp8 KV", in("gemma-4-26b-a4b-it-fp8-dynamic", "9.0", "fp8"), resolves(16), none},
		{"Gemma-4 26B-A4B FP8-dynamic on Hopper with auto KV", in("gemma-4-26b-a4b-it-fp8-dynamic", "9.0", "auto"), resolves(16), none},
		{"Gemma-4 26B-A4B FP8-dynamic on Blackwell", in("gemma-4-26b-a4b-it-fp8-dynamic", "10.0", "fp8"), resolves(16), none},
		{"Gemma-4 26B-A4B FP8-dynamic text-only drops the multimodal prefix, which the oracle did not run", textOnly("gemma-4-26b-a4b-it-fp8-dynamic", "9.0", "auto"), refusedFor("language_model_only"), none},
		{"Gemma-4 26B-A4B on Blackwell with fp8 KV", in("gemma-4-26b-a4b-it", "10.0", "fp8"), resolves(16), none},
		// DeepSeek-V4 hands the platform its own backends: the sparse MLA and the indexer take 256, the
		// sliding-window cache a multiple of 32, the compressor any size, so the smallest all accept is 256.
		{"DeepSeek-V4 on Blackwell, by what its layers' backends all accept", in("deepseek-v4-pro", "10.0", "auto"), resolvesVia(256, "the attention backends of deepseek-v4-pro's layers all accept"), resolvesVia(256, "the attention backends of deepseek-v4-pro's layers all accept")},
		{"DeepSeek-V4 on Hopper with fp8 KV", in("deepseek-v4-pro", "9.0", "fp8"), resolves(256), none},
		{"DeepSeek-V4 NVFP4 on B300", in("deepseek-v4-pro-nvfp4", "10.3", "auto"), resolves(256), resolves(256)},
		{"DeepSeek-V4.1 has its own backends", in("deepseek-v4.1-flash", "10.0", "auto"), refusedFor("deepseek_v41"), refusedFor("deepseek_v41")},
		{"Gemma-4 text-only drops the multimodal prefix, which the oracle did not run", textOnly("gemma-4-31b-it", "9.0", "auto"), refusedFor("language_model_only"), refusedFor("language_model_only")},
		{"language_model_only changes nothing for a text-only model", textOnly("llama-3.1-70b-instruct", "9.0", "auto"), resolves(16), none},
		{"a model the oracle does not resolve", in("minimax-m3", "10.0", "fp8"), refusedFor("MiniMaxM3SparseBackend"), refusedFor("MiniMaxM3SparseBackend")},
		{"a hybrid model", in("qwen3.5-397b-a17b", "10.0", "fp8"), refusedFor("hybrid"), refusedFor("hybrid")},
		{"a model the oracle has never seen", in("no-such-model", "9.0", "auto"), refusedFor("not a combination the oracle resolves"), refusedFor("not a combination the oracle resolves")},
		// The rows are keyed by shape: a model of a known shape reads its row whatever its name, and only a
		// model of an architecture the oracle has a rule for reads one.
		{"another name of Llama-3.1-70B's shape", with(func(i *BlockSizeInput) { i.Model = "a-new-llama-checkpoint" }), resolvesVia(16, "for a-new-llama-checkpoint on compute capability 9.0"), resolvesVia(64, "for a-new-llama-checkpoint on compute capability 9.0")},
		{"Kimi-K2.6 has Kimi-K2.5's shape", in("kimi-k2.6", "10.0", "auto"), resolves(32), resolves(64)},
		{"a shape of an architecture the oracle has no rule for", with(func(i *BlockSizeInput) { i.Architecture = "SomeNewForCausalLM" }), refusedFor("not a combination the oracle resolves"), refusedFor("not a combination the oracle resolves")},
		{"a graph whose layers the oracle does not run", with(func(i *BlockSizeInput) { i.Shape = nil }), refusedFor("not a combination the oracle resolves"), refusedFor("not a combination the oracle resolves")},
		{"an architecture the oracle does not resolve, by any name", with(func(i *BlockSizeInput) { i.Architecture = "Qwen3_5MoeForConditionalGeneration" }), refusedFor("hybrid"), refusedFor("hybrid")},
		{"a KV dtype the oracle has not run", with(func(i *BlockSizeInput) { i.KVCacheDType = "nvfp4" }), refusedFor("not a combination the oracle resolves"), none},
		{"a chip that states no compute capability", with(func(i *BlockSizeInput) { i.Capability = "" }), refusedFor("ComputeCapability"), refusedFor("ComputeCapability")},
		{"tensor parallelism wider than the oracle ran", with(func(i *BlockSizeInput) { i.TP = 32 }), refusedFor("tensor_parallel_size 32"), refusedFor("tensor_parallel_size 32")},
		{"the widest tensor parallelism the oracle ran", with(func(i *BlockSizeInput) { i.TP = MaxBlockSizeTP }), resolves(16), resolves(64)},
		{"a drafter adds layers", with(func(i *BlockSizeInput) { i.Speculative = true }), refusedFor("drafter"), refusedFor("drafter")},
		{"context parallelism", with(func(i *BlockSizeInput) { i.ContextParallel = true }), refusedFor("context parallelism"), refusedFor("context parallelism")},
		{"use_trtllm_attention stated", with(func(i *BlockSizeInput) { i.UsesTRTLLMAttention = true }), refusedFor("use_trtllm_attention"), none},
		{"mla_prefill_backend stated", with(func(i *BlockSizeInput) { i.MLAPrefillBackend = "FLASHINFER" }), refusedFor("mla_prefill_backend"), none},
		{"an attention environment variable", with(func(i *BlockSizeInput) { i.Env = map[string]string{"VLLM_ATTENTION_BACKEND": "TRITON_ATTN"} }), refusedFor("VLLM_ATTENTION_BACKEND"), refusedFor("VLLM_ATTENTION_BACKEND")},
		{"an unrelated environment variable is ignored", with(func(i *BlockSizeInput) { i.Env = map[string]string{"VLLM_LOGGING_LEVEL": "DEBUG"} }), resolves(16), none},
	} {
		t.Run(c.name, func(t *testing.T) {
			if c.rec.stated {
				got, err := ResolveBlockSizeAsRecorded(c.in)
				checkBlockSize(t, "recorded", got, err, c.rec, []string{"vllm/platforms/interface.py:797-841@3b3ffc97"})
			}
			if c.pin.stated {
				got, err := ResolveBlockSize(c.in)
				checkBlockSize(t, "pin", got, err, c.pin, []string{"vllm/platforms/interface.py:814-828@3b3ffc97", "vllm/config/cache.py:185@3b3ffc97", "_preferred_block_size_for_backends :728-794"})
			}
		})
	}
}

func checkBlockSize(t *testing.T, table string, got BlockSize, err error, want blockSizeWant, cites []string) {
	t.Helper()
	if want.refuses != "" {
		if err == nil || !strings.Contains(err.Error(), want.refuses) || !strings.Contains(err.Error(), BlockSizeIssue) {
			t.Errorf("%s: err %v, want a refusal containing %q and %s", table, err, want.refuses, BlockSizeIssue)
		}
		return
	}
	if err != nil || got.Size != want.size {
		t.Fatalf("%s: got %+v, %v; want size %d", table, got, err, want.size)
	}
	for _, c := range cites {
		if !strings.Contains(got.Source, c) {
			t.Errorf("%s: source %q does not cite %s", table, got.Source, c)
		}
	}
	if want.via != "" && !strings.Contains(got.Source, want.via) {
		t.Errorf("%s: source %q does not say how the size was reached (%q)", table, got.Source, want.via)
	}
	// A size that rests on an assumed fact says so, with its evidence; one that does not, does not.
	if assumed := strings.Contains(got.Source, "assuming "); assumed != (want.assumes != "") {
		t.Errorf("%s: source %q: assumes a fact: %t, want %t", table, got.Source, assumed, want.assumes != "")
	}
	if want.assumes != "" && !strings.Contains(got.Source, "assuming "+want.assumes+": ") {
		t.Errorf("%s: source %q does not say it assumes %s", table, got.Source, want.assumes)
	}
	if table == "pin" && (strings.Contains(got.Source, "4ba787ec") || strings.Contains(got.Source, "v0.33.0")) {
		t.Errorf("pin: source %q cites another commit", got.Source)
	}
}

// fp8_e4m3 is vLLM's name for fp8, and bfloat16 and float16 run as auto does where the model is
// served in bfloat16 (CacheDType, vllm/config/cache.py:39-59). The oracle runs every one of these
// names through vLLM's own selection, so the table, not an alias in Go, says they resolve alike:
// on each table, each name must give the same answer, resolved or refused, as the name it stands
// for. The case the review reproduced: llama-3.1-70b-instruct on compute capability 9.0.
func TestKVDTypeNamesResolveAsTheirAliasInBothTables(t *testing.T) {
	alias := map[string]string{"fp8_e4m3": "fp8", "bfloat16": "auto", "float16": "auto"}
	for _, tb := range []struct {
		name        string
		table       blockSizeFile
		resolve     func(BlockSizeInput) (BlockSize, error)
		llamaResolv int
	}{
		{"recorded", recordedBlockSizes(), ResolveBlockSizeAsRecorded, 16},
		{"pin", blockSizes(), ResolveBlockSize, 64},
	} {
		t.Run(tb.name, func(t *testing.T) {
			seen := 0
			for _, c := range tb.table.Combinations {
				base, ok := alias[c.KVCacheDType]
				if !ok {
					continue
				}
				seen++
				got, gerr := tb.resolve(inputOf(c, c.KVCacheDType))
				exp, eerr := tb.resolve(inputOf(c, base))
				if (gerr == nil) != (eerr == nil) || (gerr == nil && got.Size != exp.Size) {
					t.Errorf("%s %s: %s gives %+v, %v but %s gives %+v, %v", shapeKey(c.Shape), c.Capability, c.KVCacheDType, got, gerr, base, exp, eerr)
				}
			}
			if seen == 0 {
				t.Error("the table holds none of fp8_e4m3, bfloat16 or float16")
			}
			for _, kv := range []string{"fp8", "fp8_e4m3", "bfloat16", "float16", "auto"} {
				got, err := tb.resolve(in(t, "llama-3.1-70b-instruct", "9.0", kv))
				if err != nil || got.Size != tb.llamaResolv {
					t.Errorf("llama-3.1-70b-instruct, 9.0, %s: %+v, %v; want %d", kv, got, err, tb.llamaResolv)
				}
			}
		})
	}
}

// inputOf is the input a table row answers, with the KV dtype kv: its shape (of an architecture the
// oracle has a rule for), capability and, for a speculative row, its drafter.
func inputOf(c blockSizeCombination, kv string) BlockSizeInput {
	shape, arch := c.Shape, "LlamaForCausalLM"
	if shape.LayerBackends != "" {
		arch = shape.LayerBackends
	}
	in := BlockSizeInput{Model: "a model of the row's shape", Architecture: arch, Shape: &shape, Capability: c.Capability, KVCacheDType: kv}
	if s := c.Speculative; s != nil {
		draft := s.DraftShape
		in.Speculative, in.SpeculativeMethod, in.DraftShape, in.AdaptiveVerification = true, s.Method, &draft, s.AdaptiveVerification
		if s.AttentionBackend != nil {
			in.DraftAttentionBackend = *s.AttentionBackend
		}
	}
	return in
}

// minimax-m2.5-nvfp4 is the same class as minimax-m2.5 with the same attention layer (its config.json,
// at the revision the catalog pins, states the same heads and head size and no window), and its
// checkpoint declares an fp8 KV scheme (kv_cache_scheme, read by modelopt.py:386-392@3b3ffc97 as
// kv_cache_quant_algo FP8). The table runs every KV dtype name, so the size is the same under auto
// and fp8, and the nvfp4 rows must equal minimax-m2.5's on every chip and KV dtype name.
func TestMiniMaxM25NVFP4ResolvesAsMiniMaxM25Does(t *testing.T) {
	for _, cap := range []string{"9.0", "10.0", "10.3"} {
		for _, kv := range []string{"auto", "fp8", "fp8_e4m3", "bfloat16", "float16"} {
			want, werr := ResolveBlockSizeAsRecorded(in(t, "minimax-m2.5", cap, kv))
			got, gerr := ResolveBlockSizeAsRecorded(in(t, "minimax-m2.5-nvfp4", cap, kv))
			if werr != nil || gerr != nil {
				t.Errorf("capability %s kv %s: minimax-m2.5 gives %v, minimax-m2.5-nvfp4 gives %v; both must resolve", cap, kv, werr, gerr)
				continue
			}
			if got.Size != want.Size {
				t.Errorf("capability %s kv %s: minimax-m2.5-nvfp4 resolves to %+v, minimax-m2.5 to %+v", cap, kv, got, want)
			}
		}
	}
	a, _ := ResolveBlockSizeAsRecorded(in(t, "minimax-m2.5-nvfp4", "10.0", "auto"))
	f, _ := ResolveBlockSizeAsRecorded(in(t, "minimax-m2.5-nvfp4", "10.0", "fp8"))
	if a.Size != 16 || f.Size != a.Size {
		t.Errorf("on Blackwell the nvfp4 checkpoint resolves to %d under auto and %d under fp8, want 16 under both", a.Size, f.Size)
	}
}

// The two tables differ in one input only, CacheConfig.DEFAULT_BLOCK_SIZE (16 recorded, 64 at the
// pin; the selection code is the same). So for every combination in both: the backends are the
// same, and where both resolve, the pin's size is a multiple of the recorded one (a backend that
// accepts 16 or 32 accepts the 64 it is now offered, and 64 is a multiple of both) and no smaller.
// A combination the recorded table refuses may resolve at the pin, never the reverse.
func TestPinAndRecordedTablesDifferOnlyByTheDefault(t *testing.T) {
	type key struct{ shape, gpu, cap, kv, spec string }
	keyOf := func(c blockSizeCombination) key {
		k := key{shape: shapeKey(c.Shape), gpu: c.GPU, cap: c.Capability, kv: c.KVCacheDType}
		if c.Speculative != nil {
			k.spec = shapeKey(c.Speculative)
		}
		return k
	}
	rec := map[key]blockSizeCombination{}
	for _, c := range recordedBlockSizes().Combinations {
		rec[keyOf(c)] = c
	}
	if len(rec) != len(recordedBlockSizes().Combinations) || len(blockSizes().Combinations) != len(rec) {
		t.Fatalf("%d pin and %d recorded combinations (%d distinct recorded): the grids must match", len(blockSizes().Combinations), len(recordedBlockSizes().Combinations), len(rec))
	}
	changed, refusedNowResolved := 0, 0
	for _, p := range blockSizes().Combinations {
		r, ok := rec[keyOf(p)]
		if !ok {
			t.Errorf("%s %s %s is at the pin and not in the recorded table", shapeKey(p.Shape), p.GPU, p.KVCacheDType)
			continue
		}
		if p.Path != r.Path || strings.Join(p.Backends, ",") != strings.Join(r.Backends, ",") {
			t.Errorf("%s %s %s: the pin selects %v by %s, the recorded table %v by %s", shapeKey(p.Shape), p.GPU, p.KVCacheDType, p.Backends, p.Path, r.Backends, r.Path)
		}
		switch {
		case r.Status == "resolved" && p.Status != "resolved":
			t.Errorf("%s %s %s resolves as recorded and is refused at the pin", shapeKey(p.Shape), p.GPU, p.KVCacheDType)
		case r.Status == "refused" && p.Status == "resolved":
			refusedNowResolved++
		case r.Status == "resolved":
			if p.BlockSize < r.BlockSize || p.BlockSize%r.BlockSize != 0 {
				t.Errorf("%s %s %s: pin %d against recorded %d, want a multiple", shapeKey(p.Shape), p.GPU, p.KVCacheDType, p.BlockSize, r.BlockSize)
			}
			if p.BlockSize != r.BlockSize {
				changed++
			}
		}
	}
	if changed == 0 || refusedNowResolved == 0 {
		t.Errorf("%d combinations changed size and %d went from refused to resolved; the default change should move some of each", changed, refusedNowResolved)
	}
}

// The pin's resolver refuses a table recorded at another commit, naming both it and #2425, rather
// than serve rows resolved from another default. (A build that moves the pin must re-run
// oracle/blocksize.)
func TestResolveBlockSizeRefusesATableFromAnotherCommit(t *testing.T) {
	in := in(t, "llama-3.1-70b-instruct", "9.0", "auto")
	if got, err := resolveAtCommit(blockSizes(), upstream.Commit, in); err != nil || got.Size != 64 {
		t.Fatalf("the pin table at the pin: %+v, %v", got, err)
	}
	_, err := resolveAtCommit(recordedBlockSizes(), upstream.Commit, in)
	if err == nil || !strings.Contains(err.Error(), recordedBlockSizes().VLLM) || !strings.Contains(err.Error(), BlockSizeIssue) {
		t.Fatalf("resolveAtCommit = %v, want a refusal naming the table's commit %s and %s", err, recordedBlockSizes().VLLM, BlockSizeIssue)
	}
}

// A speculating pool adds the drafter's attention layers to the selection exactly when its proposer
// loads a model: no speculation and zero tokens add none, the n-gram and suffix proposers have no model,
// and any other method is taken to add layers (a refusal rather than a guess).
func TestSpeculationAddsAttentionLayersOnlyWhenTheProposerLoadsAModel(t *testing.T) {
	for _, c := range []struct {
		method string
		tokens int
		adds   bool
	}{
		{"", 0, false}, {"", 3, false}, {"eagle", 0, false}, {"eagle", -1, false},
		{"ngram", 3, false}, {"ngram_gpu", 3, false}, {"suffix", 3, false},
		{"eagle", 1, true}, {"mtp", 3, true}, {"draft_model", 2, true}, {"a-new-method", 1, true},
	} {
		if got := SpeculationAddsAttentionLayers(c.method, c.tokens); got != c.adds {
			t.Errorf("method %q with %d tokens adds layers: %v, want %v", c.method, c.tokens, got, c.adds)
		}
	}
}

// Beam's vLLM recipe (recipes/models/reflection/Beam-1.0-501B-A23B.yaml@3b3ffc97) states no block_size.
// Its layers are vLLM's Attention with head size 128, 48 heads and 8 KV heads, sliding and full
// (vllm/models/beam/nvidia/attention.py:131-144@3b3ffc97), and the oracle resolves them to 64 on
// gb200-nvl72 (compute capability 10.0) under the recipe's fp8 KV cache and under auto.
func TestBeamBlockSizeResolvesOnBlackwell(t *testing.T) {
	for _, m := range []string{"beam-1.0-501b-a23b", "beam-1.0-501b-a23b-fp8", "beam-1.0-501b-a23b-nvfp4"} {
		for _, kv := range []string{"fp8", "auto"} {
			i := in(t, m, "10.0", kv)
			i.TP = 4
			got, err := ResolveBlockSize(i)
			if err != nil || got.Size != 64 {
				t.Errorf("%s on 10.0 with KV %s: got %+v, %v; want 64", m, kv, got, err)
			}
		}
	}
}

// beamDFlash2 is the recipe's speculative pool (recipes/models/reflection/Beam-1.0-501B-A23B.yaml:80@3b3ffc97):
// Beam NVFP4 on gb200-nvl72 at TP 4 with an fp8 KV cache, and the DFlash2 drafter with draft attention_backend
// FLASH_ATTN under adaptive verification.
func beamDFlash2(t testing.TB) BlockSizeInput {
	i := withDrafter(t, in(t, "beam-1.0-501b-a23b-nvfp4", "10.0", "fp8"), "dflash", "beam-1.0-501b-a23b-dflash2", true)
	i.TP, i.DraftAttentionBackend, i.AdaptiveVerification = 4, "FLASH_ATTN", true
	return i
}

// With its DFlash2 drafter, Beam's unstated block_size resolves from the backends of the target's layers
// and the drafter's together, as vLLM sizes the blocks after it loads both (uniproc_executor.py:71-72@3b3ffc97).
// The oracle runs that selection: FlashInfer for the target and FlashAttention for the non-causal drafter,
// which all accept 64. A stated FLASH_ATTN with an fp8 KV cache is valid on SM100 only with FA4, so that size
// rests on the assumed fa4_available; an unstated draft backend needs no assumption.
func TestBeamDFlash2BlockSizeResolvesWithItsDrafter(t *testing.T) {
	for _, c := range []struct {
		name    string
		in      func(*BlockSizeInput)
		assumes string
	}{
		{"the recipe's FLASH_ATTN under adaptive verification", func(*BlockSizeInput) {}, "fa4_available"},
		{"FLASH_ATTN with fixed verification", func(i *BlockSizeInput) { i.AdaptiveVerification = false }, "fa4_available"},
		{"an unstated draft backend", func(i *BlockSizeInput) { i.DraftAttentionBackend = "" }, ""},
		{"the BF16 target with auto KV", func(i *BlockSizeInput) { i.Model, i.KVCacheDType = "beam-1.0-501b-a23b", "auto" }, ""},
		{"another target of the same shape, by any name", func(i *BlockSizeInput) { i.Model = "a-new-beam-checkpoint" }, "fa4_available"},
	} {
		t.Run(c.name, func(t *testing.T) {
			in := beamDFlash2(t)
			c.in(&in)
			got, err := ResolveBlockSize(in)
			checkBlockSize(t, "pin", got, err, blockSizeWant{size: 64, assumes: c.assumes, via: "beam-1.0-501b-a23b-dflash2", stated: true},
				[]string{"uniproc_executor.py:71-72", "vllm/platforms/interface.py:814-828@3b3ffc97"})
		})
	}
}

// Every other speculative pool stays refused (SIM-9): a drafter the oracle does not run with the model, a
// method it does not run the drafter with, and a stated draft KV dtype, which changes the drafter's layers.
func TestBeamBlockSizeRefusesADrafterTheOracleDoesNotRun(t *testing.T) {
	for _, c := range []struct {
		name, refuses string
		in            func(*BlockSizeInput)
	}{
		{"the target's own speculator", "drafter", func(i *BlockSizeInput) {
			i.SpeculativeMethod, i.DraftModel, i.DraftShape, i.DraftAttentionBackend = "mtp", "", nil, ""
		}},
		{"another drafter", "drafter", func(i *BlockSizeInput) {
			*i = withDrafter(t, *i, "dflash", "muse-spark-open-dflash2", true)
		}},
		{"the drafter built causal", "drafter", func(i *BlockSizeInput) { i.DraftShape.NonCausal = false }},
		{"another method with the DFlash2 drafter", "drafter", func(i *BlockSizeInput) { i.SpeculativeMethod = "eagle3" }},
		{"another draft backend", "drafter", func(i *BlockSizeInput) { i.DraftAttentionBackend = "FLASHINFER" }},
		{"a target the drafter was not run with", "drafter", func(i *BlockSizeInput) {
			l := in(t, "llama-3.1-70b-instruct", "10.0", "fp8")
			i.Model, i.Architecture, i.Shape = l.Model, l.Architecture, l.Shape
		}},
		{"a stated draft KV dtype", "speculative_config.kv_cache_dtype", func(i *BlockSizeInput) { i.DraftKVCacheDType = "auto" }},
	} {
		t.Run(c.name, func(t *testing.T) {
			in := beamDFlash2(t)
			c.in(&in)
			got, err := ResolveBlockSize(in)
			checkBlockSize(t, "pin", got, err, refusedFor(c.refuses), nil)
		})
	}
}
