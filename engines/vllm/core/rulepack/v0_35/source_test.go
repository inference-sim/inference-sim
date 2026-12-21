package v0_35

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/enginefacts"

	"github.com/inference-sim/inference-sim/engines/vllm/core/rulepack/pack"
)

// This file re-derives the pack's constants from an engine checkout, when one is
// available at VLLM_SOURCE. It exists because every constant here was transcribed by
// hand, and hand transcription is where the errors were: an earlier draft carried
// four of seventeen cache dtypes, four of five graph modes, a backend enum for a
// setting that is a boolean, and a field name the engine does not use. Three of those
// would have rejected valid deployments.
//
// constants_test.go pins the values so a refactor cannot quietly narrow them. This
// file checks the values are right in the first place, which no amount of internal
// pinning can establish.
//
// Without a checkout the tests SKIP and say so. A skipped test reads like a passing
// one in a summary line, so the message names what was not checked.

func vllmSource(t *testing.T) string {
	t.Helper()
	root := os.Getenv("VLLM_SOURCE")
	// CI sets VLLM_SOURCE_REQUIRED, so a checkout that went missing fails the job rather
	// than skipping every check and leaving it green.
	skip := t.Skipf
	if os.Getenv("VLLM_SOURCE_REQUIRED") != "" {
		skip = t.Fatalf
	}
	if root == "" {
		skip("VLLM_SOURCE is unset: the pack's constants were NOT checked against " +
			"an engine checkout. Set it to a vllm tree at version " + Version +
			" to verify them.")
	}
	if _, err := os.Stat(filepath.Join(root, "vllm", "config")); err != nil {
		skip("VLLM_SOURCE=%s has no vllm/config: the pack's constants were NOT checked", root)
	}
	return root
}

// readSource returns one engine file's contents, failing rather than skipping: the
// tree exists, so a missing file means the layout moved and the transcription's basis
// is gone.
func readSource(t *testing.T, root string, parts ...string) string {
	t.Helper()
	path := filepath.Join(append([]string{root}, parts...)...)
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("reading %s: %v (the engine layout may have moved; the pack's "+
			"constants can no longer be verified against it)", path, err)
	}
	return string(b)
}

// literalMembers extracts the string members of a Python Literal type alias. A member
// that is not a quoted string -- another alias nested in it, which Python flattens into
// the accepted set -- fails the test rather than being dropped, since a dropped member
// would leave a value the engine accepts missing from both sides of the comparison.
func literalMembers(t *testing.T, src, name string) []string {
	t.Helper()
	re := regexp.MustCompile(`(?s)\b` + name + `\s*=\s*Literal\[(.*?)\]`)
	m := re.FindStringSubmatch(src)
	if m == nil {
		t.Fatalf("no Literal named %s found; the engine may have changed how it "+
			"declares this vocabulary", name)
	}
	var vals []string
	for _, line := range strings.Split(m[1], "\n") {
		if i := strings.Index(line, "#"); i >= 0 {
			line = line[:i]
		}
		for _, part := range strings.Split(line, ",") {
			part = strings.TrimSpace(part)
			switch {
			case part == "":
			case len(part) >= 2 && part[0] == '"' && part[len(part)-1] == '"':
				vals = append(vals, part[1:len(part)-1])
			default:
				t.Fatalf("Literal %s has a member that is not a quoted string, %q; resolve it "+
					"before comparing", name, part)
			}
		}
	}
	sort.Strings(vals)
	return vals
}

func assertSameSet(t *testing.T, what string, pack map[string]bool, source []string) {
	t.Helper()
	inSource := map[string]bool{}
	for _, s := range source {
		inSource[s] = true
	}
	var extra, missing []string
	for k := range pack {
		if !inSource[k] {
			extra = append(extra, k)
		}
	}
	for _, s := range source {
		if !pack[s] {
			missing = append(missing, s)
		}
	}
	sort.Strings(extra)
	sort.Strings(missing)
	if len(extra) > 0 {
		t.Errorf("%s: the pack accepts %v, which the engine does not; a deployment "+
			"using one would validate here and fail to launch", what, extra)
	}
	if len(missing) > 0 {
		t.Errorf("%s: the engine accepts %v, which the pack does not; a valid "+
			"deployment would be rejected", what, missing)
	}
}

func TestAll2AllBackendsMatchSource(t *testing.T) {
	root := vllmSource(t)
	src := readSource(t, root, "vllm", "config", "parallel.py")
	assertSameSet(t, "All2AllBackends", Pack().All2AllBackends,
		literalMembers(t, src, "All2AllBackend"))
}

func TestDCPCommBackendsMatchSource(t *testing.T) {
	root := vllmSource(t)
	src := readSource(t, root, "vllm", "config", "parallel.py")
	assertSameSet(t, "DCPCommBackends", Pack().DCPCommBackends,
		literalMembers(t, src, "DCPCommBackend"))
}

// dcp-divides-tp is vLLM's own startup check: with prefill-context parallelism off,
// tp % dcp must be 0; with it on, dcp must be one of 1, pcp, tp x pcp. A release that moved
// or changed the condition fails here, so the rule cannot pass on a check vLLM no longer
// makes.
func TestDCPDividesTPMatchSource(t *testing.T) {
	root := vllmSource(t)
	src := readSource(t, root, "vllm", "config", "parallel.py")
	for _, want := range []string{
		"if pcp == 1:",
		"if tp % dcp != 0:",
		"elif dcp not in (1, pcp, tp * pcp):",
	} {
		if !strings.Contains(src, want) {
			t.Errorf("vllm/config/parallel.py no longer contains %q: dcp-divides-tp may no longer be the engine's check", want)
		}
	}
}

// The cache-dtype set is the one an earlier draft got most wrong, so it is checked
// member by member rather than only by size.
func TestCacheDTypesMatchSource(t *testing.T) {
	root := vllmSource(t)
	src := readSource(t, root, "vllm", "config", "cache.py")
	assertSameSet(t, "CacheDTypes", Pack().CacheDTypes,
		literalMembers(t, src, "CacheDType"))
}

// The pack has no mamba_cache_mode vocabulary and the mamba-cache-mode-matches-model rule
// refuses any stated value, so the engine must have neither the cache field nor the
// --mamba-cache-mode argument (#63830).
func TestMambaCacheModeIsGoneFromSource(t *testing.T) {
	root := vllmSource(t)
	for _, f := range [][]string{{"vllm", "config", "cache.py"}, {"vllm", "engine", "arg_utils.py"}} {
		if src := readSource(t, root, f...); strings.Contains(src, "mamba_cache_mode") || strings.Contains(src, "MambaCacheMode") {
			t.Errorf("%s names mamba_cache_mode again; the mamba-cache-mode-matches-model rule must be re-derived", strings.Join(f, "/"))
		}
	}
}

func TestSchedulerPoliciesMatchSource(t *testing.T) {
	root := vllmSource(t)
	src := readSource(t, root, "vllm", "config", "scheduler.py")
	assertSameSet(t, "SchedulerPolicies", Pack().SchedulerPolicies,
		literalMembers(t, src, "SchedulerPolicy"))
}

// CUDAGraphMode is an enum class rather than a Literal, so it is parsed differently.
// The fifth member an earlier draft missed, FULL_DECODE_ONLY, is declared as a tuple
// of two other members; the pattern accepts both forms.
func TestCUDAGraphModesMatchSource(t *testing.T) {
	root := vllmSource(t)
	src := readSource(t, root, "vllm", "config", "compilation.py")
	i := strings.Index(src, "class CUDAGraphMode(")
	if i < 0 {
		t.Fatal("no CUDAGraphMode enum found; the engine may have moved it")
	}
	body := src[i:]
	if j := strings.Index(body, "\n\nclass "); j > 0 {
		body = body[:j]
	}
	re := regexp.MustCompile(`(?m)^\s{4}([A-Z][A-Z_]*)\s*=`)
	var members []string
	for _, m := range re.FindAllStringSubmatch(body, -1) {
		members = append(members, m[1])
	}
	sort.Strings(members)
	assertSameSet(t, "CUDAGraphModes", Pack().CUDAGraphModes, members)
}

// mlaPrefillBackends is MLAPrefillBackendEnum's members, the names attention_config's parser
// looks an upper-cased mla_prefill_backend up in (vllm/config/attention.py:195-201). The members
// are the class body's assignments at its own indent, as for CUDAGraphMode.
func TestMLAPrefillBackendsMatchSource(t *testing.T) {
	root := vllmSource(t)
	attn := readSource(t, root, "vllm", "config", "attention.py")
	for _, want := range []string{
		`@field_validator("mla_prefill_backend", mode="before")`,
		"return MLAPrefillBackendEnum[value.upper()]",
	} {
		if !strings.Contains(attn, want) {
			t.Errorf("vllm/config/attention.py no longer has %q; the rule's basis moved", want)
		}
	}
	src := readSource(t, root, "vllm", "v1", "attention", "backends", "mla", "prefill", "registry.py")
	i := strings.Index(src, "class MLAPrefillBackendEnum(")
	if i < 0 {
		t.Fatal("no MLAPrefillBackendEnum found; the engine may have moved it")
	}
	body := src[i:]
	if j := strings.Index(body, "\n    @classmethod"); j > 0 {
		body = body[:j]
	}
	re := regexp.MustCompile(`(?m)^\s{4}([A-Z][A-Z0-9_]*)\s*=`)
	var members []string
	for _, m := range re.FindAllStringSubmatch(body, -1) {
		members = append(members, m[1])
	}
	sort.Strings(members)
	assertSameSet(t, "mlaPrefillBackends", set(mlaPrefillBackends...), members)

	// The rule warns rather than refuses because a plugin can add a name: a new string name is
	// registered as a member, and vllm serve loads plugins while it builds its parser, before it
	// parses the flag. A release that dropped either would make an unknown name a refusal again.
	if !strings.Contains(src, `backend = MLAPrefillBackendEnum.register(backend, class_path or "")`) {
		t.Error("registry.py no longer registers a new MLA prefill backend by name; the rule's severity rests on it")
	}
	// A plugin can register only a Python identifier, so a name that is not one is always refused:
	// the rule makes that an error (pythonIdentifier).
	if !strings.Contains(src, "if not name.isidentifier() or hasattr(cls, name):") {
		t.Error("MLAPrefillBackendEnum.register no longer refuses a name that is not a Python identifier; " +
			"the rule's error for such a name rests on it")
	}
	args := readSource(t, root, "vllm", "engine", "arg_utils.py")
	a := strings.Index(args, "class AsyncEngineArgs(EngineArgs):")
	if a < 0 {
		t.Fatal("no AsyncEngineArgs found; the engine may have moved its command-line arguments")
	}
	load := strings.Index(args[a:], "load_general_plugins()")
	flags := strings.Index(args[a:], "parser = EngineArgs.add_cli_args(parser)")
	if load < 0 || flags < 0 || load > flags {
		t.Error("AsyncEngineArgs.add_cli_args no longer loads plugins before it adds the engine's flags; " +
			"the rule's severity rests on it")
	}
}

func TestOffloadSpecsMatchSource(t *testing.T) {
	root := vllmSource(t)
	src := readSource(t, root, "vllm", "v1", "kv_offload", "factory.py")
	re := regexp.MustCompile(`register_spec\(\s*"(\w+)"`)
	var specs []string
	for _, m := range re.FindAllStringSubmatch(src, -1) {
		specs = append(specs, m[1])
	}
	sort.Strings(specs)
	assertSameSet(t, "OffloadSpecs", Pack().OffloadSpecs, specs)
}

// Quantizations is the QuantizationMethods literal — a plain Literal[...] like the cache
// and backend sets, so it uses the same extractor. The engine extends QUANTIZATION_METHODS
// at runtime for out-of-tree methods, but the literal is the in-tree set the pack mirrors;
// a divergence here means a method was added or renamed in the release.
func TestQuantizationsMatchSource(t *testing.T) {
	root := vllmSource(t)
	src := readSource(t, root, "vllm", "model_executor", "layers", "quantization", "__init__.py")
	assertSameSet(t, "Quantizations", Pack().Quantizations,
		literalMembers(t, src, "QuantizationMethods"))
}

// Connectors is a registry like OffloadSpecs: names passed to register_connector rather
// than a Literal, so it is extracted the same way. The first string argument of each call
// is the connector name a deployment selects.
func TestConnectorsMatchSource(t *testing.T) {
	root := vllmSource(t)
	src := readSource(t, root, "vllm", "distributed", "kv_transfer", "kv_connector", "factory.py")
	re := regexp.MustCompile(`register_connector\(\s*"([^"]+)"`)
	var names []string
	for _, m := range re.FindAllStringSubmatch(src, -1) {
		names = append(names, m[1])
	}
	sort.Strings(names)
	assertSameSet(t, "Connectors", Pack().Connectors, names)
}

// EvictionPolicies is the CachePolicyFactory registry — register_cache_policy calls in
// vllm/v1/kv_offload/cpu/policies/factory.py, the same shape as the connector registry (the
// name is the call's first string argument, on the line after the paren). A divergence means
// a built-in policy was added or renamed in the release.
func TestEvictionPoliciesMatchSource(t *testing.T) {
	root := vllmSource(t)
	src := readSource(t, root, "vllm", "v1", "kv_offload", "cpu", "policies", "factory.py")
	re := regexp.MustCompile(`register_cache_policy\(\s*"([^"]+)"`)
	var names []string
	for _, m := range re.FindAllStringSubmatch(src, -1) {
		names = append(names, m[1])
	}
	sort.Strings(names)
	assertSameSet(t, "EvictionPolicies", Pack().EvictionPolicies, names)
}

// The numeric constants are single values rather than sets, so each is matched
// against its declaration site.
func TestNumericConstantsMatchSource(t *testing.T) {
	root := vllmSource(t)
	p := Pack()

	parallel := readSource(t, root, "vllm", "config", "parallel.py")
	for field, want := range map[string]int{
		"dbo_decode_token_threshold":  p.DefaultDBODecodeThreshold,
		"dbo_prefill_token_threshold": p.DefaultDBOPrefillThreshold,
	} {
		re := regexp.MustCompile(field + `: int = Field\(default=(\d+)`)
		m := re.FindStringSubmatch(parallel)
		if m == nil {
			t.Errorf("%s: no default found in the engine's parallel config", field)
			continue
		}
		if m[1] != itoa(want) {
			t.Errorf("%s: pack has %d, the engine declares %s", field, want, m[1])
		}
	}

	// The Triton fast path's constants moved with the per-platform CPU offload worker
	// (e086d460a5) into vllm/v1/kv_offload/cpu/platforms/cuda.py.
	triton := readSource(t, root, "vllm", "v1", "kv_offload", "cpu", "platforms",
		"cuda.py")
	if m := regexp.MustCompile(`NUM_SMS = (\d+)`).FindStringSubmatch(triton); m != nil {
		if m[1] != itoa(p.TritonFetchSMs) {
			t.Errorf("TritonFetchSMs: pack has %d, the engine declares %s",
				p.TritonFetchSMs, m[1])
		}
	} else {
		t.Error("NUM_SMS not found in the engine's Triton swap-blocks module")
	}
	if m := regexp.MustCompile(`THRESHOLD_BYTES = (\d+) \* 1024`).FindStringSubmatch(triton); m != nil {
		if m[1] != itoa(p.TritonFetchPageBytes/1024) {
			t.Errorf("TritonFetchPageBytes: pack has %d KiB, the engine declares %s KiB",
				p.TritonFetchPageBytes/1024, m[1])
		}
	} else {
		t.Error("THRESHOLD_BYTES not found in the engine's Triton swap-blocks module")
	}

	custom := readSource(t, root, "vllm", "distributed", "device_communicators",
		"custom_all_reduce.py")
	m := regexp.MustCompile(`_SUPPORTED_WORLD_SIZES = \[([\d, ]+)\]`).FindStringSubmatch(custom)
	if m == nil {
		t.Fatal("_SUPPORTED_WORLD_SIZES not found; the custom all-reduce may have moved")
	}
	declared := map[int]bool{}
	for _, part := range strings.Split(m[1], ",") {
		declared[atoi(strings.TrimSpace(part))] = true
	}
	for k := range p.CustomAllReduceWorldSizes {
		if !declared[k] {
			t.Errorf("world size %d is in the pack but not supported by the engine", k)
		}
	}
	for k := range declared {
		if !p.CustomAllReduceWorldSizes[k] {
			t.Errorf("world size %d is supported by the engine but absent from the pack", k)
		}
	}

	// Cascade attention was removed: the deprecated no-op disable_cascade_attn left ModelConfig
	// too (6875771693), and no GPU runner file names cascade attention any more (the V1 runner
	// that hard-set it off is gone). Both are read here, so the pack's CascadeAttnOptIn, false,
	// cannot pass while the engine still runs cascade attention.
	modelCfg := readSource(t, root, "vllm", "config", "model.py")
	namesCascade := false
	err := filepath.WalkDir(filepath.Join(root, "vllm", "v1", "worker", "gpu"), func(path string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() || !strings.HasSuffix(path, ".py") {
			return err
		}
		b, err := os.ReadFile(path)
		namesCascade = namesCascade || strings.Contains(string(b), "cascade_attn")
		return err
	})
	if err != nil {
		t.Fatalf("reading the GPU runner: %v", err)
	}
	removed := !strings.Contains(modelCfg, "cascade_attn") && !namesCascade
	if removed == p.CascadeAttnOptIn {
		t.Errorf("CascadeAttnOptIn: pack has %v, but the engine has cascade attention removed = %v",
			p.CascadeAttnOptIn, removed)
	}
}

// The sequence-parallel MoE subset is derived from a property body rather than a
// declaration, so it is extracted from that function's text.
func TestSPMoEBackendsMatchSource(t *testing.T) {
	root := vllmSource(t)
	src := readSource(t, root, "vllm", "config", "parallel.py")
	i := strings.Index(src, "def use_sequence_parallel_moe(self) -> bool:")
	if i < 0 {
		t.Fatal("use_sequence_parallel_moe not found; the engine may have changed " +
			"how it decides sequence-parallel MoE")
	}
	body := src[i:]
	if j := strings.Index(body, "\n    @property"); j > 0 {
		body = body[:j]
	}
	var names []string
	for _, m := range regexp.MustCompile(`"([a-z0-9_]+)"`).FindAllStringSubmatch(body, -1) {
		names = append(names, m[1])
	}
	sort.Strings(names)
	assertSameSet(t, "SPMoEBackends", Pack().SPMoEBackends, names)
}

// The engine has no allreduce-backend enum. This test asserts the absence, because
// the pack's shape depends on it: an earlier draft invented such an enum.
func TestNoAllReduceBackendEnumMatchSource(t *testing.T) {
	root := vllmSource(t)
	src := readSource(t, root, "vllm", "config", "parallel.py")
	if regexp.MustCompile(`AllReduceBackend\s*=\s*Literal\[`).MatchString(src) {
		t.Error("the engine now declares an AllReduceBackend literal; the pack " +
			"models this as a boolean and should be revisited")
	}
	if !strings.Contains(src, "disable_custom_all_reduce: bool") {
		t.Error("disable_custom_all_reduce is no longer a boolean; the deployment " +
			"field mirrors it and should be revisited")
	}
}

// itoa is declared in pack.go and reused here.

func atoi(s string) int {
	n := 0
	for _, c := range s {
		if c < '0' || c > '9' {
			return -1
		}
		n = n*10 + int(c-'0')
	}
	return n
}

// literalTree resolves a Literal alias whose members may name other Literal aliases, as
// SpeculativeMethod nests EagleModelTypes, which nests MTPModelTypes. Python flattens a
// nested Literal into its members, so the engine accepts exactly the leaves.
func literalTree(t *testing.T, src, name string) []string {
	t.Helper()
	re := regexp.MustCompile(`(?s)\b` + name + `\s*=\s*Literal\[(.*?)\]\n`)
	m := re.FindStringSubmatch(src)
	if m == nil {
		t.Fatalf("no Literal named %s found; the engine may have changed how it "+
			"declares this vocabulary", name)
	}
	var out []string
	for _, part := range strings.Split(m[1], ",") {
		part = strings.TrimSpace(part)
		switch {
		case part == "":
		case strings.HasPrefix(part, `"`):
			out = append(out, strings.Trim(part, `"`))
		default:
			out = append(out, literalTree(t, src, part)...)
		}
	}
	sort.Strings(out)
	return out
}

// The speculative-method set is the whole SpeculativeMethod literal, so it can be checked
// member by member.
func TestSpeculativeMethodsMatchSource(t *testing.T) {
	root := vllmSource(t)
	src := readSource(t, root, "vllm", "config", "speculative.py")
	assertSameSet(t, "SpeculativeMethods", Pack().SpeculativeMethods,
		literalTree(t, src, "SpeculativeMethod"))
}

// With the V1 model runner removed, vllm/config/vllm.py has no speculative-method or
// pipeline-parallel incompatibility with async scheduling, so every accepted method keeps
// it. The test reads that the V1 runner's incompatibility block and its use_v2_model_runner
// switch are gone, and that async_scheduling is resolved without reading the speculative
// config; a release that brings a method-based incompatibility back fails here.
func TestAsyncCompatibleSpecMatchSource(t *testing.T) {
	root := vllmSource(t)
	cfg := readSource(t, root, "vllm", "config", "vllm.py")
	for _, gone := range []string{"v1_async_sched_incompat", "use_v2_model_runner"} {
		if strings.Contains(cfg, gone) {
			t.Errorf("vllm/config/vllm.py mentions %q again; AsyncCompatibleSpec must be re-derived", gone)
		}
	}
	i := strings.Index(cfg, "if self.scheduler_config.async_scheduling:\n            # Async scheduling explicitly enabled")
	if i < 0 {
		t.Fatal("the async-scheduling resolution was not found; it may have moved")
	}
	j := strings.Index(cfg[i:], "disable_nccl_for_dp_synchronization")
	if j < 0 {
		t.Fatal("the end of the async-scheduling resolution was not found")
	}
	if strings.Contains(cfg[i:i+j], "speculative_config") {
		t.Error("the async-scheduling resolution reads the speculative config again; AsyncCompatibleSpec must be re-derived")
	}
	assertSameSet(t, "AsyncCompatibleSpec", Pack().AsyncCompatibleSpec, keysOf(Pack().SpeculativeMethods))
}

// Each startup refusal a rule encodes is asserted present by its message text, and the
// PCP-with-DP refusal an earlier release had is asserted absent. This pins that the refusals exist,
// not the conditions that trigger them, which rest on review and on the rules' own tests;
// a release that drops a refusal fails here rather than leaving a rule refusing what the
// engine runs.
func TestRefusalMessagesMatchSource(t *testing.T) {
	root := vllmSource(t)
	parallel := readSource(t, root, "vllm", "config", "parallel.py")
	cfg := readSource(t, root, "vllm", "config", "vllm.py")
	engram := readSource(t, root, "vllm", "config", "engram.py")
	spec := readSource(t, root, "vllm", "config", "speculative.py")
	modelCfg := readSource(t, root, "vllm", "config", "model.py")
	// The V4.1 refusal moved out of SpeculativeConfig into the MTP speculator's
	// adapt_draft_model_config (the V1 runner it shared a file with is removed).
	mtpCfg := readSource(t, root, "vllm", "v1", "worker", "gpu", "spec_decode", "mtp", "config.py")
	for _, c := range []struct{ rule, src, text string }{
		{"engram-config-valid", engram, "EngramConfig requires a model with supported Engram"},
		{"engram-config-valid", engram, "use_thp requires cpu_offload=True and dp_shared_memory=False"},
		{"deepseek-v41-refuses-mtp", mtpCfg, "DeepSeek V4.1 has no classic-MTP draft"},
		{"deepseek-v41-refuses-mtp", mtpCfg, `target.hf_config.model_type == "deepseek_v41"`},
		{"deepseek-v41-refuses-mtp", spec, `if hf_config.model_type in ("deepseek_v4", "deepseek_v41"):`},
		{"deepseek-v41-refuses-mtp", spec, `if self.method in get_args(MTPModelTypes) and self.method != "mtp":`},
		{"moonep-requirements", cfg, "The moonep all2all backend currently supports BF16 models"},
		{"engram-config-valid", engram, "dp_shared_memory requires cpu_offload=True"},
		{"engram-config-valid", engram, "dp_shared_memory requires data_parallel_size > 1."},
		{"engram-config-valid", engram, "Flash Engram does not support {option}"},
		{"max-model-len-within-context-window", modelCfg, "is greater \"\n                f\"than the derived max_model_len"},
		{"dbo-thresholds-at-least-microbatches", parallel, "be at least the number of microbatches"},
		{"engram-excludes-dbo", cfg, "f\"{model_config.architecture} Engram does not support DBO or \"\n                \"microbatching. \""},
		{"engram-excludes-dbo", cfg, "\"DeepseekV41ForCausalLM\",\n                \"HYV4FlashForCausalLM\",\n                \"HYV4FlashVLForConditionalGeneration\",\n            )\n            and getattr(model_config.hf_text_config, \"engram_layer_ids\", None)"},
		{"moonep-requirements", cfg, "The moonep all2all backend currently supports unquantized"},
		{"moonep-requirements", cfg, "The moonep all2all backend does not support EPLB yet"},
		{"cp-kv-cache-interleave-fits-block", cfg, `has_connector("NixlPullConnector")`},
		{"cp-kv-cache-interleave-fits-block", cfg, "self.parallel_config._allow_auto_resolve_cp_interleave_size"},
		{"cp-kv-cache-interleave-fits-block", cfg, "Runs after adjust_dcp_kv_cache_interleave_size"},
	} {
		if !strings.Contains(c.src, c.text) {
			t.Errorf("%s: the engine no longer contains %q", c.rule, c.text)
		}
	}
	kernelCfg := readSource(t, root, "vllm", "config", "kernel.py")
	for _, want := range []string{
		"cannot be paired with all2all_backend=",
		"is only valid with a moe_backend that ",
		"if moe_backend in FLASHINFER_MOE_EP_BACKENDS:",
		`if a2a != "allgather_reducescatter":`,
		"parallel_config.all2all_backend = PASSTHROUGH_ALL2ALL_BACKEND",
	} {
		if !strings.Contains(kernelCfg, want) {
			t.Errorf("moe-ep-backend-binds-passthrough: the engine no longer contains %q", want)
		}
	}
	// flashinfer-mega-deep-gemm-model, eplb-needs-expert-parallelism and the cudagraph_mode case.
	for _, want := range []string{
		"def validate_flashinfer_moe_ep_model(",
		"if moe_backend != FLASHINFER_MOE_EP_DEEP_GEMM:",
		"is only supported for DeepSeek-V4 ",
		`"DeepseekV4ForCausalLM",`, `"DeepSeekV4MTPModel",`, `"DeepseekV41ForCausalLM",`,
		"validate_flashinfer_moe_ep_model(\n                self.moe_backend, vllm_config.model_config.architectures",
	} {
		if !strings.Contains(kernelCfg, want) {
			t.Errorf("flashinfer-mega-deep-gemm-model: the engine no longer contains %q", want)
		}
	}
	for _, want := range []string{
		`raise ValueError("enable_expert_parallel must be True to use EPLB.")`,
		"EPLB requires tensor, prefill-context, or data parallelism, ",
		"self.tensor_parallel_size\n                * self.prefill_context_parallel_size\n                * self.data_parallel_size\n                <= 1",
		"if self.eplb_config.num_redundant_experts not in (None, 0):",
	} {
		if !strings.Contains(parallel, want) {
			t.Errorf("eplb-needs-expert-parallelism: the engine no longer contains %q", want)
		}
	}
	compilation := readSource(t, root, "vllm", "config", "compilation.py")
	if !strings.Contains(compilation, "return CUDAGraphMode[value.upper()]") {
		t.Error("enum-values-known: the engine no longer upper-cases cudagraph_mode before parsing it")
	}
	if strings.Contains(parallel, "PCP does not support data parallelism yet") {
		t.Error("the engine refuses PCP with DP again; this pack has no rule for it")
	}
}

// A recurrent state's cache dtype has its own literal, MambaDType, which is not CacheDType.
func TestMambaDTypesMatchSource(t *testing.T) {
	root := vllmSource(t)
	src := readSource(t, root, "vllm", "config", "cache.py")
	assertSameSet(t, "MambaDTypes", Pack().MambaDTypes, literalMembers(t, src, "MambaDType"))
}

func TestMoEBackendsMatchSource(t *testing.T) {
	root := vllmSource(t)
	src := readSource(t, root, "vllm", "config", "kernel.py")
	assertSameSet(t, "MoEBackends", Pack().MoEBackends, literalMembers(t, src, "InTreeMoEBackend"))
	// MEGA_MOE_BACKENDS = NATIVE_MEGA_MOE_BACKENDS | FLASHINFER_MOE_EP_BACKENDS
	// (vllm/config/kernel.py:175-196@3b3ffc97). FLASHINFER_MOE_EP_BACKENDS names its members
	// through two module constants, which are resolved here, so a renamed or added member
	// changes the comparison rather than slipping past it.
	if !strings.Contains(src, "\nMEGA_MOE_BACKENDS = NATIVE_MEGA_MOE_BACKENDS | FLASHINFER_MOE_EP_BACKENDS\n") {
		t.Fatal("MEGA_MOE_BACKENDS is no longer NATIVE_MEGA_MOE_BACKENDS | FLASHINFER_MOE_EP_BACKENDS")
	}
	constants := map[string]string{}
	for _, m := range regexp.MustCompile(`(?m)^([A-Z_]+) = "([a-z0-9_]+)"$`).FindAllStringSubmatch(src, -1) {
		constants[m[1]] = m[2]
	}
	frozen := func(name string) []string {
		i := strings.Index(src, "\n"+name+" = frozenset(")
		if i < 0 {
			t.Fatalf("%s was not found; it may have moved", name)
		}
		body := src[i+1:]
		body = body[strings.Index(body, "(")+1 : strings.Index(body, ")")]
		var out []string
		for _, tok := range regexp.MustCompile(`"[a-z0-9_]+"|[A-Z][A-Z0-9_]+`).FindAllString(body, -1) {
			if tok[0] == '"' {
				out = append(out, strings.Trim(tok, `"`))
				continue
			}
			v, ok := constants[tok]
			if !ok {
				t.Fatalf("%s names %s, which is not a module string constant", name, tok)
			}
			out = append(out, v)
		}
		return out
	}
	names := append(frozen("NATIVE_MEGA_MOE_BACKENDS"), frozen("FLASHINFER_MOE_EP_BACKENDS")...)
	sort.Strings(names)
	assertSameSet(t, "MegaMoEBackends", Pack().MegaMoEBackends, names)
}

func TestDefaultAll2AllBackendMatchSource(t *testing.T) {
	root := vllmSource(t)
	src := readSource(t, root, "vllm", "config", "parallel.py")
	m := regexp.MustCompile(`all2all_backend: All2AllBackend = "([a-z_0-9]+)"`).FindStringSubmatch(src)
	if m == nil {
		t.Fatal("the all2all_backend default was not found; it may have moved")
	}
	if m[1] != Pack().DefaultAll2AllBackend {
		t.Errorf("DefaultAll2AllBackend: pack has %q, the engine declares %q", Pack().DefaultAll2AllBackend, m[1])
	}
}

// EngramArchitectures is _NGRAM_LAYER_FIELDS' keys, and EngramCPUOffloadDefault its
// cpu_offload default, which the engram-config-valid and engram-residency-default rules read.
func TestEngramMatchSource(t *testing.T) {
	root := vllmSource(t)
	src := readSource(t, root, "vllm", "config", "engram.py")
	i := strings.Index(src, "_NGRAM_LAYER_FIELDS = {")
	if i < 0 {
		t.Fatal("_NGRAM_LAYER_FIELDS was not found; it may have moved")
	}
	body := src[i:]
	body = body[:strings.Index(body, "}")]
	var archs []string
	for _, m := range regexp.MustCompile(`"([A-Za-z0-9]+)":`).FindAllStringSubmatch(body, -1) {
		archs = append(archs, m[1])
	}
	sort.Strings(archs)
	assertSameSet(t, "EngramArchitectures", Pack().EngramArchitectures, archs)
	flash := regexp.MustCompile(`(?s)_FLASH_ENGRAM_ARCHITECTURES\s*=\s*\{([^}]*)\}`).FindStringSubmatch(src)
	if flash == nil {
		t.Fatal("_FLASH_ENGRAM_ARCHITECTURES was not found")
	}
	var names []string
	for _, m := range regexp.MustCompile(`"([^"]+)"`).FindAllStringSubmatch(flash[1], -1) {
		names = append(names, m[1])
	}
	assertSameSet(t, "Flash Engram architectures", flashEngramArchitectures, names)
	m := regexp.MustCompile(`cpu_offload: bool = (True|False)`).FindStringSubmatch(src)
	if m == nil {
		t.Fatal("EngramConfig.cpu_offload's default was not found")
	}
	if got := m[1] == "True"; got != Pack().EngramCPUOffloadDefault {
		t.Errorf("EngramCPUOffloadDefault: pack has %v, the engine declares %s", Pack().EngramCPUOffloadDefault, m[1])
	}
}

// The deepseek-v41-refuses-mtp rule refuses exactly the MTPModelTypes names, so that list
// is checked against the engine on its own, not only as part of SpeculativeMethods.
func TestMTPMethodsMatchSource(t *testing.T) {
	root := vllmSource(t)
	src := readSource(t, root, "vllm", "config", "speculative.py")
	assertSameSet(t, "mtpMethods", set(mtpMethods...), literalMembers(t, src, "MTPModelTypes"))
}

// spCondition parses an architecture's _use_sequence_parallel into the condition the pack
// encodes, clause by clause, failing on a clause it does not recognize -- so a release that
// adds, drops or changes one fails here rather than leaving the pack's data stale.
func spCondition(t *testing.T, src string) pack.SequenceParallelCondition {
	t.Helper()
	i := strings.Index(src, "def _use_sequence_parallel(")
	if i < 0 {
		t.Fatal("_use_sequence_parallel not found; the model may have moved its rule")
	}
	body := src[i:]
	r := strings.Index(body, "return (")
	if r < 0 {
		t.Fatal("_use_sequence_parallel no longer returns one parenthesized condition")
	}
	prelude := body[:r]
	body = body[r+len("return ("):]
	body = body[:strings.Index(body, "\n    )")]
	// The head spells the condition in two shapes. DeepSeek-V4.1 names the mega-MoE test
	// moe_needs_token_sharded_input and keeps "(moe_needs_token_sharded_input or
	// parallel_config.data_parallel_size > 1)" in the return. DeepSeek-V4 names it use_mega_moe,
	// defines dp_sp as data parallelism above one with pipeline parallelism one ("SP from DP
	// alone is not validated with PP"), and returns "(use_mega_moe or dp_sp)", so a mega-MoE
	// backend counts at any pipeline width and the data-parallel route only at pp 1. The
	// variables' definitions are checked, not assumed.
	var dpOnlyAtPP1 bool
	megaClause := ""
	if m := regexp.MustCompile(`(?s)moe_needs_token_sharded_input = \(\s*(.*?)\s*\)\n`).FindStringSubmatch(prelude); m != nil {
		if def := strings.Join(strings.Fields(m[1]), " "); def != "vllm_config.kernel_config.moe_backend in MEGA_MOE_BACKENDS" {
			t.Fatalf("moe_needs_token_sharded_input is %q, which the pack cannot encode", def)
		}
		megaClause = "(moe_needs_token_sharded_input or parallel_config.data_parallel_size > 1)"
	} else if m := regexp.MustCompile(`(?s)use_mega_moe = (.*?)\n.*?dp_sp = \(\s*(.*?)\s*\)\n`).FindStringSubmatch(prelude); m != nil {
		if def := strings.Join(strings.Fields(m[1]), " "); def != "vllm_config.kernel_config.moe_backend in MEGA_MOE_BACKENDS" {
			t.Fatalf("use_mega_moe is %q, which the pack cannot encode", def)
		}
		if def := strings.Join(strings.Fields(m[2]), " "); def != "parallel_config.data_parallel_size > 1 and parallel_config.pipeline_parallel_size == 1" {
			t.Fatalf("dp_sp is %q, which the pack cannot encode", def)
		}
		megaClause, dpOnlyAtPP1 = "(use_mega_moe or dp_sp)", true
	} else {
		t.Fatal("_use_sequence_parallel defines neither moe_needs_token_sharded_input nor use_mega_moe and dp_sp")
	}
	var c pack.SequenceParallelCondition
	for _, clause := range strings.Split(body, "\n") {
		clause = strings.TrimPrefix(strings.TrimSpace(clause), "and ")
		switch clause {
		case "":
		case "parallel_config.pipeline_parallel_size == 1":
			c.PipelineParallelOne = true
		case "parallel_config.enable_expert_parallel":
			c.ExpertParallel = true
		case "parallel_config.tensor_parallel_size > 1":
			c.TensorParallelAboveOne = true
		case megaClause:
			c.MegaMoEOrDataParallelAboveOne = true
			c.DataParallelRouteNeedsPipelineParallelOne = dpOnlyAtPP1
		default:
			t.Fatalf("_use_sequence_parallel has a clause the pack cannot encode: %q", clause)
		}
	}
	return c
}

// Each architecture the pack gives a sequence-parallelism rule has that rule, parsed from
// its own model module, and every module that defines one is in the pack.
func TestModelSequenceParallelRulesMatchSource(t *testing.T) {
	root := vllmSource(t)
	modules := map[string][]string{
		enginefacts.ArchDeepseekV4:  {"vllm", "models", "deepseek_v4", "nvidia", "model.py"},
		enginefacts.ArchDeepseekV41: {"vllm", "models", "deepseek_v41", "nvidia", "model.py"},
	}
	for arch, parts := range modules {
		if _, err := os.Stat(filepath.Join(append([]string{root}, parts...)...)); err != nil {
			if _, inPack := Pack().ModelSequenceParallelRules[arch]; inPack {
				t.Errorf("%s has a rule in the pack but no module in this release", arch)
			}
			continue
		}
		want := spCondition(t, readSource(t, root, parts...))
		got, ok := Pack().ModelSequenceParallelRules[arch]
		if !ok || got != want {
			t.Errorf("%s: pack has %+v (present %v), the engine's rule is %+v", arch, got, ok, want)
		}
	}
}

// The collectives a model-level sequence parallelism changes, for each architecture the
// pack gives a rule: the attention input is all-gathered and its output reduce-scattered,
// the MoE and its shared expert take the model's flag, the shared expert's weights are
// replicated under it, the embedding runs before the stream is sharded, and FusedMoE skips
// its final all-reduce. The engine's collective rules (lowering's sharding tables) rest on each.
func TestModelSequenceParallelCollectivesMatchSource(t *testing.T) {
	root := vllmSource(t)
	for _, dir := range []string{"deepseek_v4", "deepseek_v41"} {
		base := filepath.Join(root, "vllm", "models", dir)
		if _, err := os.Stat(base); err != nil {
			continue
		}
		err := filepath.WalkDir(base, func(path string, d os.DirEntry, err error) error {
			if err != nil || d.IsDir() || !strings.HasSuffix(path, ".py") {
				return err
			}
			b, err := os.ReadFile(path)
			if err == nil && strings.Contains(string(b), "use_sequence_parallel_moe") {
				t.Errorf("%s reads use_sequence_parallel_moe; the rule's premise no longer holds", path)
			}
			return err
		})
		if err != nil {
			t.Fatal(err)
		}
		model := readSource(t, root, "vllm", "models", dir, "nvidia", "model.py")
		for _, want := range []string{
			"x = sp_all_gather(x)[: positions.shape[0]]",
			"x = sp_reduce_scatter(x)",
			"use_sequence_parallel=self.use_sequence_parallel,",
		} {
			if !strings.Contains(model, want) {
				t.Errorf("%s: %q is gone", dir, want)
			}
		}
		embed := strings.Index(model, "hidden_states = self.embed_input_ids(input_ids)")
		shard := strings.Index(model, "hidden_states = sp_shard(hidden_states)")
		if embed < 0 || shard < 0 || embed > shard {
			t.Errorf("%s: the embedding no longer runs before the stream is sharded", dir)
		}
	}
	v4 := readSource(t, root, "vllm", "models", "deepseek_v4", "nvidia", "model.py")
	if strings.Count(v4, "disable_tp=is_sequence_parallel,") < 2 ||
		!strings.Contains(v4, "replicated and no collective ops are needed") {
		t.Error("the shared expert is no longer replicated under sequence parallelism")
	}
	// The mega-MoE path keeps the same reduction outside sequence parallelism, which it
	// leaves only at pp above 1 (it requires expert parallelism, and the model's rule
	// turns sequence parallelism on for a mega backend at pp 1 and tp above 1): the routed
	// experts combine over the expert-parallel group with no tensor-parallel all-reduce,
	// and the shared expert, unfused there, all-reduces its own hidden-width output.
	for _, c := range []struct{ what, text string }{
		{"mega-MoE requiring expert parallelism", "MegaMoE currently requires expert parallel."},
		// The model spells it use_native_mega_moe (deepseek_v4/nvidia/model.py:234,339@3b3ffc97),
		// moe_backend in NATIVE_MEGA_MOE_BACKENDS, the one-member set {deep_gemm_mega_moe}
		// that TestMoEBackendsMatchSource checks.
		{"the shared expert reducing itself under native mega-MoE", "reduce_results=self.use_native_mega_moe,"},
		{"native mega-MoE being the native backend set", "self.use_native_mega_moe = moe_backend in NATIVE_MEGA_MOE_BACKENDS"},
		{"the shared expert fusing only under sequence parallelism or tp 1", "and (self.use_sequence_parallel or self.tp_size == 1)"},
		// The model passes the unfused shared expert into the MegaMoE call, which adds it
		// (deepseek_v4/nvidia/model.py:527-529@3b3ffc97; DeepGemmMegaMoE.forward, below).
		{"the unfused shared expert handed to the mega-MoE call", "hidden_states, topk_weights, topk_ids, self.shared_experts\n"},
		{"a fused shared expert leaving no unfused one", "if self.experts.has_fused_shared_experts:\n            self.shared_experts = None"},
	} {
		if !strings.Contains(v4, c.text) {
			t.Errorf("%s changed: %q is gone", c.what, c.text)
		}
	}
	mega := "final_hidden_states = self.experts(\n            hidden_states, topk_weights, topk_ids, self.shared_experts"
	at := strings.Index(v4, mega)
	if at < 0 {
		t.Fatal("the mega-MoE forward path was not found; it may have moved")
	}
	block := v4[at:]
	block = block[:strings.Index(block, "return final_hidden_states.view(org_shape)")]
	if strings.Contains(block, "all_reduce") {
		t.Error("the mega-MoE forward path now all-reduces its routed output")
	}
	// DeepGemmMegaMoE.forward adds the unfused shared expert to the routed output and
	// all-reduces neither (vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:989-1111@3b3ffc97).
	mm := readSource(t, root, "vllm", "model_executor", "layers", "fused_moe", "deep_gemm_mega_moe.py")
	f := strings.Index(mm, "    def forward(\n        self,\n        hidden_states: torch.Tensor,\n        topk_weights: torch.Tensor,")
	if f < 0 {
		t.Fatal("DeepGemmMegaMoE.forward was not found; it may have moved")
	}
	fwd := mm[f+1:]
	if j := strings.Index(fwd, "\n    def "); j > 0 {
		fwd = fwd[:j]
	}
	if !strings.Contains(fwd, "if shared_experts is not None:\n            y += shared_experts(hidden_states)") {
		t.Error("DeepGemmMegaMoE.forward no longer adds the unfused shared expert to the routed output")
	}
	if strings.Contains(fwd, "all_reduce") {
		t.Error("DeepGemmMegaMoE.forward now all-reduces its output")
	}
	runner := readSource(t, root, "vllm", "model_executor", "layers", "fused_moe", "runner", "moe_runner.py")
	i := strings.Index(runner, "def _maybe_reduce_final_output(")
	if i < 0 {
		t.Fatal("_maybe_reduce_final_output not found; FusedMoE's reduction may have moved")
	}
	body := runner[i:]
	if j := strings.Index(body[1:], "\n    def "); j > 0 {
		body = body[:j+1]
	}
	if !strings.Contains(body, "not self.moe_config.is_sequence_parallel") ||
		!strings.Contains(body, "tensor_model_parallel_all_reduce(") {
		t.Error("FusedMoE's final all-reduce no longer depends on sequence parallelism")
	}
}

// The facts the schema's sequence-parallel split and draft embedding rest on: sp_shard
// pads the token count to a multiple of tp before slicing, so a rank holds ceil(tokens /
// tp) rows; Engram's wkv is column-split without the mode and replicated with it; and
// V4.1's DSpark drafter embeds, through a vocab-parallel lookup whose forward ends in a
// tensor-parallel all-reduce, before it shards its stream.
func TestSequenceParallelSplitsMatchSource(t *testing.T) {
	root := vllmSource(t)
	sp := readSource(t, root, "vllm", "models", "common", "ops", "sequence_parallel.py")
	for _, want := range []string{
		"sp_pad = (-x.shape[0]) % tp_size",
		"chunk = x.shape[0] // tp_size",
		"return x[tp_rank * chunk : (tp_rank + 1) * chunk]",
	} {
		if !strings.Contains(sp, want) {
			t.Errorf("sp_shard changed: %q is gone", want)
		}
	}
	engram := readSource(t, root, "vllm", "models", "deepseek_v41", "common", "engram.py")
	// The head builds wkv in _create_wkv, from the layer's use_sequence_parallel flag
	// (self.wkv = self._create_wkv(...) in __init__).
	if !strings.Contains(engram, "self.use_sequence_parallel = use_sequence_parallel") ||
		!strings.Contains(engram, "self.wkv = self._create_wkv(") {
		t.Error("Engram's wkv is no longer built from the layer's sequence-parallel flag")
	}
	at := strings.Index(engram, "def _create_wkv(")
	if at < 0 {
		t.Fatal("Engram's _create_wkv is gone")
	}
	body := engram[at:]
	if ctor := strings.Index(body, "return ColumnParallelLinear("); ctor < 0 {
		t.Fatal("Engram's wkv is no longer a ColumnParallelLinear")
	} else if end := strings.Index(body[ctor:], "\n        )"); end < 0 ||
		!strings.Contains(body[ctor:ctor+end], "disable_tp=self.use_sequence_parallel,") {
		t.Error("Engram's wkv no longer turns its split off under sequence parallelism")
	}
	dspark := readSource(t, root, "vllm", "models", "deepseek_v41", "nvidia", "dspark.py")
	if !strings.Contains(dspark, "self.embed_tokens = VocabParallelEmbedding(") {
		t.Error("the DSpark drafter no longer holds a vocab-parallel embedding")
	}
	fwd := strings.Index(dspark, "def forward(")
	if fwd < 0 {
		t.Fatal("the DSpark drafter's forward was not found")
	}
	embed := strings.Index(dspark[fwd:], "inputs_embeds = self.embed_input_ids(input_ids)")
	shard := strings.Index(dspark[fwd:], "inputs_embeds = sp_shard(inputs_embeds)")
	if embed < 0 || shard < 0 || embed > shard {
		t.Error("the DSpark drafter no longer embeds before it shards its stream")
	}
	// vLLM puts the reduction behind reduce_results and an optional parallel group
	// (vllm/model_executor/layers/vocab_parallel_embedding.py:581-586@3b3ffc97). The
	// drafter builds its embedding with neither argument (dspark.py:118-122@3b3ffc97), so the
	// defaults decide: reduce_results=True and no group, which is the tensor-parallel
	// all-reduce.
	vocab := readSource(t, root, "vllm", "model_executor", "layers", "vocab_parallel_embedding.py")
	for _, want := range []string{
		"        reduce_results: bool = True,\n",
		"        if self.reduce_results:\n",
		"                else tensor_model_parallel_all_reduce(output_parallel)\n",
	} {
		if !strings.Contains(vocab, want) {
			t.Errorf("the vocab-parallel lookup no longer ends in a tensor-parallel all-reduce by default: %q is gone", want)
		}
	}
	ctor := strings.Index(dspark, "self.embed_tokens = VocabParallelEmbedding(")
	if end := strings.Index(dspark[ctor:], "\n        )"); end < 0 ||
		strings.Contains(dspark[ctor:ctor+end], "reduce_results") || strings.Contains(dspark[ctor:ctor+end], "parallel_group") {
		t.Error("the DSpark drafter's embedding no longer takes the default reduction")
	}
}

// pplx and naive run as allgather_reducescatter (the validator renames them through
// _resolve_all2all_backend, which also resolves "auto"), and flashinfer_all2allv as
// flashinfer_nvlink_two_sided (the communicator treats it as that backend).
func TestAll2AllBackendRenamesMatchSource(t *testing.T) {
	root := vllmSource(t)
	src := readSource(t, root, "vllm", "config", "parallel.py")
	// The head resolves it in _resolve_all2all_backend (which also resolves "auto").
	resolveAt := strings.Index(src, "def _resolve_all2all_backend(")
	renameAt := strings.Index(src, `if requested in ("pplx", "naive"):`)
	if resolveAt < 0 || renameAt < resolveAt ||
		!strings.Contains(src[renameAt:], "return \"allgather_reducescatter\"") ||
		strings.Contains(src[resolveAt:renameAt], "\ndef ") {
		t.Error("the engine no longer replaces pplx and naive with allgather_reducescatter")
	}
	// moe-ep-backend-binds-passthrough reads the renamed backend: the rename runs in
	// ParallelConfig's own validator, when the config is built, and the binding later reads
	// parallel_config.all2all_backend from VllmConfig's post-init.
	const validatorHead = "@model_validator(mode=\"after\")\n    def _validate_parallel_config(self) -> Self:"
	validator := strings.Index(src, validatorHead)
	rename := strings.Index(src, "self.all2all_backend = _resolve_all2all_backend(self)")
	if validator < 0 || rename < validator+len(validatorHead) ||
		strings.Contains(src[validator+len(validatorHead):rename], "\n    def ") {
		t.Error("pplx and naive are no longer renamed in ParallelConfig's validator, so the " +
			"passthrough binding may see them unrenamed")
	}
	if !strings.Contains(readSource(t, root, "vllm", "config", "kernel.py"),
		"a2a = parallel_config.all2all_backend\n    if moe_backend in FLASHINFER_MOE_EP_BACKENDS:") {
		t.Error("the passthrough binding no longer reads parallel_config.all2all_backend")
	}
	// flashinfer_all2allv is not renamed by the validator: the CUDA communicator builds the same
	// manager for it as for flashinfer_nvlink_two_sided, with a deprecation warning, and
	// parallel.py lists it as "a temporary alias" (cuda_communicator.py:252-263, parallel.py:56).
	comm := readSource(t, root, "vllm", "distributed", "device_communicators", "cuda_communicator.py")
	if !strings.Contains(comm, `self.all2all_backend == "flashinfer_all2allv"
                or self.all2all_backend == "flashinfer_nvlink_two_sided"`) ||
		!strings.Contains(src, `"flashinfer_all2allv",  # temporary alias for flashinfer_nvlink_two_sided`) {
		t.Error("flashinfer_all2allv is no longer an alias of flashinfer_nvlink_two_sided")
	}
	want := map[string]string{"pplx": "allgather_reducescatter", "naive": "allgather_reducescatter",
		"flashinfer_all2allv": "flashinfer_nvlink_two_sided"}
	if !reflect.DeepEqual(Pack().All2AllBackendRenames, want) {
		t.Errorf("All2AllBackendRenames: pack has %v, the engine %v", Pack().All2AllBackendRenames, want)
	}
}

// The engine lower-cases --moe-backend and turns dashes into underscores, as
// pack.NormalizeMoEBackend does.
func TestMoEBackendNormalizationMatchSource(t *testing.T) {
	root := vllmSource(t)
	if !strings.Contains(readSource(t, root, "vllm", "config", "kernel.py"),
		`return value.lower().replace("-", "_")`) {
		t.Error("the engine no longer normalizes moe_backend as pack.NormalizeMoEBackend does")
	}
}

// WindowPagesPerRequest's formula is the engine's per-request admission cap.
func TestWindowPagesMatchSource(t *testing.T) {
	root := vllmSource(t)
	src := readSource(t, root, "vllm", "v1", "core", "single_type_kv_cache_manager.py")
	for _, want := range []string{
		"params.sliding_window\n            - 1\n            + params.extra_retained_tokens\n            + max_in_flight_tokens,\n            max_model_len,",
		"return cdiv(num_tokens, block_size) + 1",
	} {
		if !strings.Contains(src, want) {
			t.Errorf("the window admission cap changed: %q is gone", want)
		}
	}
}

// The block size validate_block_size checks is the smallest prefix-cacheable group's,
// which effectiveBlocks encodes.
func TestEffectiveBlockMatchSource(t *testing.T) {
	root := vllmSource(t)
	src := readSource(t, root, "vllm", "v1", "engine", "core.py")
	for _, want := range []string{"g.block_size for g in kv_cache_groups if g.prefix_cacheable", "vllm_config.cache_config.block_size = min(", "else [g.block_size for g in kv_cache_groups]", "vllm_config.validate_block_size()"} {
		if !strings.Contains(src, want) {
			t.Errorf("the block-size replacement changed: %q is gone", want)
		}
	}
}

// The resolutions ResolveCacheDType encodes for DeepSeek-V4.1: on the packed layout auto
// and fp8 become the backend's record; FlashMLA's is fp8_ds_mla and mega attention's
// nvfp4_ds_mla; mega attention is SM100's default where it can serve the width, which
// needs tp to divide the heads and output groups. The pack's TPDivides of 8 is
// DeepSeek-V4.1-Flash's o_groups, which every width dividing it also leaves 8 heads per
// group (64 heads), as the rule's last clause needs.
func TestCacheDTypeResolutionsMatchSource(t *testing.T) {
	root := vllmSource(t)
	attn := readSource(t, root, "vllm", "models", "deepseek_v41", "attention.py")
	mega := readSource(t, root, "vllm", "models", "deepseek_v41", "nvidia", "flash_mla_mega_attn.py")
	sel := readSource(t, root, "vllm", "models", "deepseek_v41", "nvidia", "model.py")
	for _, c := range []struct{ src, what, text string }{
		{attn, "the auto/fp8 rewrite", `if kv_cache_dtype in ("auto", "fp8"):`},
		{attn, "FlashMLA's record", `return "fp8_ds_mla"`},
		{mega, "mega attention's record", `return "nvfp4_ds_mla"`},
		{mega, "the SM100 requirement", "if not current_platform.is_device_capability_family(100):"},
		{mega, "the width rule", "if n_heads % tp_size or n_groups % tp_size:"},
		{mega, "the group rule", "return n_local_heads // n_local_groups == WV_GROUP_SIZE"},
		{sel, "mega attention as the default", "vllm_config.lora_config is None and DeepseekV4MegaAttnAttention.is_available_for("},
	} {
		if !strings.Contains(c.src, c.text) {
			t.Errorf("%s changed: %q is gone", c.what, c.text)
		}
	}
}

// The GlmMoeDsaForCausalLM resolution in CacheDTypeResolutions: the hook changes "auto" to
// fp8_e4m3 only on CUDA with capability family 100, and is the one registered for the architecture.
func TestGlmMoeDsaCacheDTypeResolutionMatchesSource(t *testing.T) {
	root := vllmSource(t)
	src := readSource(t, root, "vllm", "model_executor", "models", "config.py")
	hook := src[strings.Index(src, "class GlmMoeDsaForCausalLM(VerifyAndUpdateConfig):"):]
	hook = hook[len("class "):]
	hook = hook[:strings.Index(hook, "\nclass ")]
	for _, want := range []string{
		`cache_config.cache_dtype == "auto"`,
		"current_platform.is_cuda()",
		"current_platform.is_device_capability_family(100)",
		`cache_config.cache_dtype = "fp8_e4m3"`,
	} {
		if !strings.Contains(hook, want) {
			t.Errorf("the GlmMoeDsaForCausalLM hook changed: %q is gone", want)
		}
	}
	if !strings.Contains(src, `"GlmMoeDsaForCausalLM": GlmMoeDsaForCausalLM,`) {
		t.Error("the hook is no longer registered for GlmMoeDsaForCausalLM")
	}
	if n := strings.Count(hook, "cache_config.cache_dtype = "); n != 1 {
		t.Errorf("the hook assigns the cache dtype %d times, want once", n)
	}
}

// pyFunction returns a top-level Python function's text, from its def line to the next
// top-level def, one newline per line.
func pyFunction(t *testing.T, src, name string) string {
	t.Helper()
	var b strings.Builder
	in := false
	for _, line := range strings.Split(src, "\n") {
		if strings.HasPrefix(line, "def ") {
			in = strings.HasPrefix(line, "def "+name+"(")
		}
		if in {
			b.WriteString(line + "\n")
		}
	}
	if b.Len() == 0 {
		t.Fatalf("no top-level def %s", name)
	}
	return b.String()
}

// KVCacheGroups transcribes these four functions, and its goldens were computed by
// running them (core/rulepack/pack/testdata/kvgroups/golden.py). A changed body is a changed grouping,
// so each is pinned by digest; re-derive the transcription and the goldens when one moves.
// The specs it maps caches to are pinned too: a state cache is a CircularBufferManager layer.
func TestKVCachePackingMatchSource(t *testing.T) {
	root := vllmSource(t)
	// At the head these functions live in kv_cache_planning.py and work on KVCacheLayerConfig
	// and KVCacheGroup (a layer's allocation policy is its ManagerConfig, no longer a spec
	// subclass), so _get_per_layer_spec is gone and a group's specs are read directly. The
	// bucketing is _bucket_layers / can_share_block_table: layers share a bucket when their
	// manager configs, block sizes and dcp sharding agree, which is what KVCacheGroups keys on.
	src := readSource(t, root, "vllm", "v1", "core", "kv_cache_planning.py")
	for fn, want := range map[string]string{
		"_approximate_gcd": "22370757cf8c20dba515cf9452594dfc484f3057a709c704214ebb68328b4f1c",
		// dd08385536 counts a balanced bucket's repeats from its first page size's layers
		// (repeats_in) instead of the most common page size's; a balanced bucket has the same
		// count at every page size, so the grouping is unchanged.
		"_get_packed_kv_cache_groups":   "78b4d3669b056d90157c7ca860eb3b71b685c834a74161e7c007d34a12e8503e",
		"_get_kv_cache_bytes_per_block": "1d35d64c125a8308eb0c840f7f2110657d03d2607dab8a9008fc9e6a77216a7d",
		"_get_layer_block_stride":       "9e48b4392643091d0523484199262265fa7458556a825afc928f05578a37c471",
	} {
		sum := sha256.Sum256([]byte(pyFunction(t, src, fn)))
		if got := hex.EncodeToString(sum[:]); got != want {
			t.Errorf("%s changed (sha256 %s); re-derive KVCacheGroups and its goldens", fn, got)
		}
	}
	// _get_kv_cache_bytes_per_block takes the resolved layout. Under a layer-outermost layout
	// each layer's page rounds to its own block-stride alignment and the widest group's sum is
	// the block; under a block-outermost one the widest group's sum rounds to the lcm of every
	// alignment, which is the form Pack.KVCacheGroups applies. With no alignment above one the
	// two agree, and KVCacheGroups gives that answer when its caller passes no alignment, as
	// the kernel does. These are the facts the agreement rests on.
	bytesFn := pyFunction(t, src, "_get_kv_cache_bytes_per_block")
	for _, want := range []string{
		"    if not layout.is_block_outermost:\n",
		"sum(_get_layer_block_stride(spec) for spec in group.kv_cache_specs.values())",
		"    return round_up(bytes_per_block, math.lcm(*alignments))\n",
		"spec.get_block_stride_alignment()",
	} {
		if !strings.Contains(bytesFn, want) {
			t.Errorf("_get_kv_cache_bytes_per_block no longer has %q; re-derive KVCacheGroups", want)
		}
	}
	if !strings.Contains(pyFunction(t, src, "_get_layer_block_stride"),
		"return round_up(spec.page_size_bytes, spec.get_block_stride_alignment())") {
		t.Error("_get_layer_block_stride no longer rounds a page to its own alignment")
	}
	// Packing a model's mixed page sizes into shared blocks happens only under a
	// block-outermost layout (_get_packed_kv_cache_groups returns None otherwise), and the
	// DeepSeek-V4 family's indexer, which shares a block with the MLA latent pages, supports
	// only block-outermost layouts. So the models whose caches these packs group run the
	// block-outermost branch, which KVCacheGroups transcribes; the head's functions return the
	// recorded goldens for every golden case under that layout (checked by running them,
	// core/rulepack/pack/testdata/kvgroups/golden.py).
	if !strings.Contains(pyFunction(t, src, "_get_packed_kv_cache_groups"),
		"    if not layout.is_block_outermost or len(page_sizes) <= 1:\n        return None\n") {
		t.Error("_get_packed_kv_cache_groups no longer packs only under a block-outermost layout")
	}
	// The bucket key: same manager config, block size and dcp sharding, and the manager's own
	// say (can_share_block_table).
	planSrc := pyFunction(t, src, "can_share_block_table")
	for _, want := range []string{
		"manager_config",
		"block_size",
		"dcp_sharded",
		"can_share_block_table(",
	} {
		if !strings.Contains(planSrc, want) {
			t.Errorf("can_share_block_table no longer keys on %q; re-derive the bucket key of KVCacheGroups", want)
		}
	}
	if !strings.Contains(src, "def _bucket_layers(") {
		t.Error("_bucket_layers is gone; re-derive the bucketing of KVCacheGroups")
	}
	indexer := readSource(t, root, "vllm", "v1", "attention", "backends", "mla", "indexer.py")
	if i := strings.Index(indexer, "class DeepseekV4IndexerBackend("); i < 0 ||
		!strings.Contains(indexer[i:], "        return (KVCacheLayout.BLHNC, KVCacheLayout.BLNHC)\n") {
		t.Error("the DeepSeek-V4 indexer no longer requires a block-outermost KV layout")
	}
	ifaceSrc := readSource(t, root, "vllm", "v1", "kv_cache_interface.py")
	if !strings.Contains(ifaceSrc, "        if not isinstance(alignment, MultipleOf):\n            return alignment or 1\n") {
		t.Error("get_block_stride_alignment no longer treats an unset alignment as one")
	}
	// A DeepSeek-V4.1 compressor's state cache is a ring of rows allocated by the
	// CircularBufferManager over a plain AttentionSpec (head_size_v=0, one KV head).
	comp := readSource(t, root, "vllm", "models", "deepseek_v41", "compressor.py")
	for _, want := range []string{
		"return CircularBufferManager.layer_config(spec)",
		"head_size_v=0,",
		"num_kv_heads=1,",
		"rows_per_step = get_current_vllm_config().num_speculative_tokens + 2",
		"self.block_size = max(8, 1 << (rows_per_step - 1).bit_length())",
	} {
		if !strings.Contains(comp, want) {
			t.Errorf("the compressor state cache changed: %q is gone; re-derive the state-cache page and CompressorRingRows", want)
		}
	}
	// Only the MLA spec pads a page to an alignment; the circular buffer's spec is a plain
	// AttentionSpec that never does, which is why a state cache's page_alignment is refused.
	iface := readSource(t, root, "vllm", "v1", "kv_cache_interface.py")
	if body := classBody(iface, "class MLAAttentionSpec("); !strings.Contains(body, "round_up(self.real_page_size_bytes, self.alignment)") {
		t.Error("MLAAttentionSpec no longer pads its page to its alignment")
	}
	if body := classBody(iface, "class AttentionSpec("); strings.Contains(body, "alignment:") || strings.Contains(body, "round_up(self.real_page_size_bytes") {
		t.Error("AttentionSpec now carries an alignment; re-derive the state-cache page")
	}
}

// Pack.CUDAGraphCaptureSizes and the cudagraph-capture-sizes rule transcribe
// _set_cudagraph_sizes; the defaults the documentation states are its too. Each
// transcribed line must still be in the release's source.
func TestCUDAGraphCaptureSizesMatchSource(t *testing.T) {
	root := vllmSource(t)
	src := readSource(t, root, "vllm", "config", "vllm.py")
	for _, want := range []string{
		"defaults = current_platform.get_cudagraph_capture_defaults(self)",
		"default_max_graph_size = defaults.legacy_max_tokens",
		"max_num_seqs * decode_query_len * 2, default_max_graph_size",
		"max_cudagraph_capture_size = min(max_num_tokens, max_cudagraph_capture_size)",
		"dedup_sizes = list(set(self.compilation_config.cudagraph_capture_sizes))",
		"i for i in dedup_sizes if i <= max_num_tokens",
		"cudagraph_capture_sizes = [\n                        i for i in [1, 2, 4] if i <= max_cudagraph_capture_size\n                    ]",
		"range(8, min(max_cudagraph_capture_size + 1, 256), 8)",
		"range(256, max_cudagraph_capture_size + 1, 16)",
		"max_num_tokens <= max_cudagraph_capture_size",
		"cudagraph_capture_sizes[-1] if cudagraph_capture_sizes else 0",
		"\"customized max_cudagraph_capture_size\"",
		"and self.compilation_config.cudagraph_mode != CUDAGraphMode.NONE",
	} {
		if !strings.Contains(src, want) {
			t.Errorf("_set_cudagraph_sizes changed: %q is gone", want)
		}
	}
	// The stated-maximum path adds no uniform decode sizes: they are populated only when
	// the default is computed.
	if !strings.Contains(src, "uniform_decode_sizes: list[int] = []") {
		t.Error("the uniform decode sizes are no longer empty for a stated maximum")
	}
	// The platform split the default capture applies (pack.DefaultCUDAGraphCapture).
	cuda := readSource(t, root, "vllm", "platforms", "cuda.py")
	for _, want := range []string{
		"if self.is_device_capability_family(100):",
		"legacy_max_tokens=1024,",
		"max_prefill_tokens=8192,",
		"max_decode_requests=vllm_config.scheduler_config.max_num_seqs,",
		"max_decode_tokens=8192,",
	} {
		if !strings.Contains(cuda, want) {
			t.Errorf("the CUDA platform's capture defaults changed: %q is gone", want)
		}
	}
	comp := readSource(t, root, "vllm", "config", "compilation.py")
	for _, want := range []string{
		"legacy_max_tokens: int = 512",
		"lambda t: min(t, max(8, t / 4), 0.07 * max(t, 4096))",
		"lambda n: 0.65 * n ** (2 / 3)",
		"stride = 1 << max(0, math.floor(math.log2(max(1.0, step(size)))))",
		"size = (size // stride + 1) * stride",
	} {
		if !strings.Contains(comp, want) {
			t.Errorf("the capture grids changed: %q is gone", want)
		}
	}
}

// pack.DefaultCUDAGraphCapture must give the sizes vLLM's own resolver does. The Python
// side is the checkout's _set_cudagraph_sizes and _split_cudagraph_capture_sizes, cut out
// of its source and run on the same inputs (core/rulepack/pack/testdata/cudagraph/harness.py).
func TestDefaultCUDAGraphCaptureMatchesSource(t *testing.T) {
	root := vllmSource(t)
	type in struct {
		Seqs      int    `json:"seqs"`
		MNBT      int    `json:"mnbt"`
		Spec      int    `json:"spec"`
		Family100 bool   `json:"family100"`
		Mode      string `json:"mode"`
		Method    string `json:"method"`
		NPredict  int    `json:"npredict"`
	}
	type out struct {
		Sizes   []int `json:"sizes"`
		Max     int   `json:"max"`
		Prefill []int `json:"prefill"`
		Decode  []int `json:"decode"`
	}
	var cases []in
	for _, seqs := range []int{1, 8, 64, 256, 512, 1024} {
		for _, mnbt := range []int{256, 2048, 8192, 16384} {
			for _, spec := range []int{0, 1, 3, 7} {
				for _, f100 := range []bool{false, true} {
					for _, mode := range []string{"FULL_AND_PIECEWISE", "FULL_DECODE_ONLY", "FULL", "PIECEWISE"} {
						cases = append(cases, in{seqs, mnbt, spec, f100, mode, "", 0})
						if spec > 0 {
							// A draft model's one-token steps, a single-module MTP, and a
							// multi-module one (three modules; two when it drafts one token).
							cases = append(cases, in{seqs, mnbt, spec, f100, mode, "eagle", 0},
								in{seqs, mnbt, spec, f100, mode, "mtp", 1},
								in{seqs, mnbt, spec, f100, mode, "mtp", 3})
						}
					}
				}
			}
		}
	}
	payload, err := json.Marshal(cases)
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command("python3", "../pack/testdata/cudagraph/harness.py", root)
	cmd.Stdin = bytes.NewReader(payload)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	raw, err := cmd.Output()
	if err != nil {
		if os.Getenv("VLLM_SOURCE_REQUIRED") == "" {
			t.Skipf("the Python harness did not run (%v: %s); the default capture was NOT checked", err, stderr.String())
		}
		t.Fatalf("the Python harness failed: %v: %s", err, stderr.String())
	}
	var want []out
	if err := json.Unmarshal(raw, &want); err != nil || len(want) != len(cases) {
		t.Fatalf("harness output: %d results for %d cases, err %v", len(want), len(cases), err)
	}
	for i, c := range cases {
		got := pack.DefaultCUDAGraphCapture(pack.DefaultCaptureInput{
			MaxNumSeqs: c.Seqs, MaxNumBatchedTokens: c.MNBT, DecodeQueryLen: 1 + c.Spec,
			Family100: c.Family100, MixedGraphs: c.Mode != "FULL_DECODE_ONLY",
			DraftDecode: c.Spec >= 2 && (c.Method == "eagle" || (c.Method == "mtp" && min(c.NPredict, c.Spec) <= 1)),
		})
		w := want[i]
		if !reflect.DeepEqual(got.Sizes, w.Sizes) || got.Max != w.Max ||
			!reflect.DeepEqual(got.PrefillSizes, w.Prefill) || !reflect.DeepEqual(got.DecodeRequestSizes, w.Decode) {
			t.Errorf("%+v:\n  got  sizes %v max %d prefill %v decode %v\n  want sizes %v max %d prefill %v decode %v",
				c, got.Sizes, got.Max, got.PrefillSizes, got.DecodeRequestSizes, w.Sizes, w.Max, w.Prefill, w.Decode)
			return
		}
	}
}

// classBody returns a top-level Python class's text, from its class line to the next
// top-level definition or decorator.
func classBody(src, header string) string {
	i := strings.Index(src, "\n"+header)
	if i < 0 {
		return ""
	}
	rest := src[i+1:]
	lines := strings.Split(rest, "\n")
	var b strings.Builder
	for j, line := range lines {
		if j > 0 && line != "" && line[0] != ' ' && line[0] != '\t' && line[0] != ')' {
			break
		}
		b.WriteString(line + "\n")
	}
	return b.String()
}

// long_prefill_token_threshold: its default and floor, the startup refusal above
// max_model_len, the per-step cap, and the scheduler's rule for when it applies: only with
// chunked prefill on, and not for a lone request.
func TestLongPrefillTokenThresholdMatchSource(t *testing.T) {
	root := vllmSource(t)
	cfg := readSource(t, root, "vllm", "config", "scheduler.py")
	for _, want := range []string{
		"long_prefill_token_threshold: int = Field(default=0, ge=0)",
		"if self.long_prefill_token_threshold > max_model_len:",
	} {
		if !strings.Contains(cfg, want) {
			t.Errorf("scheduler.py changed: %q is gone", want)
		}
	}
	sched := readSource(t, root, "vllm", "v1", "core", "sched", "scheduler.py")
	for _, want := range []string{
		"if 0 < long_prefill_token_threshold < num_new_tokens:",
		// _effective_long_prefill_threshold (5fc22b6b6b) keeps the waiver: no cap without chunked
		// prefill or for a lone request.
		"if not scheduler_config.enable_chunked_prefill or num_eligible_reqs <= 1:\n            return 0",
	} {
		if !strings.Contains(sched, want) {
			t.Errorf("the scheduler's cap changed: %q is gone", want)
		}
	}
	if !Pack().LongPrefillExemptsLoneRequest {
		t.Error("the pack no longer records the lone-request waiver the source states")
	}
}

// The three load-balancing modes, how the engine resolves hybrid, the refusals the
// data-parallel-load-balancing rule encodes, and which client each mode gets.
func TestDataParallelLoadBalancingMatchSource(t *testing.T) {
	root := vllmSource(t)
	args := readSource(t, root, "vllm", "engine", "arg_utils.py")
	for _, want := range []string{
		"data_parallel_hybrid_lb: bool = False",
		"data_parallel_external_lb: bool = False",
		`"--data-parallel-multi-port-external-lb",`,
		"Non-MoE models do not support external data parallel mode.",
		"`--data-parallel-hybrid-lb` requires ",
		"data_parallel_hybrid_lb is not eligible when ",
		"if data_parallel_size_local == self.data_parallel_size:",
		"`--data-parallel-external-lb` cannot be enabled together.",
	} {
		if !strings.Contains(args, want) {
			t.Errorf("arg_utils.py changed: %q is gone", want)
		}
	}
	client := readSource(t, root, "vllm", "v1", "engine", "core_client.py")
	ext := strings.Index(client, "if parallel_config.data_parallel_external_lb:")
	if ext < 0 || !strings.Contains(client[ext:ext+300], "DPAsyncMPClient(") ||
		!strings.Contains(client[ext:ext+600], "DPLBAsyncMPClient(") {
		t.Error("core_client.py no longer gives external a per-rank client and internal the balancing one")
	}
	serve := readSource(t, root, "vllm", "entrypoints", "cli", "serve.py")
	if !strings.Contains(serve, "Cannot use more than one data parallel load balancing mode.") {
		t.Error("serve.py no longer refuses two load-balancing modes at once")
	}
	// The api server count only defaults per mode; it is not part of the mode.
	if !strings.Contains(serve, "# Default api_server_count if not explicitly set.") {
		t.Error("serve.py no longer defaults api_server_count per mode")
	}
}

// The frontend is chosen by VLLM_USE_RUST_FRONTEND, off by default, and serve launches
// the Rust binary only when it is set: what engineconfig.Engine.Frontend's python default
// and rust value transcribe.
func TestFrontendMatchSource(t *testing.T) {
	root := vllmSource(t)
	env := readSource(t, root, "vllm", "envs.py")
	for _, want := range []string{
		"VLLM_USE_RUST_FRONTEND: bool = False",
		`int(os.getenv("VLLM_USE_RUST_FRONTEND", "0"))`,
	} {
		if !strings.Contains(env, want) {
			t.Errorf("envs.py changed: %q is gone", want)
		}
	}
	serve := readSource(t, root, "vllm", "entrypoints", "cli", "serve.py")
	if !strings.Contains(serve, "envs.VLLM_RUST_FRONTEND_PATH if envs.VLLM_USE_RUST_FRONTEND else None") {
		t.Error("serve.py no longer launches the Rust frontend only when VLLM_USE_RUST_FRONTEND is set")
	}
}

// swa_bounded_replay defaults to true and is the --swa-bounded-replay flag: what
// engineconfig.Engine.SWABoundedReplay's unstated (engine-resolved) value and name transcribe.
func TestSWABoundedReplayMatchSource(t *testing.T) {
	root := vllmSource(t)
	cache := readSource(t, root, "vllm", "config", "cache.py")
	if !strings.Contains(cache, "swa_bounded_replay: bool = True") {
		t.Error("cache.py changed: swa_bounded_replay no longer defaults to True")
	}
	args := readSource(t, root, "vllm", "engine", "arg_utils.py")
	if !strings.Contains(args, `"--swa-bounded-replay", **cache_kwargs["swa_bounded_replay"]`) {
		t.Error("arg_utils.py no longer exposes swa_bounded_replay as --swa-bounded-replay")
	}
}

// DeepSeek-V4.1's sparse-MLA and indexer backends accept one page: 64 tokens on SM90, 128 elsewhere
// (SM100), and the engine gives the compressed and indexer caches that page (#2470). The pack states
// 64 on family 9 and 128 on family 10 for both caches.
func TestDeepseekV41SparsePagesMatchSource(t *testing.T) {
	root := vllmSource(t)
	want := `return [64 if current_platform.is_device_capability_family(90) else 128]`
	for _, f := range [][]string{
		{"vllm", "models", "deepseek_v41", "sparse_mla.py"},
		{"vllm", "v1", "attention", "backends", "mla", "indexer.py"},
	} {
		if src := readSource(t, root, f...); !strings.Contains(src, want) {
			t.Errorf("%s no longer pages sparse caches 64 on SM90 and 128 otherwise (%q)", filepath.Join(f...), want)
		}
	}
	p := Pack()
	for _, cache := range []string{"compressed", "index"} {
		for family, tokens := range map[int]int{9: 64, 10: 128} {
			if b, _, ok := p.Paging(enginefacts.ArchDeepseekV41, family, cache); !ok || b != tokens {
				t.Errorf("the pack pages V4.1's %s cache %d tokens on family %d, the engine %d", cache, b, family, tokens)
			}
		}
	}
}

// The one-sided "auto" rule (pack.OneSidedAll2All, ResolveAll2AllBackend) is the pin's: the
// supported top_k set and the conditions of the two resolution steps are still in the source.
func TestOneSidedAll2AllMatchSource(t *testing.T) {
	root := vllmSource(t)
	o := Pack().OneSidedAll2All
	topK := make([]int, 0, len(o.SupportedTopK))
	for k := range o.SupportedTopK {
		topK = append(topK, k)
	}
	sort.Ints(topK)
	parts := make([]string, len(topK))
	for i, k := range topK {
		parts[i] = strconv.Itoa(k)
	}
	vllmPy := readSource(t, root, "vllm", "config", "vllm.py")
	parallelPy := readSource(t, root, "vllm", "config", "parallel.py")
	for file, wants := range map[string][]string{
		"vllm/config/vllm.py": {
			"_ONE_SIDED_SUPPORTED_TOP_K = frozenset({" + strings.Join(parts, ", ") + "})",
			`if quantization == "modelopt_fp4":`,
			`if quantization == "fp8" and quant_cfg.get("weight_block_size") == [128, 128]:`,
			"if model_config.dtype in (torch.bfloat16, torch.float16):",
			`if self.lora_config is not None:`,
			`if moe_backend != "auto":`,
			"self._maybe_fall_back_from_auto_one_sided_all2all()",
		},
		"vllm/config/parallel.py": {
			"if not config.enable_expert_parallel or config.enable_elastic_ep:",
			"config.nnodes == 1",
			"and config.data_parallel_size_local in (0, config.data_parallel_size)",
			"return current_platform.is_device_capability_family(100)",
			`requested = "` + o.Backend + `"`,
			"self.all2all_backend = _resolve_all2all_backend(self)",
		},
	} {
		src := vllmPy
		if file == "vllm/config/parallel.py" {
			src = parallelPy
		}
		for _, w := range wants {
			if !strings.Contains(src, w) {
				t.Errorf("%s no longer contains %q: the one-sided all2all rule may no longer be the engine's", file, w)
			}
		}
	}
}
