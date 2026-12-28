// Original to blis-vllm.

package engineconfig

import (
	"encoding/json"
	"os"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/fields"
	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/engines/vllm/internal/testgz"
)

// notVLLMNames are the engine block keys that are not EngineArgs names, with why. env is a
// container of environment variables, whose keys are vLLM's own variables. allreduce_backend is
// the resolved all-reduce choice, which the engine derives and EngineArgs has no field for; the
// rules packs read it, and it is the one setting of the block with no vLLM name.
var notVLLMNames = map[string]string{
	"env":                          "a container of environment variables, named as vLLM reads them",
	"allreduce_backend":            "the resolved choice; EngineArgs has no such field",
	"vllm_build":                   "names which vLLM build runs (pin or pin + one open PR), not an EngineArgs field",
	"draft_kv_pool":                "taken only by build pr-72024 (vllm/engine/arg_utils.py:863@6cec31a2)",
	"draft_kv_pool_cache_fraction": "taken only by build pr-72024 (vllm/engine/arg_utils.py:864@6cec31a2)",
	"mamba_cache_mode":             "removed from vllm/config/cache.py by vllm-project/vllm#63830 (absent at 3b3ffc97); the key stays so a stated value is refused naming the release (rule mamba-cache-mode-matches-model)",
	"disable_cascade_attn":         "removed from EngineArgs and ModelConfig by vllm-project/vllm#68789 (6875771693, absent at 3b3ffc97); the key stays so a stated value is refused naming the release (rule disable-cascade-attn-removed)",
	"enable_scale_out":             "a front-end argument of vllm serve (BaseFrontendArgs, entrypoints/common/cli_args.py:218@3b3ffc97), not an EngineArgs field",
	"enable_auto_tool_choice":      "an API-server flag of FrontendArgs (vllm/entrypoints/common/cli_args.py:124@3b3ffc97), not EngineArgs",
	"tool_call_parser":             "an API-server flag of FrontendArgs (vllm/entrypoints/common/cli_args.py:131@3b3ffc97), not EngineArgs",
	"tool_strict_level":            "an API-server flag of FrontendArgs (vllm/entrypoints/common/cli_args.py:139@3b3ffc97), not EngineArgs",
}

// testdata/vllm_names.json is oracle/run_engineargs.py --key-names run at the pinned vLLM over
// the keys VLLMKeys lists (the oracle-tier2 job re-derives it): whether EngineArgs takes each
// top-level name, and whether the config class behind each config object takes each nested name.
type namesTrace struct {
	Top    map[string]bool            `json:"top"`
	Nested map[string]map[string]bool `json:"nested"`
}

func loadNames(t *testing.T) namesTrace {
	t.Helper()
	raw, err := os.ReadFile("testdata/vllm_names.json")
	if err != nil {
		t.Fatal(err)
	}
	var n namesTrace
	if err := json.Unmarshal(raw, &n); err != nil {
		t.Fatal(err)
	}
	return n
}

// Every key the engine block takes is a name vLLM's own EngineArgs takes (design X1), except the
// two listed above. The oracle's answer covers exactly the keys VLLMKeys lists, so a key added to
// Engine without a name in vLLM's, or a trace out of date, fails.
func TestEveryBlockKeyIsAVLLMName(t *testing.T) {
	tr := loadNames(t)
	top, nested := VLLMKeys()
	for _, k := range top {
		known, asked := tr.Top[k]
		if !asked {
			t.Errorf("%s: the oracle was not asked about this key; regenerate testdata/vllm_names.json", k)
			continue
		}
		if why, ok := notVLLMNames[k]; ok {
			if known {
				t.Errorf("%s: listed as not a vLLM name (%s) but EngineArgs takes it; remove it from the list", k, why)
			}
			continue
		}
		if !known {
			t.Errorf("%s: not a name vLLM's EngineArgs takes", k)
		}
	}
	for g, leaves := range nested {
		for _, l := range leaves {
			known, asked := tr.Nested[g][l]
			if !asked {
				t.Errorf("%s.%s: the oracle was not asked about this key; regenerate testdata/vllm_names.json", g, l)
			} else if !known {
				t.Errorf("%s.%s: not a field of vLLM's %s", g, l, g)
			}
		}
	}
	for k := range tr.Top {
		if !contains(top, k) {
			t.Errorf("the trace has %q, which the block no longer takes; regenerate it", k)
		}
	}
}

// The check can fail: a block key that is not a vLLM name is reported, and the earlier names are
// refused with the new one named. This is the known-bad input for the test above.
func TestAKeyThatIsNotAVLLMNameFails(t *testing.T) {
	tr := loadNames(t)
	// A top-level key vLLM does not take, as the earlier layout spelled the cache dtype.
	if known, asked := tr.Top["cache_dtype"]; asked && known {
		t.Error("vLLM's EngineArgs takes cache_dtype, so the earlier spelling would pass the check")
	}
	if _, asked := tr.Top["cache_dtype"]; asked {
		t.Error("the block still takes cache_dtype; vLLM's name is kv_cache_dtype")
	}
	// The earlier spellings are refused, each naming the key to use.
	for old, want := range map[string]string{
		"cache_dtype: fp8":                          "kv_cache_dtype",
		"cudagraph_mode: FULL":                      "compilation_config.cudagraph_mode",
		"speculative: {method: mtp}":                "speculative_config",
		"dbo: {enable_dbo: true}":                   "enable_dbo",
		"eplb: {enable_eplb: true}":                 "eplb_config",
		"kv_events: {enable_kv_cache_events: true}": "kv_events_config",
		"frontend: rust":                            "VLLM_USE_RUST_FRONTEND",
	} {
		var n yaml.Node
		if err := yaml.Unmarshal([]byte(old), &n); err != nil {
			t.Fatal(err)
		}
		if _, err := FromVLLM(n.Content[0]); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: err %v, want one naming %s", old, err, want)
		}
	}
	// The refusal of frontend depends on its value.
	for val, want := range map[string]string{
		"python": "omit the key",
		"rust":   `env: {VLLM_USE_RUST_FRONTEND: "1"}`,
	} {
		var n yaml.Node
		if err := yaml.Unmarshal([]byte("frontend: "+val), &n); err != nil {
			t.Fatal(err)
		}
		_, err := FromVLLM(n.Content[0])
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("frontend: %s: err %v, want one containing %q", val, err, want)
		}
		if val == "python" && err != nil && strings.Contains(err.Error(), `"1"`) {
			t.Errorf("frontend: python was told to set the variable: %v", err)
		}
	}
	// And a name that is in neither layout is the strict decoder's, naming the line.
	n := yamlBlock(t, "no_such_setting: 1\n")
	if _, err := Decode(n); err == nil || !strings.Contains(err.Error(), "no_such_setting") {
		t.Errorf("an unknown key: %v", err)
	}
}

func yamlBlock(t *testing.T, src string) deployment.EngineBlock {
	t.Helper()
	var n yaml.Node
	if err := yaml.Unmarshal([]byte(src), &n); err != nil {
		t.Fatal(err)
	}
	return deployment.NewEngineBlock(n.Content[0])
}

func mustMarshal(t *testing.T, v any) []byte {
	t.Helper()
	out, err := yaml.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// Decode then Encode is the identity on a block written in vLLM's names, for every key the block
// takes: a translation that dropped or misplaced a key would change the block.
func TestTheTranslationRoundTripsEveryKey(t *testing.T) {
	e, err := Decode(block(t, "testdata/every-field.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	b, err := Encode(e)
	if err != nil {
		t.Fatal(err)
	}
	again, err := Decode(b)
	if err != nil || !reflect.DeepEqual(again, e) {
		t.Errorf("Decode(Encode(e)) = %+v, %v; want %+v", again, err, e)
	}
	top, nested := VLLMKeys()
	var written yaml.Node
	if err := yaml.Unmarshal(mustMarshal(t, b), &written); err != nil {
		t.Fatal(err)
	}
	have := map[string]bool{}
	for i := 0; i+1 < len(written.Content[0].Content); i += 2 {
		have[written.Content[0].Content[i].Value] = true
		if g := written.Content[0].Content[i].Value; nested[g] != nil {
			for j := 0; j+1 < len(written.Content[0].Content[i+1].Content); j += 2 {
				have[g+"."+written.Content[0].Content[i+1].Content[j].Value] = true
			}
		}
	}
	for _, k := range top {
		if !have[k] {
			t.Errorf("every-field.yaml states every key, but the encoded block lacks %s", k)
		}
	}
	for g, leaves := range nested {
		for _, l := range leaves {
			if !have[g+"."+l] {
				t.Errorf("the encoded block lacks %s.%s", g, l)
			}
		}
	}
}

// Every key of the block is also a name in fields.json, the list of vLLM's settings the estimator
// classifies (design X1: a name in fields.json is a name in the block). Two block keys are not in
// it: allreduce_backend (see notVLLMNames) and env, whose own keys are the environment variables
// fields.json lists with source env. engram_config is a config object; its leaves, which the
// oracle is asked about, are fields.json names.
func TestEveryBlockKeyIsAFieldsJSONName(t *testing.T) {
	raw, err := testgz.ReadFile("../../fields.json")
	if err != nil {
		t.Fatal(err)
	}
	var fl struct {
		Fields []struct {
			Name string `json:"name"`
		} `json:"fields"`
	}
	if err := json.Unmarshal(raw, &fl); err != nil {
		t.Fatal(err)
	}
	listed := map[string]bool{}
	for _, f := range fl.Fields {
		listed[f.Name] = true
	}
	top, nested := VLLMKeys()
	for _, k := range top {
		if _, ok := notVLLMNames[k]; ok {
			continue
		}
		if nested[k] != nil {
			continue // a config object: its leaves are checked below
		}
		if !listed[k] {
			t.Errorf("%s: a block key that fields.json does not list", k)
		}
	}
	for g, leaves := range nested {
		for _, l := range leaves {
			if !listed[g+"."+l] && !listsLeafOf(listed, g+"."+l) {
				t.Errorf("%s.%s: a block key that fields.json does not list", g, l)
			}
		}
	}
	if !contains(nested["engram_config"], "use_thp") {
		t.Error("engram_config's leaves are not among the keys asked of vLLM")
	}
}

// The pin has none of the extra_config keys. Each is modelled, and its evidence in
// blis fields must name exactly the builds that take it. The selector names every build.
// No other field may cite a build-only example.
func TestNamedBuildKeysAreFieldsJSONNames(t *testing.T) {
	raw, err := os.ReadFile("../../fields/status.json")
	if err != nil {
		t.Fatal(err)
	}
	var status struct {
		ExtraConfig map[string]string `json:"extra_config"`
	}
	if err := json.Unmarshal(raw, &status); err != nil {
		t.Fatal(err)
	}
	fl, err := fields.Load("../../fields.json")
	if err != nil {
		t.Fatal(err)
	}
	const dir = "core/engineconfig/testdata/build-only/"
	config := map[string]fields.Status{}
	got := map[string][]string{}
	for _, f := range fl.Fields {
		if f.Source == fields.SourceConfig {
			config[f.Name] = f.Status
		}
		for _, trace := range f.Evidence.Traces {
			if !strings.HasPrefix(trace, dir) {
				continue
			}
			if _, extra := status.ExtraConfig[f.Name]; f.Source != fields.SourceConfig || !extra {
				t.Errorf("%s:%s cites %s, reserved for extra_config settings", f.Source, f.Name, trace)
				continue
			}
			got[f.Name] = append(got[f.Name], trace)
		}
	}

	want := map[string][]string{}
	for name, b := range builds {
		for _, key := range append([]string{"vllm_build"}, b.Keys...) {
			if !strings.Contains(status.ExtraConfig[key], name) {
				t.Errorf("extra_config[%s] must name build %s", key, name)
			}
			want[key] = append(want[key], dir+name+".yaml")
		}
	}
	for key := range status.ExtraConfig {
		if len(want[key]) == 0 {
			t.Errorf("extra_config[%s] belongs to no named build", key)
			continue
		}
		if config[key] != fields.StatusModelled {
			t.Errorf("fields.json must list %s as a modelled config field", key)
		}
		slices.Sort(got[key])
		slices.Sort(want[key])
		if !slices.Equal(got[key], want[key]) {
			t.Errorf("%s: build-only evidence %v, want %v from builds.go", key, got[key], want[key])
		}
	}
}

// listsLeafOf reports whether fields.json lists a leaf of the config object at path, as it lists
// quantization_config.moe.weight for the QuantSpec quantization_config.moe.
func listsLeafOf(listed map[string]bool, path string) bool {
	for k := range listed {
		if strings.HasPrefix(k, path+".") {
			return true
		}
	}
	return false
}
