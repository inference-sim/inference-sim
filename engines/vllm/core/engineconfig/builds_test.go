package engineconfig

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"gopkg.in/yaml.v3"
)

func decodeYAML(t *testing.T, src string) (Engine, error) {
	t.Helper()
	var n yaml.Node
	if err := yaml.Unmarshal([]byte(src), &n); err != nil {
		t.Fatal(err)
	}
	return Decode(deployment.NewEngineBlock(n.Content[0]))
}

// Without vllm_build the pool runs the pin: a setting only an open vLLM PR adds is refused with the
// pin's message, whatever else the block states.
func TestBuild_PinRefusesWhatOnlyABuildTakes(t *testing.T) {
	_, err := decodeYAML(t, "draft_kv_pool: true\n")
	if err == nil || !strings.Contains(err.Error(), "--draft-kv-pool is not a vLLM 3b3ffc97 flag") {
		t.Fatalf("pin must refuse draft_kv_pool with its own message, got %v", err)
	}
	// A build that does not take the key refuses it as the pin does.
	_, err = decodeYAML(t, "vllm_build: pr-71223\ndraft_kv_pool: true\n")
	if err == nil || !strings.Contains(err.Error(), "--draft-kv-pool is not a vLLM 3b3ffc97 flag") {
		t.Fatalf("pr-71223 must refuse draft_kv_pool, got %v", err)
	}
}

func TestBuild_UnknownNameIsRefused(t *testing.T) {
	_, err := decodeYAML(t, "vllm_build: pr-1\n")
	if err == nil || !strings.Contains(err.Error(), `vllm_build "pr-1" is not a named vLLM build`) {
		t.Fatalf("unknown build must be refused by name, got %v", err)
	}
}

func TestBuild_NamedBuildDecodes(t *testing.T) {
	for _, name := range []string{BuildDraftKVPool, BuildMegaMoESP} {
		e, err := decodeYAML(t, "vllm_build: "+name+"\n")
		if err != nil || e.VLLMBuild != name {
			t.Fatalf("%s: got %+v, %v", name, e.VLLMBuild, err)
		}
		b, ok := LookupBuild(name)
		if !ok || len(b.Head) != 40 {
			t.Fatalf("%s: build record %+v", name, b)
		}
	}
}

// Each build-only trace cited by fields.json must exercise the keys the build adds.
func TestBuild_FieldsEvidence(t *testing.T) {
	for name, b := range builds {
		path := "testdata/build-only/" + name + ".yaml"
		input := block(t, path)
		e, err := Decode(input)
		if err != nil || e.VLLMBuild != name {
			t.Fatalf("%s: decoded build %q, error %v", path, e.VLLMBuild, err)
		}
		if p := engineOnly(e).Validate(); !p.OK() {
			t.Errorf("%s: %v", path, p.All())
		}
		var settings map[string]any
		if err := input.Decode(&settings); err != nil {
			t.Fatal(err)
		}
		for _, key := range b.Keys {
			if _, ok := settings[key]; !ok {
				t.Errorf("%s: missing build setting %s", path, key)
			}
		}
	}
}
