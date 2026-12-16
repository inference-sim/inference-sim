// Original to blis-vllm.

package engineconfig

import (
	"bytes"
	"errors"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strconv"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/fields"
	"gopkg.in/yaml.v3"
)

// fields.json says, for every field, where a scenario states it (write_as, inference-sim#3012).
// These tests hold each engine and engine.env placement to what Decode accepts, each none to a
// refusal, and the paths to the blocks the repository's scenarios state, so a tool that writes a
// block from write_as writes one BLIS reads as the scenario's author meant.

func fieldList(t *testing.T) *fields.FieldList {
	t.Helper()
	l, err := fields.Load("../../fields.json")
	if err != nil {
		t.Fatal(err)
	}
	return l
}

// placeAt writes value at the dotted path under m, one mapping level per dot.
func placeAt(m *yaml.Node, path string, value *yaml.Node) {
	head, rest, nested := strings.Cut(path, ".")
	for i := 0; i+1 < len(m.Content); i += 2 {
		if m.Content[i].Value == head {
			if nested {
				placeAt(m.Content[i+1], rest, value)
			} else {
				m.Content[i+1] = value
			}
			return
		}
	}
	str := &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: head}
	if !nested {
		m.Content = append(m.Content, str, value)
		return
	}
	child := &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
	m.Content = append(m.Content, str, child)
	placeAt(child, rest, value)
}

// writeBlock is the generic writer a tool runs: each (field, value) is set at its write_as path,
// under the block for engine and under env for engine.env. It reads nothing but write_as.
func writeBlock(t *testing.T, values []placed) *yaml.Node {
	t.Helper()
	block := &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
	for _, v := range values {
		w := v.field.WriteAs
		switch w.In {
		case fields.PlacementEngine:
			placeAt(block, w.Path, v.value)
		case fields.PlacementEngineEnv:
			placeAt(block, "env."+w.Path, v.value)
		default:
			t.Fatalf("%s: write_as %+v is not a key of the engine block", v.field.Name, *w)
		}
	}
	return block
}

type placed struct {
	field fields.Field
	value *yaml.Node
}

func null() *yaml.Node { return &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!null", Value: "null"} }

func plain(s string) *yaml.Node { return &yaml.Node{Kind: yaml.ScalarNode, Value: s} }

func quoted(s string) *yaml.Node {
	return &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: s, Style: yaml.DoubleQuotedStyle}
}

// sample is a value to write a field with alone: null (YAML's no value, which every key type
// takes, so only the key is tested), an empty string for an environment variable, and for
// vllm_build, which names a build, the first build the engine knows.
func sample(f fields.Field) *yaml.Node {
	switch {
	case f.Source == fields.SourceEnv:
		return quoted("")
	case f.Name == "vllm_build":
		var names []string
		for n := range builds {
			names = append(names, n)
		}
		sort.Strings(names)
		return plain(names[0])
	}
	return null()
}

func decodeNode(n *yaml.Node) (Engine, error) { return Decode(deployment.NewEngineBlock(n)) }

// buildOf is the vllm_build that takes key, "" when the pin does.
func buildOf(key string) string {
	for name, b := range builds {
		for _, k := range b.Keys {
			if k == key {
				return name
			}
		}
	}
	return ""
}

// Every entry of fields.json states write_as, and every engine and engine.env entry, written
// alone at its path, decodes: the block takes the key there.
func TestEveryEngineFieldWrittenAloneAtItsPathDecodes(t *testing.T) {
	l := fieldList(t)
	n := map[fields.Placement]int{}
	for _, f := range l.Fields {
		if f.WriteAs == nil {
			t.Errorf("%s (%s): no write_as", f.Name, f.Source)
			continue
		}
		n[f.WriteAs.In]++
		if f.WriteAs.In != fields.PlacementEngine && f.WriteAs.In != fields.PlacementEngineEnv {
			continue
		}
		vs := []placed{{f, sample(f)}}
		if b := buildOf(f.Name); b != "" {
			// A setting only a named build takes is written beside the build that takes it.
			vs = append(vs, placed{fields.Field{Name: "vllm_build", WriteAs: &fields.WriteAs{In: fields.PlacementEngine, Path: "vllm_build"}}, plain(b)})
		}
		if _, err := decodeNode(writeBlock(t, vs)); err != nil {
			t.Errorf("%s at %s %s does not decode: %v", f.Name, f.WriteAs.In, f.WriteAs.Path, err)
		}
	}
	// A floor per placement, so a list that places almost nothing cannot pass (X22).
	if n[fields.PlacementEngine] < 80 || n[fields.PlacementEngineEnv] < 20 || n[fields.PlacementNone] < 900 {
		t.Errorf("placements %v: want at least 80 engine, 20 engine.env and 900 none", n)
	}
}

// Every configuration entry placed none is refused at its name: the block written with the name
// as its dotted path does not decode, and the error names a key of that path.
func TestEveryNoneConfigFieldIsRefusedAtItsName(t *testing.T) {
	l := fieldList(t)
	checked := 0
	for _, f := range l.Fields {
		if f.WriteAs == nil || f.WriteAs.In != fields.PlacementNone || f.Source != fields.SourceConfig {
			continue
		}
		checked++
		block := &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
		placeAt(block, f.Name, sample(f))
		_, err := decodeNode(block)
		if err == nil {
			t.Errorf("%s is placed none, and a block stating it decodes", f.Name)
			continue
		}
		named := false
		for _, seg := range strings.Split(f.Name, ".") {
			named = named || strings.Contains(err.Error(), seg)
		}
		if !named {
			t.Errorf("%s: the refusal names no key of it: %v", f.Name, err)
		}
	}
	if checked < 400 {
		t.Errorf("non-vacuity: %d none configuration fields checked", checked)
	}
}

// The two placements tools copied by hand (inference-sim#3012, Why): quantization_config.moe.weight
// is written nested, and the front end is the environment variable VLLM_USE_RUST_FRONTEND.
func TestTheNestedQuantSpecAndTheFrontEndArePlacedAsTheBlockReadsThem(t *testing.T) {
	by := map[string]fields.Field{}
	for _, f := range fieldList(t).Fields {
		by[string(f.Source)+":"+f.Name] = f
	}
	moe := by["config:quantization_config.moe.weight"]
	if moe.WriteAs == nil || *moe.WriteAs != (fields.WriteAs{In: fields.PlacementEngine, Path: "quantization_config.moe.weight"}) {
		t.Fatalf("quantization_config.moe.weight: write_as %+v", moe.WriteAs)
	}
	e, err := decodeNode(writeBlock(t, []placed{
		{by["config:quantization"], plain("online")}, {moe, plain("mxfp8")}}))
	if err != nil {
		t.Fatal(err)
	}
	if e.QuantizationConfig == nil || e.QuantizationConfig.MoE == nil || e.QuantizationConfig.MoE.Weight != "mxfp8" {
		t.Errorf("the nested write decodes to %+v", e.QuantizationConfig)
	}
	if w, err := e.OnlineMoEWeight(); err != nil || w != "mxfp8" {
		t.Errorf("OnlineMoEWeight = %q, %v", w, err)
	}
	// The dotted name as one flat key is not the placement: the block refuses it.
	var flat yaml.Node
	if err := yaml.Unmarshal([]byte("quantization_config.moe.weight: mxfp8"), &flat); err != nil {
		t.Fatal(err)
	}
	if _, err := decodeNode(flat.Content[0]); err == nil {
		t.Error("a flat key quantization_config.moe.weight decodes; the path's dots must be levels")
	}

	if _, ok := by["config:frontend"]; ok {
		t.Error("fields.json lists frontend, which is not a vLLM setting")
	}
	fe := by["env:VLLM_USE_RUST_FRONTEND"]
	if fe.WriteAs == nil || *fe.WriteAs != (fields.WriteAs{In: fields.PlacementEngineEnv, Path: "VLLM_USE_RUST_FRONTEND"}) {
		t.Fatalf("VLLM_USE_RUST_FRONTEND: write_as %+v", fe.WriteAs)
	}
	e, err = decodeNode(writeBlock(t, []placed{{fe, quoted("1")}}))
	if err != nil || e.Frontend != "rust" {
		t.Errorf("env VLLM_USE_RUST_FRONTEND=1 decodes to frontend %q, %v; want rust", e.Frontend, err)
	}
	var old yaml.Node
	if err := yaml.Unmarshal([]byte("frontend: rust"), &old); err != nil {
		t.Fatal(err)
	}
	if _, err := decodeNode(old.Content[0]); err == nil || !strings.Contains(err.Error(), "VLLM_USE_RUST_FRONTEND") {
		t.Errorf("frontend: rust: %v, want a refusal naming VLLM_USE_RUST_FRONTEND", err)
	}
}

// The generic writer rebuilds every engine block the repository's scenarios state from the fields'
// write_as, and BLIS reads the rebuilt block as the original. The original is read in vLLM's names
// (Encode of what Decode read: one spelling per setting, a quantization spec's shorthand written
// out); each key is the field of that name, and the writer places its value at write_as.path.
func TestTheWriterRebuildsEveryScenarioEngineBlock(t *testing.T) {
	by := map[string]fields.Field{}
	for _, f := range fieldList(t).Fields {
		by[string(f.Source)+":"+f.Name] = f
	}
	blocks := scenarioEngineBlocks(t, "../../../..")
	rebuilt, refused := 0, 0
	unlisted := map[string]bool{}
	for _, b := range blocks {
		orig, err := decodeNode(b.node)
		if err != nil {
			refused++ // a fixture of a refusal: nothing to rebuild
			continue
		}
		enc, err := Encode(orig)
		if err != nil {
			t.Fatalf("%s: %v", b.where, err)
		}
		var values []placed
		var kept []*yaml.Node // keys with no field, written as they were (none so far)
		flatten(enc.Node(), "", by, &values, func(path string, k, v *yaml.Node) {
			unlisted[path] = true
			kept = append(kept, k, v)
		})
		block := writeBlock(t, values)
		block.Content = append(block.Content, kept...)
		got, err := decodeNode(block)
		if err != nil {
			t.Errorf("%s: the rebuilt block does not decode: %v", b.where, err)
			continue
		}
		if !reflect.DeepEqual(got, orig) {
			t.Errorf("%s: the rebuilt block reads differently:\n got %+v\nwant %+v", b.where, got, orig)
		}
		rebuilt++
	}
	// allreduce_backend is the one block key with no vLLM name (notVLLMNames); a block that states
	// it cannot be written from the field list.
	for k := range unlisted {
		if _, ok := notVLLMNames[k]; !ok {
			t.Errorf("%s: a block key no fields.json entry names", k)
		}
	}
	if rebuilt < 500 {
		t.Errorf("non-vacuity: %d blocks rebuilt (%d refused, %d found)", rebuilt, refused, len(blocks))
	}
	t.Logf("%d engine blocks rebuilt from write_as, %d fixtures refused as written, keys with no field: %v",
		rebuilt, refused, sortedKeys(unlisted))
}

func sortedKeys(m map[string]bool) []string {
	var out []string
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// flatten walks an encoded block: a key whose dotted path is a field's name is that field's value,
// env's keys are environment variables, and a mapping that is no field is opened.
func flatten(n *yaml.Node, prefix string, by map[string]fields.Field, out *[]placed, unlisted func(string, *yaml.Node, *yaml.Node)) {
	for i := 0; i+1 < len(n.Content); i += 2 {
		k, v := n.Content[i], n.Content[i+1]
		path := k.Value
		if prefix != "" {
			path = prefix + "." + k.Value
		}
		if path == "env" {
			for j := 0; j+1 < len(v.Content); j += 2 {
				name := v.Content[j].Value
				f, ok := by["env:"+name]
				if !ok {
					unlisted("env."+name, &yaml.Node{Kind: yaml.ScalarNode, Value: "env"},
						&yaml.Node{Kind: yaml.MappingNode, Tag: "!!map", Content: []*yaml.Node{v.Content[j], v.Content[j+1]}})
					continue
				}
				*out = append(*out, placed{f, v.Content[j+1]})
			}
			continue
		}
		if f, ok := by["config:"+path]; ok {
			*out = append(*out, placed{f, v})
			continue
		}
		if v.Kind == yaml.MappingNode {
			flatten(v, path, by, out, unlisted)
			continue
		}
		if prefix != "" {
			// A nested key with no field: kept under its group as written.
			unlisted(path, &yaml.Node{Kind: yaml.ScalarNode, Value: prefix},
				&yaml.Node{Kind: yaml.MappingNode, Tag: "!!map", Content: []*yaml.Node{k, v}})
			continue
		}
		unlisted(path, k, v)
	}
}

type sourceBlock struct {
	where string
	node  *yaml.Node
}

// scenarioEngineBlocks is every pool engine block of every Deployment document under root that a
// vLLM scenario states: a file with a Scenario of engine kind sglang is skipped.
func scenarioEngineBlocks(t *testing.T, root string) []sourceBlock {
	t.Helper()
	var out []sourceBlock
	err := filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			switch d.Name() {
			case ".git", "vllm-source", "sglang-source", "node_modules":
				return filepath.SkipDir
			}
			return nil
		}
		if ext := filepath.Ext(p); ext != ".yaml" && ext != ".yml" {
			return nil
		}
		raw, err := os.ReadFile(p)
		if err != nil || !bytes.Contains(raw, []byte("kind: Deployment")) {
			return err
		}
		var docs []*yaml.Node
		dec := yaml.NewDecoder(bytes.NewReader(raw))
		for {
			var doc yaml.Node
			err := dec.Decode(&doc)
			if errors.Is(err, io.EOF) {
				break
			}
			if err != nil {
				return nil // not YAML a run reads
			}
			if len(doc.Content) == 1 {
				docs = append(docs, doc.Content[0])
			}
		}
		sglang := false
		for _, d := range docs {
			if get(d, "kind") == "Scenario" && get(child(d, "engine"), "kind") != "vllm" {
				sglang = true
			}
		}
		if sglang {
			return nil
		}
		for _, d := range docs {
			if get(d, "kind") != "Deployment" {
				continue
			}
			pools := child(d, "pools")
			if pools == nil {
				continue
			}
			for i, pool := range pools.Content {
				if e := child(pool, "engine"); e != nil && e.Kind == yaml.MappingNode {
					out = append(out, sourceBlock{where: p + " pools[" + strconv.Itoa(i) + "]", node: e})
				}
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func child(m *yaml.Node, key string) *yaml.Node {
	if m == nil || m.Kind != yaml.MappingNode {
		return nil
	}
	for i := 0; i+1 < len(m.Content); i += 2 {
		if m.Content[i].Value == key {
			return m.Content[i+1]
		}
	}
	return nil
}

func get(m *yaml.Node, key string) string {
	if c := child(m, key); c != nil {
		return c.Value
	}
	return ""
}
