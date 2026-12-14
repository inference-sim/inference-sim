// Original to blis-sglang.

package lower

import (
	"bytes"
	"errors"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/fields"
	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/engines/sglang/config"
	"github.com/inference-sim/inference-sim/engines/sglang/core/sglang"
)

// fields.json says, for every field, where a scenario states it (write_as, inference-sim#3012).
// These tests hold each placement to the code that reads an SGLang pool: an engine.env variable is
// one EnvFrom takes, a none name that is no ServerArgs field is refused at its name, and a block
// rebuilt from write_as lowers to the same ServerArgs. The config package holds each ServerArgs
// field, set away from its default, to its placement.

func sglangFields(t *testing.T) map[string]fields.Field {
	t.Helper()
	l, err := fields.Load("../fields.json")
	if err != nil {
		t.Fatal(err)
	}
	by := map[string]fields.Field{}
	for _, f := range l.Fields {
		by[string(f.Source)+":"+f.Name] = f
	}
	return by
}

func TestEverySGLangFieldIsTakenOrRefusedAtItsName(t *testing.T) {
	n := map[fields.Placement]int{}
	for _, f := range sglangFields(t) {
		if f.WriteAs == nil {
			t.Errorf("%s (%s): no write_as", f.Name, f.Source)
			continue
		}
		w := *f.WriteAs
		n[w.In]++
		if f.Source == fields.SourceEnv {
			var unread *sglang.UnreadEnvError
			_, err := sglang.EnvFrom(sglang.DefaultEnv(), map[string]any{f.Name: ""})
			refused := errors.As(err, &unread) && unread.Name == f.Name
			switch {
			case w.In == fields.PlacementEngineEnv && (refused || w.Path != f.Name):
				t.Errorf("%s is placed %+v, and EnvFrom refuses it at its name: %v", f.Name, w, err)
			case w.In == fields.PlacementNone && !refused:
				t.Errorf("%s is placed none, and EnvFrom does not refuse it at its name: %v", f.Name, err)
			case w.In != fields.PlacementEngineEnv && w.In != fields.PlacementNone:
				t.Errorf("%s: an environment variable placed %+v", f.Name, w)
			}
			continue
		}
		if config.IsField(f.Name) {
			// A ServerArgs field is set away from its default with a model path in the config
			// package (TestEveryServerArgsFieldAwayFromItsDefaultIsTakenOrRefusedAsPlaced).
			continue
		}
		// A name that is no ServerArgs field is refused at its name whatever its value.
		args := map[string]any{f.Name: nil}
		_, err := config.Resolve(config.Input{Args: args})
		var unknown *config.UnknownField
		atName := (errors.As(err, &unknown) && unknown.Name == f.Name) || config.CheckRemoved(args) != nil
		switch w.In {
		case fields.PlacementNone:
			if !atName {
				t.Errorf("%s is placed none, and Resolve does not refuse it at its name: %v", f.Name, err)
			}
		case fields.PlacementEngine, fields.PlacementPoolParallel, fields.PlacementDerived:
			if atName {
				t.Errorf("%s is placed %+v, and Resolve refuses it at its name: %v", f.Name, w, err)
			}
			if w.In == fields.PlacementEngine && w.Path != f.Name {
				t.Errorf("%s: write_as path %q, want the ServerArgs name", f.Name, w.Path)
			}
		default:
			t.Errorf("%s: placed %+v", f.Name, w)
		}
	}
	if n[fields.PlacementEngine] < 50 || n[fields.PlacementEngineEnv] < 5 || n[fields.PlacementNone] < 1000 {
		t.Errorf("non-vacuity: placements %v", n)
	}
}

// The writer a tool runs rebuilds every SGLang pool the repository's scenarios state from the
// fields' write_as: an engine field at its path, an env variable under env, a pool.parallel field
// in the pool's parallel block, and a derived field not at all. The rebuilt pool lowers to the
// same ServerArgs (Args) as the original.
func TestTheWriterRebuildsEverySGLangScenarioPool(t *testing.T) {
	by := sglangFields(t)
	rebuilt, refused, derived := 0, 0, 0
	for _, d := range sglangDeployments(t, "../../..") {
		for i := range d.dep.Pools {
			want, err := Args(PoolInput{Deployment: d.dep, PoolIndex: i})
			if err != nil {
				refused++
				continue
			}
			re := *d.dep
			re.Pools = append([]deployment.Pool(nil), d.dep.Pools...)
			pool := re.Pools[i]
			block := &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
			var env *yaml.Node
			src := pool.Engine.Node()
			for j := 0; src != nil && j+1 < len(src.Content); j += 2 {
				k, v := src.Content[j], src.Content[j+1]
				if k.Value == "env" {
					for e := 0; e+1 < len(v.Content); e += 2 {
						f, ok := by["env:"+v.Content[e].Value]
						if !ok || f.WriteAs.In != fields.PlacementEngineEnv {
							t.Fatalf("%s: env %s has no engine.env field", d.where, v.Content[e].Value)
						}
						if env == nil {
							env = &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
							block.Content = append(block.Content, &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: "env"}, env)
						}
						env.Content = append(env.Content, &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: f.WriteAs.Path}, v.Content[e+1])
					}
					continue
				}
				f, ok := by["config:"+k.Value]
				if !ok {
					t.Fatalf("%s: engine key %s is no field", d.where, k.Value)
				}
				switch f.WriteAs.In {
				case fields.PlacementEngine:
					block.Content = append(block.Content, &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: f.WriteAs.Path}, v)
				case fields.PlacementPoolParallel:
					setParallel(t, &pool.Parallel, f.WriteAs.Path, v)
				case fields.PlacementDerived:
					derived++ // the lowering derives it from the setting From names
				default:
					t.Errorf("%s: engine key %s is placed %+v", d.where, k.Value, *f.WriteAs)
				}
			}
			pool.Engine = deployment.NewEngineBlock(block)
			re.Pools[i] = pool
			got, err := Args(PoolInput{Deployment: &re, PoolIndex: i})
			if err != nil {
				t.Errorf("%s pools[%d]: the rebuilt pool does not lower: %v", d.where, i, err)
				continue
			}
			if !reflect.DeepEqual(got, want) {
				t.Errorf("%s pools[%d]: the rebuilt pool lowers to\n%v\nwant\n%v", d.where, i, got, want)
			}
			rebuilt++
		}
	}
	if rebuilt < 15 {
		t.Errorf("non-vacuity: %d pools rebuilt (%d refused)", rebuilt, refused)
	}
	t.Logf("%d SGLang pools rebuilt from write_as (%d derived keys left to the lowering), %d refused as written", rebuilt, derived, refused)
}

// setParallel writes v at key of the parallel block, through its yaml names.
func setParallel(t *testing.T, p *deployment.Parallelism, key string, v *yaml.Node) {
	t.Helper()
	var n yaml.Node
	if err := n.Encode(p); err != nil {
		t.Fatal(err)
	}
	found := false
	for i := 0; i+1 < len(n.Content); i += 2 {
		if n.Content[i].Value == key {
			n.Content[i+1], found = v, true
		}
	}
	if !found {
		n.Content = append(n.Content, &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: key}, v)
	}
	if err := n.Decode(p); err != nil {
		t.Fatalf("parallel.%s: %v", key, err)
	}
}

type sourceDeployment struct {
	where string
	dep   *deployment.Deployment
}

// sglangDeployments is every Deployment document under root in a file whose Scenario names the
// sglang engine.
func sglangDeployments(t *testing.T, root string) []sourceDeployment {
	t.Helper()
	var out []sourceDeployment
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
		if err != nil || !bytes.Contains(raw, []byte("kind: sglang")) || !bytes.Contains(raw, []byte("kind: Deployment")) {
			return err
		}
		var docs []*yaml.Node
		dec := yaml.NewDecoder(bytes.NewReader(raw))
		for {
			var doc yaml.Node
			if err := dec.Decode(&doc); errors.Is(err, io.EOF) {
				break
			} else if err != nil {
				return nil
			}
			if len(doc.Content) == 1 {
				docs = append(docs, doc.Content[0])
			}
		}
		isSGLang := false
		for _, d := range docs {
			if value(d, "kind") == "Scenario" && value(mapping(d, "engine"), "kind") == "sglang" {
				isSGLang = true
			}
		}
		if !isSGLang {
			return nil
		}
		for i, d := range docs {
			if value(d, "kind") != "Deployment" {
				continue
			}
			var dep deployment.Deployment
			if err := d.Decode(&dep); err != nil {
				continue // a fixture of a refusal
			}
			out = append(out, sourceDeployment{where: p + " doc " + strconv.Itoa(i), dep: &dep})
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func mapping(m *yaml.Node, key string) *yaml.Node {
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

func value(m *yaml.Node, key string) string {
	if c := mapping(m, key); c != nil {
		return strings.TrimSpace(c.Value)
	}
	return ""
}
