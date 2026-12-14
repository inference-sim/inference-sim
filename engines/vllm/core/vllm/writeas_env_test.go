// Original to blis-vllm.

package vllm

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/fields"
	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/engines/vllm/core/engineconfig"
)

// fields.json places every environment variable (write_as, inference-sim#3012): engine.env when
// the engine block's env takes it, none when the engine refuses it at its name. Each variable is
// written alone in env, decoded as a deployment's block is, and checked by the engine's env rule
// (refuseUnmodelled): an engine.env variable is never refused as unread (its value may still be
// refused, as NCCL_CUMEM_ENABLE="" is), and a none variable is refused naming it.
func TestEveryEnvFieldIsTakenOrRefusedAtItsName(t *testing.T) {
	l, err := fields.Load("../../fields.json")
	if err != nil {
		t.Fatal(err)
	}
	const unread = "is not read by this engine"
	n := map[fields.Placement]int{}
	for _, f := range l.Fields {
		if f.Source != fields.SourceEnv {
			continue
		}
		if f.WriteAs == nil {
			t.Errorf("%s: no write_as", f.Name)
			continue
		}
		n[f.WriteAs.In]++
		block := &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map", Content: []*yaml.Node{
			{Kind: yaml.ScalarNode, Tag: "!!str", Value: "env"},
			{Kind: yaml.MappingNode, Tag: "!!map", Content: []*yaml.Node{
				{Kind: yaml.ScalarNode, Tag: "!!str", Value: f.Name},
				{Kind: yaml.ScalarNode, Tag: "!!str", Value: "", Style: yaml.DoubleQuotedStyle},
			}},
		}}
		e, err := engineconfig.Decode(deployment.NewEngineBlock(block))
		if err != nil {
			t.Errorf("%s: env does not decode: %v", f.Name, err)
			continue
		}
		err = refuseUnmodelled(e)
		switch f.WriteAs.In {
		case fields.PlacementEngineEnv:
			if f.WriteAs.Path != f.Name {
				t.Errorf("%s: write_as path %q, want the variable", f.Name, f.WriteAs.Path)
			}
			if err != nil && strings.Contains(err.Error(), unread) {
				t.Errorf("%s is placed engine.env, and the engine refuses it as unread: %v", f.Name, err)
			}
		case fields.PlacementNone:
			if err == nil || !strings.Contains(err.Error(), unread) || !strings.Contains(err.Error(), f.Name) {
				t.Errorf("%s is placed none, and the engine does not refuse it by name: %v", f.Name, err)
			}
		default:
			t.Errorf("%s: an environment variable placed %+v", f.Name, *f.WriteAs)
		}
	}
	if n[fields.PlacementEngineEnv] < 20 || n[fields.PlacementNone] < 500 {
		t.Errorf("non-vacuity: placements %v", n)
	}
}
