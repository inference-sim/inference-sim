package cmd

import (
	"path/filepath"
	"sort"
	"testing"

	"github.com/spf13/cobra"
	"github.com/spf13/pflag"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/fields"
)

// Every field `blis fields` prints for each engine says where a scenario states it (write_as,
// inference-sim#3012), and a field written as a command-line option names an option of both run
// and replay. The options are read from the commands, so a renamed or removed option fails here.
// Every front-end option (registerFrontendFlags) is the home of a vLLM field, so none is missed.
func TestFieldsCommand_EveryFieldSaysWhereItIsWritten(t *testing.T) {
	vllm := reportedByTheEngine(t, filepath.Join(pdScenarios, fieldsFixture))
	spec, data := sglangTestSpec(t, "glm-5-h200-fp8-sglang-tp8.yaml")
	e, err := newContractEngine(spec, data)
	if err != nil {
		t.Fatalf("building the SGLang engine: %v", err)
	}
	flagged := map[string]string{} // option -> the vLLM field it is the home of
	for _, l := range []fields.FieldList{vllm, e.Fields()} {
		if len(l.Fields) < 1000 {
			t.Fatalf("non-vacuity: %s reports %d fields", l.Engine.Kind, len(l.Fields))
		}
		for _, f := range l.Fields {
			if f.WriteAs == nil {
				t.Errorf("%s %s (%s): no write_as", l.Engine.Kind, f.Name, f.Source)
				continue
			}
			if f.WriteAs.In != fields.PlacementFlag {
				continue
			}
			if l.Engine.Kind == "vllm" {
				flagged[f.WriteAs.Path] = f.Name
			}
			for _, c := range []*cobra.Command{runCmd, replayCmd} {
				if c.Flags().Lookup(f.WriteAs.Path[2:]) == nil {
					t.Errorf("%s %s is written as %s, which %s does not take", l.Engine.Kind, f.Name, f.WriteAs.Path, c.Name())
				}
			}
		}
	}
	probe := &cobra.Command{}
	registerFrontendFlags(probe)
	var options []string
	probe.Flags().VisitAll(func(fl *pflag.Flag) { options = append(options, "--"+fl.Name) })
	sort.Strings(options)
	if len(options) == 0 {
		t.Fatal("non-vacuity: no front-end option")
	}
	for _, o := range options {
		if _, ok := flagged[o]; !ok {
			t.Errorf("%s is a front-end option and no vLLM field is written as it", o)
		}
	}
}
