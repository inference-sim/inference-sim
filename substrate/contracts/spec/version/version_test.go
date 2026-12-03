package version

import (
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/deployment"
)

// valid is a document every rule accepts.
func valid() *Document {
	return &Document{
		InferenceSim: "v0.16.0-0.20261104120000-0123456789ab",
		Substrate:    "v0.11.0-0.20261104110000-ba9876543210",
		Engines: []Engine{{
			Kind:                   "some-engine",
			Version:                "1.2.3",
			Commit:                 strings.Repeat("a", 40),
			KernelBehaviourVersion: "1.2.3",
			KernelBehaviourCommit:  strings.Repeat("a", 40),
			Roles:                  []deployment.Role{deployment.RoleColocated},
		}},
		LLMD: &LLMD{Version: "1.0.0", Commit: strings.Repeat("b", 40), RouterFork: "v1.0.0-blis.1"},
	}
}

func TestValidateAcceptsADocumentTheBuildWrites(t *testing.T) {
	if p := valid().Validate(); !p.OK() {
		t.Fatalf("a valid document reports %v", p.All())
	}
}

func TestValidateRefusesWhatTheBuildCannotWrite(t *testing.T) {
	for name, mutate := range map[string]func(*Document){
		"no simulator":            func(d *Document) { d.InferenceSim = "" },
		"no substrate":            func(d *Document) { d.Substrate = "" },
		"no engines":              func(d *Document) { d.Engines = nil },
		"no kind":                 func(d *Document) { d.Engines[0].Kind = "" },
		"short commit":            func(d *Document) { d.Engines[0].Commit = "abc1234" },
		"no kernel behaviour pin": func(d *Document) { d.Engines[0].KernelBehaviourVersion = "" },
		"short kernel commit":     func(d *Document) { d.Engines[0].KernelBehaviourCommit = "abc1234" },
		"no roles":                func(d *Document) { d.Engines[0].Roles = nil },
		"an unknown role":         func(d *Document) { d.Engines[0].Roles = append(d.Engines[0].Roles, "both") },
		"a repeated role":         func(d *Document) { d.Engines[0].Roles = append(d.Engines[0].Roles, deployment.RoleColocated) },
		"one kind twice":          func(d *Document) { d.Engines = append(d.Engines, d.Engines[0]) },
		"a router without a fork": func(d *Document) {
			d.LLMD = &LLMD{Version: "1.0.0", Commit: strings.Repeat("b", 40)}
		},
	} {
		d := valid()
		mutate(d)
		if p := d.Validate(); p.OK() {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestParseRefusesWhatTheStrictDecoderRefuses(t *testing.T) {
	doc := `{"inference_sim":"v1","substrate":"v2","engines":[{"kind":"k","version":"1",` +
		`"commit":"` + strings.Repeat("a", 40) + `","kernel_behaviour_version":"1",` +
		`"kernel_behaviour_commit":"` + strings.Repeat("a", 40) + `","roles":["colocated"]}]}`
	if _, err := Parse("t.json", []byte(doc)); err != nil {
		t.Fatalf("the minimal document is refused: %v", err)
	}
	for name, bad := range map[string]string{
		"unknown key":       strings.Replace(doc, `{"inference_sim"`, `{"notes":"x","inference_sim"`, 1),
		"repeated key":      strings.Replace(doc, `{"inference_sim"`, `{"inference_sim":"v1","inference_sim"`, 1),
		"another case":      strings.Replace(doc, `"substrate"`, `"Substrate"`, 1),
		"a second document": doc + "\n" + doc,
	} {
		if _, err := Parse("t.json", []byte(bad)); err == nil {
			t.Errorf("%s: parsed", name)
		}
	}
}
