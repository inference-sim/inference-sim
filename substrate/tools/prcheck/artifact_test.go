package main

import (
	"encoding/json"
	"strings"
	"testing"
)

func artifactJSON(t *testing.T, mut func(g map[string]map[string]map[string]any)) []byte {
	t.Helper()
	g := map[string]map[string]map[string]any{}
	for _, who := range []string{"decision_stage", "simulator_alone", "all_points_rule", "replaced_artifact"} {
		g[who] = map[string]map[string]any{}
		for _, f := range artifactFronts {
			g[who][f] = map[string]any{"front_f1": 0.70, "configuration_order": 0.80}
		}
	}
	if mut != nil {
		mut(g)
	}
	b, err := json.Marshal(map[string]any{"chosen": map[string]any{"grades": g}})
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// An artifact with all its held-out grades, not lower than the one it replaces, is clean; each defect is named by its front.
func TestArtifactPolicyRefusesAnArtifactWithoutGradesOrWorseThanTheOneItReplaces(t *testing.T) {
	if bad := ArtifactPolicy(artifactJSON(t, nil), ArtifactMargin); len(bad) != 0 {
		t.Errorf("a complete artifact was refused: %v", bad)
	}
	cases := map[string]struct {
		doc  []byte
		want string
	}{
		"no grades at all": {[]byte(`{"chosen": {}}`), "no chosen.grades"},
		"a front with no F1": {artifactJSON(t, func(g map[string]map[string]map[string]any) {
			delete(g["decision_stage"], "IT")
		}), "decision_stage has no held-out front F1 on the front IT"},
		"a null F1": {artifactJSON(t, func(g map[string]map[string]map[string]any) {
			g["simulator_alone"]["XT"]["front_f1"] = nil
		}), "simulator_alone has no held-out front F1 on the front XT"},
		"no configuration order": {artifactJSON(t, func(g map[string]map[string]map[string]any) {
			g["decision_stage"]["XIT"]["configuration_order"] = nil
		}), "decision_stage has no held-out configuration order on the front XIT"},
		"worse in F1 than the artifact it replaces": {artifactJSON(t, func(g map[string]map[string]map[string]any) {
			g["decision_stage"]["XI"]["front_f1"] = 0.60
		}), "front XI: the artifact's held-out front F1 0.600 is below the 0.700"},
		"worse in order than the artifact it replaces": {artifactJSON(t, func(g map[string]map[string]map[string]any) {
			g["decision_stage"]["IT"]["configuration_order"] = 0.70
		}), "front IT: the artifact's held-out configuration order 0.700 is below the 0.800"},
	}
	for name, c := range cases {
		bad := ArtifactPolicy(c.doc, ArtifactMargin)
		if len(bad) == 0 || !strings.Contains(strings.Join(bad, "\n"), c.want) {
			t.Errorf("%s: findings %v, want one containing %q", name, bad, c.want)
		}
	}
	// within the margin is not worse
	near := artifactJSON(t, func(g map[string]map[string]map[string]any) { g["decision_stage"]["XI"]["front_f1"] = 0.69 })
	if bad := ArtifactPolicy(near, ArtifactMargin); len(bad) != 0 {
		t.Errorf("a grade 0.01 below the replaced artifact's, inside the margin, was refused: %v", bad)
	}
}

func TestArtifactChangedWatchesTheArtifactDirectoryOnly(t *testing.T) {
	if !ArtifactChanged([]string{"README.md", "substrate/decision/artifact/model-XI.json"}) {
		t.Error("a change to a model file was not seen")
	}
	if ArtifactChanged([]string{"substrate/decision/stage.go", "substrate/decision/testdata/artifact/artifact.json"}) {
		t.Error("a change outside the artifact directory was seen as an artifact change")
	}
}
