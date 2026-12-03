package main

import (
	"encoding/json"
	"fmt"
	"strings"
)

// The decision-artifact check (DEC-5, #2749). A new artifact lands only with its held-out decision grades, against those of the
// artifact it replaces and of the simulator alone. The writer (substrate/tools/frontfit) refuses to write an artifact without them; this
// check is the second hand: it reads the artifact.json of a pull request that changes anything under substrate/decision/artifact/ and
// refuses it when
//
//   - it records no held-out grade (front F1 and configuration order) for the decision stage, for the simulator alone and for the rule that
//     calls every point a front point, on each of the four fronts, naming the front that lacks one;
//   - it records the grades of the artifact it replaces on the same held-out cases, and the new artifact is lower than it by more than the
//     margin in front F1 or in configuration order on some front, naming the front and the grade.
//
// The landing decision is the whole-run gate (VAL-6) on the dashboard's held-out units; this check cannot replace it, and does not read a
// held-out unit. A refit of the shipped stage on its own training table cannot grade the artifact it replaces on cases that artifact was
// fitted on (it was fitted on them), so the writer records that it replaced none and the check requires nothing of it beyond the first rule.

// ArtifactPath is the directory the check watches.
const ArtifactPath = "substrate/decision/artifact/"

// ArtifactMargin is the non-inferiority margin of the check: how far below the replaced artifact a front's grade may fall before the change
// is refused. It is the check's own, a screen on the artifact's self-reported grades; VAL-6's pre-registered margins govern the landing.
const ArtifactMargin = 0.02

var artifactFronts = []string{"XI", "XT", "IT", "XIT"}

type artifactGrade struct {
	FrontF1 *float64 `json:"front_f1"`
	Order   *float64 `json:"configuration_order"`
}

// ArtifactPolicy returns the findings for the head artifact.json (raw bytes).
func ArtifactPolicy(head []byte, margin float64) []string {
	var art struct {
		Chosen struct {
			Grades map[string]json.RawMessage `json:"grades"`
		} `json:"chosen"`
	}
	if err := json.Unmarshal(head, &art); err != nil {
		return []string{fmt.Sprintf("artifact.json is not JSON: %v", err)}
	}
	if len(art.Chosen.Grades) == 0 {
		return []string{"artifact.json has no chosen.grades: an artifact lands with its held-out decision grades from the writer's own grading (DEC-5); regenerate it with `blis front fit`, not by editing it"}
	}
	grades := map[string]map[string]artifactGrade{}
	for _, who := range []string{"decision_stage", "simulator_alone", "all_points_rule", "replaced_artifact"} {
		raw, ok := art.Chosen.Grades[who]
		if !ok {
			continue
		}
		var g map[string]artifactGrade
		if err := json.Unmarshal(raw, &g); err != nil {
			return []string{fmt.Sprintf("chosen.grades.%s is not a grade for each front: %v", who, err)}
		}
		grades[who] = g
	}
	var bad []string
	for _, who := range []string{"decision_stage", "simulator_alone", "all_points_rule"} {
		for _, f := range artifactFronts {
			g, ok := grades[who][f]
			switch {
			case !ok || g.FrontF1 == nil:
				bad = append(bad, fmt.Sprintf("chosen.grades.%s has no held-out front F1 on the front %s", who, f))
			case who != "all_points_rule" && g.Order == nil:
				bad = append(bad, fmt.Sprintf("chosen.grades.%s has no held-out configuration order on the front %s", who, f))
			}
		}
	}
	if rep, ok := grades["replaced_artifact"]; ok && len(bad) == 0 {
		for _, f := range artifactFronts {
			n, r := grades["decision_stage"][f], rep[f]
			if r.FrontF1 != nil && *n.FrontF1 < *r.FrontF1-margin {
				bad = append(bad, fmt.Sprintf("front %s: the artifact's held-out front F1 %.3f is below the %.3f of the artifact it replaces by more than %.2f", f, *n.FrontF1, *r.FrontF1, margin))
			}
			if r.Order != nil && n.Order != nil && *n.Order < *r.Order-margin {
				bad = append(bad, fmt.Sprintf("front %s: the artifact's held-out configuration order %.3f is below the %.3f of the artifact it replaces by more than %.2f", f, *n.Order, *r.Order, margin))
			}
		}
	}
	return bad
}

// ArtifactChanged reports whether any of the changed paths is under the artifact directory.
func ArtifactChanged(paths []string) bool {
	for _, p := range paths {
		if strings.HasPrefix(p, ArtifactPath) {
			return true
		}
	}
	return false
}
