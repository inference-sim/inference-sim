package cmd

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// Catalog-only onboarding (design §12.1, T-M1): a model that needs no model support and no new
// primitive family is onboarded by catalog data alone, with no engine code. Each fixture under
// testdata/onboarding/models is such a model: a synthetic member of a family the catalog holds
// (its config.json, model.yaml and the deriver's graph.yaml, which is all an onboarding pull
// request adds; substrate/catalog/tests re-derives each graph). The build under test is the one in
// the tree, unchanged.
//
//	O1 - without the fixture, the model is refused as absent from the catalog: the catalog data is
//	     what onboards it.
//	O2 - added as a catalog overlay, it runs on an engine exactly when its family's catalog member
//	     runs on that engine, on an H200 with the support matrix's engine settings (the member at
//	     tp 1, which it fits; the family at the smallest width the matrix search finds it fits): a family
//	     that runs needs no code for a new member, and a member is not taken where its family is
//	     refused.
//	O3 - a fixture that runs completes every request and prices every step with a coefficient that
//	     has a method.

type onboardingFamilies struct {
	Fixtures map[string]struct {
		Family string `json:"family"`
	} `json:"fixtures"`
}

// onboardingRun runs one matrix-shaped scenario of model on engine, with the catalog overlay when one
// is given: accepted with the run's problems (empty when it is sound), or refused with its cause.
func onboardingRun(t *testing.T, r *matrixRunner, c matrixCell, overlay string) matrixOutcome {
	t.Helper()
	name, doc := matrixScenario(c)
	file := name + ".yaml"
	if err := os.WriteFile(filepath.Join(r.dir, file), []byte(doc), 0o644); err != nil {
		t.Fatal(err)
	}
	args := []string{"run", "--scenarios", r.dir, "--scenario", file, "--rate", "4", "--num-requests", fmt.Sprint(matrixRequests),
		"--prompt-tokens", fmt.Sprint(matrixPromptTokens), "--output-tokens", fmt.Sprint(matrixOutputTokens)}
	if overlay != "" {
		args = append(args, "--catalog-overlay", overlay)
	}
	cmd := exec.Command(r.blis, args...)
	var out, errBuf bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &errBuf
	if err := cmd.Run(); err != nil {
		return matrixOutcome{reason: refusalReason(errBuf.String())}
	}
	problems, _ := methodCoverageProblems(out.Bytes())
	var res matrixResult
	if err := json.Unmarshal(out.Bytes(), &res); err != nil {
		problems = append(problems, "stdout is not a Result: "+err.Error())
	} else if res.Requests.Completed != matrixRequests {
		problems = append(problems, fmt.Sprintf("completed %d of %d requests", res.Requests.Completed, matrixRequests))
	}
	return matrixOutcome{ok: true, err: strings.Join(problems, "; ")}
}

// familyShape is the tensor width and block size the support matrix's search settles a catalog
// model at on an H200 under an engine (climb: the smallest that fits), computed here rather than
// read from docs/support-matrix.tsv. A model the catalog does not hold, or whose climb ends at a
// refusal no class names, has no shape and fails the test.
func familyShape(t *testing.T, r *matrixRunner, model, engine string) (tp, block int) {
	t.Helper()
	if !contains(matrixCatalogModels(t), model) {
		t.Fatalf("family %s is not a catalog model, so it has no shape", model)
	}
	c, o, known := r.climb(t, model, engine, matrixChipOf("h200"))
	if !known {
		t.Fatalf("family %s on %s has no shape: the climb ends at a refusal no class names: %s", model, engine, o.reason)
	}
	return c.TP, c.BlockSize
}

func TestCatalogOnboarding_ASyntheticMemberOfAFamilyRunsFromCatalogDataAlone(t *testing.T) {
	if testing.Short() {
		t.Skip("simulates the onboarding fixtures and their families")
	}
	raw, err := os.ReadFile("testdata/onboarding/families.json")
	if err != nil {
		t.Fatal(err)
	}
	var fam onboardingFamilies
	if err := json.Unmarshal(raw, &fam); err != nil {
		t.Fatal(err)
	}
	overlay, err := filepath.Abs("testdata/onboarding")
	if err != nil {
		t.Fatal(err)
	}
	entries, err := os.ReadDir(filepath.Join(overlay, "models"))
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != len(fam.Fixtures) {
		t.Fatalf("%d fixtures, %d named in families.json", len(entries), len(fam.Fixtures))
	}
	r := newMatrixRunner(t)
	for _, e := range entries {
		tiny := e.Name()
		f, ok := fam.Fixtures[tiny]
		if !ok {
			t.Fatalf("%s: families.json names no family for it", tiny)
		}
		for _, engine := range matrixEngines {
			t.Run(tiny+"/"+engine, func(t *testing.T) {
				tp, block := familyShape(t, r, f.Family, engine)
				cell := matrixCell{Model: tiny, Engine: engine, Chip: "h200", Fabric: "ib-400g", Mode: "agg", TP: 1, BlockSize: block}
				// O1
				if o := onboardingRun(t, r, cell, ""); o.ok || !strings.Contains(o.reason, tiny) {
					t.Errorf("O1: without the catalog data, %s should be refused as absent from the catalog; got ok=%v %q", tiny, o.ok, o.reason)
				}
				// O2
				member := onboardingRun(t, r, cell, overlay)
				familyCell := cell
				familyCell.Model, familyCell.TP = f.Family, tp
				family := onboardingRun(t, r, familyCell, "")
				switch {
				case family.ok && !member.ok:
					t.Errorf("O2: %s runs on %s and its new member %s, added as catalog data only, is refused: %s", f.Family, engine, tiny, member.reason)
				case !family.ok && member.ok:
					t.Errorf("O2: %s is refused on %s (%s) and its member %s runs", f.Family, engine, family.reason, tiny)
				case member.ok && member.err != "":
					t.Errorf("O3: %s on %s: %s", tiny, engine, member.err)
				}
				t.Logf("%s (family %s, tp %d) on %s: family runs=%v, member runs=%v %s", tiny, f.Family, tp, engine, family.ok, member.ok, member.reason)
			})
		}
	}
}
