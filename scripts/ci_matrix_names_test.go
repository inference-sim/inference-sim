package scripts_test

import (
	"fmt"
	"os"
	"sort"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

// GitHub builds a matrix only for a job that runs. A job its own `if` skips whole shows its
// name as written, so a name holding ${{ matrix.* }} is shown unexpanded in the checks list. A
// matrix job with no matrix expression in its name is shown as "<name> (<values>)" when it runs,
// every matrix value appended, and as "<name>" when skipped. So a matrix job of ci.yml that can
// be skipped whole names no matrix value, and its matrix values are identifiers that read well
// in that list, not package lists. (A job that always runs, such as the test matrices whose
// names are required checks, can spell its name out.)
func TestCIMatrixJobsThatCanBeSkippedShowTheirName(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile("../.github/workflows/ci.yml")
	if err != nil {
		t.Fatal(err)
	}
	var wf struct {
		Jobs map[string]struct {
			Name     string `yaml:"name"`
			If       string `yaml:"if"`
			Strategy struct {
				Matrix map[string]any `yaml:"matrix"`
			} `yaml:"strategy"`
		} `yaml:"jobs"`
	}
	if err := yaml.Unmarshal(raw, &wf); err != nil {
		t.Fatal(err)
	}
	checked := 0
	for id, j := range wf.Jobs {
		if j.Strategy.Matrix == nil || strings.TrimSpace(j.If) == "${{ !cancelled() }}" {
			continue
		}
		checked++
		if strings.Contains(j.Name, "${{") {
			t.Errorf("job %s can be skipped whole, so its name %q would be shown unexpanded; drop the name (GitHub appends the matrix values)", id, j.Name)
		}
		var values []string
		for key, v := range j.Strategy.Matrix {
			switch v := v.(type) {
			case []any:
				for _, x := range v {
					if key == "include" {
						for _, y := range x.(map[string]any) {
							values = append(values, fmt.Sprint(y))
						}
					} else {
						values = append(values, fmt.Sprint(x))
					}
				}
			default:
				values = append(values, fmt.Sprint(v))
			}
		}
		sort.Strings(values)
		for _, v := range values {
			if strings.ContainsAny(v, " \t\n") {
				t.Errorf("job %s: matrix value %q would be appended to the job's name; keep identifiers in the matrix and derive lists in a step", id, v)
			}
		}
	}
	if checked < 3 {
		t.Fatalf("only %d skippable matrix jobs found in ci.yml; the test is not looking at the workflow", checked)
	}
}
