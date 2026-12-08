package cmd

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"testing"

	"gopkg.in/yaml.v3"
)

// Contract: no lowering and no price is keyed by a model's catalog name (design SUB-3, SUB-20,
// §9 "What a coefficient is keyed by"). A model is its checkpoint: its graph and the identity of
// the files it was derived from. A catalog entry copied under another name is the same checkpoint,
// so every engine plans it the same and the cost model prices it the same, coefficient for
// coefficient. A name-keyed table in an engine, or a coefficient scoped to a catalog name rather
// than to the checkpoint, makes the copy differ and fails this test.
//
// The test reads only what a user sees: the Result each `blis run` prints, and its refusal when it
// refuses. The copy's Result, with the copy's name written back to the original's, must be the
// original's byte for byte.

// nameInvarianceSuffix is appended to a catalog name to make the copy's name. It is a name no
// catalog entry, engine table or coefficient scope holds.
const nameInvarianceSuffix = "-relabelled"

// cloneCatalogEntry writes models/<name><suffix>/ into dir: the entry's model.yaml and graph.yaml
// with only their name changed. Nothing else is copied or edited, so the copy holds the same
// checkpoint facts and the same pins as the original. A drafter entry names the models it drafts
// for, and each of them must list it (the catalog's drafter check), so the copy is also added to
// each target's drafters, in a copy of the target's model.yaml that changes nothing else.
func cloneCatalogEntry(t *testing.T, dir, name string) string {
	t.Helper()
	clone := name + nameInvarianceSuffix
	src := filepath.Join(testCatalogDir(), "models", name)
	dst := filepath.Join(dir, "models", clone)
	if err := os.MkdirAll(dst, 0o755); err != nil {
		t.Fatal(err)
	}
	var rel struct {
		Targets  []string `yaml:"targets"`
		Drafters []string `yaml:"drafters"`
	}
	for _, f := range []string{"model.yaml", "graph.yaml"} {
		b, err := os.ReadFile(filepath.Join(src, f))
		if err != nil {
			t.Fatal(err)
		}
		if f == "model.yaml" {
			if err := yaml.Unmarshal(b, &rel); err != nil {
				t.Fatalf("%s/model.yaml: %v", name, err)
			}
		}
		renamed, n := renameTopLevel(b, name, clone)
		if n != 1 {
			t.Fatalf("%s/%s: %d top-level name lines, want 1", name, f, n)
		}
		if err := os.WriteFile(filepath.Join(dst, f), renamed, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	// The other side of each drafter relation lists the copy too.
	for _, other := range rel.Targets {
		addToList(t, dir, other, "drafters", clone)
	}
	for _, other := range rel.Drafters {
		if _, err := os.Stat(filepath.Join(testCatalogDir(), "models", other)); err == nil {
			addToList(t, dir, other, "targets", clone)
		}
	}
	return clone
}

// addToList writes models/<entry>/ into dir, the catalog's entry with clone appended to the flow
// list key of its model.yaml; graph.yaml is copied unchanged. An entry already written there (by an
// earlier relation) is extended in place.
func addToList(t *testing.T, dir, entry, key, clone string) {
	t.Helper()
	out := filepath.Join(dir, "models", entry)
	if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(filepath.Join(out, "model.yaml"))
	if errors.Is(err, os.ErrNotExist) {
		b, err = os.ReadFile(filepath.Join(testCatalogDir(), "models", entry, "model.yaml"))
	}
	if err != nil {
		t.Fatal(err)
	}
	list := regexp.MustCompile(`(?m)^` + key + `: \[(.*)\]$`)
	if !list.Match(b) {
		t.Fatalf("%s/model.yaml states no %s in the flow form this test extends", entry, key)
	}
	b = list.ReplaceAll(b, []byte(key+": [$1, "+clone+"]"))
	if err := os.WriteFile(filepath.Join(out, "model.yaml"), b, 0o644); err != nil {
		t.Fatal(err)
	}
	g, err := os.ReadFile(filepath.Join(testCatalogDir(), "models", entry, "graph.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(out, "graph.yaml"), g, 0o644); err != nil {
		t.Fatal(err)
	}
}

var topLevelName = regexp.MustCompile(`(?m)^name: (.*)$`)

func renameTopLevel(b []byte, from, to string) ([]byte, int) {
	n := 0
	out := topLevelName.ReplaceAllFunc(b, func(line []byte) []byte {
		if strings.TrimSpace(strings.TrimPrefix(string(line), "name:")) != from {
			return line
		}
		n++
		return []byte("name: " + to)
	})
	return out, n
}

// nameInvarianceCells are the recorded cells the test runs. A pull request runs every model in
// aggregated serving over InfiniBand on h200 for each engine, the prefill/decode cell of every fourth
// model there, and every deployment at which a registry entry states a value for a named model
// (scopedPointCells), on whichever chip it names, so a value keyed by a catalog name is always read.
// BLIS_MATRIX_FULL=1 (the nightly contracts job) runs every recorded cell that runs.
func nameInvarianceCells(t *testing.T) []matrixCell {
	t.Helper()
	full := os.Getenv("BLIS_MATRIX_FULL") == "1"
	fourth := map[string]bool{}
	for i, m := range matrixCatalogModels(t) {
		fourth[m] = i%(matrixSampleEvery/2) == 0
	}
	var out []matrixCell
	for _, c := range readMatrixTSV(t) {
		if c.Outcome != "runs" || c.isRoCE() {
			continue
		}
		if full || c.Chip == "h200" && (c.Mode == "agg" || fourth[c.Model]) {
			out = append(out, c)
		}
	}
	if len(out) == 0 {
		t.Fatal("the support matrix records no running cell to copy")
	}
	return append(out, scopedPointCells(t, out)...)
}

// scopedPointCells are the deployments at which a registry entry states a value for a named model:
// for each entry whose scope lists models, its models on each matrix chip and at each tensor-parallel
// width it lists (the recorded width when it lists none), in aggregated serving over InfiniBand, for
// each engine whose recorded cell there runs. The registry only chooses where to look; the assertion
// is on the two Results.
func scopedPointCells(t *testing.T, base []matrixCell) []matrixCell {
	t.Helper()
	files, err := filepath.Glob(filepath.Join(testRegistryDir(), "coefficients", "*.yaml"))
	if err != nil || len(files) == 0 {
		t.Fatalf("listing the registry's coefficient sets: %v", err)
	}
	type scope struct {
		Hardware, Model []string
		TP              []int
	}
	var scopes []scope
	var walk func(v any)
	walk = func(v any) {
		switch v := v.(type) {
		case map[string]any:
			if sc, ok := v["scope"].(map[string]any); ok && sc["model"] != nil {
				b, _ := yaml.Marshal(sc)
				var s scope
				if err := yaml.Unmarshal(b, &s); err != nil {
					t.Fatalf("a scope: %v", err)
				}
				scopes = append(scopes, s)
			}
			for _, x := range v {
				walk(x)
			}
		case []any:
			for _, x := range v {
				walk(x)
			}
		}
	}
	for _, f := range files {
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		var doc any
		if err := yaml.Unmarshal(b, &doc); err != nil {
			t.Fatalf("%s: %v", f, err)
		}
		walk(doc)
	}
	recorded := map[string]matrixCell{}
	for _, c := range readMatrixTSV(t) {
		if c.Outcome == "runs" && c.Mode == "agg" && !c.isRoCE() {
			recorded[c.Model+"/"+c.Engine+"/"+c.Chip] = c
		}
	}
	seen := map[string]bool{}
	for _, c := range base {
		seen[fmt.Sprintf("%s/%d", c.key(), c.TP)] = true
	}
	var out []matrixCell
	for _, s := range scopes {
		for _, m := range s.Model {
			for _, chip := range s.Hardware {
				for _, e := range matrixEngines {
					c, ok := recorded[m+"/"+e+"/"+chip]
					if !ok {
						continue
					}
					tps := s.TP
					if len(tps) == 0 {
						tps = []int{c.TP}
					}
					for _, tp := range tps {
						v := c
						v.TP = tp
						if k := fmt.Sprintf("%s/%d", v.key(), tp); !seen[k] {
							seen[k] = true
							out = append(out, v)
						}
					}
				}
			}
		}
	}
	return out
}

// runNamed runs one cell with the given overlay and returns stdout, or the refusal reason.
func (r *matrixRunner) runNamed(t *testing.T, c matrixCell, overlay, scenario string) (out []byte, refusal string) {
	t.Helper()
	_, doc := matrixScenario(c)
	// The scenario's own name is fixed, so the only difference between the two runs is the model.
	doc = regexp.MustCompile(`(?m)^name: .*$`).ReplaceAllString(doc, "name: "+scenario)
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, "router"), 0o755); err != nil {
		t.Fatal(err)
	}
	pick, err := os.ReadFile(filepath.Join(r.dir, "router", "pd-always.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "router", "pd-always.yaml"), pick, 0o644); err != nil {
		t.Fatal(err)
	}
	file := scenario + ".yaml"
	if err := os.WriteFile(filepath.Join(dir, file), []byte(doc), 0o644); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(r.blis, "run", "--scenarios", dir, "--scenario", file, "--catalog-overlay", overlay,
		"--rate", "4", "--num-requests", fmt.Sprint(matrixRequests),
		"--prompt-tokens", fmt.Sprint(matrixPromptTokens), "--output-tokens", fmt.Sprint(matrixOutputTokens))
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		if _, isExit := err.(*exec.ExitError); !isExit {
			t.Fatalf("starting blis: %v", err)
		}
		return nil, refusalReason(stderr.String())
	}
	return stdout.Bytes(), ""
}

func TestContract_ACatalogEntryCopiedUnderAnotherNamePlansAndPricesTheSame(t *testing.T) {
	if testing.Short() {
		t.Skip("simulates each model twice")
	}
	cells := nameInvarianceCells(t)
	// Each model's copy sits in an overlay of its own, which both runs of the model read, so the two
	// Results record the same data and one copy's fault cannot refuse another model's runs.
	clones, overlays := map[string]string{}, map[string]string{}
	for _, c := range cells {
		if _, ok := clones[c.Model]; !ok {
			overlays[c.Model] = t.TempDir()
			clones[c.Model] = cloneCatalogEntry(t, overlays[c.Model], c.Model)
		}
	}
	recordedTP := map[string]int{}
	for _, c := range readMatrixTSV(t) {
		recordedTP[c.key()] = c.TP
	}
	r := newMatrixRunner(t)
	next := make(chan matrixCell)
	var wg sync.WaitGroup
	for w, workers := 0, clusterMatrixWorkers(t); w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for c := range next {
				clone := clones[c.Model]
				overlay := overlays[c.Model]
				orig, origRefusal := r.runNamed(t, c, overlay, "name-invariance")
				cc := c
				cc.Model = clone
				copied, copyRefusal := r.runNamed(t, cc, overlay, "name-invariance")
				switch {
				case origRefusal != "" && c.TP == recordedTP[c.key()]:
					// The recorded cell runs, so a refusal here is the overlay's or the test's fault,
					// and would make the comparison vacuous.
					t.Errorf("%s: recorded as running, refused beside the copy's overlay: %s", c.key(), origRefusal)
				case origRefusal != "" || copyRefusal != "":
					if origRefusal != strings.ReplaceAll(copyRefusal, clone, c.Model) {
						t.Errorf("%s: the original %s and its copy %s are decided differently:\n  original: %s\n  copy:     %s",
							c.key(), c.Model, clone, orDash(origRefusal), orDash(copyRefusal))
					}
				default:
					back := withoutRuntime(t, strings.ReplaceAll(string(copied), clone, c.Model))
					if orig := withoutRuntime(t, string(orig)); orig != back {
						t.Errorf("%s tp %d: the copy %s plans or prices differently from %s: %s",
							c.key(), c.TP, clone, c.Model, firstDifference([]byte(orig), []byte(back)))
					}
				}
			}
		}()
	}
	for _, c := range cells {
		next <- c
	}
	close(next)
	wg.Wait()
}

func orDash(s string) string {
	if s == "" {
		return "runs"
	}
	return s
}

// firstDifference names the first line of the Results that differs, for a reader.
func firstDifference(a, b []byte) string {
	al, bl := strings.Split(string(a), "\n"), strings.Split(string(b), "\n")
	for i := 0; i < len(al) && i < len(bl); i++ {
		if al[i] != bl[i] {
			return fmt.Sprintf("line %d:\n  original: %s\n  copy:     %s", i+1, clip(al[i]), clip(bl[i]))
		}
	}
	return fmt.Sprintf("the Results have %d and %d lines", len(al), len(bl))
}

func clip(s string) string {
	if len(s) > 400 {
		return s[:400] + "..."
	}
	return s
}
