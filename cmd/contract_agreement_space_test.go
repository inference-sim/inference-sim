package cmd

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

// The engine-agreement space's own checks (design §7.4, T1), run on every pull request without an
// oracle: each committed recording's inputs are the repository's current ones, so a verdict
// record.py --reuse kept is never stale, and the committed cases hold every value of every factor
// and every pair of values of any two factors. The nightly engine-agreement job draws the cases and
// records every verdict again.

// agreementSpaceDoc is what these checks read of an engine's cases.json.
type agreementSpaceDoc struct {
	Choices map[string][]any          `json:"choices"`
	Layout  map[string][]any          `json:"layout"`
	Chips   map[string]map[string]any `json:"chips"`
	Models  map[string]struct {
		ConfigSHA256 string `json:"config_sha256"`
	} `json:"models"`
	Drafters map[string][]string `json:"drafters"`
	Cases    []struct {
		Name    string         `json:"name"`
		Model   string         `json:"model"`
		Drafter string         `json:"drafter"`
		Chip    string         `json:"chip"`
		Layout  map[string]any `json:"layout"`
		Engine  map[string]any `json:"engine"`
	} `json:"cases"`
}

// agreementSpecOption is the option an engine's drafter cases vary: the speculative method.
var agreementSpecOption = map[string]string{"vllm": "speculative_method", "sglang": "speculative_algorithm"}

// committedAgreementDir is the engine's committed space, whatever space the agreement test reads.
func committedAgreementDir(engine string) string {
	return filepath.Join("..", "engines", engine, "oracle", "agreement")
}

func gunzipFile(t *testing.T, path string) []byte {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	z, err := gzip.NewReader(bytes.NewReader(b))
	if err != nil {
		t.Fatalf("%s: %v", path, err)
	}
	out, err := io.ReadAll(z)
	if err != nil {
		t.Fatalf("%s: %v", path, err)
	}
	return out
}

func readAgreementSpaceDoc(t *testing.T, engine string) agreementSpaceDoc {
	t.Helper()
	var d agreementSpaceDoc
	if err := json.Unmarshal(gunzipFile(t, filepath.Join(committedAgreementDir(engine), "cases.json.gz")), &d); err != nil {
		t.Fatal(err)
	}
	return d
}

// catalogConfigSHA256 is the configuration hash record.py gives the engine for a catalog model: its
// config.json, decompressed if gzipped, or the hash model.yaml pins for one fetched at its revision.
func catalogConfigSHA256(catalog, m string) (string, error) {
	dir := filepath.Join(catalog, "models", m)
	if b, err := os.ReadFile(filepath.Join(dir, "config.json")); err == nil {
		s := sha256.Sum256(b)
		return hex.EncodeToString(s[:]), nil
	}
	if f, err := os.Open(filepath.Join(dir, "config.json.gz")); err == nil {
		defer func() { _ = f.Close() }()
		z, err := gzip.NewReader(f)
		if err != nil {
			return "", err
		}
		h := sha256.New()
		if _, err := io.Copy(h, z); err != nil {
			return "", err
		}
		return hex.EncodeToString(h.Sum(nil)), nil
	}
	b, err := os.ReadFile(filepath.Join(dir, "model.yaml"))
	if err != nil {
		return "", err
	}
	var y struct {
		Config struct {
			SHA256 string `yaml:"sha256"`
		} `yaml:"config"`
	}
	if err := yaml.Unmarshal(b, &y); err != nil {
		return "", err
	}
	return y.Config.SHA256, nil
}

// catalogChipFacts are the facts of a catalog chip the engine's oracle reads, as gen_cases.py writes
// them: the compute capability, the GPUs on a node, and the device memory (vLLM's in GiB, SGLang's
// as the MiB nvidia-smi reports).
func catalogChipFacts(t *testing.T, catalog, engine, chip string) map[string]any {
	t.Helper()
	var h struct {
		ComputeCapability string  `yaml:"ComputeCapability"`
		MemoryGiB         float64 `yaml:"MemoryGiB"`
		GPUsPerNode       int     `yaml:"GPUsPerNode"`
	}
	b, err := os.ReadFile(filepath.Join(catalog, "hardware", chip+".yaml"))
	if err != nil {
		return nil
	}
	if err := yaml.Unmarshal(b, &h); err != nil {
		t.Fatalf("%s: %v", chip, err)
	}
	major, minor, _ := strings.Cut(h.ComputeCapability, ".")
	ma, _ := strconv.Atoi(major)
	mi, _ := strconv.Atoi(minor)
	if h.GPUsPerNode == 0 {
		h.GPUsPerNode = 8
	}
	facts := map[string]any{"capability": []any{float64(ma), float64(mi)}, "gpus_per_node": float64(h.GPUsPerNode)}
	if engine == "vllm" {
		facts["memory_gib"] = h.MemoryGiB
	} else {
		facts["nvidia_smi_memory_total_mib"] = float64(int(h.MemoryGiB * 1024))
	}
	return facts
}

// agreementInputErrors are the ways an engine's committed recording no longer has the repository's
// inputs: its commit (the pin), its locked environment and manifest, the cases it was recorded over,
// and, for each case, its chip's facts and its models' configuration hashes.
func agreementInputErrors(t *testing.T, engine, catalog string) []string {
	t.Helper()
	dir := committedAgreementDir(engine)
	raw := gunzipFile(t, filepath.Join(dir, "cases.json.gz"))
	var d agreementSpaceDoc
	if err := json.Unmarshal(raw, &d); err != nil {
		t.Fatal(err)
	}
	var v struct {
		Provenance map[string]any `json:"provenance"`
	}
	if err := json.Unmarshal(gunzipFile(t, filepath.Join(dir, "verdicts.json.gz")), &v); err != nil {
		t.Fatal(err)
	}
	oracle := filepath.Join("..", "engines", engine, "oracle")
	lock, err := os.ReadFile(filepath.Join(oracle, "requirements.lock"))
	if err != nil {
		t.Fatal(err)
	}
	var mocks struct {
		Version string `json:"version"`
	}
	b, err := os.ReadFile(filepath.Join(oracle, "mocks.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &mocks); err != nil {
		t.Fatal(err)
	}
	ls, cs := sha256.Sum256(lock), sha256.Sum256(raw)
	var bad []string
	for _, want := range []struct{ key, value, what string }{
		{"commit", stackCommit(t, engine), "the pin stack.json names"},
		{"requirements_lock_sha256", hex.EncodeToString(ls[:]), "oracle/requirements.lock's hash"},
		{"mock_version", mocks.Version, "oracle/mocks.json's version"},
		{"cases_sha256", hex.EncodeToString(cs[:]), "the committed cases' hash"},
	} {
		if got := fmt.Sprint(v.Provenance[want.key]); got != want.value {
			bad = append(bad, fmt.Sprintf("%s: the verdicts record %s %s, not %s %s", engine, want.key, got, want.what, want.value))
		}
	}
	for _, chip := range spaceKeys(d.Chips) {
		want := catalogChipFacts(t, catalog, engine, chip)
		if want == nil {
			bad = append(bad, fmt.Sprintf("%s: the cases name chip %s, which the catalog no longer holds", engine, chip))
			continue
		}
		for k, w := range want {
			if got, _ := json.Marshal(d.Chips[chip][k]); string(got) != jsonKey(w) {
				bad = append(bad, fmt.Sprintf("%s: chip %s's %s is %s in the cases and %s in the catalog", engine, chip, k, got, jsonKey(w)))
			}
		}
	}
	for _, m := range spaceKeys(d.Models) {
		want, err := catalogConfigSHA256(catalog, m)
		switch {
		case err != nil:
			bad = append(bad, fmt.Sprintf("%s: the cases name model %s, which the catalog does not hold as recorded: %v", engine, m, err))
		case d.Models[m].ConfigSHA256 != want:
			bad = append(bad, fmt.Sprintf("%s: model %s's configuration is %s in the cases and %s in the catalog", engine, m, d.Models[m].ConfigSHA256, want))
		}
	}
	return bad
}

func jsonKey(v any) string {
	b, err := json.Marshal(v)
	if err != nil {
		panic(err)
	}
	return string(b)
}

func spaceKeys[V any](m map[string]V) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// agreementCoverageGaps are the values and pairs of values the committed cases do not hold, by kind:
// layouts (model, chip and the layout), options (those and every option, unset among its values),
// and each drafter's own (its targets, chip, the layout and the speculative method).
func agreementCoverageGaps(d agreementSpaceDoc, engine string) []string {
	var models []string
	for _, m := range spaceKeys(d.Models) {
		if _, drafter := d.Drafters[m]; !drafter {
			models = append(models, m)
		}
	}
	strs := func(s []string) []any {
		out := make([]any, len(s))
		for i, x := range s {
			out[i] = x
		}
		return out
	}
	base := map[string][]any{"model": strs(models), "chip": strs(spaceKeys(d.Chips))}
	for k, v := range d.Layout {
		base[k] = v
	}
	options := map[string][]any{}
	for k, v := range base {
		options[k] = v
	}
	for o, v := range d.Choices {
		options[o] = append([]any{nil}, v...)
	}
	spec := agreementSpecOption[engine]
	value := func(c int, f string) any {
		x := d.Cases[c]
		switch f {
		case "model", "target":
			return x.Model
		case "chip":
			return x.Chip
		}
		if v, ok := x.Layout[f]; ok {
			return v
		}
		if f == "speculative_method" {
			if sc, ok := x.Engine["speculative_config"].(map[string]any); ok {
				return sc["method"]
			}
			return nil
		}
		return x.Engine[f]
	}
	type kind struct {
		name    string
		factors map[string][]any
		rows    []int
	}
	kinds := []*kind{{name: "layouts", factors: base}, {name: "options", factors: options}}
	byDrafter := map[string]*kind{}
	for _, dr := range spaceKeys(d.Drafters) {
		f := map[string][]any{"target": strs(d.Drafters[dr]), "chip": base["chip"], spec: d.Choices[spec]}
		for k, v := range d.Layout {
			f[k] = v
		}
		byDrafter[dr] = &kind{name: "drafter " + dr, factors: f}
		kinds = append(kinds, byDrafter[dr])
	}
	for i, c := range d.Cases {
		switch k, _, _ := strings.Cut(c.Name, "-"); {
		case c.Drafter != "":
			if byDrafter[c.Drafter] != nil {
				byDrafter[c.Drafter].rows = append(byDrafter[c.Drafter].rows, i)
			}
		case k == "layouts":
			kinds[0].rows = append(kinds[0].rows, i)
		case k == "options":
			kinds[1].rows = append(kinds[1].rows, i)
		}
	}
	var gaps []string
	for _, k := range kinds {
		names := spaceKeys(k.factors)
		for a, fa := range names {
			for _, fb := range names[a+1:] {
				seen := map[[2]string]bool{}
				for _, r := range k.rows {
					seen[[2]string{jsonKey(value(r, fa)), jsonKey(value(r, fb))}] = true
				}
				missing := 0
				example := ""
				for _, x := range k.factors[fa] {
					for _, y := range k.factors[fb] {
						if !seen[[2]string{jsonKey(x), jsonKey(y)}] {
							if missing == 0 {
								example = fmt.Sprintf("%s=%s with %s=%s", fa, jsonKey(x), fb, jsonKey(y))
							}
							missing++
						}
					}
				}
				if missing > 0 {
					gaps = append(gaps, fmt.Sprintf("%s %s: %d pairs of %s and %s in no case, e.g. %s", engine, k.name, missing, fa, fb, example))
				}
			}
		}
	}
	return gaps
}

// Each committed recording's inputs are the repository's: a pull request that changes a model's
// configuration, a chip's facts, the locked environment, the manifest or the pin, without recording
// the cases they reach again, fails here rather than in the nightly job.
func TestAgreementSpaceInputsAreCurrent(t *testing.T) {
	for _, engine := range agreementEngines {
		for _, e := range agreementInputErrors(t, engine, testCatalogDir()) {
			t.Error(e + ": draw and record the space again (scripts/onboard-regen.sh --linux)")
		}
	}
}

// The committed cases hold every value of every factor and every pair of values of any two
// factors, in each kind (design §7.4, T1).
func TestAgreementSpaceCoversEveryPair(t *testing.T) {
	for _, engine := range agreementEngines {
		d := readAgreementSpaceDoc(t, engine)
		if len(d.Layout) == 0 || len(d.Choices) == 0 {
			t.Fatalf("%s: cases.json states no layout or choice lists", engine)
		}
		for _, g := range agreementCoverageGaps(d, engine) {
			t.Error(g)
		}
	}
}

// Known-bad input (X18): a space that holds every pair passes, and the same space with one case taken
// out fails, naming each pair that case alone held.
func TestAgreementSpaceCoverageFailsOnAMissingPair(t *testing.T) {
	var d agreementSpaceDoc
	if err := json.Unmarshal([]byte(`{
	  "choices": {"block_size": [16]}, "layout": {"tp": [1, 2]},
	  "chips": {"h100": {}, "b200": {}}, "models": {"a": {}, "b": {}}, "drafters": {},
	  "cases": [
	    {"name": "layouts-0", "model": "a", "chip": "h100", "layout": {"tp": 1}},
	    {"name": "layouts-1", "model": "a", "chip": "b200", "layout": {"tp": 2}},
	    {"name": "layouts-2", "model": "b", "chip": "h100", "layout": {"tp": 2}},
	    {"name": "layouts-3", "model": "b", "chip": "b200", "layout": {"tp": 1}},
	    {"name": "options-0", "model": "a", "chip": "h100", "layout": {"tp": 1}, "engine": {}},
	    {"name": "options-1", "model": "a", "chip": "b200", "layout": {"tp": 2}, "engine": {"block_size": 16}},
	    {"name": "options-2", "model": "b", "chip": "h100", "layout": {"tp": 2}, "engine": {"block_size": 16}},
	    {"name": "options-3", "model": "b", "chip": "b200", "layout": {"tp": 1}, "engine": {}},
	    {"name": "options-4", "model": "b", "chip": "h100", "layout": {"tp": 1}, "engine": {"block_size": 16}},
	    {"name": "options-5", "model": "a", "chip": "b200", "layout": {"tp": 1}, "engine": {}},
	    {"name": "options-6", "model": "a", "chip": "h100", "layout": {"tp": 2}, "engine": {}}
	  ]}`), &d); err != nil {
		t.Fatal(err)
	}
	if gaps := agreementCoverageGaps(d, "vllm"); len(gaps) > 0 {
		t.Fatalf("the full space has gaps: %v", gaps)
	}
	d.Cases = d.Cases[1:]
	gaps := agreementCoverageGaps(d, "vllm")
	want := []string{
		`vllm layouts: 1 pairs of chip and model in no case, e.g. chip="h100" with model="a"`,
		`vllm layouts: 1 pairs of chip and tp in no case, e.g. chip="h100" with tp=1`,
		`vllm layouts: 1 pairs of model and tp in no case, e.g. model="a" with tp=1`,
	}
	if strings.Join(gaps, "\n") != strings.Join(want, "\n") {
		t.Errorf("with layouts-0 taken out, gaps %q, want the three pairs it alone held %q", gaps, want)
	}
}
