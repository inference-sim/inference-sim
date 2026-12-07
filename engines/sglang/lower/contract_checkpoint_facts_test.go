// Original to blis-sglang.

package lower

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"sort"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/model"

	"github.com/inference-sim/inference-sim/engines/sglang/config"
	"github.com/inference-sim/inference-sim/engines/sglang/internal/testgz"
	"github.com/inference-sim/inference-sim/engines/sglang/internal/vendorfacts"
)

// Contract: the facts the lowering hands SGLang's resolution come from the checkpoint, never from
// the architecture's name or the catalog's (design SUB-3, SUB-15, §12.1). For every catalog model
// whose checkpoint the oracle ran through SGLang's own ModelConfig (oracle/run_serverargs.py
// model_facts), the lowering of the catalog graph either states exactly the facts SGLang derived
// from that checkpoint, or refuses the model by name. A fact read from a per-architecture table
// that one checkpoint of the architecture does not share (a quantization, a block scale, a scale
// format, a vision tower) differs here for that checkpoint.

const catalogModels = "../../../substrate/catalog/models"

// oracleCheckpoint is one checkpoint the oracle's cases read, with the cases that read it.
type oracleCheckpoint struct {
	name, repo, revision string
	cases                []string
}

func oracleCheckpoints(t *testing.T) map[string]*oracleCheckpoint {
	t.Helper()
	b, err := os.ReadFile("../oracle/serverargs/cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var d struct {
		Models map[string]struct {
			Repo     string `json:"repo"`
			Revision string `json:"revision"`
		} `json:"models"`
		Cases []struct {
			Name  string `json:"name"`
			Model string `json:"model"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(b, &d); err != nil {
		t.Fatal(err)
	}
	byRef := map[string]*oracleCheckpoint{}
	byName := map[string]*oracleCheckpoint{}
	for name, m := range d.Models {
		c := &oracleCheckpoint{name: name, repo: m.Repo, revision: m.Revision}
		byRef[checkpointRef(m.Repo, m.Revision)] = c
		byName[name] = c
	}
	for _, c := range d.Cases {
		if m, ok := byName[c.Model]; ok {
			m.cases = append(m.cases, c.Name)
		}
	}
	return byRef
}

// checkpointRef identifies a checkpoint by where it is published: its repository (Hugging Face
// matches names without regard to case) and its revision.
func checkpointRef(repo, revision string) string { return strings.ToLower(repo) + "@" + revision }

var (
	sourceRepo     = regexp.MustCompile(`(?m)^  repo: (\S+)$`)
	sourceRevision = regexp.MustCompile(`(?m)^  revision: (\S+)$`)
)

// catalogCheckpoint is the repository and revision a catalog entry's model.yaml pins.
func catalogCheckpoint(t *testing.T, name string) (string, bool) {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(catalogModels, name, "model.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	repo, rev := sourceRepo.FindSubmatch(b), sourceRevision.FindSubmatch(b)
	if repo == nil || rev == nil {
		return "", false
	}
	return checkpointRef(string(repo[1]), string(rev[1])), true
}

func catalogModelNames(t *testing.T) []string {
	t.Helper()
	entries, err := os.ReadDir(catalogModels)
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, e := range entries {
		if e.IsDir() {
			out = append(out, e.Name())
		}
	}
	sort.Strings(out)
	return out
}

// recordedFacts are, for each oracle case, the model facts its answer records, by SGLang name. A
// fact the recording predates is not SGLang's answer and is not compared; the vendor-config
// comparison below reads it instead.
func recordedFacts(t *testing.T) map[string]map[string]bool {
	t.Helper()
	b, err := testgz.ReadFile("../config/testdata/serverargs.json")
	if err != nil {
		t.Fatal(err)
	}
	var d struct {
		Cases []struct {
			Name       string                     `json:"name"`
			ModelFacts map[string]json.RawMessage `json:"model_facts"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(b, &d); err != nil {
		t.Fatal(err)
	}
	out := map[string]map[string]bool{}
	for _, c := range d.Cases {
		out[c.Name] = map[string]bool{}
		for k := range c.ModelFacts {
			out[c.Name][k] = true
		}
	}
	return out
}

// factDifferences names each recorded fact on which got and want differ, by its SGLang name.
func factDifferences(got, want config.ModelFacts, recorded map[string]bool) []string {
	// The oracle records an empty list for a checkpoint that lists no mixed-precision algorithms;
	// the lowering leaves it unset. Both state that there are none.
	if len(got.MixedPrecisionMoEQuantAlgos) == 0 && len(want.MixedPrecisionMoEQuantAlgos) == 0 {
		got.MixedPrecisionMoEQuantAlgos, want.MixedPrecisionMoEQuantAlgos = nil, nil
	}
	gv, wv := reflect.ValueOf(got), reflect.ValueOf(want)
	var out []string
	for i := 0; i < gv.NumField(); i++ {
		g, w := gv.Field(i).Interface(), wv.Field(i).Interface()
		tag := strings.Split(gv.Type().Field(i).Tag.Get("json"), ",")[0]
		if recorded[tag] && !reflect.DeepEqual(g, w) {
			out = append(out, fmt.Sprintf("%s: lowered %s, SGLang %s", tag, show(g), show(w)))
		}
	}
	return out
}

func show(v any) string {
	rv := reflect.ValueOf(v)
	if rv.Kind() == reflect.Pointer {
		if rv.IsNil() {
			return "None"
		}
		return fmt.Sprint(rv.Elem().Interface())
	}
	return fmt.Sprint(v)
}

func TestContract_EveryCheckpointSGLangReadLowersToSGLangsOwnFacts(t *testing.T) {
	answers := readAnswersByCase(t)
	recorded := recordedFacts(t)
	oracle := oracleCheckpoints(t)
	stated := statedQuantizations(t)
	compared, cases := 0, 0
	for _, name := range catalogModelNames(t) {
		ref, ok := catalogCheckpoint(t, name)
		if !ok {
			continue
		}
		ck, ok := oracle[ref]
		if !ok || len(ck.cases) == 0 {
			continue
		}
		got, err := ModelFactsOf(catalogGraph(t, name))
		if err != nil {
			var nl *NotLowered
			if !errors.As(err, &nl) {
				t.Errorf("%s: refused without a name: %v", name, err)
			}
			continue
		}
		compared++
		cases += len(ck.cases)
		for _, c := range ck.cases {
			want, ok := answers[c]
			if !ok {
				t.Fatalf("the oracle's answers have no case %s", c)
			}
			// ModelConfig.quantization is the checkpoint's method as the case's --quantization leaves it
			// (_verify_quantization): the lowering states the checkpoint's, the resolution applies the argument.
			// The case is compared as SGLang built it, with the argument it was given.
			gotCase := got
			q, err := config.ModelConfigQuantization(got, stated[c])
			if err != nil {
				t.Errorf("%s (oracle case %s): %v", name, c, err)
				continue
			}
			gotCase.ModelQuantization = q
			if d := factDifferences(gotCase, want, recorded[c]); len(d) > 0 {
				t.Errorf("%s (the checkpoint of oracle case %s): the lowering states facts SGLang does not derive from it:\n  %s",
					name, c, strings.Join(d, "\n  "))
			}
		}
	}
	if compared == 0 {
		t.Fatal("no catalog checkpoint is one the oracle read; the comparison is empty")
	}
	t.Logf("%d catalog checkpoints compared with %d oracle cases", compared, cases)
}

// sglangQuant is the part of a checkpoint's quantization that SGLang's ModelConfig derives from its
// config.json and the resolution reads: hf_config.quantization_config after _parse_quant_hf_config
// (configs/model_config.py:1994-2010@c4af57ff), which rewrites a ModelOpt block's quant_method from its
// quant_algo (_parse_modelopt_quant_config, :2107-2165), and the expert layers' algorithms of a ModelOpt
// MIXED_PRECISION block (_mixed_precision_moe_quant_algos, arg_groups/model_overrides/qwen3_moe.py:20-29).
type sglangQuant struct {
	method     *string
	blockSize  []int
	scaleFmt   *string
	expertAlgo []string
}

// vendorQuant reads sglangQuant from the catalog model's vendor config.json; ok is false for an entry
// that commits no config.json (its licence keeps the file out of the repository, model.yaml pins its hash).
func vendorQuant(t *testing.T, name string) (q sglangQuant, ok bool) {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(catalogModels, name, "config.json"))
	if errors.Is(err, os.ErrNotExist) {
		return q, false
	}
	if err != nil {
		t.Fatal(err)
	}
	var c struct {
		Quant      map[string]any `json:"quantization_config"`
		TextConfig struct {
			Quant map[string]any `json:"quantization_config"`
		} `json:"text_config"`
	}
	if err := json.Unmarshal(b, &c); err != nil {
		t.Fatalf("%s/config.json: %v", name, err)
	}
	cfg := c.Quant
	if cfg == nil {
		// A multimodal class's config carries its text model's quantization (KimiK25Config propagates
		// text_config's, configs/kimi_k25.py:158-159).
		cfg = c.TextConfig.Quant
	}
	if cfg == nil {
		return q, true
	}
	method, _ := cfg["quant_method"].(string)
	if _, stated := cfg["quant_method"]; !stated || method == "modelopt" {
		if m, block, fmt_ := modeloptMethod(cfg); m != "" {
			method = m
			if block != nil {
				cfg["weight_block_size"], cfg["scale_fmt"] = block, fmt_
			}
		}
	}
	if method != "" {
		q.method = &method
	}
	if bs, ok := cfg["weight_block_size"].([]any); ok {
		for _, v := range bs {
			q.blockSize = append(q.blockSize, int(v.(float64)))
		}
	}
	if s, ok := cfg["scale_fmt"].(string); ok {
		q.scaleFmt = &s
	}
	if layers, ok := cfg["quantized_layers"].(map[string]any); ok {
		set := map[string]bool{}
		for layer, info := range layers {
			if m, ok := info.(map[string]any); ok && strings.Contains(layer, ".experts") {
				a, _ := m["quant_algo"].(string)
				set[strings.ToUpper(a)] = true
			}
		}
		for a := range set {
			q.expertAlgo = append(q.expertAlgo, a)
		}
		sort.Strings(q.expertAlgo)
	}
	return q, true
}

// modeloptMethod is _parse_modelopt_quant_config's quant_method for a ModelOpt block, and the block
// size and scale format it sets for MXFP8 (configs/model_config.py:2107-2165@c4af57ff).
func modeloptMethod(cfg map[string]any) (method string, block []any, scaleFmt string) {
	q := cfg
	if inner, ok := q["quantization"].(map[string]any); ok {
		q = inner
		if nested, ok := q["quantization"].(map[string]any); ok {
			q = nested
		}
	}
	algo, _ := q["quant_algo"].(string)
	switch {
	case algo == "MIXED_PRECISION":
		layers, _ := q["quantized_layers"].(map[string]any)
		for _, info := range layers {
			if m, ok := info.(map[string]any); ok {
				a, _ := m["quant_algo"].(string)
				if u := strings.ToUpper(a); u == "NVFP4" || u == "W4A16_NVFP4" {
					return "modelopt_mixed", nil, ""
				}
			}
		}
		return "w4afp8", nil, ""
	case algo != "" && (strings.Contains(algo, "FP4") || strings.Contains(algo, "NVFP4")):
		return "modelopt_fp4", nil, ""
	case algo == "FP8":
		return "modelopt_fp8", nil, ""
	case algo == "MXFP8":
		group := 32.0
		if g, ok := q["group_size"].(float64); ok {
			group = g
		}
		return "mxfp8", []any{1.0, group}, "ue8m0"
	}
	return "", nil, ""
}

// For every catalog model the lowering accepts and whose vendor config.json the catalog commits, the
// quantization the lowering hands SGLang's resolution is SGLang's own reading of that config.json:
// the method, the block size, the scale format and the expert layers' algorithms. Changing only a
// checkpoint's quantization (int4, NVFP4, bf16, another block or scale) therefore changes the facts,
// or the model is refused by name; a table keyed by the architecture cannot answer for two
// checkpoints of one architecture that differ here.
func TestContract_EveryLoweredQuantizationIsSGLangsReadingOfTheVendorConfig(t *testing.T) {
	compared := 0
	for _, name := range catalogModelNames(t) {
		got, err := ModelFactsOf(catalogGraph(t, name))
		if err != nil {
			var nl *NotLowered
			if !errors.As(err, &nl) {
				t.Errorf("%s: refused without a name: %v", name, err)
			}
			continue
		}
		// is_kimi_k2_k25_thinking_int4 is a predicate on config.json's quantization block; an entry that
		// commits no config.json states no such block, so the lowering may not claim it.
		if int4, err := vendorfacts.KimiInt4(catalogModels, name); err != nil {
			t.Fatal(err)
		} else if got.IsKimiInt4 != int4 {
			t.Errorf("%s: is_kimi_k2_k25_thinking_int4: lowered %t, SGLang's predicate on the vendor config.json %t", name, got.IsKimiInt4, int4)
		}
		want, ok := vendorQuant(t, name)
		if !ok {
			continue
		}
		compared++
		var d []string
		if show(got.QuantMethod) != show(want.method) {
			d = append(d, fmt.Sprintf("quant_method: lowered %s, SGLang %s", show(got.QuantMethod), show(want.method)))
		}
		if fmt.Sprint(got.QuantWeightBlockSize) != fmt.Sprint(want.blockSize) {
			d = append(d, fmt.Sprintf("quant_weight_block_size: lowered %v, SGLang %v", got.QuantWeightBlockSize, want.blockSize))
		}
		if show(got.QuantScaleFmt) != show(want.scaleFmt) {
			d = append(d, fmt.Sprintf("quant_scale_fmt: lowered %s, SGLang %s", show(got.QuantScaleFmt), show(want.scaleFmt)))
		}
		if fmt.Sprint(got.MixedPrecisionMoEQuantAlgos) != fmt.Sprint(want.expertAlgo) && (len(got.MixedPrecisionMoEQuantAlgos) != 0 || len(want.expertAlgo) != 0) {
			d = append(d, fmt.Sprintf("mixed_precision_moe_quant_algos: lowered %v, SGLang %v", got.MixedPrecisionMoEQuantAlgos, want.expertAlgo))
		}
		if len(d) > 0 {
			t.Errorf("%s: the lowering's quantization is not SGLang's reading of the vendor config.json:\n  %s", name, strings.Join(d, "\n  "))
		}
	}
	if compared == 0 {
		t.Fatal("no lowered catalog model commits its vendor config.json; the comparison is empty")
	}
	t.Logf("%d lowered catalog models compared with their vendor config.json", compared)
}

// For every catalog model the lowering accepts, keeping the architecture and every layer and changing
// only the checkpoint's quantization (its stored weight format, its declared method and its block
// scale) either changes the facts handed to SGLang's resolution or is refused by name. No two
// quantizations of one architecture read the same: a fact keyed by the architecture would.
func TestContract_ChangingOnlyTheQuantizationChangesTheFactsOrIsRefused(t *testing.T) {
	type quant struct {
		dtype  model.DType
		method string
		scale  *model.WeightScale
	}
	variants := []quant{
		{model.DTypeBF16, "", nil},
		{model.DTypeFP8, "fp8", &model.WeightScale{Elements: 128 * 128, Bytes: 4}},
		{model.DTypeFP8, "fp8", &model.WeightScale{Elements: 32, Bytes: 1}},
		{model.DTypeINT4, "compressed-tensors", &model.WeightScale{Elements: 32, Bytes: 2}},
		{model.DTypeINT4, "compressed-tensors", &model.WeightScale{Elements: 128, Bytes: 2}},
		{model.DTypeBF16, "modelopt", nil},
	}
	same := func(a, b quant) bool {
		return a.dtype == b.dtype && a.method == b.method && reflect.DeepEqual(a.scale, b.scale)
	}
	checked := 0
	for _, name := range catalogModelNames(t) {
		g := catalogGraph(t, name)
		base, err := ModelFactsOf(g)
		if err != nil {
			continue
		}
		orig := quant{g.Global.WeightDType, g.Global.QuantMethod, g.Global.WeightScale}
		for _, v := range variants {
			if same(v, orig) {
				continue
			}
			if orig.scale == nil && v.dtype == orig.dtype && v.method == orig.method {
				// The graph states its scales on the nodes that hold them (an architecture whose
				// checkpoint scales its own blocks), so a global scale restates them rather than
				// changing the quantization.
				continue
			}
			if orig.method == "modelopt_mixed" && v.method == "modelopt" && v.dtype == orig.dtype {
				// A ModelOpt block over nodes stored in both NVFP4 and FP8 is MIXED_PRECISION whichever of
				// the two names it states: _parse_modelopt_quant_config reads both as modelopt_mixed
				// (configs/model_config.py:2126-2135@c4af57ff), so the quantization has not changed.
				continue
			}
			h := catalogGraph(t, name)
			h.Global.WeightDType, h.Global.QuantMethod, h.Global.WeightScale = v.dtype, v.method, v.scale
			got, err := ModelFactsOf(h)
			checked++
			if err != nil {
				var nl *NotLowered
				if !errors.As(err, &nl) {
					t.Errorf("%s as %s/%s: refused without a name: %v", name, v.dtype, v.method, err)
				}
				continue
			}
			if reflect.DeepEqual(got, base) {
				t.Errorf("%s: its quantization changed from %s/%s/%v to %s/%s/%v, and the facts handed to SGLang did not",
					name, orig.dtype, orig.method, orig.scale, v.dtype, v.method, v.scale)
			}
		}
	}
	if checked == 0 {
		t.Fatal("no lowered catalog model to vary")
	}
}

// statedQuantizations is, by oracle case, the --quantization the case's server arguments state, if any.
func statedQuantizations(t *testing.T) map[string]*string {
	t.Helper()
	b, err := testgz.ReadFile("../config/testdata/serverargs.json")
	if err != nil {
		t.Fatal(err)
	}
	var d struct {
		Cases []struct {
			Name string `json:"name"`
			Args struct {
				Quantization *string `json:"quantization"`
			} `json:"args"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(b, &d); err != nil {
		t.Fatal(err)
	}
	out := map[string]*string{}
	for _, c := range d.Cases {
		out[c.Name] = c.Args.Quantization
	}
	return out
}
