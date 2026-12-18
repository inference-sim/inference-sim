package latencykernel

import (
	"encoding/json"
	"math"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// A prompt's admission is the frontend's tokenization of it, so its cost per prompt token is the
// tokenizer's own rate. The registry carries the rate timed per tokenizer for the four model
// families InferenceX serves, and an 8k-token prompt's admission grows at that
// rate: the measured rates differ by model (Kimi's tiktoken class is about 2.5 times faster than
// MiniMax's byte-pair encoder), so the slope must too.
func TestAdmissionOfALongPromptTakesTheModelsMeasuredTokenizerRate(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		model, chip, par string
		usPerToken       float64
	}{
		{"minimax-m2.5", "b200", "tp: 2, pp: 1, dp: 1", 1.44},
		{"minimax-m3", "b200", "tp: 4, pp: 1, dp: 1", 1.28},
		{"gpt-oss-120b", "b200", "tp: 2, pp: 1, dp: 1", 1.17},
		{"kimi-k2.5", "b200", "tp: 8, pp: 1, dp: 1", 0.53},
	}
	for _, c := range cases {
		t.Run(c.model, func(t *testing.T) {
			k := mustKernel(t, planCase(t, d, c.model, c.chip, 1, c.par, nil))
			grown := k.AdmissionOverhead(8192) - k.AdmissionOverhead(1024)
			want := time.Duration(c.usPerToken * float64(8192-1024) * float64(time.Microsecond))
			if math.Abs(float64(grown-want)) > 0.02*float64(want) {
				t.Errorf("admission of 8192 tokens costs %v more than of 1024; the %s tokenizer's measured %.2f us/token gives %v",
					grown, c.model, c.usPerToken, want)
			}
		})
	}
}

// A model with no measured tokenizer rate keeps the generic one.
func TestAdmissionOfAnUnmeasuredModelKeepsTheGenericRate(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	k := mustKernel(t, planCase(t, d, "llama-3.1-70b-instruct", "h100", 1, "tp: 4, pp: 1, dp: 1", nil))
	grown := k.AdmissionOverhead(8192) - k.AdmissionOverhead(1024)
	perToken := 0.35
	want := time.Duration(perToken * float64(8192-1024) * float64(time.Microsecond))
	if math.Abs(float64(grown-want)) > 0.02*float64(want) {
		t.Errorf("admission grows by %v over 7168 tokens, want the generic 0.35 us/token = %v", grown, want)
	}
}

// The rate belongs to the tokenizer, not to the catalog's name for the model (design 9, X3): the same
// checkpoint entered under another name admits a long prompt at the same rate, and the same graph with
// no tokenizer pinned keeps the generic rate.
func TestTheTokenizerRateFollowsTheTokenizerNotTheModelName(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	in := planCase(t, d, "minimax-m2.5", "b200", 1, "tp: 2, pp: 1, dp: 1", nil)
	grown := func(in Inputs) time.Duration {
		k := mustKernel(t, in)
		return k.AdmissionOverhead(8192) - k.AdmissionOverhead(1024)
	}
	base := grown(in)
	renamed := in
	g := *in.Model
	g.Name = "a-renamed-checkpoint"
	renamed.Model = &g
	if got := grown(renamed); got != base {
		t.Errorf("the renamed checkpoint's 8k admission grows by %v, the named one's by %v: the name must not choose the rate", got, base)
	}
	unpinned := renamed
	unpinned.Tokenizer = ""
	generic := 0.35
	want := time.Duration(generic * float64(8192-1024) * float64(time.Microsecond))
	if got := grown(unpinned); math.Abs(float64(got-want)) > 0.02*float64(want) {
		t.Errorf("with no tokenizer pinned the admission grows by %v, want the generic 0.35 us/token = %v", got, want)
	}
}

// DeepSeek-V4.1-Flash's admission (no fixed per-request part, 2.67 us per prompt token) is its
// tokenizer's, like the four above: the same checkpoint entered under another name admits a prompt of
// any length at the same cost, not at the part-wide per-request cost and the generic per-token rate.
func TestDeepSeekV41AdmissionFollowsItsTokenizerNotItsName(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	in := planCase(t, d, "deepseek-v4.1-flash", "h200", 1, "tp: 8, pp: 1, dp: 1", nil)
	named := mustKernel(t, in)
	renamed := in
	g := *in.Model
	g.Name = "a-renamed-checkpoint"
	renamed.Model = &g
	other := mustKernel(t, renamed)
	for _, n := range []int{1024, 8192} {
		if a, b := other.AdmissionOverhead(n), named.AdmissionOverhead(n); a != b {
			t.Errorf("a %d-token prompt of the renamed checkpoint admits in %v, of the named one in %v: the name must not choose the cost", n, a, b)
		}
	}
	grown := named.AdmissionOverhead(8192) - named.AdmissionOverhead(1024)
	rate := 2.67
	want := time.Duration(rate * float64(8192-1024) * float64(time.Microsecond))
	if math.Abs(float64(grown-want)) > 0.02*float64(want) {
		t.Errorf("admission of 8192 tokens costs %v more than of 1024, want the measured 2.67 us/token = %v", grown, want)
	}
}

// The provenance of a tokenizer's own rate says so: its scope names the tokenizer, so a reader can
// tell it from the part-wide entry it displaces.
func TestTheProvenanceOfATokenizerRateNamesTheTokenizer(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	k := mustKernel(t, planCase(t, d, "deepseek-v4.1-flash", "h200", 1, "tp: 8, pp: 1, dp: 1", nil))
	for _, o := range k.Provenance() {
		if o.Name == "host_admission_per_token" {
			if want := "hardware: h200, tokenizer: c90dfa01249d"; !strings.HasPrefix(o.Scope, want) {
				t.Errorf("host_admission_per_token provenance scope = %q, want it to start %q", o.Scope, want)
			}
			return
		}
	}
	t.Fatal("no host_admission_per_token in the provenance")
}

// Ergo's admission on GB200 is its tokenizer's measured render rate, 0.79 us per prompt token
// (the serving engine's render timer on the Grace hosts), not the generic 0.35: the catalog pins
// Ergo's tokenizer.json, and the registry's measured entry is keyed by its SHA-256 on GB200 and
// Grace, for the code of the engine it was measured on. A part the measurement does not cover
// keeps the generic rate.
func TestErgoAdmissionOnGB200IsItsMeasuredRenderRate(t *testing.T) {
	d, err := load.Embedded()
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile("../registry/inputs/engine_code_ids.json")
	if err != nil {
		t.Fatal(err)
	}
	var ids struct {
		Engines map[string]struct{ Host string } `json:"engines"`
	}
	if err := json.Unmarshal(raw, &ids); err != nil {
		t.Fatal(err)
	}
	measuredOn := ids.Engines["vllm"].Host
	if measuredOn == "" {
		t.Fatal("no host CodeID for the measured engine in engine_code_ids.json")
	}
	cases := []struct {
		chip, par  string
		usPerToken float64
		method     string
	}{
		{"gb200-nvl72", "tp: 4, pp: 1, dp: 2, enable_expert_parallel: true", 0.79, "measured"},
		{"b200", "tp: 8, pp: 1, dp: 1", 0.35, "assumed"},
	}
	for _, c := range cases {
		t.Run(c.chip, func(t *testing.T) {
			nodes := 1
			if c.chip == "gb200-nvl72" {
				nodes = 2
			}
			k := mustKernel(t, planCase(t, d, "ergo", c.chip, nodes, c.par,
				func(l *plan.Lowered) { l.Plan.Host.CodeID = measuredOn }))
			grown := k.AdmissionOverhead(100_000) - k.AdmissionOverhead(10_000)
			want := time.Duration(c.usPerToken * 90_000 * float64(time.Microsecond))
			if math.Abs(float64(grown-want)) > 0.02*float64(want) {
				t.Errorf("Ergo on %s: admission of 100k tokens costs %v more than of 10k, want %.2f us/token = %v",
					c.chip, grown, c.usPerToken, want)
			}
			found := false
			for _, o := range k.Provenance() {
				if o.Name == "host_admission_per_token" {
					found = true
					if o.Method != c.method {
						t.Errorf("Ergo on %s: host_admission_per_token method %q, want %q (scope %q)",
							c.chip, o.Method, c.method, o.Scope)
					}
				}
			}
			if !found {
				t.Errorf("Ergo on %s: no host_admission_per_token in the provenance", c.chip)
			}
		})
	}
}
