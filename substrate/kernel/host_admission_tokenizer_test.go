package latencykernel

import (
	"math"
	"testing"
	"time"

	"github.com/inference-sim/inference-sim/substrate/load"
)

// A prompt's admission is the frontend's tokenization of it, and the pinned vLLM runs that on one
// renderer thread (config/model.py:435, renderers/base.py:150-162), so its cost per prompt token
// is the tokenizer's own rate. The registry carries the rate measured per tokenizer for the four
// model families InferenceX serves under it, and an 8k-token prompt's admission grows at that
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
