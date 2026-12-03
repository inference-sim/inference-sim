package cmd

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
)

// SIM-19, the user report behind issue #1602: an output-length option beside a workload that
// states the lengths used to be ignored without a word, so the run simulated lengths other than
// the ones asked for. Each such combination is refused, naming the option and the workload that
// owns the field.
func TestWorkloadInputs_AnOptionThatWouldBeIgnoredIsRefusedByName(t *testing.T) {
	spec := filepath.Join(t.TempDir(), "spec.yaml")
	body := "version: \"2\"\nseed: 9\naggregate_rate: 10\nnum_requests: 20\nclients:\n" + capClient("c", "standard", 1, 128, 16, "")
	if err := os.WriteFile(spec, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name  string
		args  []string
		wants []string
	}{
		{"output length beside a spec", []string{"--workload-spec", spec, "--output-tokens", "64"}, []string{"--output-tokens", "--workload-spec", "one home"}},
		{"several, all named", []string{"--workload-spec", spec, "--output-tokens", "64", "--prompt-tokens", "8", "--rate", "5"},
			[]string{"--output-tokens", "--prompt-tokens", "--rate"}},
		{"a preset beside a spec", []string{"--workload-spec", spec, "--workload", "chatbot"}, []string{"--workload chatbot", "--workload-spec", "one home"}},
		{"a preset and a length", []string{"--workload", "chatbot", "--output-tokens", "64"}, []string{"--output-tokens", "chatbot", "ignored"}},
		{"a preset in closed loop", []string{"--workload", "chatbot", "--concurrency", "4"}, []string{"--workload chatbot", "--concurrency", "ignored"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, stderr, err := runKernelCLI(t, append([]string{"run", "--scenario", kernelTestScenario, "--num-requests", "20"}, tc.args...)...)
			if err == nil {
				t.Fatal("accepted")
			}
			for _, w := range tc.wants {
				if !strings.Contains(stderr, w) {
					t.Errorf("the refusal does not say %q:\n%s", w, lastLines(stderr, 4))
				}
			}
		})
	}
}

// The closest runs that do not trigger a refusal run: the same options with no workload that
// owns them.
func TestWorkloadInputs_TheClosestRunsAreAccepted(t *testing.T) {
	for name, args := range map[string][]string{
		"lengths in the distribution":   {"--output-tokens", "32", "--prompt-tokens", "64", "--prompt-tokens-stdev", "0", "--prompt-tokens-min", "64", "--prompt-tokens-max", "64"},
		"a preset with its open fields": {"--workload", "chatbot", "--rate", "5"},
		"closed loop with lengths":      {"--concurrency", "4", "--output-tokens", "32", "--output-tokens-stdev", "0", "--output-tokens-min", "32", "--output-tokens-max", "32"},
	} {
		if _, stderr, err := runKernelCLI(t, append([]string{"run", "--scenario", kernelTestScenario, "--num-requests", "20"}, args...)...); err != nil {
			t.Errorf("%s: %v\n%s", name, err, lastLines(stderr, 3))
		}
	}
}

// SIM-20: the Result records each resolved workload input with the place its value came from:
// the option that stated it, the preset that fixed it, the workload that stated it, or, where
// nothing stated it, the option's own built-in value, named as such.
func TestWorkloadInputs_EachResolvedInputNamesItsSource(t *testing.T) {
	sources := func(t *testing.T, args ...string) map[string]result.InputSource {
		t.Helper()
		out, stderr, err := runKernelCLI(t, append([]string{"run", "--scenario", kernelTestScenario}, args...)...)
		if err != nil {
			t.Fatalf("%v\n%s", err, lastLines(stderr, 3))
		}
		m := map[string]result.InputSource{}
		for _, in := range parseResult(t, out).Input.Resolved {
			m[in.Field+"="+in.Value] = in.Source
		}
		return m
	}
	expect := func(t *testing.T, got map[string]result.InputSource, fieldValue string, want result.InputSource) {
		t.Helper()
		if g, ok := got[fieldValue]; !ok || g != want {
			t.Errorf("%s: source %+v (recorded: %v), want %+v", fieldValue, g, ok, want)
		}
	}
	cl := func(flag string) result.InputSource {
		return result.InputSource{Kind: result.SourceCommandLine, Flag: flag}
	}
	fd := func(flag string) result.InputSource {
		return result.InputSource{Kind: result.SourceFlagDefault, Flag: flag}
	}

	t.Run("distribution", func(t *testing.T) {
		got := sources(t, "--num-requests", "20", "--rate", "5", "--output-tokens", "32", "--output-tokens-stdev", "0", "--output-tokens-min", "32", "--output-tokens-max", "32")
		expect(t, got, "workload.rate=5", cl("rate"))
		expect(t, got, "workload.num_requests=20", cl("num-requests"))
		expect(t, got, "workload.output.tokens=32", cl("output-tokens"))
		// The prompt lengths were not stated: the option's built-in values apply, and say so.
		expect(t, got, "workload.prompt.tokens=512", fd("prompt-tokens"))
		expect(t, got, "workload.prompt.tokens_max=7000", fd("prompt-tokens-max"))
	})
	t.Run("preset", func(t *testing.T) {
		got := sources(t, "--num-requests", "20", "--workload", "chatbot", "--rate", "5")
		preset := result.InputSource{Kind: result.SourcePreset, Preset: "chatbot"}
		expect(t, got, "workload.prompt.tokens=256", preset)
		expect(t, got, "workload.output.tokens_max=1024", preset)
		expect(t, got, "workload.preset=chatbot", cl("workload"))
		expect(t, got, "workload.rate=5", cl("rate"))
	})
	t.Run("workload spec", func(t *testing.T) {
		spec := filepath.Join(t.TempDir(), "spec.yaml")
		body := "version: \"2\"\nseed: 9\naggregate_rate: 10\nnum_requests: 20\nclients:\n" + capClient("c", "standard", 1, 128, 16, "")
		if err := os.WriteFile(spec, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		got := sources(t, "--workload-spec", spec)
		doc := func(f string) result.InputSource {
			return result.InputSource{Kind: result.SourceDocument, Document: "workload", Field: f}
		}
		expect(t, got, "workload.aggregate_rate=10", doc("aggregate_rate"))
		expect(t, got, "workload.num_requests=20", doc("num_requests"))
	})
}
