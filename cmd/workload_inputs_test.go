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
		{"think time in an open-loop run", []string{"--rate", "8", "--think-time-ms", "5000"}, []string{"--think-time-ms", "open-loop", "ignored"}},
		{"think time beside a preset", []string{"--workload", "chatbot", "--rate", "5", "--think-time-ms", "5000"}, []string{"--think-time-ms", "open-loop", "ignored"}},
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
		"closed loop with think time":   {"--concurrency", "4", "--think-time-ms", "50"},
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

// SIM-20: an engine setting the scenario leaves unset takes the upstream's default, as the
// upstream would, and the Result records the value with that source.
func TestWorkloadInputs_AnUnsetEngineFieldTakesTheUpstreamsDefaultAndSaysSo(t *testing.T) {
	out, stderr, err := runKernelCLI(t, "run", "--scenario", kernelTestScenario, "--num-requests", "20", "--rate", "5")
	if err != nil {
		t.Fatalf("%v\n%s", err, lastLines(stderr, 3))
	}
	r := parseResult(t, out)
	if len(r.Resolutions) == 0 {
		t.Fatal("non-vacuity: the run has no engine resolutions")
	}
	byField := map[string]result.ResolvedInput{}
	for _, in := range r.Input.Resolved {
		byField[in.Field] = in
	}
	n := 0
	for _, res := range r.Resolutions {
		if res.Host != "" {
			continue // the scenario stated it
		}
		field := "scenario.engine." + res.Setting
		if res.Pool != "" {
			field = "scenario.pools." + res.Pool + ".engine." + res.Setting
		}
		got, ok := byField[field]
		if !ok || got.Value != res.Engine || got.Source.Kind != result.SourceUpstreamDefault || got.Source.Field != "engine."+res.Setting {
			t.Errorf("%s: recorded %+v (present %v), want the engine's value %q from the upstream's default", field, got, ok, res.Engine)
		}
		n++
	}
	if n == 0 {
		t.Fatal("non-vacuity: no resolution was the engine's own choice")
	}
}

// SIM-20: a field of the workload document that BLIS owns (lengths, arrival, how many requests
// arrive) has no built-in value. Each, left out of an otherwise valid specification, is refused
// naming the field.
func TestWorkloadInputs_AFieldTheWorkloadOwnsHasNoBuiltInValue(t *testing.T) {
	const full = "version: \"2\"\nseed: 9\naggregate_rate: 10\nnum_requests: 20\nclients:\n" +
		"  - id: c\n    slo_class: standard\n    rate_fraction: 1\n    arrival: {process: poisson}\n" +
		"    input_distribution: {type: constant, params: {value: 128}}\n" +
		"    output_distribution: {type: constant, params: {value: 16}}\n"
	run := func(t *testing.T, doc string) (string, error) {
		t.Helper()
		p := filepath.Join(t.TempDir(), "spec.yaml")
		if err := os.WriteFile(p, []byte(doc), 0o644); err != nil {
			t.Fatal(err)
		}
		_, stderr, err := runKernelCLI(t, "run", "--scenario", kernelTestScenario, "--workload-spec", p)
		return stderr, err
	}
	if _, err := run(t, full); err != nil {
		t.Fatalf("the complete specification is refused: %v", err)
	}
	for _, tc := range []struct{ omit, want string }{
		{"    input_distribution: {type: constant, params: {value: 128}}\n", "input_distribution"},
		{"    output_distribution: {type: constant, params: {value: 16}}\n", "output_distribution"},
		{"    arrival: {process: poisson}\n", "arrival process"},
		{"aggregate_rate: 10\n", "aggregate_rate"},
		{"num_requests: 20\n", "num_requests"},
		{"    rate_fraction: 1\n", "rate_fraction"},
	} {
		stderr, err := run(t, strings.Replace(full, tc.omit, "", 1))
		if err == nil || !strings.Contains(stderr, tc.want) {
			t.Errorf("leaving out %q: want a refusal naming %q, got %v\n%s", strings.TrimSpace(tc.omit), tc.want, err, lastLines(stderr, 2))
		}
	}
}
