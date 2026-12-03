package cmd

// What arrives, as a run resolved it (design SIM-19, SIM-20, D8). The workload is the one home of
// request counts, lengths and arrival. A run states it as a workload specification
// (--workload-spec), a catalog preset (--workload <name>) with the fields the preset leaves open,
// or the length and rate options of the `distribution` workload. This file records each resolved
// workload input with its source, and refuses the combinations in which a value was stated
// beside the document that owns it and was silently ignored.

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"

	"github.com/inference-sim/inference-sim/sim/workload"
)

// workloadResolved is the run's resolved workload inputs, set by the run command once its
// workload is built and appended to input.resolved. Nil for a command that resolves none.
var workloadResolved []result.ResolvedInput

// lengthFlags are the options that state a request length or a shared prefix: what a workload
// specification states for each client, and what a preset states for its shape.
var lengthFlags = []string{"prompt-tokens", "prompt-tokens-stdev", "prompt-tokens-min", "prompt-tokens-max",
	"output-tokens", "output-tokens-stdev", "output-tokens-min", "output-tokens-max", "prefix-tokens"}

// refuseSilentWorkloadFlags refuses a run that states, by option, a workload input the workload it
// named does not read. Each such option used to be ignored without a word, so the run simulated
// lengths or arrivals other than the ones asked for. The message names the option, the workload
// that owns the field and what to change.
func refuseSilentWorkloadFlags(cmd *cobra.Command) {
	given := func(names ...string) []string {
		var out []string
		for _, n := range names {
			if cmd.Flags().Changed(n) {
				out = append(out, "--"+n)
			}
		}
		return out
	}
	// Think time is read by the closed-loop (--concurrency) synthesis alone. An open-loop run, a
	// preset or a distribution run never reads it, yet the Result would record it as applied.
	if workloadSpecPath == "" && concurrency == 0 && cmd.Flags().Changed("think-time-ms") {
		logrus.Fatalf("--think-time-ms states the pause between a user's response and its next request, and this run is open-loop " +
			"(--rate, no --concurrency): no user waits, so the option would be ignored. Remove --think-time-ms, or run closed-loop with --concurrency")
	}
	switch {
	case workloadSpecPath != "":
		// A specification states each client's lengths, arrival and think time; --num-requests,
		// --timeout and --seed still override it until the options leave the command line.
		if g := given(append([]string{"rate", "think-time-ms"}, lengthFlags...)...); len(g) > 0 {
			logrus.Fatalf("%s state%s what arrives, and --workload-spec %s states it too (each client's arrival, lengths and think time): "+
				"a workload field has one home, the workload document (SIM-19), and the option would be ignored. Remove %s, or state the value in the workload spec",
				strings.Join(g, ", "), plural(len(g)), workloadSpecPath, strings.Join(g, ", "))
		}
		if cmd.Flags().Changed("workload") {
			logrus.Fatalf("--workload %s and --workload-spec %s both name the workload: it has one home; remove one", workloadType, workloadSpecPath)
		}
	case concurrency > 0 && cmd.Flags().Changed("workload") && workloadType != "distribution":
		logrus.Fatalf("--workload %s names a catalog preset, and --concurrency asks for closed-loop users whose lengths come from the length options: "+
			"the preset would be ignored. State the lengths with --prompt-tokens and --output-tokens, or run the preset open-loop with --rate", workloadType)
	case workloadType != "distribution":
		if g := given(lengthFlags...); len(g) > 0 {
			logrus.Fatalf("%s state%s request lengths, and --workload %s fixes them (a catalog preset fixes its shape and leaves open the rate and the request count): "+
				"the option would be ignored. Remove %s, or use --workload distribution to state the lengths", strings.Join(g, ", "), plural(len(g)), workloadType, strings.Join(g, ", "))
		}
	}
}

func plural(n int) string {
	if n == 1 {
		return "s"
	}
	return ""
}

// recordWorkloadInputs records the run's resolved workload inputs with their sources. spec is
// the specification the run generates from, maxRequests the request count it was given, and
// preset the catalog preset's name, or "" for none.
func recordWorkloadInputs(cmd *cobra.Command, spec *workload.WorkloadSpec, maxRequests int64, preset *presetWorkload) {
	workloadResolved = nil
	add := func(field, value string, src result.InputSource) {
		workloadResolved = append(workloadResolved, result.ResolvedInput{Field: "workload." + field, Value: value, Source: src})
	}
	given := func(flag string) bool { return cmd.Flags().Changed(flag) }
	// flagOr is the source of an option's value: the command line when given, else the option's
	// own built-in value, which no schema names (SIM-20).
	flagOr := func(flag string) result.InputSource {
		if given(flag) {
			return result.InputSource{Kind: result.SourceCommandLine, Flag: flag}
		}
		return result.InputSource{Kind: result.SourceFlagDefault, Flag: flag}
	}
	inDoc := func(field string) result.InputSource {
		return result.InputSource{Kind: result.SourceDocument, Document: "workload", Field: field}
	}
	num := func(v int) string { return strconv.Itoa(v) }

	switch {
	case workloadSpecPath != "":
		d, err := fileDigest(workloadSpecPath)
		if err != nil {
			logrus.Fatalf("--workload-spec %s: %v", workloadSpecPath, err)
		}
		add("spec", "sha256:"+d, result.InputSource{Kind: result.SourceCommandLine, Flag: "workload-spec"})
		if spec.AggregateRate > 0 {
			add("aggregate_rate", strconv.FormatFloat(spec.AggregateRate, 'g', -1, 64), inDoc("aggregate_rate"))
		}
	case concurrency > 0:
		add("concurrency", num(concurrency), result.InputSource{Kind: result.SourceCommandLine, Flag: "concurrency"})
		add("think_time_ms", num(thinkTimeMs), flagOr("think-time-ms"))
		addLengths(add, flagOr)
	case workloadType == "distribution":
		add("preset", "distribution", flagOr("workload"))
		add("rate", strconv.FormatFloat(rate, 'g', -1, 64), flagOr("rate"))
		addLengths(add, flagOr)
	default:
		src := result.InputSource{Kind: result.SourcePreset, Preset: workloadType}
		add("preset", workloadType, result.InputSource{Kind: result.SourceCommandLine, Flag: "workload"})
		add("rate", strconv.FormatFloat(rate, 'g', -1, 64), flagOr("rate"))
		if preset != nil {
			c := preset.toPresetConfig()
			add("prefix_tokens", num(c.PrefixTokens), src)
			add("prompt.tokens", num(c.PromptTokensMean), src)
			add("prompt.tokens_stdev", num(c.PromptTokensStdev), src)
			add("prompt.tokens_min", num(c.PromptTokensMin), src)
			add("prompt.tokens_max", num(c.PromptTokensMax), src)
			add("output.tokens", num(c.OutputTokensMean), src)
			add("output.tokens_stdev", num(c.OutputTokensStdev), src)
			add("output.tokens_min", num(c.OutputTokensMin), src)
			add("output.tokens_max", num(c.OutputTokensMax), src)
		}
	}

	// The request count: the option when given, else the workload's own, else the option's
	// built-in value (a closed-loop run states none and is bounded by a horizon).
	switch {
	case given("num-requests"):
		add("num_requests", strconv.FormatInt(maxRequests, 10), result.InputSource{Kind: result.SourceCommandLine, Flag: "num-requests"})
	case workloadSpecPath != "" && spec.NumRequests > 0:
		add("num_requests", strconv.FormatInt(maxRequests, 10), inDoc("num_requests"))
	case workloadSpecPath != "" && len(spec.Phases) > 0:
		add("num_requests", strconv.FormatInt(maxRequests, 10), inDoc("phases"))
	case concurrency > 0:
		add("num_requests", strconv.FormatInt(maxRequests, 10), result.InputSource{Kind: result.SourceFlagDefault, Flag: "num-requests"})
	default:
		add("num_requests", strconv.FormatInt(maxRequests, 10), flagOr("num-requests"))
	}
	if workloadSpecPath == "" || given("timeout") {
		add("timeout_s", num(requestTimeoutSecs), flagOr("timeout"))
	}
	sort.Slice(workloadResolved, func(i, j int) bool { return workloadResolved[i].Field < workloadResolved[j].Field })
}

// addLengths records the length options of a synthesized workload.
func addLengths(add func(field, value string, src result.InputSource), flagOr func(string) result.InputSource) {
	for _, l := range []struct {
		field, flag string
		v           int
	}{
		{"prefix_tokens", "prefix-tokens", prefixTokens},
		{"prompt.tokens", "prompt-tokens", promptTokensMean}, {"prompt.tokens_stdev", "prompt-tokens-stdev", promptTokensStdev},
		{"prompt.tokens_min", "prompt-tokens-min", promptTokensMin}, {"prompt.tokens_max", "prompt-tokens-max", promptTokensMax},
		{"output.tokens", "output-tokens", outputTokensMean}, {"output.tokens_stdev", "output-tokens-stdev", outputTokensStdev},
		{"output.tokens_min", "output-tokens-min", outputTokensMin}, {"output.tokens_max", "output-tokens-max", outputTokensMax},
	} {
		add(l.field, fmt.Sprint(l.v), flagOr(l.flag))
	}
}
