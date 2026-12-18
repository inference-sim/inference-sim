package cmd

// The workload source of an inference command (design SIM-24, SIM-25). A workload source is what
// the workload says arrives, of one of three kinds: generated clients, the records of a trace, or
// an agentic corpus. One resolver finds the source a command was given and refuses, by one cause
// for every command, an input that names no source, names two, or names a kind the command does
// not accept. The loaders of each kind are shared too: a command builds what arrives from the
// resolved source and holds no reader of its own.

import (
	"fmt"
	"os"
	"strings"

	"github.com/spf13/cobra"
	"gopkg.in/yaml.v3"
)

// workloadSourceKind is the kind of a workload source.
type workloadSourceKind string

const (
	sourceGenerated workloadSourceKind = "generated"
	sourceTrace     workloadSourceKind = "trace"
	sourceAgentic   workloadSourceKind = "agentic"
)

// acceptedSources lists, for each inference command, the kinds of source it accepts (the table of
// design §5: run takes generated clients, replay a trace or an agentic corpus).
var acceptedSources = map[string][]workloadSourceKind{
	"run":      {sourceGenerated},
	"replay":   {sourceTrace, sourceAgentic},
	"estimate": {sourceGenerated, sourceTrace, sourceAgentic},
}

// namedSource is one source an input names, with the options that name it.
type namedSource struct {
	kind  workloadSourceKind
	given []string
}

// errNoSource and errTwoSources are the causes of SIM-24's two refusals of a workload input as such,
// the same for every command.
var (
	errNoSource   = fmt.Errorf("the workload names no source")
	errTwoSources = fmt.Errorf("the workload names more than one source")
)

// resolveWorkloadSource returns the kind of source the command's workload options name. It refuses
// an input that names none or more than one, and a kind the command does not accept, naming the
// kind, the command and the commands that accept it.
func resolveWorkloadSource(cmd *cobra.Command, command string) (workloadSourceKind, error) {
	named := namedSources(cmd, command)
	switch len(named) {
	case 0:
		return "", fmt.Errorf("%w: state one, a trace (--trace-header and --trace-data), an agentic corpus "+
			"(--agentic-scenario or a replay --workload-spec) or generated clients (--workload, --workload-spec, --rate or --concurrency)", errNoSource)
	case 1:
	default:
		var parts []string
		for _, n := range named {
			parts = append(parts, fmt.Sprintf("%s (%s)", n.kind, strings.Join(n.given, ", ")))
		}
		return "", fmt.Errorf("%w: %s. State one source: export the generated clients as a trace and join its records "+
			"with the trace's, or run the workloads apart", errTwoSources, strings.Join(parts, " and "))
	}
	k := named[0].kind
	for _, a := range acceptedSources[command] {
		if a == k {
			return k, nil
		}
	}
	return "", fmt.Errorf("blis %s does not accept a workload source of kind %s (%s): %s accept%s it",
		command, k, strings.Join(named[0].given, ", "), strings.Join(commandsAccepting(k), " and "), plural(len(commandsAccepting(k))))
}

// commandsAccepting names the commands that accept kind k, in a fixed order.
func commandsAccepting(k workloadSourceKind) []string {
	var out []string
	for _, c := range []string{"run", "replay", "estimate"} {
		for _, a := range acceptedSources[c] {
			if a == k {
				out = append(out, "blis "+c)
			}
		}
	}
	return out
}

// namedSources lists the sources the command's options name, in the order generated, trace,
// agentic. A command names only what its options can state: a trace's options exist on replay
// alone, and run's workload is generated even when no option is given (the distribution workload
// is its preset until SIM-20 removes it).
func namedSources(cmd *cobra.Command, command string) []namedSource {
	changed := func(names ...string) []string {
		var out []string
		for _, n := range names {
			if f := cmd.Flags().Lookup(n); f != nil && f.Changed {
				out = append(out, "--"+n)
			}
		}
		return out
	}
	var out []namedSource
	add := func(k workloadSourceKind, given []string) {
		if len(given) > 0 {
			out = append(out, namedSource{kind: k, given: given})
		}
	}
	switch command {
	case "estimate":
		// estimate takes run's generated clients, replay's trace and replay's agentic corpus. Its one
		// --workload-spec is a generated specification, or an agentic descriptor when the document is
		// one; its --concurrency is the generated clients', or the agentic replay's lanes.
		add(sourceTrace, changed("trace-header", "trace-data"))
		var agentic []string
		if agxScenarioFlag != "" {
			agentic = append(agentic, "--agentic-scenario")
		}
		if workloadSpecPath != "" && specIsReplayDocument(workloadSpecPath) {
			agentic = append(agentic, "--workload-spec "+workloadSpecPath)
		}
		add(sourceAgentic, agentic)
		switch {
		case len(out) == 0 || (len(changed("workload-spec")) > 0 && !specIsReplayDocument(workloadSpecPath)) || len(changed("workload", "rate")) > 0 ||
			(len(changed("concurrency")) > 0 && !hasKind(out, sourceAgentic)):
			// --concurrency is an agentic replay's lane count when the source is one
			out = append(out, namedSource{kind: sourceGenerated, given: generatedOptions(cmd)})
		}
	case "run":
		if workloadSpecPath != "" && specIsReplayDocument(workloadSpecPath) {
			add(sourceAgentic, []string{"--workload-spec " + workloadSpecPath})
		} else {
			out = append(out, namedSource{kind: sourceGenerated, given: generatedOptions(cmd)})
		}
	case "replay":
		add(sourceTrace, changed("trace-header", "trace-data"))
		var agentic []string
		if agxScenarioFlag != "" {
			agentic = append(agentic, "--agentic-scenario")
		}
		if agxWorkloadSpec != "" {
			if !specIsReplayDocument(agxWorkloadSpec) && specIsGeneratedDocument(agxWorkloadSpec) {
				add(sourceGenerated, []string{"--workload-spec " + agxWorkloadSpec})
			} else {
				agentic = append(agentic, "--workload-spec")
			}
		}
		add(sourceAgentic, agentic)
		// replay's --concurrency is an agentic corpus's lane count; with no agentic source it
		// states generated clients, which replay names as a source like estimate does, so it is
		// refused rather than left unused.
		if len(changed("concurrency")) > 0 && !hasKind(out, sourceAgentic) {
			add(sourceGenerated, []string{"--concurrency"})
		}
	}
	return out
}

// generatedOptions names the options that stated run's generated clients, or the preset it used.
func generatedOptions(cmd *cobra.Command) []string {
	var out []string
	for _, n := range []string{"workload-spec", "workload", "rate", "concurrency"} {
		if f := cmd.Flags().Lookup(n); f != nil && f.Changed {
			out = append(out, "--"+n)
		}
	}
	if len(out) == 0 {
		out = []string{"--workload " + workloadType}
	}
	return out
}

// replayKeys are the top-level keys that make a workload document a replay descriptor (an agentic
// source): its wrappers and the fields no generated specification has.
var replayKeys = []string{"replay", "workload", "scenario", "corpus", "harness_version"}

// generatedKeys are the top-level keys only a generated specification has.
var generatedKeys = []string{"clients", "cohorts", "aggregate_rate", "servegen_data", "inference_perf", "phases"}

// specIsReplayDocument reports whether the document at path is a replay descriptor. A file that
// cannot be read or parsed is not one here: its own loader reports the fault.
func specIsReplayDocument(path string) bool { return specHasKey(path, replayKeys) }

// specIsGeneratedDocument reports whether the document at path is a generated specification.
func specIsGeneratedDocument(path string) bool { return specHasKey(path, generatedKeys) }

func specHasKey(path string, keys []string) bool {
	b, err := os.ReadFile(path)
	if err != nil {
		return false
	}
	var doc map[string]any
	if yaml.Unmarshal(b, &doc) != nil {
		return false
	}
	for _, k := range keys {
		if _, ok := doc[k]; ok {
			return true
		}
	}
	return false
}

// hasKind reports whether a source of kind k is among the named ones.
func hasKind(named []namedSource, k workloadSourceKind) bool {
	for _, n := range named {
		if n.kind == k {
			return true
		}
	}
	return false
}
