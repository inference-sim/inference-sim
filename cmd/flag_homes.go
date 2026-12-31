package cmd

// Every option of `blis run` and `blis replay` has a home (design SIM-19, issue #1602, "every flag
// has a home"): a field of the scenario, the workload or the frame document, or the registry, or
// the option is a process control that stays. This table is that mapping. A removed option is
// refused with a message that names the document and field (flagHomeMessage), and a document
// field exists before its option is refused: the State of a row says which.

import (
	"fmt"
	"sort"
)

// flagState says how far an option's move has gone.
type flagState string

const (
	// flagStays: the option is a process control or names a document, and stays on the command line.
	flagStays flagState = "stays"
	// flagHomed: the document field exists and states the same thing the option does (a field
	// stated in both is refused); the option is refused once the callers have moved.
	flagHomed flagState = "document field exists"
	// flagPending: the home is decided (design, issue #1602) and its field is not in a schema yet.
	flagPending flagState = "field to add"
	// flagRemoved: the option is gone for good (#2216): its job is not the simulator's.
	flagRemoved flagState = "removed"
)

// flagHome is where an option's value is stated once the option is gone.
type flagHome struct {
	// Document is "scenario", "workload", "frame", "registry", or "" for a process control.
	Document string
	// Field is the field's path in the document, "clients.concurrency" for a field of each
	// client. Empty for a process control.
	Field string
	State flagState
}

// flagHomes maps each option to its home. TestEveryOptionHasAHome holds it complete, holds each
// flagHomed row to a field its document's schema has, and holds each frame option to the frame
// table (frameFlagHomes) that applies it.
var flagHomes = map[string]flagHome{
	// Process controls and the documents' names.
	"output": {"", "", flagStays}, "format": {"", "", flagStays}, "view": {"", "", flagStays},
	"log": {"", "", flagStays}, "saturation-report": {"", "", flagStays}, "trace-output": {"", "", flagStays},
	"corpus-cache": {"", "", flagStays}, "from-result": {"", "", flagStays}, "check": {"", "", flagStays},
	"scenario": {"", "", flagStays}, "scenarios": {"", "", flagStays}, "frame": {"", "", flagStays},

	// The frame document (design 8.6).
	"seed": {"frame", "seed", flagHomed}, "horizon": {"frame", "stop", flagHomed},
	"slo-ttft": {"frame", "metrics.goodput.ttft_s", flagHomed}, "slo-itl": {"frame", "metrics.goodput.itl_s", flagHomed},
	"slo-e2e":      {"frame", "metrics.goodput.e2e_s", flagHomed},
	"replications": {"frame", "replications.count", flagHomed}, "max-replications": {"frame", "replications.max", flagHomed},
	"interval-width": {"frame", "replications.interval_width", flagHomed},
	"trace-level":    {"frame", "observations.trace_level", flagHomed}, "counterfactual-k": {"frame", "observations.counterfactual_k", flagHomed},
	"summarize-trace":          {"frame", "observations.summarize_trace", flagHomed},
	"server-series-interval-s": {"frame", "observations.server_series_interval_s", flagHomed},
	"detectors":                {"frame", "observations.detectors", flagHomed},
	"catalog":                  {"frame", "data.catalog", flagHomed}, "registry": {"frame", "data.registry", flagHomed},
	"catalog-overlay": {"frame", "data.catalog_overlays", flagHomed}, "registry-overlay": {"frame", "data.registry_overlays", flagHomed},

	// The workload document: generated clients.
	"workload-spec": {"workload", "(the document itself: --workload <file>)", flagPending},
	"workload":      {"workload", "(a catalog preset named by the document)", flagPending},
	"rate":          {"workload", "aggregate_rate", flagHomed}, "num-requests": {"workload", "num_requests", flagHomed},
	"concurrency": {"workload", "clients.concurrency", flagHomed}, "think-time-ms": {"workload", "clients.think_time_us", flagHomed},
	"prompt-tokens": {"workload", "clients.input_distribution", flagHomed}, "prompt-tokens-stdev": {"workload", "clients.input_distribution", flagHomed},
	"prompt-tokens-min": {"workload", "clients.input_distribution", flagHomed}, "prompt-tokens-max": {"workload", "clients.input_distribution", flagHomed},
	"output-tokens": {"workload", "clients.output_distribution", flagHomed}, "output-tokens-stdev": {"workload", "clients.output_distribution", flagHomed},
	"output-tokens-min": {"workload", "clients.output_distribution", flagHomed}, "output-tokens-max": {"workload", "clients.output_distribution", flagHomed},
	"prefix-tokens": {"workload", "clients.prefix_length", flagHomed}, "timeout": {"workload", "clients.timeout", flagHomed},

	// The workload document: a trace or an agentic corpus.
	"trace-header": {"workload", "trace.header", flagPending}, "trace-data": {"workload", "trace.data", flagPending},
	"session-mode": {"workload", "trace.session_mode", flagPending}, "concurrent-sessions": {"workload", "trace.concurrent_sessions", flagPending},
	"total-sessions": {"workload", "trace.total_sessions", flagPending}, "shuffle-corpus": {"workload", "trace.shuffle_corpus", flagPending},
	"think-time-dist":  {"workload", "trace.think_time_dist", flagPending},
	"agentic-scenario": {"workload", "agentic.scenario", flagPending}, "corpus": {"workload", "agentic.corpus", flagPending},
	"corpus-sha256": {"workload", "agentic.corpus_sha256", flagPending}, "benchmark-duration": {"workload", "agentic.benchmark_duration", flagPending},
	"grace-period": {"workload", "agentic.grace_period", flagPending}, "output-length-ratio": {"workload", "agentic.output_length_ratio", flagPending}, "max-context-length": {"workload", "agentic.max_context_length", flagPending},

	// The workload document: what the content is (design D8: speculative acceptance's one home).
	"speculative-acceptance-length":      {"workload", "acceptance.value.acceptance_length", flagPending},
	"speculative-acceptance-rate":        {"workload", "acceptance.value.rate", flagPending},
	"speculative-acceptance-realisation": {"workload", "acceptance.value.realisation", flagPending},
	"speculative-category":               {"workload", "acceptance.category", flagPending},
	"speculative-thinking":               {"workload", "acceptance.thinking", flagPending},
	"speculative-fallback-category":      {"workload", "acceptance.fallback_category", flagPending},
	"routing-token-imbalance":            {"workload", "routing.token_imbalance", flagPending},
	"routing-expert-imbalance":           {"workload", "routing.expert_imbalance", flagPending},

	// The scenario: what serves.
	"num-instances": {"scenario", "pools.instances", flagHomed}, "prefill-instances": {"scenario", "pools.instances", flagHomed},
	"decode-instances": {"scenario", "pools.instances", flagHomed}, "prefill-decode-instances": {"scenario", "pools.instances", flagPending},
	"encode-instances":              {"scenario", "pools.instances", flagPending},
	"api-server-count":              {"scenario", "pools.engine.api_server_count", flagPending},
	"renderer-num-workers":          {"scenario", "pools.engine.renderer_num_workers", flagPending},
	"pd-transfer-contention":        {"scenario", "pd_transfer.contention", flagPending},
	"gateway-latency":               {"scenario", "router.environment.gateway_latency_us", flagHomed},
	"gateway-latency-per-1k-tokens": {"scenario", "router.environment.gateway_latency_per_1k_tokens_us", flagHomed},
	"epp-scrape-jitter":             {"scenario", "router.environment.scrape_jitter_us", flagHomed},
	"kv-event-delay":                {"scenario", "router.environment.kv_event_delay_us", flagHomed},
	"policy-config":                 {"scenario", "control_loops", flagHomed},
	"model-autoscaler-interval-us":  {"scenario", "control_loops.autoscaler.interval_us", flagPending},
	"lora-config":                   {"scenario", "adapters", flagHomed}, "lora-adapter-capacity": {"scenario", "adapters.capacity", flagPending},

	// The registry: cost coefficients, with their methods (#2216).
	"lora-footprint-bytes-per-rank": {"registry", "coefficients", flagPending}, "lora-load-base-latency-us": {"registry", "coefficients", flagPending},
	"lora-load-bandwidth-bytes-us": {"registry", "coefficients", flagPending}, "defaults-filepath": {"registry", "coefficients", flagPending},

	// Not the simulator's job: ranking is the search's.
	"fitness-weights": {"", "", flagRemoved},
}

// flagHomeMessage is the text of a refusal of a removed option: the document and field that
// state its setting now.
func flagHomeMessage(name string) string {
	h, ok := flagHomes[name]
	switch {
	case !ok:
		return ""
	case h.State == flagRemoved:
		return "omit it: ranking candidates is the search's job, not the simulator's"
	case h.Document == "":
		return ""
	}
	return fmt.Sprintf("state it in the %s document, field %s", h.Document, h.Field)
}

// flagsOf is the options of a state, sorted.
func flagsOf(state flagState) []string {
	var out []string
	for n, h := range flagHomes {
		if h.State == state {
			out = append(out, n)
		}
	}
	sort.Strings(out)
	return out
}
