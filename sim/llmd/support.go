package llmd

import (
	"cmp"
	"errors"
	"fmt"
	"sort"
	"strings"

	embed "github.com/llm-d/llm-d-router/blisembed"

	"github.com/inference-sim/inference-sim/sim/cluster"
)

// supported is BLIS's signal policy: the router plugin types whose every consumed signal the
// simulated engines and workload produce. The router consults it (embed.Config.Allow) for every
// type the fork can host, before that type's constructor runs; the fork refuses the types it
// cannot host with its own reason. Each type here is also one the fork can host
// (TestSupportedTypesAreHostedByTheFork), so a plugin runs only when both agree: the simulation
// never runs a plugin it cannot run as llm-d does.
var supported = map[string]bool{
	// profile handlers and pickers
	"single-profile-handler": true,
	"disagg-profile-handler": true,
	"max-score-picker":       true,
	"random-picker":          true,
	"weighted-random-picker": true,
	// filters
	"decode-filter":                    true,
	"prefill-filter":                   true,
	"encode-filter":                    true,
	"always-disagg-multimodal-decider": true,
	"label-selector-filter":            true,
	"topology-affinity-filter":         true,
	"topology-stamp-handler":           true,
	// Its TTFT load gate reads the in-flight load (inflight-load-producer) on its default source;
	// the fork refuses the latency-predictor source.
	"prefix-cache-affinity-filter": true,
	// Drops an endpoint over a threshold on signals BLIS already produces: the EPP's in-flight
	// load (active-requests, from the inflight-load-producer) and the engine's running requests,
	// waiting queue and KV-cache utilization (server.go publishes all three). It reads no
	// predicted latency or other signal BLIS cannot produce (#2205). StabilityAlpha in the fork,
	// so a scenario using it states --allow-experimental-plugins in router.epp_flags.
	"utilization-filter": true,
	// scorers
	"queue-scorer":                 true,
	"kv-cache-utilization-scorer":  true,
	"prefix-cache-scorer":          true,
	"load-aware-scorer":            true,
	"running-requests-size-scorer": true,
	"lora-affinity-scorer":         true,
	"token-load-scorer":            true,
	"no-hit-lru-scorer":            true,
	"active-request-scorer":        true,
	"context-length-aware":         true,
	"topology-affinity-scorer":     true,
	// P/D deciders
	"always-disagg-pd-decider": true,
	"prefix-based-pd-decider":  true,
	// data producers
	"approx-prefix-cache-producer": true,
	"inflight-load-producer":       true,
	"token-producer":               true,
	// The engines publish vLLM's KV-cache events, ingested synchronously by the hosted producer
	// (sim/llmd/kvevents.go); checkPrecisePrefix refuses the configurations it cannot host.
	"precise-prefix-cache-producer": true,
	// Session affinity: a multi-turn client sends its session id as the plugins read it, and echoes the
	// token the router writes on its responses (session.go).
	"session-affinity-scorer": true,
	"session-affinity-filter": true,
	"session-id-producer":     true,
	// admission
	"probabilistic-admitter": true,
	// saturation detectors
	"utilization-detector":    true,
	"concurrency-detector":    true,
	"max-saturation-detector": true,
	// flow control
	"global-strict-fairness-policy":            true,
	"round-robin-fairness-policy":              true,
	"fcfs-ordering-policy":                     true,
	"edf-ordering-policy":                      true,
	"slo-deadline-ordering-policy":             true,
	"static-usage-limit-policy":                true,
	"static-usage-limit-policy-type":           true, // the policy's TypedName type
	"strict-band-selection-policy":             true,
	"priority-holdback-policy":                 true,
	"soft-reflective-ceiling-policy":           true,
	"sheddable-eviction-filter":                true,
	"priority-then-time-eviction-order-policy": true,
	// data layer
	"metrics-data-source":          true,
	"core-metrics-extractor":       true,
	"endpoint-notification-source": true,
	"topology-extractor":           true,
	// request parsing: the simulated workload sends only token-ID completions requests, and the
	// parsers are pure functions of the request and response bytes
	"openai-parser":      true,
	"vllmhttp-parser":    true,
	"sglanghttp-parser":  true,
	"anthropic-parser":   true,
	"passthrough-parser": true,
	"vertexai-parser":    true,
	// The router adds it when a configuration lists no parsers (v1.1.0). It claims only the
	// /v1/systemone path, which the simulated workload never sends, and is a pure function of the
	// request and response bytes like the parsers above.
	"systemone-parser": true,
	// The router adds it to every configuration (v1.1.0). It only declares, for each polling
	// data source, the PollStatus key the data-layer collector writes; it reads nothing and runs
	// no code of its own after construction.
	"datalayer-poll-status": true,
}

// signalReasons give, for plugin types BLIS's signal policy refuses, why: a signal the simulated
// engines or workload do not produce. The fork gives the reasons of the types it cannot host.
var signalReasons = map[string]string{
	"mm-embeddings-cache-producer":              "the simulated workload carries no multimodal inputs",
	"mm-embeddings-cache-scorer":                "the simulated workload carries no multimodal inputs",
	"p2p-source-producer":                       "peer KV pulls are not modeled by the simulated engines",
	"selective-kv-policy":                       "peer KV pulls are not modeled by the simulated engines",
	"dcgm-data-source":                          "the simulated engines publish no DCGM GPU telemetry",
	"dcgm-extractor":                            "the simulated engines publish no DCGM GPU telemetry",
	"file-discovery":                            "endpoints come from the simulated deployment, not from a discovery file",
	"multicluster-file-discovery":               "multi-cluster routing is not simulated",
	"models-data-source":                        "the simulated engines do not serve /v1/models yet",
	"models-data-extractor":                     "the simulated engines do not serve /v1/models yet",
	"models-responder":                          "the simulated workload sends only completions requests",
	"header-based-testing-filter":               "it is a conformance-test fixture",
	"destination-endpoint-served-verifier":      "it is a conformance-test fixture",
	"agent-identity":                            "the simulated workload carries no agent identity",
	"outlen-bucket":                             "its request headers are not produced by the simulated workload",
	"header-profile-handler":                    "its request headers are not produced by the simulated workload",
	"header-label-affinity-scorer":              "its request headers are not produced by the simulated workload",
	"endpoint-attribute-filter":                 "the simulated pods carry no custom endpoint attributes",
	"endpoint-attribute-scorer":                 "the simulated pods carry no custom endpoint attributes",
	"endpoint-attribute-weight-scorer":          "the simulated pods carry no custom endpoint attributes",
	"label-producer":                            "the simulated pods carry no custom endpoint attributes",
	"endpoint-pin-screener":                     "its request headers are not produced by the simulated workload",
	"disaggregatedset-rollout-screener":         "the simulated pods carry no DisaggregatedSet name, revision and role labels, which it reads",
	"multicluster-approx-prefix-cache-producer": "multi-cluster routing is not simulated",
	"multicluster-kv-cache-utilization-scorer":  "multi-cluster routing is not simulated",
	"multicluster-metrics-data-source":          "multi-cluster routing is not simulated",
	"multicluster-metrics-extractor":            "multi-cluster routing is not simulated",
	"multicluster-prefix-cache-scorer":          "multi-cluster routing is not simulated",
	"multicluster-queue-scorer":                 "multi-cluster routing is not simulated",
	"multicluster-session-affinity-filter":      "multi-cluster routing is not simulated",
	"agent-lineage":                             "its request headers are not produced by the simulated workload",
	"attributes-producer":                       "the simulated pods carry no custom endpoint attributes",
	"endpoint-header-stamper":                   "the simulated pods carry no custom endpoint attributes",
	"p2p-syncer":                                "the router runs as one replica, so no state is shared between replicas",
	"request-header-copy-handler":               "the simulated deployment has no coordinator to read the copied headers",
	"sglanggrpc-parser":                         "the simulated workload sends only HTTP completions requests",
	"vllminference-parser":                      "the simulated workload sends only HTTP completions requests",
}

// Types of the llm-d router v1.1.0 that read signals BLIS produces, so they are candidates to
// allow after an audit for the hosting runtime. Until then they are refused as not audited:
//   - kv-events-source: the engines publish KV events, but they reach only the hosted
//     precise-prefix-cache-producer (kvevents.go); the source opens its own ZMQ subscriptions
//     on a goroutine. kvEventsSourceRef, on inflight-load-producer and
//     precise-prefix-cache-producer, names it.
//   - endpoint-health-filter: poll status, response status codes and response stalls.
//   - forward-prompt-token-ids: rewrites the request body; the workload sends token IDs already.
//   - latency-reporter: observability only, with TTFT and TPOT from the clock.
//   - lora-residency-scorer: vllm:lora_requests_info and the requests' adapters.
//   - qos-contract: the request's tenant and its token counts.
//   - weighted-fair-share-fairness-policy: the request's tenant, under flow control.

// unreleased are router features that exist only in an open pull request of llm-d's router: no release
// carries them, the fork stays on a release plus its BLIS patches, so a configuration naming one is refused by
// name (inference-sim#2206, after M4). Any feature that exists only in an unmerged upstream pull request is
// added here. The last two, kv-events-source (llm-d/llm-d-router#3911) and prefillCompletionFromKVEvents
// (#3975, released as inflight-load-producer's kvEventsSourceRef), are in llm-d router v1.1.0.
var unreleased = []struct{ name, pr, what string }{}

// checkUnreleased refuses, before the router is built, a router configuration that names an unreleased feature.
func checkUnreleased(flags []string) error {
	for _, f := range flags {
		for _, u := range unreleased {
			if strings.Contains(f, u.name) {
				return fmt.Errorf("the router configuration uses %s (%s), which exists only in the open pull request %s and in no llm-d router release; "+
					"the router fork stays on a release, so BLIS cannot host it yet", u.name, u.what, u.pr)
			}
		}
	}
	return nil
}

// notAudited is the reason for a type with no recorded one.
const notAudited = "it has not been audited for the hosting runtime"

// allow is BLIS's plugin policy, passed to the router as embed.Config.Allow.
func allow(typ string) (bool, string) {
	if supported[typ] {
		return true, ""
	}
	return false, cmp.Or(signalReasons[typ], notAudited)
}

// IsSupported reports whether BLIS's signal policy allows router plugins of type typ. Every type it
// allows is also one the fork can host (TestSupportedTypesAreHostedByTheFork holds it there), so a
// supported type runs.
func IsSupported(typ string) bool { return supported[typ] }

// UnsupportedReason is why BLIS's signal policy refuses plugins of type typ, or "" for a supported
// type or one with no signal-level reason. A type the fork cannot host is refused by the fork, with
// the fork's reason, at startup; this returns "" for it.
func UnsupportedReason(typ string) string { return signalReasons[typ] }

// legacyMetricFlags name the engine series the router reads when its configuration does not, in
// the order they are checked.
var legacyMetricFlags = []string{
	"total-queued-requests-metric", "total-running-requests-metric", "kv-cache-usage-percentage-metric",
	"lora-info-metric", "cache-info-metric",
}

// checkMetricFlags refuses router flags that name an engine series the simulated engines do not
// publish.
func checkMetricFlags(set map[string]string) error {
	for _, name := range legacyMetricFlags {
		if v := set[name]; v != "" && !isPublished(v) {
			return fmt.Errorf("EPP flag --%s=%s names an engine series the simulated engines do not publish (%s)",
				name, v, strings.Join(publishedSeries, ", "))
		}
	}
	return nil
}

// topologyLabels are the pod labels BLIS's synthetic Pods carry for each topology level.
var topologyLabels = []struct{ key, label string }{
	{"hostname", "kubernetes.io/hostname"},
	{"rack", "topology.kubernetes.io/rack"},
	{"zone", "topology.kubernetes.io/zone"},
	{"region", "topology.kubernetes.io/region"},
}

// checkTopologyLabels admits only topology extractors that read the labels BLIS sets on its
// synthetic Pods from the simulated placement.
func checkTopologyLabels(t embed.Topology) error {
	for _, x := range t.Extractors {
		for i, value := range []string{x.Hostname, x.Rack, x.Zone, x.Region} {
			level := topologyLabels[i]
			if value != "" && value != level.label {
				return fmt.Errorf("topology-extractor %s label %q is not supported; synthetic Pods use %q", level.key, value, level.label)
			}
		}
	}
	return nil
}

// checkEngineSignals refuses a configuration that reads a signal the simulated engines do not
// produce:
//   - a precise-prefix-cache-producer whose keys do not divide an engine block evenly,
//     or that reads another engine's KV events. The router rehashes a stored block's
//     tokens at the producer's size and can map one engine hash to several keys.
//   - a metrics-data-source scraping another path than vLLM's /metrics, which would read nothing;
//   - a core-metrics-extractor that reads, for some pod, an engine's series the simulated engines
//     do not publish: the extractor picks each pod's mapping by its engine label or else its
//     default engine, and the simulated engines publish vLLM's series. The router's implicit
//     extractor is checked too.
func checkEngineSignals(req embed.Requirements, podLabels []map[string]string, engineBlockSizes ...int) error {
	for _, p := range req.PrefixIndexes {
		// The router delivers every engine's stores to every precise producer.
		for _, engineBlockSize := range engineBlockSizes {
			if engineBlockSize > 0 && (p.BlockSize <= 0 || engineBlockSize%p.BlockSize != 0) {
				examples := ""
				if engineBlockSize%2 == 0 {
					examples = fmt.Sprintf(" (for example, %d or %d)", engineBlockSize, engineBlockSize/2)
				}
				return fmt.Errorf("plugin %q cuts block keys every %d tokens, but the simulated engines' KV block size is %d; "+
					"tokenProcessorConfig.blockSizeTokens must divide it evenly%s", p.Name, p.BlockSize, engineBlockSize, examples)
			}
		}
		if p.EngineType != "" && p.EngineType != "vllm" {
			return fmt.Errorf("plugin %q reads %s KV events; the simulated engines publish vLLM's", p.Name, p.EngineType)
		}
	}
	for _, m := range req.MetricsSources {
		if m.Path != "" && m.Path != "/metrics" {
			return fmt.Errorf("plugin %q scrapes %q; the simulated vLLM servers serve their metrics at /metrics", m.Name, m.Path)
		}
	}
	for _, x := range req.Extractors {
		if err := checkExtractor(x, podLabels); err != nil {
			return err
		}
	}
	return nil
}

// specKeys are an engine mapping's series keys, in the order they are reported. llm-d v1.1.0 adds
// deferredRequestsSpec, cacheTotalTokensSpec and cacheOffloadDetectionSpec
// (extractor/metrics/factories.go:44-78 at the fork pin). The router reads each as optional, so a
// mapping that names a series the simulated engines do not publish would run with the attribute
// silently missing; it is refused like the other keys.
var specKeys = []string{"queuedRequestsSpec", "deferredRequestsSpec", "runningRequestsSpec", "kvUsageSpec", "loraSpec",
	"cacheInfoSpec", "cacheBlockSizeSpec", "cacheNumBlocksSpec", "cacheTotalTokensSpec", "cacheOffloadDetectionSpec"}

func checkExtractor(x embed.MetricsExtractor, podLabels []map[string]string) error {
	labelKey := cmp.Or(x.EngineLabelKey, "llm-d.ai/engine-type")
	engines := map[string]bool{cmp.Or(x.DefaultEngine, "vllm"): true}
	for _, labels := range podLabels {
		if e := labels[labelKey]; e != "" {
			engines[e] = true
		}
	}
	names := make([]string, 0, len(engines))
	for e := range engines {
		names = append(names, e)
	}
	sort.Strings(names)
	for _, engine := range names {
		var mapping *embed.EngineMapping
		for i := range x.Engines {
			if x.Engines[i].Name == engine {
				mapping = &x.Engines[i] // the last mapping for an engine wins, as in the router
			}
		}
		if mapping == nil {
			if engine != "vllm" {
				return fmt.Errorf("plugin %q reads the %q engine's metrics (pod label %s or defaultEngine); the simulated engines publish vLLM's series (%s)",
					x.Name, engine, labelKey, strings.Join(publishedSeries, ", "))
			}
			continue // the built-in vLLM mapping
		}
		var missing []string
		for _, key := range specKeys {
			if s := mapping.Series[key]; s != "" && !isPublished(s) {
				missing = append(missing, fmt.Sprintf("%s %q", key, s))
			}
		}
		for _, c := range mapping.Custom {
			if !c.Optional && c.Series != "" && !isPublished(c.Series) {
				missing = append(missing, fmt.Sprintf("custom metric %q", c.Series))
			}
		}
		if len(missing) > 0 {
			return fmt.Errorf("plugin %q requires engine series the simulated engines do not publish: %s (published: %s)",
				x.Name, strings.Join(missing, ", "), strings.Join(publishedSeries, ", "))
		}
	}
	return nil
}

// checkTargetPorts refuses a pool whose pods each serve several ports. Several target ports make
// each pod several endpoints (data-parallel ranks behind one pod). BLIS simulates each rank as its
// own instance and pod (DP placement), so the ports would name endpoints no engine serves.
func checkTargetPorts(pool embed.Pool) error {
	if len(pool.TargetPorts) > 1 {
		return fmt.Errorf("the pool has %d target ports %v; BLIS simulates each data-parallel rank as its own pod "+
			"with one port, so give the pool a single target port", len(pool.TargetPorts), pool.TargetPorts)
	}
	return nil
}

// validateTopology refuses a deployment whose pools the router configuration cannot serve as
// that deployment: a P/D deployment needs a disaggregating configuration, or the router would
// treat the prefill and decode pods as one flat pool.
func validateTopology(req embed.Requirements, host cluster.GatewayHost) error {
	var prefill, decode bool
	for _, inst := range host.Instances() {
		role := host.PoolRole(inst.ID())
		prefill = prefill || role.Has(cluster.PoolRolePrefill)
		decode = decode || role.Has(cluster.PoolRoleDecode)
	}
	if !prefill || !decode || req.Disaggregates {
		return nil
	}
	return errors.New("the deployment has prefill and decode pools, but the router configuration has no " +
		"disagg-profile-handler, so the router would serve every request from one flat pool; state a " +
		"disaggregating configuration in the scenario's router block (endpoint_picker_config; for example examples/llm-d/pd.yaml)")
}
