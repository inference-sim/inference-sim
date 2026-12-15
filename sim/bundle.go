package sim

import (
	"bytes"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"

	"gopkg.in/yaml.v3"
)

// PolicyBundle holds unified policy configuration, loadable from a YAML file.
// Nil pointer fields mean "not set in YAML" — they do not override DeploymentConfig.
// String fields use empty string for "not set".
//
// Admission, routing and flow control are not part of a bundle: they are the llm-d router's,
// configured by the deployment's router inputs (see sim/llmd).
type PolicyBundle struct {
	Priority          PriorityConfig                `yaml:"priority"`
	NodePools         []NodePoolBundleConfig        `yaml:"node_pools"`         // nil = no node pools
	Autoscaler        AutoscalerBundleConfig        `yaml:"autoscaler"`         // IntervalUs=0 = disabled
	InstanceLifecycle InstanceLifecycleBundleConfig `yaml:"instance_lifecycle"` // zero = instant loading
	// ClusterAutoscaler decides how many nodes each pool needs (inference-sim#740); absent, no node
	// is provisioned beyond the pools' initial nodes.
	ClusterAutoscaler ClusterAutoscalerBundleConfig `yaml:"cluster_autoscaler"`
}

// PriorityConfig holds priority policy configuration.
type PriorityConfig struct {
	Policy string `yaml:"policy"`
	// SLOPriorities overrides the default SLO class to engine priority mapping used by priority
	// scheduling and preemption. nil = defaults (critical=4, standard=3, batch=-1,
	// sheddable=-2, background=-3).
	SLOPriorities map[string]int `yaml:"slo_priorities,omitempty"`
}

// NodePoolBundleConfig mirrors cluster.NodePoolConfig for YAML loading in PolicyBundle.
// Converted to cluster.NodePoolConfig in cmd/ to avoid a sim→sim/cluster circular import.
type NodePoolBundleConfig struct {
	Name              string          `yaml:"name"`
	GPUType           string          `yaml:"gpu_type"`
	GPUsPerNode       int             `yaml:"gpus_per_node"`
	GPUMemoryGiB      float64         `yaml:"gpu_memory_gib"`
	InitialNodes      int             `yaml:"initial_nodes"`
	MinNodes          int             `yaml:"min_nodes"`
	MaxNodes          int             `yaml:"max_nodes"`
	ProvisioningDelay DelayBundleSpec `yaml:"provisioning_delay"`
	CostPerHour       float64         `yaml:"cost_per_hour"`
}

// DelayBundleSpec mirrors cluster.DelaySpec for YAML loading. Mean and Stddev in seconds.
type DelayBundleSpec struct {
	Mean   float64 `yaml:"mean"`
	Stddev float64 `yaml:"stddev"`
}

// AnalyzerBundleConfig holds V2SaturationAnalyzer thresholds.
// Zero values mean "use defaults" (applied by effectiveAnalyzerConfig in cluster package).
type AnalyzerBundleConfig struct {
	KVCacheThreshold  float64 `yaml:"kv_cache_threshold"`
	ScaleUpThreshold  float64 `yaml:"scale_up_threshold"`
	ScaleDownBoundary float64 `yaml:"scale_down_boundary"`
	AvgInputTokens    float64 `yaml:"avg_input_tokens"`
	// MinReplicas is the fewest ready replicas scale-down leaves a model; 0 means the default, 1.
	MinReplicas int `yaml:"min_replicas"`
	// Kind selects the analyzer: v2-saturation (the default) or threshold (#2063). Signal and Target
	// belong to threshold: the per-replica signal (in_flight, queue_depth, kv_utilization) and the
	// value one replica is sized for.
	Kind   string  `yaml:"kind"`
	Signal string  `yaml:"signal"`
	Target float64 `yaml:"target"`
}

// InstanceLifecycleBundleConfig holds instance lifecycle timing for YAML loading.
// Mean and Stddev are in seconds; converted to microseconds when building DeploymentConfig.
type InstanceLifecycleBundleConfig struct {
	LoadingDelay              DelayBundleSpec `yaml:"loading_delay"`
	WarmStartInitialInstances bool            `yaml:"warm_start_initial_instances"`
	// WeightSource names the catalog storage tier an instance's weights are read from when it
	// loads (#1215), such as nvme_gen4 or s3. The loading time then has two parts: the time to
	// read the instance's resident weights from that tier, priced from the registry's
	// offload_tier_<tier>_* entries for the instance's chip, and loading_delay, which is what
	// remains (process start, CUDA context, graph capture). Empty keeps loading_delay as the
	// whole loading time.
	WeightSource string `yaml:"weight_source"`
	// DrainPolicy is how a scale-down drains an instance (#910): IMMEDIATE, WAIT or REDIRECT. Empty is WAIT.
	// In a P/D deployment WAIT and REDIRECT also wait for every KV handoff to or from the pod, and
	// REDIRECT re-routes nothing on a prefill pod (every request there is a prefill leg) and, on a
	// decode pod, only the requests the router sent there whole (#2826 H3a).
	DrainPolicy string `yaml:"drain_policy"`
}

// ClusterAutoscalerBundleConfig is the policy bundle's cluster_autoscaler block
// (cluster.ClusterAutoscalerConfig).
type ClusterAutoscalerBundleConfig struct {
	Policy             string  `yaml:"policy"`
	PendingThresholdUs float64 `yaml:"pending_threshold_us"`
	MaxNodesPerPool    int     `yaml:"max_nodes_per_pool"`
	ScaleDown          string  `yaml:"scale_down"`
	LowWaterMark       float64 `yaml:"low_water_mark"`
	MinNodesPerPool    int     `yaml:"min_nodes_per_pool"`
}

// AutoscalerBundleConfig holds autoscaler pipeline configuration.
// IntervalUs == 0 disables the autoscaler (default).
// Note: ScaleDownStabilizationWindowUs = 0 (the Go zero value, used when the field is
// absent from YAML) means no stabilization — scale-down acts on the first signal. To match
// the Kubernetes HPA default scale-down behavior, set it to 300,000,000 (5 min) explicitly.
type AutoscalerBundleConfig struct {
	IntervalUs                     float64              `yaml:"interval_us"`
	ScaleUpStabilizationWindowUs   float64              `yaml:"scale_up_stabilization_window_us"`
	ScaleDownStabilizationWindowUs float64              `yaml:"scale_down_stabilization_window_us"`
	HPAScrapeDelay                 DelayBundleSpec      `yaml:"hpa_scrape_delay"`
	Analyzer                       AnalyzerBundleConfig `yaml:"analyzer"`
	// CollectorWindowSize keeps that many ticks of readings for the analyzer (#1141); 0 = none.
	CollectorWindowSize int `yaml:"collector_window_size"`
	// ScaleToZeroIdleUs drains all of a model's replicas after that long without a request (#909); 0 = never.
	ScaleToZeroIdleUs float64 `yaml:"scale_to_zero_idle_us"`
	// ScaleFromZeroHoldUs: a request for a model with no replica starts one and waits up to this long (#908); 0 = reject.
	ScaleFromZeroHoldUs float64 `yaml:"scale_from_zero_hold_us"`
	ScaleFromZeroPollUs float64 `yaml:"scale_from_zero_poll_us"`
}

// removedBundleKeys are the top-level keys a bundle no longer takes, each with what states its
// setting now: the scheduler and preemption policy are the engine's, stated in the scenario
// (inference-sim #2037, #1602).
var removedBundleKeys = map[string]string{
	"scheduler":  "state engine.scheduling_policy (fcfs or priority, vLLM's) in each pool's engine block of the scenario",
	"preemption": "state engine.scheduling_policy (fcfs or priority, vLLM's) in each pool's engine block of the scenario; it sets the preemption victim too",
}

// bundlePluginsKey is the key of the control_loops block's plugins list (pluginconfig.Key, held
// equal by cmd's TestPolicyBundleReservesThePluginsKey), which the bundle reserves: no bundle
// setting takes it, and a policy file that states it is refused, pointing at the deployment. It
// is a literal so the simulator's core does not import an experimental contract.
const bundlePluginsKey = "plugins"

// LoadPolicyBundle reads and parses a YAML policy configuration file.
// Uses strict parsing: unrecognized keys (typos) are rejected, and a removed key is refused
// with what replaces it.
func LoadPolicyBundle(path string) (*PolicyBundle, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("reading policy config: %w", err)
	}
	var top map[string]yaml.Node
	if err := yaml.Unmarshal(data, &top); err == nil {
		var removed []string
		for k := range top {
			if _, ok := removedBundleKeys[k]; ok {
				removed = append(removed, k)
			}
		}
		sort.Strings(removed)
		if _, ok := top[bundlePluginsKey]; ok {
			return nil, fmt.Errorf("parsing policy config: %s is not a policy bundle key: a control-loop plugin is named in the deployment's control_loops.%s (#2888 H7)", bundlePluginsKey, bundlePluginsKey)
		}
		if len(removed) > 0 {
			k := removed[0]
			return nil, fmt.Errorf("parsing policy config: %s was removed from the policy bundle: %s", k, removedBundleKeys[k])
		}
	}
	var bundle PolicyBundle
	decoder := yaml.NewDecoder(bytes.NewReader(data))
	decoder.KnownFields(true)
	if err := decoder.Decode(&bundle); err != nil {
		return nil, fmt.Errorf("parsing policy config: %w", err)
	}
	return &bundle, nil
}

// Validate checks that the parameter ranges in the bundle are valid.
func (b *PolicyBundle) Validate() error {
	// Validate autoscaler config.
	if math.IsNaN(b.Autoscaler.IntervalUs) || math.IsInf(b.Autoscaler.IntervalUs, 0) {
		return fmt.Errorf("autoscaler.interval_us must be a finite number")
	}
	if b.Autoscaler.IntervalUs < 0 {
		return fmt.Errorf("autoscaler.interval_us must be >= 0 (0 = disabled), got %v", b.Autoscaler.IntervalUs)
	}
	if math.IsNaN(b.Autoscaler.ScaleUpStabilizationWindowUs) || math.IsInf(b.Autoscaler.ScaleUpStabilizationWindowUs, 0) || b.Autoscaler.ScaleUpStabilizationWindowUs < 0 {
		return fmt.Errorf("autoscaler.scale_up_stabilization_window_us must be a finite non-negative number, got %v", b.Autoscaler.ScaleUpStabilizationWindowUs)
	}
	if math.IsNaN(b.Autoscaler.ScaleDownStabilizationWindowUs) || math.IsInf(b.Autoscaler.ScaleDownStabilizationWindowUs, 0) || b.Autoscaler.ScaleDownStabilizationWindowUs < 0 {
		return fmt.Errorf("autoscaler.scale_down_stabilization_window_us must be a finite non-negative number, got %v", b.Autoscaler.ScaleDownStabilizationWindowUs)
	}
	if math.IsNaN(b.Autoscaler.HPAScrapeDelay.Mean) || math.IsInf(b.Autoscaler.HPAScrapeDelay.Mean, 0) || b.Autoscaler.HPAScrapeDelay.Mean < 0 {
		return fmt.Errorf("autoscaler.hpa_scrape_delay.mean must be a finite non-negative number, got %v", b.Autoscaler.HPAScrapeDelay.Mean)
	}
	if math.IsNaN(b.Autoscaler.HPAScrapeDelay.Stddev) || math.IsInf(b.Autoscaler.HPAScrapeDelay.Stddev, 0) || b.Autoscaler.HPAScrapeDelay.Stddev < 0 {
		return fmt.Errorf("autoscaler.hpa_scrape_delay.stddev must be a finite non-negative number, got %v", b.Autoscaler.HPAScrapeDelay.Stddev)
	}
	// Validate analyzer thresholds (non-zero = explicitly set; zero = use default).
	// Mirrors the panic guards in NewV2SaturationAnalyzer so invalid values are caught
	// at the CLI boundary (R3) rather than at runtime during simulation.
	a := b.Autoscaler.Analyzer
	if a.KVCacheThreshold != 0 && (a.KVCacheThreshold <= 0 || a.KVCacheThreshold > 1 || math.IsNaN(a.KVCacheThreshold) || math.IsInf(a.KVCacheThreshold, 0)) {
		return fmt.Errorf("autoscaler.analyzer.kv_cache_threshold must be in (0, 1], got %v", a.KVCacheThreshold)
	}
	if a.ScaleUpThreshold != 0 && (a.ScaleUpThreshold <= 0 || math.IsNaN(a.ScaleUpThreshold) || math.IsInf(a.ScaleUpThreshold, 0)) {
		return fmt.Errorf("autoscaler.analyzer.scale_up_threshold must be > 0, got %v", a.ScaleUpThreshold)
	}
	if a.ScaleDownBoundary != 0 && (a.ScaleDownBoundary <= 0 || math.IsNaN(a.ScaleDownBoundary) || math.IsInf(a.ScaleDownBoundary, 0)) {
		return fmt.Errorf("autoscaler.analyzer.scale_down_boundary must be > 0, got %v", a.ScaleDownBoundary)
	}
	if a.AvgInputTokens != 0 && (a.AvgInputTokens <= 0 || math.IsNaN(a.AvgInputTokens) || math.IsInf(a.AvgInputTokens, 0)) {
		return fmt.Errorf("autoscaler.analyzer.avg_input_tokens must be > 0, got %v", a.AvgInputTokens)
	}
	if a.MinReplicas < 0 {
		return fmt.Errorf("autoscaler.analyzer.min_replicas must be >= 1 (0 or absent = 1; a model scales to zero through autoscaler.scale_to_zero_idle_us), got %d", a.MinReplicas)
	}
	// Cross-check scale_down_boundary < scale_up_threshold using effective (post-default) values.
	// A one-sided override (e.g. scale_down_boundary: 0.9, scale_up_threshold unset → default 0.8)
	// would pass individual checks but panic inside NewV2SaturationAnalyzer (R3).
	effectiveUp := a.ScaleUpThreshold
	if effectiveUp == 0 {
		effectiveUp = 0.8 // WVA reference default (mirrors effectiveAnalyzerConfig)
	}
	effectiveDown := a.ScaleDownBoundary
	if effectiveDown == 0 {
		effectiveDown = 0.4 // WVA reference default (mirrors effectiveAnalyzerConfig)
	}
	if effectiveDown >= effectiveUp {
		return fmt.Errorf("autoscaler.analyzer.scale_down_boundary (%v) must be < effective scale_up_threshold (%v)",
			effectiveDown, effectiveUp)
	}
	// Validate node pools — mirrors cluster.NodePoolConfig.IsValid() (NodePoolBundleConfig is a
	// separate mirror type to avoid sim→sim/cluster circular import, so we inline the checks).
	for i, np := range b.NodePools {
		if np.Name == "" {
			return fmt.Errorf("node_pools[%d]: name must not be empty", i)
		}
		if np.GPUType == "" {
			return fmt.Errorf("node_pools[%d] %q: gpu_type must not be empty", i, np.Name)
		}
		if np.GPUsPerNode < 1 {
			return fmt.Errorf("node_pools[%d] %q: gpus_per_node must be >= 1, got %d", i, np.Name, np.GPUsPerNode)
		}
		if math.IsNaN(np.GPUMemoryGiB) || math.IsInf(np.GPUMemoryGiB, 0) {
			return fmt.Errorf("node_pools[%d] %q: gpu_memory_gib must be finite, got %v", i, np.Name, np.GPUMemoryGiB)
		}
		if np.GPUMemoryGiB <= 0 {
			return fmt.Errorf("node_pools[%d] %q: gpu_memory_gib must be > 0, got %v", i, np.Name, np.GPUMemoryGiB)
		}
		if np.InitialNodes < 0 {
			return fmt.Errorf("node_pools[%d] %q: initial_nodes must be >= 0, got %d", i, np.Name, np.InitialNodes)
		}
		if np.MinNodes < 0 {
			return fmt.Errorf("node_pools[%d] %q: min_nodes must be >= 0, got %d", i, np.Name, np.MinNodes)
		}
		if np.MaxNodes < np.InitialNodes {
			return fmt.Errorf("node_pools[%d] %q: max_nodes (%d) must be >= initial_nodes (%d)", i, np.Name, np.MaxNodes, np.InitialNodes)
		}
		if np.MinNodes > np.MaxNodes {
			return fmt.Errorf("node_pools[%d] %q: min_nodes (%d) must be <= max_nodes (%d)", i, np.Name, np.MinNodes, np.MaxNodes)
		}
		if math.IsNaN(np.ProvisioningDelay.Mean) || math.IsInf(np.ProvisioningDelay.Mean, 0) || np.ProvisioningDelay.Mean < 0 {
			return fmt.Errorf("node_pools[%d] %q: provisioning_delay.mean must be finite and >= 0, got %v", i, np.Name, np.ProvisioningDelay.Mean)
		}
		if math.IsNaN(np.ProvisioningDelay.Stddev) || math.IsInf(np.ProvisioningDelay.Stddev, 0) || np.ProvisioningDelay.Stddev < 0 {
			return fmt.Errorf("node_pools[%d] %q: provisioning_delay.stddev must be finite and >= 0, got %v", i, np.Name, np.ProvisioningDelay.Stddev)
		}
		if math.IsNaN(np.CostPerHour) || math.IsInf(np.CostPerHour, 0) {
			return fmt.Errorf("node_pools[%d] %q: cost_per_hour must be finite, got %v", i, np.Name, np.CostPerHour)
		}
		if np.CostPerHour < 0 {
			return fmt.Errorf("node_pools[%d] %q: cost_per_hour must be >= 0, got %v", i, np.Name, np.CostPerHour)
		}
	}
	// Validate instance lifecycle config.
	lm := b.InstanceLifecycle.LoadingDelay.Mean
	if math.IsNaN(lm) || math.IsInf(lm, 0) {
		return fmt.Errorf("instance_lifecycle.loading_delay.mean must be a finite number, got %v", lm)
	}
	if lm < 0 {
		return fmt.Errorf("instance_lifecycle.loading_delay.mean must be >= 0, got %v", lm)
	}
	ls := b.InstanceLifecycle.LoadingDelay.Stddev
	if math.IsNaN(ls) || math.IsInf(ls, 0) {
		return fmt.Errorf("instance_lifecycle.loading_delay.stddev must be a finite number, got %v", ls)
	}
	if ls < 0 {
		return fmt.Errorf("instance_lifecycle.loading_delay.stddev must be >= 0, got %v", ls)
	}
	if ws := b.InstanceLifecycle.WeightSource; ws != strings.TrimSpace(ws) || strings.ContainsAny(ws, " \t\n") {
		return fmt.Errorf("instance_lifecycle.weight_source must be a storage tier name such as nvme_gen4, got %q", ws)
	}
	return nil
}
