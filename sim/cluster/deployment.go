package cluster

import (
	"time"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"

	"github.com/inference-sim/inference-sim/sim"
)

// DeploymentConfig describes a cluster where all instances share identical
// hardware and model configuration. NumInstances must be >= 1.
type DeploymentConfig struct {
	// InstanceConfig is every instance's configuration (the host's settings and the engine's,
	// unopened), before a P/D pool role's own (Roles).
	sim.InstanceConfig

	NumInstances int

	// ClusterAutoscaler configures the node-count loop (cluster_autoscaler.go, #740). The zero
	// value is none: no node is ever provisioned beyond the pools' initial nodes.
	ClusterAutoscaler ClusterAutoscalerConfig

	// NewEngine builds an instance's engine through blis-schemas' engine.Engine contract, for a
	// release the compatibility engine does not model (GOAL.md); nil
	// builds the compatibility engine (sim.NewEngine). It receives the instance's index in the
	// cluster and its configuration, resolved for its pool role as the compatibility engine's is.
	// The build site (cmd/engine_build.go) supplies it, so this package names no engine
	// implementation.
	NewEngine func(index int, cfg sim.InstanceConfig) (*sim.EngineDriver, error) `json:"-" yaml:"-"`

	// WeightLoadTime prices reading an instance's resident weights from a storage tier (#1215):
	// the time for an instance of tpDegree ranks on chip gpu to load from tier. It is used when
	// InstanceLifecycle.WeightSource names a tier; the build site supplies it from the kernel of
	// the instance's chip, so this package prices nothing itself. An error means the tier cannot
	// be priced for the chip, which the build site refuses before the run starts.
	WeightLoadTime func(gpu, tier string, tpDegree int) (time.Duration, error) `json:"-" yaml:"-"`

	// DPLockstepRanks is the data-parallel width of an MoE replica (#1909): each run of this
	// many consecutive instances is one replica whose ranks step in lockstep and share one
	// router endpoint, behind vLLM's internal DP load balancer. 0 or 1 = every instance is an
	// independent engine and its own endpoint. NumInstances and every pool count must be a
	// multiple of it.
	DPLockstepRanks int

	// DPLoadBalancing is how a lockstep replica's requests reach its ranks (#1909), as vLLM
	// serve flags choose (vllm/engine/arg_utils.py:540-542, 1298-1315@3b3ffc97;
	// EngineCoreClient.make_async_mp_client, vllm/v1/engine/core_client.py:172-183@3b3ffc97):
	//   - DPLoadBalancingInternal ("" or "internal", vLLM's default) and
	//     DPLoadBalancingHybrid (--data-parallel-hybrid-lb): one endpoint per replica,
	//     whose front-end balances requests over its ranks (DPLBAsyncMPClient). Hybrid
	//     balances over one node's ranks, which is the whole replica when it fits a node.
	//   - DPLoadBalancingExternal (--data-parallel-external-lb, or
	//     --data-parallel-multi-port-external-lb): every rank serves its own port
	//     (DPAsyncMPClient, one client per rank), so the router sees and picks ranks.
	// Lockstep stepping is the same in every mode.
	DPLoadBalancing string

	// Decision trace configuration (PR13)
	TraceLevel      string // "none" (default), "decisions"
	CounterfactualK int    // routing trace: top-k scored endpoints per decision, 0 = off

	// Phase 1A: Node pool infrastructure (optional — empty = backward-compatible mode).
	// When non-empty, activates PlacementManager for GPU inventory tracking.
	NodePools []NodePoolConfig
	// ScenarioEndpointTopology is derived from the kernel-backed scenario's
	// per-rank placement, when present. It is not a second placement scheduler.
	// NodePools and this map use independent coordinates; the gateway refuses
	// topology-aware routing when both are present. NodePool-based topology is
	// outside this first routing slice until its placement and kernel pricing
	// can be aligned.
	ScenarioEndpointTopology EndpointTopologyResolver `json:"-" yaml:"-"`

	// Phase 1A: Instance lifecycle configuration (loading delay, warm-up, drain policy).
	// Zero value is safe: no loading delay, no warm-up, WAIT drain policy.
	InstanceLifecycle InstanceLifecycleConfig

	// PD disaggregation configuration (PR1)
	// When both PrefillInstances and DecodeInstances are 0, disaggregation is disabled
	// and the pipeline is unchanged (BC-PD-1).
	PrefillInstances int // Number of instances dedicated to prefill (0 = disabled)
	DecodeInstances  int // Number of instances dedicated to decode (0 = disabled)
	// SharedInstances — number of instances serving both
	// prefill and decode (shared-role pods, llm-d "prefill-decode" / legacy "both"
	// role labels). When > 0, ValidatePoolTopology accepts
	// prefill+decode+shared <= total, and BuildPoolMembershipFromIndices
	// assigns PoolRolePrefillDecode to the last `shared` indices after
	// the prefill-only and decode-only ranges.
	SharedInstances int

	// E/P/D disaggregation configuration.
	// When EncodeInstances == 0 (default), the encode stage is disabled and the
	// pipeline is byte-identical to the pre-PR simulator (BC-EPD-1).
	EncodeInstances int // Number of instances dedicated to encoding multimodal input (0 = disabled)

	// PD KV transfer configuration (PR2).
	//
	// InstanceEndpoint is where an instance's workers sit: the node and rack, in the numbering
	// of the instance's own pool (plan.Endpoint). A decode engine learns where it pulls from only
	// through its request (engine.Request.Peer), so when a decode sub-request reaches its engine
	// the cluster states the prefill instance's endpoint. Required whenever PD disaggregation is
	// enabled; NewClusterSimulator refuses a PD deployment without it. The price of the pull is
	// not the cluster's: the decode engine states the move (engine.Transfer.Move), and the
	// driver's Environment prices it (design 6.2); the cluster owns when it ends.
	InstanceEndpoint func(InstanceID) plan.Endpoint `json:"-" yaml:"-"`

	// PeerEndpoint is where an instance's workers sit, in the numbering of the instance's own pool,
	// for the engines that exchange peer messages and WRITEs (engine.PeerPlaced). Unset, engines are
	// told nothing and refuse a WRITE to a peer.
	PeerEndpoint func(InstanceID) plan.Endpoint `json:"-" yaml:"-"`
	// PeerMessageLatency is how long a peer message takes from sender to receiver, in ticks: the
	// named substitution peer_message_delivery_latency, until the ZMQ round trip is measured.
	PeerMessageLatency int64 `json:"-" yaml:"-"`

	// PDTransferContention makes concurrent handoffs share the links they cross (#1922,
	// INV-P2-2): each handoff's demand, which the Environment states with the links it crosses
	// and their full rates, enters a LinkArbiter, which divides every link max-min fairly among
	// the handoffs on it and re-rates them as handoffs start, drain and finish. A handoff alone
	// still completes at exactly its demand's AloneTime. False (the default) completes every
	// handoff as if alone on the fabric.
	PDTransferContention bool

	// PDPrefillKVHold keeps a finished prefill sub-request's KV blocks allocated on its
	// prefill instance until the decode side has pulled them, as a NIXL prefill engine does:
	// request_finished returns delay_free_blocks and records a lease deadline instead of
	// freeing (vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py:253-272@3b3ffc97;
	// push_scheduler.py:291-301@3b3ffc97 likewise). The blocks are freed when the pull
	// completes, at once when the decode side aborts the request before pulling, and at lease
	// expiry when the decode side vanishes (#1934, INV-PD-7). False frees them when the
	// prefill finishes, the behaviour before #1934.
	PDPrefillKVHold bool
	// PDPrefillSamplesFirstToken gives a P/D prefill sub-request the request's first output token
	// and max_tokens 1, as the P/D proxy sends the prefill leg (vLLM's toy_proxy_server.py:167-169;
	// llm-d's CapSingleToken), for an engine that samples it (the vLLM engine). The
	// compatibility engines model the leg without output.
	PDPrefillSamplesFirstToken bool
	// PDPush makes a P/D pair run as SGLang's disaggregation does (pd_push.go): the pools' engines
	// are SGLang's and declare the prefill and decode roles, so the gateway sends both sub-requests
	// to their engines when it dispatches the request and the engines move the KV by peer messages
	// and WRITEs, and nothing waits for the prefill to finish. A pair whose instances are not both
	// engines of that kind is refused by name. False: the vLLM pair, whose decode request is handed
	// to its engine when the prefill ends (the pull model).
	PDPush bool `json:"-" yaml:"-"`
	// PDKVLeaseUs is the handoff's kv_lease_duration in microseconds: how long a prefill
	// engine keeps a finished request's blocks for a decode side that neither pulls them nor
	// renews the lease. 0 takes the engine's default (NIXLLease).
	PDKVLeaseUs int64

	// Roles are the P/D pools' own instance configurations; empty uses the global one (BC-P2-1).
	Roles PoolRoleConfigs
	// PDPoolCapacity is how many pods each P/D pool can hold, its ranks in the scenario's layout: a
	// pod an autoscaler adds to a pool takes a free rank, and waits Pending while there is none
	// (pd_ranks.go, #2826 H3b). Zero is the pool's startup count. Read only by a P/D scale-up.
	PDPoolCapacity PDPoolCapacity

	// Phase 1C: Model autoscaler pipeline (issue #692).
	// Zero value is safe: ModelAutoscalerIntervalUs=0 disables the autoscaler entirely (INV-6).
	// ScaleToZeroIdleUs, above 0, drains all of a model's replicas after that long without a request
	// and with nothing in flight (#909). 0, the default, never does.
	ScaleToZeroIdleUs float64 `yaml:"scale_to_zero_idle_us,omitempty"`
	// ScaleFromZeroHoldUs, above 0, makes a request for a model with no replica start one and wait,
	// up to that long, for it (#908); ScaleFromZeroPollUs is how often a held request looks again
	// (0: 100 ms). 0, the default, rejects such a request as before.
	ScaleFromZeroHoldUs            float64   `yaml:"scale_from_zero_hold_us,omitempty"`
	ScaleFromZeroPollUs            float64   `yaml:"scale_from_zero_poll_us,omitempty"`
	ModelAutoscalerIntervalUs      float64   `yaml:"model_autoscaler_interval_us,omitempty"`       // tick interval in μs; 0 = autoscaler disabled
	HPAScrapeDelay                 DelaySpec `yaml:"hpa_scrape_delay,omitempty"`                   // HPA scrape lag: time from WVA metric emission to HPA acting; zero = same-tick actuation; Mean/Stddev in seconds
	ScaleUpStabilizationWindowUs   float64   `yaml:"scale_up_stabilization_window_us,omitempty"`   // HPA scale-up stabilization window in μs; 0 = act on first signal (HPA default)
	ScaleDownStabilizationWindowUs float64   `yaml:"scale_down_stabilization_window_us,omitempty"` // HPA scale-down stabilization window in μs; 0 = no stabilization (pass immediately). Set to 300,000,000 (= 5 minutes) to match the Kubernetes HPA default.
	// AutoscalerAnalyzerConfig holds V2SaturationAnalyzer thresholds.
	// Zero values are safe: NewClusterSimulator applies WVA reference defaults
	// (KvCacheThreshold=0.8, ScaleUpThreshold=0.8, ScaleDownBoundary=0.4, AvgInputTokens=512).
	AutoscalerAnalyzerConfig V2SaturationAnalyzerConfig `yaml:"autoscaler_analyzer,omitempty"`
	// AutoscalerAnalyzer selects the analyzer (inference-sim#2063): v2-saturation (the default, whose
	// thresholds are AutoscalerAnalyzerConfig) or threshold, a target-value rule on one signal.
	AutoscalerAnalyzer AnalyzerSelection `yaml:"autoscaler_analyzer_selection,omitempty"`
	// CollectorWindowSize, above 0, makes the autoscaler's collector a WindowedCollector that keeps
	// that many ticks of readings and fills the latency fields from per-tick deltas (#1141). 0, the
	// default, uses the plain collector.
	CollectorWindowSize int `yaml:"collector_window_size,omitempty"`
}

// resolveConfigForRole returns the configuration an instance in the given pool role is built
// with: a prefill pool's or a decode pool's own (Roles), or the global one. A shared-role
// (prefill-decode) pod takes the decode pool's, "decode wins" per issue #1276 D-2 (matches the
// spirit of llm-d's allowsNoLabel=true decode default; a shared pod is decode-capable in every
// deployment, and picking decode avoids oversizing TP for pods that also do prefill). The
// encode pool uses the global configuration (GAP-4 design doc D6).
func (d DeploymentConfig) resolveConfigForRole(role PoolRole) sim.InstanceConfig {
	switch role {
	case PoolRolePrefillDecode, PoolRoleDecode:
		if d.Roles.Decode != nil {
			return *d.Roles.Decode
		}
	case PoolRolePrefill:
		if d.Roles.Prefill != nil {
			return *d.Roles.Prefill
		}
	}
	return d.InstanceConfig
}
