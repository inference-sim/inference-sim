# BLIS System Invariants

Invariants are properties that must hold at all times during and after simulation. They are verified by invariant tests (see R7) and checked during self-audit (Step 4.75).

## How to use this registry

**The resolution rule (#1721):** *if an invariant ID appears in code, it must be resolvable from this registry.* An ID a reader cannot look up is worse than no ID — `INV-A` was cited 11 times and printed `"INV-A violation on node %s"` at runtime while being documented nowhere. The registry therefore lists **every** `INV-*` ID cited in `sim/` or `cmd/`.

`TestInvariantRegistry_ResolvesEveryCitedID` (`sim/inv_registry_complete_test.go`) enforces it: it fails, naming the ID and where it is cited, when `sim/` or `cmd/` cites an ID this registry does not resolve. To list the IDs by hand:

```bash
git grep -ho 'INV-[A-Za-z0-9-]*' -- 'sim/**' 'cmd/**' | sort -u
```

Every result must appear in the index below. (`INV-6-safe` in `sim/workload/fixed_accumulate_test.go` is a known false positive — it is the adjective "INV-6-safe", not an ID.) The test names that false positive in a constant, so another such adjective is a decision, not a silent regex change.

Resolvable does not mean restated in full. Where a design plan is already authoritative for a feature-local invariant (the LoRA control plane), this registry carries a **pointer line** and the plan keeps the prose. Full entries live here for everything else.

**Grouping.** Entries are grouped so a reader can tell a whole-system guarantee from one module's internal rule at a glance:

| Group | What it means | If it is violated |
|---|---|---|
| **Run-level** | A property of the whole run's accounting, output, or forward progress. Applies to any run of a configuration it is defined for, rather than to one subsystem. | The simulator is wrong, wherever the bug lives. |
| **Subsystem** | Scoped to one subsystem or one optional feature. | That subsystem is wrong; elsewhere the invariant is not applicable. |
| **Code-boundary** *(cross-cutting)* | A rule about which code may read or do what — not a statement about simulation state. | The code is structurally wrong even if today's output looks right. |

The first two grade by **scope**; code-boundary grades by *kind*, so it sits alongside them rather than between them, and code-boundary rules also appear inside subsystem entries (`INV-L6`, and `INV-P2-1`'s no-global-mutation clause).

**Section order within a group is by ID, with one deliberate exception:** an invariant that *mirrors* another is sited beside the one it mirrors, because the contrast is the point (`INV-14` sits after `INV-2`, and `INV-15` after `INV-3`). The Index below is the authoritative by-ID lookup; do not read section order as a numbering claim.

Grouping is **orthogonal to the hypothesis-family mapping** below: the family says which experimental campaign validates an invariant, the group says how far its blast radius reaches.

**Hypothesis family mapping:** INV-1 through INV-3, INV-5, INV-6, INV-10 (session causality), and INV-13 (run/replay parity) belong to the **Scheduler invariants (safety/liveness)** family. INV-4 (KV cache conservation), INV-7 (signal freshness), INV-8 (work-conserving property), INV-9 (oracle knowledge boundary), INV-11 (session completeness), and INV-12 (Phase 1 completeness under priority preemption) belong to the **Structural model** family. The PD disaggregation invariants (INV-PD-*) and pool/transfer invariants (INV-P2-*) below are feature-scoped structural invariants for disaggregated serving. The six **enforcement-anchored** invariants promoted by #1772 (INV-14 … INV-19) belong to no family: each is anchored by a runtime assertion in production code rather than by an experimental campaign, which is what made them discoverable at all (see the note below).

**Enforcement-anchored entries (#1772).** INV-14 … INV-19 were promoted by reading every runtime assertion whose message says an internal state is impossible — a `panic`, or in INV-19's case a `logrus.Warnf` — and declaring the property it protects. Each was *already* written down in executable form before it had an ID; none is inferred from a structural pattern. Two consequences for a reader. First, each entry names an **Enforced** site as well as a **Verification** test, and the enforced site is the primary anchor: a reviewer editing that function is the audience. Second, the method has a floor but no ceiling — a property upheld without being checked is invisible to it, so the absence of an entry for a subsystem is not evidence that the subsystem has no invariants. Config-struct `Validate()` methods are deliberately excluded: they guard *user input*, not system state, and R3 already covers them.

## Index

Ordered by ID, since the common use is resolving an ID seen in code.

| ID | Group | Subsystem |
|---|---|---|
| [INV-1](#inv-1-request-conservation) Request conservation | Run-level | — |
| [INV-2](#inv-2-request-lifecycle) Request lifecycle | Run-level | — |
| [INV-3](#inv-3-clock-monotonicity) Clock monotonicity | Run-level | — |
| [INV-4](#inv-4-kv-cache-conservation) KV cache conservation | Subsystem | KV cache |
| [INV-5](#inv-5-causality) Causality | Run-level | — |
| [INV-6](#inv-6-determinism) Determinism | Run-level | — |
| [INV-7](#inv-7-signal-freshness-hierarchy) Signal freshness hierarchy | Subsystem | routing / observability |
| [INV-8](#inv-8-work-conserving-property) Work-conserving property | Run-level | — |
| [INV-9](#inv-9-oracle-knowledge-boundary) Oracle knowledge boundary | Code-boundary | control plane |
| [INV-10](#inv-10-session-causality) Session causality | Subsystem | sessions |
| [INV-11](#inv-11-session-completeness) Session completeness | Subsystem | sessions |
| [INV-12](#inv-12-phase-1-completeness-under-priority-preemption) Phase 1 completeness | Subsystem | batch formation |
| [INV-13](#inv-13-runreplay-parity) Run/replay parity | Run-level | — |
| [INV-14](#inv-14-instance-lifecycle-transitions) Instance lifecycle transitions | Run-level | — |
| [INV-15](#inv-15-arrival-ordering-into-the-cluster) Arrival ordering into the cluster | Run-level | — |
| [INV-16](#inv-16-inv-17-retired) Gateway queue counter consistency — *retired* | Subsystem | gateway queue |
| [INV-17](#inv-16-inv-17-retired) Shed victim is the flow tail — *retired* | Subsystem | gateway queue |
| [INV-18](#inv-18-retired) Prefix-cache LRU structural consistency — *retired* | Subsystem | routing / observability |
| [INV-19](#inv-19-scale-decisions-carry-a-non-zero-delta) Scale decisions carry a non-zero delta | Subsystem | autoscaling |
| [INV-A](#inv-a-gpu-conservation) GPU conservation | Subsystem | cluster placement |
| [INV-A2](#inv-a2-placement-failure-visibility) Placement failure visibility | Code-boundary | autoscaler / actuator |
| [INV-AX1 … INV-AX4](#agentic-replay) Agentic replay: conservation, dependency causality, lane bound, sending window | Subsystem | agentic replay |
| [INV-BC-DP1](#retired-latency-model-invariants) Dense DP=1 step-time byte-identity — *retired* | Subsystem | latency model |
| [INV-K1](#inv-k1-no-blis-side-draft-cost) No BLIS-side draft cost | Subsystem | latency model |
| [INV-K2](#inv-k2-rejected-drafts-do-not-advance-computed) Rejected drafts do not advance Computed | Subsystem | latency model / batch formation |
| [INV-M1](#inv-m1-measured-window-accounting-closes) Measured-window accounting closes | Subsystem | metrics output |
| [INV-M2](#inv-m2-derived-aggregates-are-exactly-their-definitions) Derived aggregates are exactly their definitions | Subsystem | metrics output |
| [INV-M3](#inv-m3-cluster-cache-hit-rate-is-prompt-lookup-weighted) Cluster cache hit rate is prompt-lookup-weighted | Subsystem | metrics output / KV cache |
| [INV-M4](#inv-m4-only-the-phase-decides-what-is-measured) Only the phase decides what is measured | Subsystem | metrics output |
| [INV-K3](#inv-k3-a-sequences-bounded-state-is-held-on-demand-and-gated-at-admission) A sequence's bounded state is held on demand and gated at admission | Subsystem | KV cache |
| [INV-K4](#inv-k4-a-speculating-request-holds-its-verify-width-and-lookahead) A speculating request holds its verify width and lookahead | Subsystem | KV cache / batch formation |
| [INV-K5](#inv-k5-the-recorded-acceptance-is-the-simulated-one) The recorded acceptance is the simulated one | Code-boundary | CLI / latency model |
| [INV-K6](#inv-k6-the-offload-tiers-hold-whole-chunks) The offload tiers hold whole chunks | Subsystem | KV cache / offload |
| [INV-K7](#inv-k7-a-cpu-tier-hit-waits-for-its-load) A CPU-tier hit waits for its load | Subsystem | KV cache / offload |
| [INV-K8](#inv-k8-a-loaded-prefix-is-computed-not-in-flight) A loaded prefix is computed, not in flight | Subsystem | KV cache / offload |
| [INV-K9](#inv-k9-the-admission-gate-counts-the-computed-prefix-against-the-window-cap) The admission gate counts the computed prefix against the window cap | Subsystem | KV cache |
| [INV-K10](#inv-k10-an-engine-starts-only-if-one-max_model_len-request-fits-its-kv-cache) An engine starts only if one max_model_len request fits its KV cache | Code-boundary | CLI / KV budget |
| [INV-K11](#inv-k11-each-prompt-block-is-hashed-once-per-engine) Each prompt block is hashed once per engine | Subsystem | KV cache (efficiency) |
| [INV-L1 … INV-L7](#lora-control-plane) LoRA control plane — *stated in the LoRA design plan; pointer lines here* | Subsystem | LoRA |
| [INV-P2-1, INV-P2-2](#pools-and-kv-transfer) Pools and KV transfer | Subsystem | pools / KV transfer |
| [INV-R1](#inv-r1-admission-demand-queues-on-the-shape-the-engine-states-in-arrival-order) Admission demand queues on the shape the engine states, in arrival order | Subsystem | latency model / front end |
| [INV-PD-1 … INV-PD-9](#pd-disaggregation) PD disaggregation | Subsystem | PD |
| [INV-W3](#inv-w3-cohort-expansion-purity) Cohort expansion purity | Subsystem | workload generation |
| [NS-6](#ns-6-catalog-is-authoritative-and-read-only) Catalog is authoritative and read-only | Code-boundary | CLI / model catalog |

---

## Run-level invariants

These hold for every configuration. A violation is a simulator bug regardless of which subsystem introduced it.

### INV-1: Request Conservation

**Statement:** At simulation end every injected request is accounted for in exactly one bucket. The canonical form is the **ten-term cluster** equation:

`injected_requests == completed_requests + still_queued + still_running + dropped_unservable + timed_out + routing_rejections + gateway_queue_depth + gateway_queue_rejected + gateway_evicted + gateway_expired`

**Single-instance specialisation:** a single-instance simulation has no cluster router, no gateway queue, so the last five terms are identically zero and the equation reduces to five:

`injected_requests == completed_requests + still_queued + still_running + dropped_unservable + timed_out`

**Which form to assert:** the five-term form is valid **only** for a single-instance simulation. A cluster-level assertion must use all ten terms. Before #1721 this statement claimed the five-term form held "at simulation end (all levels)" and presented the cluster equation as a secondary "extension" — which is self-contradicting, and is why #1720 found 18 cluster-level tests asserting the narrower equation. Any shared conservation helper should be generated from the ten-term list above.

**Cluster-only term definitions.** The five cluster-only buckets are the outcomes of the embedded llm-d router (`sim/llmd`), which makes every admission, routing and flow-control decision; each router outcome maps to exactly one bucket in `sim/llmd/gateway.go` (`classify`). `routing_rejections` counts requests no endpoint could serve (no candidates, or every filter and screener eliminated all). `gateway_queue_depth` counts requests still waiting in the router's flow control at the end of the run. `gateway_queue_rejected` counts requests flow control rejected because its queues were at capacity. `gateway_expired` counts requests that waited in flow control past their queue-wait budget (TTL). `gateway_evicted` counts dispatched requests the router revoked in flight (flow control's `enableEviction`): BLIS aborts the request on its engine, and a disaggregated one at the stage it is in (its queued prefill, waiting for decode KV, its KV transfer, whose reserved decode KV is released, or its decode), exactly once; a handoff waiting for decode KV is evicted at once and its held prefill KV is freed as for a decode abort (`NIXLDecodeRejected`). There is no encode-stage bucket: in a supported E/P/D configuration the router places multimodal requests on encode pods (`TestEncode_RouterPlacesMultimodalRequestsOnEncoders`), and it treats the encode stage as optional, so a topology with no encode pods runs the request without one. A whole-request routing failure that involves encode selection is classified by the router's own outcome like any other: `routing_rejections` when no endpoint could serve it, and `gateway_*` for flow control. Requests an admission check refused (an admitter plugin, or the legacy admission controller shedding a sheddable request from a saturated pool) are `rejected_requests` and close the full-pipeline equation below. Each terminal bucket is mutually exclusive — a request lands in exactly one. The former `gateway_queue_shed` bucket is gone with BLIS's own gateway queue: llm-d never sheds a queued request to admit another. Single-instance simulations have no cluster router or gateway queue; all **five** cluster-only terms are always zero there.

**Full pipeline:** `num_requests == injected_requests + rejected_requests`; in the `Result` ledger, `generated == injected + rejected`.

**Verification:** every cluster-level conservation assertion in the tree goes through one shared helper (#1720). `sim/llmd/flowcontrol_test.go` — `TestFlowControl_INV1_UnderCapacityRejectionAndTTLExpiry` drives the real router's flow control into both capacity rejections and TTL expiries, so it is the conservation test that exercises the `gateway_queue_rejected` and `gateway_expired` buckets. `sim/llmd/eviction_test.go` (`TestFlowControl_InFlightEviction`, `...Disaggregated`) and `sim/cluster/pd_eviction_test.go` (`TestEvict_DisaggregatedAtEachStage`) exercise `gateway_evicted`. The CLI output carries the whole ledger: the `Result` document's `requests` section states every term under its INV-1 name (`completed` for `completed_requests`, `injected` for `injected_requests`, `timed_out` for `timed_out`), plus `rejected` and `generated`, and blis-schemas' validator checks both clauses on every emission, a failure being fatal (#1871). `generated` is the cluster's own arrival count (`ClusterSimulator.Arrivals`), observed at the cluster boundary independently of the buckets, so the ten-term clause checks the run rather than restating a sum.

**How to assert it (#1720).** Do not hand-roll a sum. There is one helper per observation layer, and each takes `total` and `rejected` separately rather than a pre-subtracted `injected`, so a fixture that must not reject anything can pass a `noRejections` constant and have a spurious rejection break the equation. Note what that does *not* do: folding the pipeline clause into the same equality means a failure cannot be attributed to one clause or the other, and `total == injected + rejected` is an identity once `injected` is derived that way. Two call sites check the pipeline clause separately, against the length of the `Metrics.Requests` map — the only observation of injected that is independent of the counters. The map is not a general-purpose baseline. The four drop guards, the drain-redirect path and the PD parent collapse delete from it, so a fixture exercising any of those undercounts. Timeout paths are the opposite trap: they do **not** delete, so a timed-out request stays in the map and a fixture with timeouts overcounts. Both call sites guard the precondition they rely on.

- `assertClusterINV1Conservation` (`sim/cluster/inv1_conservation_test.go`) — the ten-term equation; use it for anything cluster-level. `total` must come from a source independent of the metrics under test, normally `len(requests)`. The helper's doc comment states the three preconditions under which that identity holds: an eager slice request source, all arrivals inside the horizon, and no session follow-ups.
- `assertInstanceINV1Conservation` (same file) and `assertINV1Conservation` (`sim/inv1_conservation_test.go`) — the five-term specialisation, for per-instance metrics only.
- `clusterConservationHolds` (`cmd/dp_placement_test.go`) — the CLI-level check: the `Result`'s `requests.generated` equals the count the fixture generated, and `injected` equals the eleven terminal buckets (`result.Requests.Terminal`). `cmd/result_output_test.go` `TestResult_RequestsLedgerIsTheElevenTermFormPlusRejectedAndGenerated` exercises a cluster-only bucket (flow-control rejections) through the CLI (#1746).

Two guard tests keep that arrangement honest. `TestINV1_HelperMatchesRegistry` diffs the helpers' term lists against the two equations stated above, so editing this section without editing the tests fails rather than drifting. `TestINV1_NoInlineClusterConservationSums` and its `sim/` counterpart walk the AST of every test file in their package and reject a newly hand-rolled sum. Both call `internal/invariantscan`, which resolves locals and `+=` accumulation, walks subtraction and comparison as well as addition, and distinguishes a conservation ledger from the other multi-bucket expressions in the tree (INV-5's non-vacuity floors, the shed-accounting identity) by requiring an instance-side bucket. Laundering through locals was the shape of one of the three sites that omitted a bucket, and it is the reason the guard is AST-based rather than a grep. `cmd/` has no such guard: its conservation checks read the `Result` ledger, which blis-schemas' `Requests.Terminal` sums, so there is no inline sum to scan.

**Exclusivity, and the count it is checked against ([DEV-9](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s8-10), #1745, #1226, #1917).** Each request's fate is written once, by `sim.FateLedger.End` (`sim/fate.go`); a second write is an error that fails the run, so a request cannot land in two buckets. The ledger keeps its own count of the requests created, at `ClusterSimulator.pushArrival` (or, under an arrival gate, when the gate admits the request), and at the end of every run `ClusterSimulator.checkFates` (`sim/cluster/fates.go`) requires created == fates written and each fate's count to equal its INV-1 bucket. A request created whose arrival falls after the horizon ends `not_started`, and one the horizon catches in the cluster's event pipeline ends `queued_at_horizon`; neither is lost from the count. Tests: `TestFates_KnownBadScenarioPerFate` (one known-bad scenario per fate), `TestFates_ArrivalCountCheckFailsOnAMissingFate`, `TestFates_DisagreementWithINV1BucketsFailsTheRun` (`sim/cluster/fates_run_test.go`), `TestFateLedger_SecondWriteFails` (`sim/fate_test.go`).

**Evidence:** Issue #183 — a silently-dropped request violated conservation for months.

**Experimental validation:** H12 confirmed conservation across 10 policy configurations (67 invariant checks) — including round-robin, least-loaded, weighted (multiple scorer configs), SJF, priority-FCFS, token-bucket admission, and always-busiest. H8 confirmed conservation under extreme KV pressure (15 configurations). Full preemption-path validation is blocked by the panic bug (#293).

**Additional evidence (hardening wave):** Issue #498, fix #504 — `InjectArrival` silently accepted requests with `ArrivalTime > Horizon`, registering them in `Metrics.Requests` but never firing the arrival event. This broke conservation accounting (LHS included the request, RHS never completed it). Fix: log warning on beyond-horizon injection.

### INV-2: Request Lifecycle

**Statement:** Requests transition `queued -> running -> completed`. No invalid transitions. Requests not completed before horizon remain in current state.

**Verification:** State machine assertions in request processing code.

**Preemption edge (running -> queued):** as vLLM's `_preempt_request` (`sched/scheduler.py:1956-2001` at 3b3ffc97), a preempted request frees its blocks and its computed tokens return to 0, but the output it emitted stands: it resumes as one prefill of prompt and output (`Request.PrefillEnd`; vLLM schedules `num_tokens - num_computed_tokens`, `:1411`), whose step samples its next token. Its TTFT is its first prefill's, its inter-token history is kept and the resumed token's interval runs from its last token. `TestSimulator_PreemptionKeepsOutputAndResumesInOnePrefill` (`sim`).

**The state machine at client granularity ([SIM-8](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-4)).** `sim.FateLedger` holds each request's lifecycle: created, arrived, ended. A created request may only end `not_started`; an arrived one may end in any other fate (completed; dropped, with a reason; timed out; in flight or queued at the horizon); an ended one has no edge. The edge table is `validLifecycleEdges` (`sim/fate.go`), tested by `TestFateLedger_TransitionTable`. Identifier reuse is refused (`TestFateLedger_IDReuseFails`). The engine-side states above (queued, running, waiting for remote KV) are the states of a request on one engine; a P/D request's stages are states of its sub-requests, each with an edge to an end state. Code that ends a request writes its fate before the gateway, a session driver or a hook is told.

**Contrast with INV-14 (#1772):** the *instance* lifecycle is the same class of invariant with the opposite protection profile — it has a legal-transition table, a single mutation choke point that panics, and an edge-table test, while INV-2 has a registry entry and no enforcement (request state is written directly at many sites). The two entries are sited adjacently for exactly that reason.

### INV-14: Instance Lifecycle Transitions

**Statement:** an instance's `State` changes only along an edge of `validInstanceTransitions`. Any other transition is a programming error and panics. Two clauses:

1. **Legal edges.** `Scheduling → {Loading, Terminated}`, `Loading → {WarmingUp, Active, Terminated}`, `WarmingUp → {Active, Draining, Terminated}`, `Active → {Draining, Terminated}`, `Draining → {Terminated}`, `Terminated → {}`. The edge set is **monotone**: every legal edge advances the instance along `Scheduling < Loading < WarmingUp < Active < Draining < Terminated` and none regresses, so a terminated instance never becomes active again and a draining one never reloads.
2. **The seeding carve-out.** When `State == ""` — lifecycle tracking is not enabled for the run — the *first* `TransitionTo` call is accepted **unvalidated** and seeds `State`; every subsequent call on that instance is validated normally. This is a documented backward-compatibility path, not an oversight, and it is stated here rather than left for a reader to discover: it means clause 1 constrains an instance's second and later transitions, and a test that asserts an illegal edge panics must set `State` first or it will observe the seeding path instead.

**Why run-level:** an instance that regresses to `Active` after `Terminated` corrupts routing, placement accounting and the run's forward progress, not one subsystem's internals — the blast radius is the whole run's output.

**Enforced:** `sim/cluster/instance.go` — the table at `:416`, and `TransitionTo` at `:434` with two panics: an unrecognised source state (`:436`) and an illegal edge (`:439`). `TransitionTo` is the **only** writer of `State` outside construction, which is what makes the table load-bearing rather than advisory.

**Verification:** `sim/cluster/instance_lifecycle_test.go` — `TestInstanceStateMachine_ValidTransitions` (legal/illegal edge table asserting a panic on exactly the illegal edges) and `TestInstanceStateMachine_NoBackwardTransitions` (the monotonicity law, checked over the whole table rather than over sampled edges, so a newly added backward edge fails without the table's test cases being extended). `TestINV14_SeedingCarveOutAcceptsAnyFirstTransition` covers clause 2, which the edge table cannot reach — it assigns `State` before every call, so it never exercises the empty-state path.

### INV-3: Clock Monotonicity

**Statement:** Simulation clock never decreases. Every **processed** event's timestamp >= the previous processed event's timestamp — except when restoring an optimistic advance after a lazily-cancelled event, where no event was processed.

**Verification:** Clock is advanced in the event loop only via min-heap extraction (`sim/event_queue.go`), which guarantees non-decreasing order; `sim.EngineDriver.ProcessNextEvent` (`sim/engine_driver.go`) returns a cancelled wake or an orphaned timeout without advancing the clock (`Skipped`). `sim/cluster/cluster_test.go` — `TestClusterSimulator_SharedClock_MonotonicGlobal` and `TestClusterSimulator_ClockMonotonicity_ClusterDominatesInstances` — and `sim/cluster/progress_hook_test.go` — `TestClusterSimulator_ProgressHook_SnapshotClockMonotonicity` — assert it at the cluster level.

The *cluster* `prevClusterClock` restore described below is **executed** by `TestClusterSimulator_OrphanedTimeout_DoesNotInflateSimEndedTime` (`sim/cluster/cluster_test.go`) — a second test of this kind, `TestClusterSimulator_SupersededIdleWake_DoesNotAdvanceClusterClock`, went with the offload-deferral end-to-end test when the engine moved to blis-vllm — but **no test can assert the restored value**, and neither claims to. Nothing observable depends on it: aggregated `SimEndedTime` is a max over per-instance metrics, each taken from that *instance's* clock, and `c.clock` is reassigned at the top of every loop iteration, so deleting the restore leaves the end-of-run cluster clock, max instance clock and `SimEndedTime` identical (measured). Its only reader is a progress snapshot delivered in the same iteration, which the restore keeps from reporting a no-op's timestamp.

**The carve-out, and why it is not a violation:** `sim/cluster/cluster.go` advances the cluster clock to an instance's next event time *before* the event is known to be real, then restores the previous value when `ProcessNextEvent()` turns out to have skipped a lazily-cancelled event (`prevClusterClock`). Two kinds are skipped this way, and the restore mirrors both (`sim/cluster/cluster.go:883-888`): a `TimeoutEvent` whose request already completed, and — since #1886 — a `StepEvent` reporting `Cancelled()`, an idle wake that `scheduleStepBy` superseded because work arrived before the wake tick. Neither no-op may advance the cluster clock, so the advance is undone. Nothing was processed across that pair of assignments, which is why the statement is scoped to *processed* events. One further case: the horizon guard between the advance and the restore reads the optimistically advanced clock and can `break` out of the loop, leaving the advance in place unrestored — benign, because the cluster's reported `SimEndedTime` comes from per-instance `Finalize` as `min(Clock, Horizon)`, progress snapshots clamp, and `ClusterSimulator.Clock()` has no production caller. This also means a test asserting on the raw `c.clock` field would fail here and look like a real bug — assert on processed event timestamps instead.

**Not to be confused with INV-15 (#1772):** INV-3 constrains the clock the simulator *advances*; INV-15 constrains the arrival stream the simulator is *given*. They are adjacent because the arrival-hook guard used to cite INV-3, and the two have different repair procedures — see below.

### INV-15: Arrival Ordering into the Cluster

**Statement:** the fresh-arrival stream delivered to `ClusterSimulator`'s arrival hook is non-decreasing in effective arrival time. For consecutive hook firings, `timeUs(n+1) >= timeUs(n)`. Clearing the hook (`SetArrivalHook(nil)`) resets the floor to zero, so a subsequently installed hook starts from a clean baseline rather than inheriting the previous stream's high-water mark.

**Why it is its own entry, and not INV-3 or INV-6.** Before #1772 the guard attributed itself to "INV-3/INV-6 violation". It is neither. INV-3 is a property the event loop *establishes* — the min-heap makes processed timestamps non-decreasing whether or not anything asserts it. INV-6 is a property of stdout. This is a **precondition on an input**: whatever feeds the hook (the workload generator, closed-loop session follow-up scheduling, the `blis run` trace writer) must supply ordered arrivals, and nothing inside the cluster can make that true. The distinction is operational, not taxonomic — it is the difference between the two repairs a violation admits:

| If it were INV-3 | It is INV-15 |
|---|---|
| Fix the clock or the event ordering | Fix the arrival source |

**What it buys.** The hook exists so `blis run --trace-output` can capture TraceV2 records at the arrival boundary (#1440) instead of sorting a post-run request list. Ordered-by-construction is the whole reason that replacement is sound: records emerge already in arrival order, so the exported trace needs no downstream sort, and INV-13 (replay reads the same trace the run produced) rests on it. A violation would silently produce an out-of-order trace, which is why it is a panic rather than a warning.

**Scope:** fresh arrivals only. `REDIRECT` re-injections (`req.Redirected`) do not fire the hook at all and are outside the statement — the drain policy reroutes them internally and a trace record for them would be spurious or duplicated. Beyond-horizon follow-ups likewise never reach the hook, because their `ClusterArrivalEvent` never executes.

**Enforced:** `sim/cluster/cluster.go:740` — `fireArrivalHook` panics when `timeUs < lastArrivalHookTime`, naming the request and both timestamps.

**Verification:** `sim/cluster/arrival_hook_test.go` — `TestArrivalHook_PanicsOnNonMonotonicArrival` (the guard fires), `TestSetArrivalHook_NilClearResetsMonotonicityFloor` (the floor-reset clause), and `TestArrivalHook_FiresOncePerInitialRequest` / `TestArrivalHook_FiresForSessionFollowUps` (the ordinary streams satisfy it, so the guard is not vacuously true).

### INV-5: Causality

**Statement:** `arrival_time <= enqueue_time <= schedule_time <= completion_time` for every request. Four timestamps, so three links — each of which must be asserted on its own.

**Verification:** `sim/cluster/causality_test.go` — `TestINV5_Causality_FullChain` asserts each link separately against a fixture with the gateway queue active, splitting the enqueue link at the *measured* gateway dispatch instant (`Request.GatewayDispatchTime`) rather than inferring it from the instance-side delay. `TestINV5_Causality_SingleInstancePath` covers the no-gateway path, where the chain reduces to `arrival <= schedule <= completion`.

Two things to preserve if you touch it. Both metric-map reads must be two-value: the scheduling-delay and completion-time keys are deleted and only conditionally re-added for PD parent requests, so a bare index yields zero and silently inverts the comparison. And each link carries its own non-vacuity floor, because a request still in the gateway queue at the horizon legitimately has no dispatch timestamp — one global counter would either fail for the wrong reason or hide a fixture that stopped exercising the gateway.

**Which timestamps.** All in ticks (µs) on the shared cluster clock. `arrival` is `Request.ArrivalTime`, never re-stamped as a request moves between instances. `enqueue` is `Request.GatewayEnqueueTime`, assigned from the router-state clock in `FlowControlAdmission.Admit` and **reset to 0** for rejected and shed-victim requests — so 0 means "no gateway timestamp", and a fixture whose arrivals start at tick 0 cannot distinguish the two cases. `schedule` is `ArrivalTime + Metrics.RequestSchedulingDelays[id]`, since the stored delay is arrival-relative. `completion` is `Metrics.RequestCompletionTimes[id]`, absolute and `float64`; compare in `float64` rather than truncating.

**The weaker property, and why it is not this invariant (#1720, Finding 2).** Many tests assert `TTFT >= 0` and `E2E >= TTFT`. That is a valid property and worth keeping, but both quantities are measured *from arrival*, so together they only say the last token follows the first: the enqueue and schedule links are untouched by it. Before #1720 every test citing INV-5 asserted only that pair.

### INV-6: Determinism

**Statement:** The same resolved input at the same revisions yields a byte-identical `Result` document (stdout of `blis run` and `blis replay`, #1871) outside its `runtime` block. The resolved input is the document's `input` (scenario, deployment, run controls, `--policy-config` bundle); the revisions are its `revisions` (the BLIS build, blis-schemas, blis-latency-kernel, the llm-d router, the engine model, and the catalog's and registry's git revisions). `runtime` holds wall-clock time, the start time and host facts, and nothing else. Two runs on inputs at different revisions (a catalog edited without committing reads `-dirty`) are different inputs: their `revisions` differ, and nothing else may.

**Verification:** Run the same input twice; compare the two `Result` documents with `runtime` removed (`cmd/result_output_test.go` `TestResult_DeterministicOutsideRuntime`; the shared helper `withoutRuntime` in `cmd/result_testhelpers_test.go` is what every same-input comparison in `cmd/` uses). `TestCatalogProvenance_RunCLI_RecordsCatalogAndKeepsStdoutIdentical` pins the data clause: a catalog edited in place changes its content hash in `data.catalog`, and the Result is otherwise byte-identical outside the data record and `runtime`. Wall-clock timing and every other diagnostic go to stderr.

**Common violation sources:**
- Go map iteration feeding output ordering (R2)
- Floating-point accumulation order dependencies
- Wall-clock-dependent or unnamed randomness (every draw comes from a named stream, `sim.NewStream`; `TestX6_NoUnnamedRandomness` refuses any other)
- Stateful scorers with non-deterministic internal state

**The embedded llm-d router.** The router is a deterministic function of its configuration, the seed and the sequence of calls BLIS makes, because every hidden input it has in a process is closed by the fork's hosting seam (`pkg/common/hosting`) and BLIS's discrete-event runtime (`sim/llmd/runtime.go`): its clock is the simulation clock on a fixed epoch; every goroutine it would start runs as a coroutine under one baton (`sim/llmd/coroutine.go`), so exactly one of the simulation and the router runs at any time and blocking waits (`Park`) resume in spawn order; its deadlines are simulation events; its random draws come from per-run streams derived from the seed; map-order tie-breaks become a seeded shuffle of a sorted order; and its logs go to stderr. Verification: `sim/llmd/determinism_test.go` — `TestDeterminism_AcrossProcesses` runs the same simulations in separate processes at `GOMAXPROCS` 1 and 8 (Go randomizes map iteration per process) and `TestDeterminism_SameProcessRepeat` repeats them in one process (shared router state); every `sim/llmd` test asserts no router coroutine survives `Stop`. Upstream release updates are guarded by the fork's `hack/hosting-lint`, which fails CI on any new direct clock, timer, deadline, goroutine or process-wide random draw on a router path.

**Streaming generation (#1441, #1442, #1451):** `blis run` has one generation path, the streaming source, and v0.18.0 deleted the eager generator and `--lazy-generation` (#1451), which retired the eager ≡ lazy sub-invariant. Every value is drawn from a named stream (`sim.NewStream`, [DEV-6](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s8-10)): a request's draws are named by its client, purpose and position. Determinism of the streamed workload is enforced at the CLI layer by `cmd/parity_run_replay_test.go`: `TestParity_RunStdout_DeterministicAndEagerLazyIdentical` (same seed, same `Result` outside `runtime`; the name is kept because the invariant registry names it) and `TestParity_RunReplay_TraceByteIdentity_Matrix` (byte-identical exported traces across two runs at the same seed).

### INV-8: Work-Conserving Property

**Statement:** After every step completion, if the engine has work waiting, the driver steps it again (a step-end or wake event exists in the event queue). The simulator must not idle while there is work waiting.

**Verification:** `sim/engine_driver_test.go`: `TestEngineDriver_StepsBackToBackAndStopsWhenIdle` and `TestEngineDriver_ArrivalDuringAStepWaitsForIt`; the engine's own liveness (`NextWake` after a schedule that ran nothing) is blis-schemas' `enginetest` conformance law, which blis-vllm's engines pass.

**Evidence:** H-MMK experiment (PR #325) — without the work-conserving fix, W_q error was 151,000% at ρ=0.3. After fix, error dropped to 47% (the remaining error comes from discrete step processing, not a bug).

**Additional evidence (hardening wave):** Issue #349, fix #519 — Go `range` over mutable `RunningBatch.Requests` during `FormBatch` Phase 1 visited evicted requests, triggering 102K+ cascading preemptions with zero completions. The simulator never made forward progress (zero completed requests = INV-8 violation). See R21.

**Data-parallel lockstep (#1909):** for the ranks of one DP group the property holds per group: while any rank has work, the group steps as one engine (the engine's DP group, `engines/vllm/core/vllm/dpgroup.go`, driven by `sim/engine_driver_group.go`).

**Code location:** the engine's loop, `engines/vllm/core/vllm`; `sim.EngineDriver` steps it whenever it has work (`sim/engine_driver.go`).

**One forward pass at a time.** Work-conserving never means overlapping: a step triggered by new work on an idle instance starts no earlier than the end of the step still executing (`TestEngineDriver_ArrivalDuringAStepWaitsForIt`). Under async scheduling the engine may queue a second batch (`InFlightLimit`), which runs after the first (`TestEngineDriver_SecondBatchInFlightWaitsForTheGPU`).

**The progress watchdog ([SIM-7](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-4)).** Work-conserving is not progress: an engine can step forever while no request changes state. `sim.EngineDriver` counts the steps since one last emitted a token or finished a request; past `EngineDriverConfig.StallSteps` (default `sim.DefaultStallSteps`, far above the chunked-prefill steps of any served prompt) the run fails with `sim.ErrNoProgress`. It also counts the schedules in a row that run no forward pass (a dummy-only or empty batch) while the engine still asks to be stepped, against the same limit; a forward pass, a token, a finish, a transfer landing or a request the engine takes resets that count, and an external data-parallel group's leader counts it for the group, any rank's news resetting it (inference-sim#2927). At the default limit that is about 1,000 s of a 1 ms idle poll with nothing new. A run that ends before its horizon with requests the cluster still holds also fails with it, naming them: no event remains that could move them. The one exception is work deferred past a finite horizon: when every engine that holds work next asks to be woken after the horizon (`EngineDriver.WakesPastHorizon`), the driver schedules no such wake, and the run ends at its horizon with the held requests' horizon fates, as an event past the horizon would end it (`TestPD_WorkDeferredPastTheHorizonEndsAtTheHorizon`). An engine that holds work and names no wake past the horizon still fails the run, whatever the other engines defer (`TestCluster_ADeferralPastTheHorizonDoesNotMaskAStallElsewhere`). Known-bad inputs: `TestEngineDriver_WatchdogFailsAStuckEngine` (an engine that steps and emits nothing), `TestEngineDriver_WatchdogFailsAnEngineThatOnlyPollsIdle` and `TestEngineDriver_WatchdogFailsAGroupThatOnlyDummySteps` (an engine, and an external group, that only schedule nothing while they ask to be stepped), `TestWatchdog_ExactFitHandoffFailsTheRun` (a P/D prompt that fills the decode pool exactly, which `NIXLDecodeAccepts` takes and the engine never admits) and `TestWatchdog_DecodeThatOutgrowsThePoolFailsTheRun` (a prompt that fits the decode pool whose prompt plus output does not; neither shape arises when the KV holds one max_model_len request, INV-K10). Their closest passing configurations are `TestEngineDriver_WatchdogAllowsLongChunkedPrefill`; `TestEngineDriver_WatchdogAllowsIdlePollingThatArrivalsAndLandingsInterrupt`, `TestEngineDriver_WatchdogIdleCountEndsAtEachForwardPass`, `TestEngineDriver_WatchdogLetsAGroupDummyStepBetweenRealSteps` and `TestEngineDriver_WatchdogCountsAGroupsMembersNewsForTheGroup` for the idle count; the handoff one token shorter; and the decode with a shorter output.

**Hypothesis family:** Structural model (same as INV-4, INV-7).

### INV-13: Run/Replay Parity

**Statement:** For any configuration supported by both `blis run` and `blis replay`, a trace exported via `blis run --trace-output` and replayed via `blis replay --session-mode fixed` with the same scenario, deployment and run controls (load from the trace) MUST yield equal `metrics`, `requests` and `breakdowns` in their `Result` documents (#1871), and with them equal per-request TTFT and E2E. The router is part of that configuration: `blis run` records its inputs (EPP flags with the EndpointPickerConfig inlined, manifests, pod labels, gateway latency, scrape jitter, KV-event delay) in the trace header's `router:` block, and `blis replay` rebuilds the same router from it. The deployment inputs come from the scenario's `router:` block and pool labels (#1950) and the environment from `router.environment` or the corresponding options (`--gateway-latency`, `--gateway-latency-per-1k-tokens`, `--epp-scrape-jitter`, `--kv-event-delay`); a replay whose scenario states a router, or that gives an environment flag, must match the header (a contradiction is a `logrus.Fatalf`, `TestReplay_ScenarioRouterContradictingTheHeaderFatal`). The header also records the seed the router ran with, and replay runs its router with that seed, whatever `--seed` the replay is given. The router is shown canonical prompt tokens (`sim/llmd/prompt.go`): BLIS token values are placeholders, a replay synthesizes new ones with the same lengths and prefix sharing, and the router hashes prompt content, so it sees tokens that depend only on the prefix-sharing structure. With both, a cluster replay reproduces the run's routing (`cmd/router_test.go`: `TestINV13_RunReplayParity_LLMDRouterInputs`, every router input with flow control; `TestINV13_RunReplayParity_PrefixSharingWorkload`, a four-instance prefix-sharing workload replayed with no flags beyond the scenario). At the CLI boundary the enforceable form of that is stronger and is what new parity tests should assert: byte-identity of every section the simulation computed (`metric_defs`, `window`, `metrics`, `requests`, `goodput`, `breakdowns`, `engine`, `router`, `kernel`, `saturation`, `overrides`), which subsumes the per-request distributions, the cache/latency aggregates, and the conservation counters in one assertion; `input`, `name`, `artifacts`, `revisions` and `runtime` describe how each command was invoked and are not compared (`inv13View` in `cmd/result_testhelpers_test.go`; `cmd/dp_replay_parity_test.go`'s `TestINV13_RunReplayParity_MoEDPPlacement` is the model; pair it with a non-vacuity gate and a conservation companion, since byte-identity alone is satisfied by two identically-wrong runs; `cmd/result_output_test.go` `TestResult_RunAndReplayAgreeOnMetricsRequestsAndBreakdowns` asserts the three sections the statement names). "Identical flags" includes `--horizon`: the two commands have different *defaults* for it (`blis run` defaults to unlimited; `blis replay` auto-computes 2x the max arrival time), so a parity comparison must pass `--horizon` explicitly on both legs or the replay leg may truncate a still-draining run. This is a difference in defaults, not in behavior — the invariant is over the resolved configuration. Features not yet supported by replay (autoscaler, node pools) MUST cause a `logrus.Fatalf` at startup when those flags are explicitly set or when a policy bundle containing those features is passed — never silent degradation or a mere warning. Both commands build the deployment through the same kernel path from the same scenario (`--scenario`/`--scenarios`/`--registry`), so MoE data parallelism (a scenario pool with `dp > 1`), expert parallelism and P/D disaggregation replay byte-identically. The model autoscaler with `dp > 1` is **rejected** (dp-group co-scaling is undefined), and on replay the autoscaler and node pools are rejected unconditionally as unreplayable features.

**Verification:** `cmd/replay_test.go` — `TestINV13_RunReplayParity_PD` verifies that a PD-disaggregated cluster produces matching `RequestTTFTs` and `RequestE2Es` maps when the same requests are run directly vs. through the trace-export-then-replay path. `TestReplayCmd_AutoscalerBundleFatal` and `TestReplayCmd_NodePoolsBundleFatal` verify fatal exit for unsupported features. For a data-parallel MoE deployment, whose engine is the whole data-parallel group behind one endpoint, `cmd/dp_replay_parity_test.go` — `TestINV13_RunReplayParity_MoEDP` asserts that a trace exported by a `dp > 1` run replays with the same flags to an identical `Result` in every simulated section, and `TestReplayCmd_MoEDP_OneGroupPerInstance` asserts one group per instance plus INV-1 conservation on the replay path.

**Under streaming generation (#1441, #1442, #1451, #1458, #1459, #1460):** the run streams its requests, so run/replay parity is enforced by tests rather than by both paths consuming one prebuilt request list. The enforcement point is `cmd/parity_run_replay_test.go`: `TestParity_RunReplay_TraceByteIdentity_Matrix` asserts two runs at the same seed export byte-identical traces across a coverage matrix (single-turn chatbot, multi-turn accumulate cohort, single-session reasoning, multi-session reasoning, concurrency clients, and time-varying / per-window workloads), and `TestParity_RunReplay_INV13` asserts an exported trace replays to the run's per-request TTFT/E2E. The streaming source covers every workload class.

**Evidence:** `cmd/replay.go::replayCmd.Run` wires the same `cluster.DeploymentConfig` field set as `runCmd` (`cmd/root.go`). This parity surface spans the PD fields (`PrefillInstances`, `DecodeInstances`, `SharedInstances`, `PrefillOverrides`, `DecodeOverrides`), `EncodeInstances`, `InstanceLifecycle`, and the router inputs (`cmd/router.go`: `resolveRouterInputs` for run, `reconcileReplayRouter` for replay). Both call sites carry an `INV-13 SYNC POINT` comment marking the literal that must stay in sync; treat that comment — not a fixed field count — as the authoritative enumeration, since it grows as features are added. Autoscaler and node-pool checks use `logrus.Fatalf` to prevent silent divergence.

**Hypothesis family:** Scheduler invariants (safety/liveness) — same as INV-1, INV-5, INV-6.

---

## Code-boundary invariants

These constrain **which code may read or do what**. They are not statements about simulation state, so a violation can leave today's output correct while making the next change unsafe. This is a *kind*, not a scope: each entry below names the scope it applies to, and code-boundary rules also appear inside subsystem entries (`INV-L6`, and `INV-P2-1`'s no-global-mutation clause).

### INV-9: Oracle Knowledge Boundary

**Statement:** Servability decisions — the enqueue guard (`EnqueueRequest`), and the admission, flow-control and routing decisions of the embedded llm-d router — must not read `Request.OutputTokens` or `len(Request.OutputTokens)`. For the router the boundary is what BLIS hands it (`sim/llmd`): the request body carries the prompt token IDs, the client's `max_tokens` (`MaxOutputLen`) and the model; response usage carries `GeneratedTokens`, the tokens the engine actually generated, set at completion; the metrics are published engine state. None of these derives from `OutputTokens`. The control plane uses `Request.MaxOutputLen` (client-declared output budget) for sequence-length checks against `MaxModelLen`. When `MaxOutputLen == 0` (no budget), only input length is checked; the proactive MaxModelLen cap in `FormBatch` (clamping to `maxModelLen-1-ProgressIndex`) and the completion boundary in `processCompletions` (`PI >= maxModelLen-1`) enforce output growth limits. Only the execution engine (`executeBatchStep`, `processCompletions`, `recordRequestCompletion`, `FormBatch` step planning) may access `OutputTokens` for token generation, completion detection, and per-step resource allocation.

**Rationale:** In real inference serving (vLLM), the engine does not know actual output length at admission time — only the client's declared `max_tokens` budget. BLIS's `Request.OutputTokens` is oracle knowledge (pre-determined for simulation). Using it for servability decisions would make the simulator's control plane behave differently from a real system, invalidating capacity planning results. See issue #567 ("Architectural Principle: Oracle Knowledge Boundary").

**Scope:** The boundary applies to *servability* decisions (admit/reject/route), not to all scheduler operations. `FormBatch` legitimately reads `OutputTokens` for decode-phase step planning (whether to allocate a decode token), which mirrors vLLM's scheduler reading sequence state for per-step execution. The distinction: "should this request enter the system?" (servability — no oracle) vs. "what should this request do in the current step?" (execution — oracle allowed).

**Bounded carve-out — the Phase-2 decode-sub-request grant cap (#1657).** `FormBatch`'s Phase-2 admission loop caps a PD decode sub-request's speculative-decode grant `g` by its distance to the completion boundary (`Request.completionProgressIndex()`, oracle-derived from `len(OutputTokens)`). This sits in the *admission* loop, not the running-request loop, so it is explicitly carved out rather than covered by the sentence above. It is safe because the cap is **monotone-shrinking and floored at 1**: it can only lower the granted token count, never below 1, so it can never reject a request, never reorder admissions, and never change *whether* a request is admitted — only how many tokens that one step grants it. The one visible effect is that a capped grant reserves *less* KV and debits *less* of the batched-token budget, so admission under KV pressure becomes marginally **more** likely, never less. Any future oracle read in this loop that could gate admission (a `break`/`continue`/reject on an `OutputTokens`-derived value) is a violation.

**Verification:** `sim/cluster/cluster_test.go` — `TestClusterSimulator_MaxModelLen_DroppedUnservable`: a request with no output budget (`MaxOutputLen=0`) is checked on its input length alone, and one with a budget on input + budget.

**How it is checked ([DEV-13](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s8-10)).** `cmd/dev13_output_length_test.go` type-checks every package under `sim/` and `cmd/` and lists each function that reads the sampled output length, `sim.Request.OutputTokens`. A read outside the sites the test declares (the engine's stop check, the P/D proxy's prefill leg, the trace writer) fails it, and a declared site that stops reading it must be deleted from the list, so the list only shrinks. Its known-bad input is a scorer-like function that reads `len(r.OutputTokens)`. A new routing, admission or priority policy is covered by default because the check reads every function, not a list of files.

**Evidence:** Issue #567 — the original implementation's BC-4 fallback (`effectiveMaxOutput = len(r.OutputTokens)`) violated this boundary. Fixed in the same PR after convergence review caught it.

**Hypothesis family:** Structural model (same as INV-4, INV-7, INV-8).

### INV-A2: Placement Failure Visibility

**Statement:** A failed `PlaceInstance` must be logged, never silently dropped — on both the autoscaler decision path and the actuator path.

**Why this tier:** this is an error-handling and observability rule (a specialization of R1, "never a silent `continue`"), not a property of simulation state. A silently dropped scale-up leaves the cluster under-provisioned with no signal, and the autoscaler's stabilization windows have already been consumed, so the next opportunity is delayed too.

**Verification:** enforced by construction at each site rather than by a dedicated test — `sim/cluster/autoscaler.go:174` (the `Actuator` interface contract, where the requirement is stated), `sim/cluster/autoscaler.go:376` (`logrus.Errorf` when decisions are dropped because no actuator is wired, naming the decision count and the consumed stabilization windows), `sim/cluster/direct_actuator.go:33` (documented contract: individual failures are always logged), `:56` (a missing `PlacementManager` returns an error rather than skipping), and `:71` (`logrus.Errorf` per failed `PlaceInstance`, preserving model id and variant).

**Cited in code:** 5 times, all in the two files above.

**Registry note (#1721):** cited by ID since the autoscaler landed, documented nowhere until #1721.

### NS-6: Catalog is Authoritative and Read-Only

**Statement:** A model runs **if and only if it is in the catalog in use**, and no run changes
the catalog or the registry. This is design §3.3 at the CLI. Three clauses:

1. **The data in use.** A run that names no catalog uses the catalog embedded in the
   binary (from `substrate/catalog`); a run that names no registry uses the embedded
   registry, so `--registry` is optional. `--catalog <dir>` / `BLIS_CATALOG` and
   `--registry <dir>` / `BLIS_REGISTRY` name directories with the layout of `substrate/catalog/`
   and `substrate/registry/`, and each replaces its embedded copy; a path never overlays.
   `--catalog-overlay` and `--registry-overlay` add or replace entries, and are the only way
   to (design [SIM-6](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-4)). The Result records each source, its content hash, every overlay hash
   and the combined hash ([X8](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4)).
2. **Read-only, refuse-on-miss.** A model is resolved from its derived graph,
   `models/<name>/graph.yaml`, never from its vendor `config.json`, which no run reads
   ([SUB-3](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s5-1)). A model with no entry is **refused, naming the catalog's source (the embedded
   release, or the path) and the relative path the entry belongs at**. No `blis run` or
   `blis replay` invocation creates or modifies a catalog or registry file, and none reaches
   the network.
3. **The deployment is chosen, never inferred.** The deployment comes from a required
   scenario (`--scenario` / `--scenarios`, a `substrate/contracts/spec` Scenario +
   Deployment file) on both `blis run` and `blis replay`; omitting it is refused. No flag
   restates the model, the hardware or the tensor-parallel width.

**Status at this commit:** clauses 1, 2 and 3 hold, except that the vLLM engine refuses a
run with an overlay (`engines/vllm/vllmengine/vllmengine.go:182`) (`--catalog-overlay` or `--registry-overlay`) until it reads overlays.

**Why this tier:** like INV-9 and INV-A2 this constrains *what the code may do* rather than
describing simulation state. A run that writes a catalog entry can leave that run's output
correct while making the catalog, which every later run and every calibration reads, drift.

**Rationale:** before #1733, an absent `config.json` triggered a HuggingFace download that was
written into `model_configs/`, so running an unknown model added a catalog entry as a side
effect. Independently, the deployment was once looked up per model in `defaults.yaml` behind a
`logrus.Warnf`, so a run could complete for a deployment nobody chose. Both are refusals (R1).
Design §3.3 then made the data a release artifact: the embedded copy is the default, so a
released binary needs no checkout, and a path is an explicit, recorded choice.

**Scope and non-scope:** NS-6 binds the **CLI boundary only**. Library callers that construct a
`sim.ModelConfig` directly are outside it.

**Byte-identity (INV-6):** NS-6 changes which inputs are *required*, not any number. The data
source is recorded in the Result and left out of what the byte gate compares ([X6](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s4)), and so are
the catalog's and the registry's content, overlay and combined hashes and the unread registry files,
which describe the whole data in use. The Result still records the hashes, and the byte gate's
`checkDataHashes` holds each to the hash of the data the run loaded.

**Verification:** `cmd/ns6_catalog_test.go`: `TestNS6_NoRuntimeFetch_StaticGuard` (no fetch
symbol and no `huggingface.co` string literal in `cmd/`'s production sources; the catalog
resolver imports no network package and makes no file-creating call) and
`TestNS6_DeploymentComesOnlyFromTheScenario` (each restating flag is refused by name on both
commands; a run naming no scenario is refused). `cmd/catalog_layout_test.go`:
`TestRunCmd_CatalogCloneRootLayout_UncataloguedModelStillRefused` (the refusal names
`models/<name>/graph.yaml`; nothing is created). `cmd/catalog_root_test.go`:
`TestCatalogRootFrom_Precedence`.

**ID note:** `NS-6` is numbered by the operator-basis design note reconciling Discussion #1700,
not by this registry's `INV-*` sequence. Delivered by #1733 (R1 task S6, tracker #1727);
rewritten for design §3.3 by inference-sim#2077.

---

## Subsystem invariants

Scoped to one subsystem or one optional feature. Outside that subsystem they are not applicable.

### KV cache

#### INV-4: KV Cache Conservation

**Statement:** `allocated_blocks + free_blocks = total_blocks` at all times.

**Verification:** The block pool (`engines/vllm/core/kv/pool.go`) refuses a double free and a block outside its queue (`TestPoolFree_RefusesADoubleFree`, `TestPoolFree_RefusesADuplicateWithinOneCallAndChangesNothing`, `TestFreeQueueRemove_RefusesABlockItDoesNotHold`), and `TestPropertiesHoldOnRandomScenarios` (`engines/vllm/core/sched/property_test.go`, seeded random scenarios) checks after every step that free blocks, the blocks held by running requests and the null block add up to the pool. Every running request holds KV for every token it has computed: a prefix-cache hit is capped at `InputLen - 1` tokens in whole blocks (an offload reload at `InputLen - 1` tokens), so a fully cached prompt -- resumed after preemption or admitted over another request's prefix -- recomputes its last token and claims its blocks (vLLM `get_computed_blocks` and `_update_waiting_for_remote_kv`). The engine's scheduler and KV cache manager (`engines/vllm/core/sched`, `engines/vllm/core/kv`) are vLLM's own, and the differential tests (`diff_test.go` beside each) check them against vLLM.

**Operational note (H8):** KV cache pressure exhibits a sharp cliff, not gradual degradation. In H8's workload, performance was identical above ~2200 blocks and collapsed below it (4.7x TTFT P99 increase with just 4.5% fewer blocks). Below ~1000 blocks, the preempt-requeue cycle can livelock (see R19). Capacity planning formula: `threshold ≈ rate / num_instances × (input_tokens + output_tokens) / block_size`.

**Additional evidence (hardening wave):** Two KV conservation bugs discovered in March 2026: (1) Issue #492, fix #502 — prefill capacity pre-check over-estimated by up to 1 block (partial last-block fill not accounted for), causing false allocation failures that triggered unnecessary preemptions. (2) Issue #501, fix #506 — TieredKVCache CPU→GPU reload could produce an inverted range (`newStart >= endIndex`), causing a slice-bounds panic in block allocation. Both bugs directly affected the allocation/deallocation balance that INV-4 protects. (See also #519 in INV-8 — the range-loop livelock primarily violated the work-conserving property, not block-level conservation.)

#### INV-K3: A Sequence's Bounded State Is Held on Demand and Gated at Admission

**Statement:** After every allocation a request holds exactly `SequenceState.Hold(computed, inFlight)` blocks for its bounded per-sequence state -- window rings, compressor and indexer state, bounded recurrent state -- where `computed` is its tokens computed before the step and `inFlight` those scheduled in it: the kernel's `SequenceBoundedBytesAt` in whole pool blocks (blis-latency-kernel#46/#56). That is vLLM's on-demand hold: `allocate_slots` allocates a window group's blocks for the scheduled tokens after `remove_skipped_blocks` frees those the window has passed (`single_type_kv_cache_manager.py:287-347, 816-854, 1311-1333` at 3b3ffc97), so the hold grows through a prefill chunk and settles at the steady `SequenceFixedBytes` while decoding; a shrink frees its blocks before any are taken. The admission cap (`SequenceAdmissionBytes`, `max_admission_blocks_per_request`) is only a gate: a request's first allocation is refused unless its whole prompt and its state at `SequenceState.Gate(prompt)` = each window group at `min(cdiv(prompt), cap)` are free (`full_sequence_must_fit`, `kv_cache_manager.py:580-601`, `single_type_kv_cache_manager.py:326-338`). State blocks hold no tokens or hash, are freed with the request, and are counted in INV-4. A model whose kernel reports no bounded per-sequence state has no `SequenceState`, no gate, and byte-identical output.

**Enforced:** the engine's KV cache manager (`engines/vllm/core/kv/manager.go`: `AllocateSlots`, `RemoveSkipped`, `Free`), which allocates a window or state group's blocks for the scheduled tokens and frees those the window has passed, and the scheduler's admission (`engines/vllm/core/sched/scheduler.go`); the figures it works from (the hold, the fixed term and the admission cap) are `engines/vllm/core/kernelmodel` `Settings.SequenceState`.

**Verification:** `TestTheBudgetChargesTheKernelsAdmissionReservationInWholeBlocks`, `TestRaisingMemoryUtilizationNeverLowersTheSequenceCeiling`, and the startup-figure golden `TestKVCapacityMatchesTheEnginesLoggedFigure` (vLLM's logged "GPU KV cache size", a request at its admission cap; a startup report, not a runtime hold) (`engines/vllm/core/kernelmodel`); the window-group allocation and release are checked against vLLM by the differential tests of `engines/vllm/core/kv` and `engines/vllm/core/sched` (`TestOneSlidingWindowGroupLooksUpThroughTheWindow`, `TestPackedGroupsAreVLLMs`, `diff_test.go`). The earlier store-level tests of the exact hold, the refusal without side effects and the charge-once rule belonged to the retired KV store and are no longer applicable.

#### INV-K4: A Speculating Request Holds Its Verify Width and Lookahead

**Statement:** On a speculating instance (`K > 0`), after any allocation a request holds `max(blocks held before, token blocks, ceil(min(end + L, max_model_len) / block))` token and spare blocks besides its INV-K3 state blocks, where `end` is its computed tokens plus everything scheduled this step and `L` is vLLM's `num_lookahead_tokens` for the method (vLLM `allocate_slots`, `num_tokens_need_slot`, `kv_cache_manager.py:604-606` at 3b3ffc97; a running request's slots are never handed back, `single_type_kv_cache_manager.py:332-337`); a speculating decode schedules and debits `1 + K` of `max_num_batched_tokens` (fewer only when the budget or `max_model_len` leaves less), never less than it advances; every scheduled request also debits the drafter's `max_num_new_slots_for_drafting` from the input budget (`stepBudget`, scheduler.py:857, 1040-1041, 1400, 1697-1698); a preemption returns what the victim debited, draft slots included. Progress is still the accepted count (INV-K2). A run without speculation reserves nothing extra and is byte-identical.

**Enforced:** the speculative reservation in the engine's scheduler (`engines/vllm/core/sched/spec.go`: `Lookahead`, `PrefillLookahead`) and KV cache manager (`engines/vllm/core/kv/manager.go`, `AllocateSlots`), which hand a request its verify width and lookahead slots as vLLM's `allocate_slots` does; the engine build (`cmd/engine_build.go`) hands the `SpeculativeConfig` to the engine.

**Verification:** `TestAsyncSchedulingGivesADecodePlaceholderDrafts`, `TestABudgetNoLargerThanTheLookaheadIsRefused`, `TestSkipDraftsWhenNoScheduledRequestCanUseThem` (`engines/vllm/core/sched`), `TestBlockStoredCarriesEachBlocksLookaheadTokens` (`engines/vllm/core/kv`), `TestASpeculativeDecodeIsPricedAtItsVerifyWidth` (`engines/vllm/core/kernelmodel`), and the differential tests of the scheduler against vLLM. The earlier store-level and simulator-level tests of the reservation arithmetic belonged to the retired KV store and batch former and are no longer applicable.

#### INV-K6: The Offload Tiers Hold Whole Chunks

**Statement:** With `blocks_per_chunk = b`, the offload tiers behave as follows.
- *Keys.* Each tier entry is one chunk of `b` GPU blocks, keyed by the hash of its last block. The chunk keyspace is therefore a subset of the GPU block hashes.
- *Capacity.* The CPU tier holds at most `cpu_bytes_to_use // (per_block_bytes × b)` chunks and evicts whole chunks in LRU order.
- *Transfers.* Every tier transfer (cascade write, promotion read) moves `b × per_block_bytes`.
- *Loads.* A load (CPU→GPU reload, or the reloadable boundary batch formation credits) starts at the chunk containing the GPU-cached boundary. It ends on a chunk boundary, spans at least one chunk past the boundary or is empty, and the pure query and the commit reach the same boundary.
- *Stores.* A store offers only whole chunks of the offloadable (prompt-clamped) range.
- *b = 1* is block-granular offload, byte-identical to the pre-chunk mechanism.

vLLM sources at 3b3ffc97:
- `offloading/state.py:257-300` (`_ChunkKeys`, one key per chunk of the request's block hashes);
- `:408-420` (`storable_chunks`);
- `offloading/scheduler.py:699-702`, `:722`, `:768-771` (lookup start and "less than a chunk" skip);
- `kv_offload/cpu/spec.py:185-215` (chunk sizing).

**Enforced:** the engine's offloading connector (`engines/vllm/core/connector/offloading`: `offloading.go`, `cpu.go`), which keys, sizes, stores and loads whole chunks as vLLM's offloading scheduler does; `engines/vllm/core/build` `SizeOffloadBlocks` sizes the block and refuses a tier that cannot hold one chunk (at the CLI, run, replay and per P/D pool).

**Verification:** `TestOffloadingAgainstVLLM` and `TestOffloadingFuzzCorpusAgainstVLLM` (`engines/vllm/core/connector/offloading`: the connector against vLLM's recorded traces); `TestBlocksPerChunkSizesTheCPUTierAsVLLMDoes`, `TestBlocksPerChunkIsRefusedAsVLLMRefusesIt` (`engines/vllm/core/vllm`); `TestSizeOffloadBlocks_TheKernelSizesTheBlockAndOneChunkMustFit` (`engines/vllm/core/build`); `TestRunCmd_ScenarioOffloadBlock` (`cmd`: `blocks_per_chunk 4` beside a scenario block, run and replay). The earlier store-level chunk tests belonged to the retired KV store and are no longer applicable.

#### INV-K7: A CPU-Tier Hit Waits for Its Load

**Statement:** A new prefill admission whose prefix is CPU-resident is not scheduled until its CPU->GPU load lands: the load moves the blocks of its loadable chunks not already on the GPU, is priced by the kernel at the catalog `cpu_dram` device and the host link (`TierTime`, the slower binds), and starts no earlier than the previous load ends, so a hit waits at least `bytes / host-device bandwidth`. The request is admitted on the first step at or after the load lands; other requests are scheduled meanwhile, and its chunks stay pinned until then. vLLM reports every offload hit as an async load while `sync_load_budget_bytes` is 0, its default (`offloading/scheduler.py:1034-1112`, `:1195-1210`, `offloading/state.py:108` at 3b3ffc97; BLIS refuses a non-zero budget), holds the request in `WAITING_FOR_REMOTE_KVS` (`scheduler.py:1643-1669`, `3991-4063`), and chains the copies on the handler's streams (`kv_offload/cpu/worker.py:588-648`). **The load holds its GPU blocks from its start:** as vLLM's async-load admission (`sched/scheduler.py:1531-1579`), the request takes the blocks of its GPU hit and of every token the load brings when the load starts -- no new tokens, no lookahead, the full-sequence gate, and refused (stopping the admission loop) unless the in-flight prefills' remaining blocks and one speculative step each stay free (`reserved_blocks`, `:1548-1559`, `3912-3945`); the blocks are cached only when the load lands (`:3991-4025`); requests holding blocks are drained ahead of the waiting queue (`kv_holding_waiting`, `:1138-1142`, `1742`), and a landed one is scheduled from the prefix its load computed with no new lookup (`:1347-1354`); one that leaves frees its blocks. A store without a `CPULoadTime` keeps the same-step reload and is byte-identical.

**Enforced:** the engine's offloading connector and scheduler (`engines/vllm/core/connector/offloading`, `engines/vllm/core/sched/connector_offload.go`), which report an offload hit as an async load and hold the request in `WAITING_FOR_REMOTE_KVS` until it lands; `engines/vllm/core/build` `priceOffload` (called from `cmd/engine_build.go`) installs `KVOffloadConfig.CPULoadTime`.

**Verification:** `TestOffloadHitLoadsBackWithoutRecomputing`, `TestOffloadStoreHoldsNoStep`, `TestAnOffloadTransferIsPricedByItsGroups` (`engines/vllm/core/vllm`); `TestHasRequestsCountsPendingPushWork` (`engines/vllm/core/sched`); `TestPriceColocatedOffload`, `TestTierTicks_RoundUpToAWholeTick` (`engines/vllm/core/build`). The earlier tests of the load's start-to-land hold and its ordering ahead of the waiting queue belonged to the retired KV store and are no longer applicable; the compatibility engine, the only engine whose legacy CPU tier served hits, no longer runs ([LIF-6](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s14-2)).

#### INV-K8: A Loaded Prefix Is Computed, Not In Flight

**Statement:** A new admission whose prefix an offload tier loads sizes its bounded state (INV-K3) from the end of the loaded prefix, capped below the prompt's last token, not from its GPU-cached prefix: the loaded tokens are computed, and only the tokens scheduled past them are in flight. vLLM sizes a window group from `total_computed_tokens`, the local and external hits together, and skips the blocks the window has passed (`single_type_kv_cache_manager.py:287-357` at 3b3ffc97). So a queued request whose sequence fits the pool is scheduled within its load and one step once the pool frees, and a CPU tier never leaves unstarted a request that starts without it. Charging the loaded prefix as in flight sized a DSV4 rank's state at the whole prompt, more than a DP rank's pool, and refused the request at every step of the run.

**Enforced:** the engine's KV cache manager (`engines/vllm/core/kv/manager.go`), which sizes a window group from the local and external hits together (vLLM `total_computed_tokens`), as the statement says.

**Verification:** `TestManagerMambaAlign_ExternalComputedTokensHoldTheStateBlock` (`engines/vllm/core/kv`) and the connector tests of INV-K7. The earlier store-level and cluster-level tests of a loaded request being scheduled once the pool frees belonged to the retired KV store and are no longer applicable.

#### INV-K9: The Admission Gate Counts the Computed Prefix Against the Window Cap

**Statement:** The admission gate (INV-K3) charges a request's bounded state `Gate(tokens) - Gate(computed) + Gate(0)`, never less than `Gate(0)`, where `computed` is its GPU prefix hit or, when an offload tier loads its prefix, the end of the load (INV-K8). vLLM gates each window group at `max(min(cdiv(num_tokens), max_admission_blocks_per_request) - max(skipped blocks of total_computed_tokens, local computed blocks), 0)` (`get_num_blocks_to_allocate`, `single_type_kv_cache_manager.py:326-381` at 3b3ffc97, called with `apply_admission_cap` and `total_computed_tokens` by `kv_cache_manager.py:580-601`) and each state group at one block (`:1604-1615`), so a long hit needs no window blocks past those it claims. A request without a hit is gated at `Gate(tokens)` as before. Charging the whole window cap regardless of the hit refused mostly cached long prompts on a DSV4 rank with room for them (at DEP8 C=256 the full 16,425-block cap was charged to a request with 102,976 of its 103,433 tokens cached, on a rank with 17,323 blocks free). Simplification: a loaded prefix's skipped blocks are taken as all of it, which under-charges a loaded admission by at most the window's pages per ring.

**Enforced:** the engine's KV cache manager (`engines/vllm/core/kv/manager.go`), which counts the computed prefix against each group's admission cap as vLLM's `get_num_blocks_to_allocate` does; the pool is sized from the same cap (INV-K3, INV-K10).

**Verification:** `TestOneSlidingWindowGroupLooksUpThroughTheWindow`, `TestMaxRequestBlocksSumsEveryGroupsAdmissionCap` (`engines/vllm/core/kv`) and the differential tests of the manager against vLLM. The earlier store-level boundary tests (admitted at exactly vLLM's count, refused one block short) belonged to the retired KV store and are no longer applicable.

#### INV-K10: An Engine Starts Only If One max_model_len Request Fits Its KV Cache

**Statement:** After BLIS sizes each engine's (each DP rank's) KV pool, the run is refused at start-up -- the CLI exits 1 with a `level=fatal` line -- unless one request of `max_model_len` tokens fits: its token pages plus each bounded group at its admission cap, against the pool less the null block. The refusal is vLLM's (`_check_enough_kv_cache_memory`, `vllm/v1/core/kv_cache_planning.py:99-138` at 3b3ffc97, applied per worker at `:1442-1447` after the null block is reserved at `:1426-1435`): "No available memory for the cache blocks ..." when no KV is left, else "To serve at least one request with the model's max seq len (N), (X GiB KV cache is needed, which is larger than the available KV cache memory (Y GiB). Based on the available memory, the estimated maximum model length is M. ..." with M vLLM's binary search (`_estimate_max_model_len_from_groups`, `:1113-1160`) and GiB rounded as `format_gib`. `max_model_len: auto` is fitted by the same search (`_auto_fit_max_model_len`, `:1162-1296`). An engine that fits starts unchanged.

**Enforced:** `engines/vllm/core/kernelmodel` `checkEnoughKVCacheMemory`, `estimateMaxModelLen`, `requestBlocks` in `SettingsReserving`; `KVBudgetReserving` (no memory left).

**Verification:** `TestStartupKVCheck_ExactlyEnoughStartsAndOneBlockShortIsRefused` (rapid boundary), `TestStartupKVCheck_ADEP8RankStartsOnlyWhereOneWindowFits`, `TestStartupKVCheck_ADEP8RankOnTheKVPoolPins` (with `BLIS_KVPOOL_PINS=1`) (`engines/vllm/core/kernelmodel`); `TestRunCmd_KernelBackend_RefusesAnEngineVLLMWouldNotStart`, `TestRunCmd_KernelBackend_ScenarioRefusals` (`cmd`).

#### INV-K11: Each Prompt Block Is Hashed Once Per Engine

**Statement:** An engine computes the SHA-256 block hash (`hash.HashBlock`) of a given prompt block -- a block's tokens together with the chain hash before it -- at most once, however many times the request is examined (a waiting request is re-examined every step), whichever lookup asks (`GetCachedBlocks`, the offload tail keys of `ReloadablePrefixEnd` / `cpuLoadPlan` / `beginCPULoad`, the router snapshot, allocation), and whether a later turn's prompt lives in the same token array or a fresh one. The memoised hashes equal `hash.ComputeBlockHashes` exactly, so outputs are byte-identical to the uncached path. It is an efficiency invariant: the 1P1D c512 corner spent 75% of its CPU re-hashing 100k-token prompts. It holds while an engine's distinct prompt blocks number at most `hash.MemoCapacity` (the memo is cleared beyond it) and output blocks are excluded (they are hashed once, at allocation).

**Enforced:** none at present. The chain cache (`hash.ChainCache`) and its counters are not in the tree; the engine hashes through `engines/vllm/core/kv/hash.go` (M3.2 row 2.R).

**Verification:** none at present. The simulator-level `TestHashOnce_EachPromptBlockHashedAtMostOncePerEngine` and `TestChainCache_EqualsComputeBlockHashes` counted `hash.PromptBlockHashes()` and toggled `hash.SetChainCacheOff`, hooks that no longer exist; they were removed in row 2.R. Restoring the check at the engine (`engines/vllm/core/kv`) is a follow-up.

### Batch formation

#### INV-12: Phase 1 Completeness Under Priority Preemption

**Statement:** After Phase 1 of `FormBatch` completes, every non-preempted running request in decode phase has `NumNewTokens > 0`, provided the token budget was not exhausted and `MaxModelLen` did not cap the request. No running request is silently skipped due to index drift from non-tail eviction.

**Context:** With priority preemption (the pool's `engine.scheduling_policy: priority`), the preemption victim may be at any index in the running batch (not just the tail). Removing an element at index `i < reqIndex` shifts subsequent elements left by one. Without the `reqIndex -= adjustment` correction (analog of vLLM `scheduler.py:853` `req_index -= 1`), the Phase 1 loop skips the shifted element.

**Verification:** the index correction is in the engine's scheduler (`engines/vllm/core/sched/scheduler.go`, `if vi < reqIndex { reqIndex-- }` after a non-tail victim, vLLM's `req_index -= 1`), checked against vLLM by the scheduler's differential tests (`engines/vllm/core/sched/diff_test.go`) and under random priority scenarios by `TestPropertiesHoldOnRandomScenarios` (`engines/vllm/core/sched/property_test.go`). The earlier simulator-level test of this correction ([bg, crit, std] with bg evicted at index 0 while crit is processed at index 1) is no longer applicable.

**Trivially satisfied for FCFS:** With `engine.scheduling_policy: fcfs` (default), victims are always at the batch tail (`victimIdx == len-1 >= reqIndex`), so `adjustment == 0` and no element skipping is possible.

**Hypothesis family:** Structural model (same as INV-4, INV-7, INV-8, INV-9).

### Gateway queue

#### INV-16: Gateway queue counter consistency (retired)

See INV-17 below for the shared reason.

#### INV-17: The shed victim is the flow tail (retired)

BLIS's own gateway queue (the former gateway-queue file of the cluster package) is gone: flow control is the embedded llm-d router's, whose flow registry and processor own their queue accounting and are tested upstream. INV-16 (gateway queue counter consistency) and INV-17 (the shed victim is the flow tail) protected code that no longer exists, and llm-d never sheds a queued request to admit another. The IDs are not reused.

### Routing and observability

#### INV-7: Signal Freshness Hierarchy

**Statement:** Every signal the embedded llm-d router reads has the freshness the same signal has in a real deployment, produced by the same mechanism rather than by a modeled delay. There are three tiers.

| Tier | Signals | Freshness | Mechanism |
|---|---|---|---|
| Router-local | in-flight load, approximate-prefix index, per-request plugin state | Synchronous with the router's own request and response hooks | Updated inside the router as it dispatches a request (`PreRequest`) and as the response reaches it (first chunk, end of stream) |
| Engine-published, scraped | `vllm:num_requests_waiting`, `vllm:num_requests_running`, `vllm:kv_cache_usage_perc`, `vllm:lora_requests_info`, ... | Lag = time since the engine's last step ended + time since the router's last scrape of that endpoint | Each engine publishes at the end of every step (`sim.Simulator.publishEngineMetrics`, vLLM's `update_from_output` → `record`), visible from the step's end time; the router scrapes each endpoint every `--refresh-metrics-interval` on its own collector, with an optional seeded phase (`--epp-scrape-jitter`) |
| Engine-published, pushed | KV-cache events (stored and removed blocks) | Lag = time since the step that changed the cache ended + `--kv-event-delay` | Each engine publishes its prefix cache's events at the end of every step (`sim.Simulator.publishKVEvents`); the router's `precise-prefix-cache-producer` ingests them `--kv-event-delay` later, in order per engine |
| Response timing | response headers, first token, end of response | At the simulated instant the client would observe each | The cluster reports dispatch, first token (`OnFirstToken`) and completion (`OnRequestDone`) to the gateway, which delivers each at its client-visible time |

KV-cache events (the precise-prefix tier) are not simulated yet; the plugins that consume them are refused at startup.

**Design implication:** staleness is not a parameter. Changing the router's configuration (a shorter `--refresh-metrics-interval`, a staleness threshold) changes it the way it would in production. The former `--snapshot-refresh-interval` and `--cache-signal-delay` knobs are gone. The model autoscaler reads live instance state (`buildRouterState` → `liveSnapshot`), which is also what made its KV-capacity signal non-zero (#1916).

**Verification:** the engine publishes its series at the end of each step (`engines/vllm/core/vllm/metrics.go`, read through `engine.Engine.Metrics` by `sim.EngineDriver.EngineMetricsAt`, `sim/engine_driver.go`), so a scrape during a step sees the previous step; `TestEngineMetricsAt_NumbersEachPublicationAtOneInstant` (`sim`) pins the publication numbering; `sim/llmd/flowcontrol_test.go` exercises scraped saturation (requests wait in flow control only once a scrape reports the queues). The single-instance identity test (`sim/llmd/single_instance_test.go`) pins that the router's reads never perturb the engine.

#### INV-18: retired

The router-side prefix-cache index (the former prefix-cache-index file of the simulator package) is gone with BLIS's native routing; approximate-prefix routing is llm-d's `approx-prefix-cache-producer`, tested upstream. The ID is not reused.

### Metrics output

These bind the measured-window aggregates of the Result (`sim/metrics_measured.go`,
#1938) and the cluster cache hit rate (#1904). The definitions mirror aiperf 0.12.0; the
code comments cite the aiperf lines.

#### INV-M1: Measured-Window Accounting Closes

**Statement:** every request whose `Phase` is measured (not `warmup`) and that was sent before
the horizon ends in exactly one of `measured_completed_requests`; `cancelled_requests` (in
flight when the window closed -- queued, running, or in the P/D pipeline including KV transfer
-- or completed after an explicit `MeasuredWindow.EndUs`); `context_overflow_requests` (prompt,
or prompt plus output budget, past `MaxModelLen`); and `failed_requests` (a client timeout,
which aiperf records as an error; any other drop; admission or routing rejection; gateway shed,
eviction or expiry; decode-KV drop). It holds for colocated and disaggregated runs. The one
open term is a request still in the gateway queue at the horizon. `completed_requests` stays
the run-wide INV-1 term.

**Enforced:** `Metrics.RecordUnserved` beside every instance drop counter, `Metrics.RecordTimeout`
beside every timeout counter (it also marks the row so it is not cancelled too),
`ClusterSimulator.recordUnserved` beside every cluster rejection, shed and decode-KV drop, and
`projectPDMetrics`, which counts a measured parent still in the pipeline at the horizon
(`MeasuredPipelineCancellations`) when it removes its rows.

**Verification:** `TestMeasuredAccountingClosesOverClusterRuns` and
`TestMeasuredAccountingClosesOverDisaggregatedRuns` (rapid, over random phases, deadlines,
oversized prompts, token-bucket admission, tight decode KV and horizons; each run asserts it
exercised the paths it claims); `TestBuildMeasured_InvariantsHoldOverRandomRequestSets`;
`TestEnqueueRequest_UnservedDropsAreCountedByPhase`; `TestBuildMeasured_ATimeoutIsAFailureNotACancellation`.

#### INV-M2: Derived Aggregates Are Exactly Their Definitions

**Statement:** a request's aiperf latency is `FirstTokenTime + ΣITL`, the time of its last
streamed token. vLLM queues the final token's output (`v1/engine/output_processor.py:901` at 3b3ffc97)
before it frees the request (`:915`) and records finish stats (`:923`), and the chat stream
yields that chunk (`entrypoints/openai/chat_completion/serving.py:869`) before usage and
`[DONE]`, so the latency model's completion overhead, which E2E carries, is not in it.
`request_itl = (latency − ttft)/(osl − 1)` over `osl ≥ 2`; `interactivity_pNN == 1000 /
request_itl_pNN_ms` exactly; `output_tok_per_user_mean` averages `1000/request_itl` over records
with a non-zero ITL only; `output_throughput_tok_s × measured_window_s` equals the measured output
tokens; every `*_pNN` is numpy-linear over one value per measured request. Under time scaling by
`s` the latency statistics and the window scale by `s` and the rates by `1/s`. Duplicating every
request keeps every mean and the extreme percentiles and doubles counts and throughput; interior
linear percentiles are not invariant under duplication (`[0,1]` p90 0.9, `[0,0,1,1]` p90 1.0).

**Verification:** `TestBuildMeasured_PinsTheAiperfDefinitions`, `TestCalculatePercentile_MatchesNumpyLinear`,
`TestMeasured_LatencyEndsAtTheLastTokenNotAtTheCompletionOverhead` (non-zero completion overhead),
`TestBuildMeasured_PerUserMeanSkipsZeroITLRecords`, `TestBuildMeasured_TheWindowEndIsInclusive`,
`TestBuildMeasured_InvariantsHoldOverRandomRequestSets`, `TestBuildMeasured_ScalingTimeScalesLatenciesAndInvertsRates`,
`TestBuildMeasured_DuplicatingEveryRequestKeepsMeansAndExtremes`, and
`TestMetricsPath_DSparkRequestITLIsTheStepIntervalOverTheAcceptedLength`.

#### INV-M3: Cluster Cache Hit Rate Is Prompt-Lookup-Weighted

**Statement:** `cache_hit_rate` is summed prompt-token prefix hits over summed prompt-token
queries, recorded per admission as vLLM counts them (`v1/core/sched/scheduler.py:1637-1641` at 3b3ffc97,
`v1/core/kv_cache_manager.py:304-313`): a new request's prompt is queried once, a re-admission
after preemption is not counted (`v1/metrics/stats.py:140-156`), and decode growth and decode-pool
admissions that skip the lookup query nothing. The device, host, disk, peer and unspecified
connector rates all use the same queried tokens. `cache_hit_rate` counts device hits and
`cpu_tier_hit_rate` counts only host hits. So the cluster rate lies within the rates of the
instances that queried anything, and adding idle or decode-only instances leaves it unchanged.
`KVThrashingRate` aggregates its own counts the same way.

**Enforced:** `EngineDriver.admit` records the first lookup through `Metrics.recordPrefixLookup`.
The cluster sums the counts across instances before `Metrics.buildMeasured` divides them.

**Verification:** `TestAggregateCacheHitRate_IdleInstancesDoNotDiluteIt`,
`TestAggregateCacheHitRate_AddingIdleInstancesChangesNothing` (rapid),
`TestAggregateCacheHitRateLiesWithinTheInstanceRates` (rapid),
`TestAggregateCacheHitRate_IsTokenWeighted`, `TestAggregateCacheHitRate_TheDecodePoolDoesNotDiluteIt`,
`TestEngineDriver_CacheSourcesCountOnlyFirstMeasuredLookups`,
`TestCapabilityExample_FSTierKeepsWhatTheCPUTierEvicts`.

**Evidence:** #1904: four instances with three idle reported 0.2181 where the busy instance's
rate was 0.8723.

#### INV-M4: Only the Phase Decides What Is Measured

**Statement:** adding warm-up requests (with their decode steps and prefix-cache lookups) to a
run's records changes no measured aggregate, including the counts and rates for every cache source.
With no phase set and no explicit window the measured set is every completed request:
`step_interval_*` equals the legacy `itl_*`, and `e2e_*` equals stdout's when the completion
overhead is zero. The file's `ttft_*` population is completed measured requests; the whole run's
also counts a request that emitted a first token and did not complete, so the two agree only when
there is none.

**Verification:** `TestBuildMeasured_AddingWarmupRequestsChangesNothingMeasured` (rapid, with
lookups), `TestBuildMeasured_WithNoPhaseEveryCompletedRequestIsMeasured` (step series, E2E and the
TTFT population), `TestAggregatedMetrics_CarriesTheMeasuredWindowInputs`.

### Autoscaling

#### INV-19: Scale Decisions Carry a Non-Zero Delta

**Statement:** every `ScaleDecision` an `Engine.Optimize` implementation emits has `Delta != 0`. A zero delta is an engine bug, and the pipeline's response is **warn and skip the decision** — the tick continues and the run does not fail.

**Why the warn-only choice is the invariant's point.** The property itself is small; what is worth writing down is the policy. BLIS applies both policies to corrupted internal state: corrupted accounting that every later number depends on fails the run, while a zero-delta decision is logged and dropped. Both are "an internal producer emitted something impossible". The reason to differ is that a zero delta is *inert* — skipping it actuates nothing and leaves cluster state exactly as a correct engine would have — whereas a negative transfer count means the accounting has already diverged and every later number is suspect. Recording that reasoning is what stops the next reviewer from "fixing" the asymmetry in either direction.

**Consequences of the skip, which are what a reader needs.** The decision is dropped *before* the stabilization-window gate, so it neither starts nor advances a window. It is also excluded from the `modelsWithScaleUp` / `modelsWithScaleDown` sets built just above, so a model whose only decision this tick was a zero delta counts as having **lost** its signal and has its timers reset. A buggy engine emitting zero deltas therefore does not merely fail to scale — it can hold a model permanently outside its stabilization window. That is still the right behaviour (a zero delta carries no direction, so it cannot legitimately sustain either timer), but it is not obvious from the `continue`.

**Enforced:** `sim/cluster/autoscaler.go:287` — `logrus.Warnf` naming the model, then `continue`. Warn-only by design (R1 is satisfied: the failure is observable, not silent).

**Verification:** `sim/cluster/autoscaler_invariant_test.go` — `TestINV19_ZeroDeltaDecisionSkippedNotFatal` drives the pipeline with an engine that emits a zero-delta decision and asserts the actuator is never called and the tick completes; `TestINV19_ZeroDeltaDoesNotSustainStabilizationTimer` asserts a zero delta interleaved into a scale-up stream resets the window rather than advancing it, pinning the timer consequence above.

### Cluster infrastructure and placement

#### INV-A: GPU Conservation

**Statement:** For every placed instance, the number of GPUs whose `AllocatedTo` names it equals the GPUs it asked for (its tensor-parallel degree), however the placement spread them over nodes, and no GPU is allocated to an instance that is not placed. (The earlier statement, `allocated + free == total` per node, holds by construction, since both counts read one slice, and could not fail.)

**Verification:** `PlacementManager.VerifyConservation()` (`sim/cluster/infra_placement.go`) counts the GPUs each instance holds, compares them with the count kept from the placement request (`placedTP`), visits instances in sorted ID order (R2, so the first-violation report is deterministic) and returns a descriptive error naming the instance and both counts. `TestVerifyConservation_PerInstanceLaw` (`sim/cluster/infra_placement_multinode_test.go`) breaks the law three ways (a GPU moved to another instance, a GPU lost from a spanning instance, a GPU held by an instance never placed) and requires each to be found. `sim/cluster/infra_placement_test.go` asserts it after a successful placement, after a *failed* placement, after a partial placement, after a full placement, and after `ReleaseInstance`; `sim/cluster/infra_node_test.go` carries the dedicated companion invariant test (T012).

**Relationship to INV-4:** the same conservation shape one level up the hierarchy. INV-4 conserves *blocks* inside one instance's KV cache; INV-A conserves *GPUs* inside a node's inventory. Both have a runtime verifier and both are checked around every allocate/release — there is no principled reason to document one and not the other.

**Cited in code:** 11 times — the verifier and its error string in `sim/cluster/infra_placement.go`, plus assertions in `infra_placement_test.go` and `infra_node_test.go`. Re-derive with `git grep -o 'INV-A[^2]' -- 'sim/**' 'cmd/**' | wc -l`; a plain `INV-A` pattern also matches the five `INV-A2` sites and returns 16.

**Registry note (#1721):** this invariant had a runtime checker and 11 citations while being absent from this registry. It is the finding that motivated the resolution rule at the top of this document.

---

### Workload generation

#### INV-W3: Cohort Expansion Purity

**Statement:** Cohort expansion is a pure function — the same `(cohorts, seed)` always produces identical output.

**Relationship to INV-6:** a component-level restatement of INV-6 (determinism), scoped to one function. It is listed here because it is cited by ID in code; the run-level guarantee it serves, and the one that is actually tested end-to-end, is INV-6.

**Verification:** documented at the expansion entry point (`sim/workload/cohort.go:10`). There is no INV-W3-specific test — determinism is covered at the run level by INV-6's byte-identity tests, which a purity regression here would break.

**Cited in code:** 1 time.

**Registry note (#1721):** cited by ID, documented nowhere until #1721.

---

### Sessions and closed-loop replay

#### INV-10: Session Causality

**Statement:** For all rounds N in a **closed-loop** session: `round[N+1].ArrivalTime >= round[N].CompletionTime + ThinkTimeUs`. Boundary: ThinkTimeUs = 0 produces equality.

**Scope (#1692):** INV-10 is scoped to closed-loop arrival *regeneration* — it constrains arrivals the `SessionManager` derives from sim completion. The `fixed-accumulate` replay mode (`blis replay --session-mode fixed-accumulate`) is **exempt by design**: it injects every round at its *recorded* arrival time (open-loop, like `--session-mode fixed`) regardless of sim completion, precisely so N large prefills pile into the scheduler at the real clock and produce genuine queueing delay. Chaining arrivals to sim completion (INV-10) is the self-throttling feedback loop that mode exists to break, so INV-10 does not apply to it. `fixed-accumulate` still reconstructs the growing accumulate-delta input (the closed-loop reconstruction) — only the arrival source differs.

**Verification:** `sim/workload/session_test.go` — `TestSession_RoundGeneration_CorrectArrivalTime` verifies the arrival time formula. The ThinkTimeUs=0 boundary is inherent in the formula.

**Evidence:** The client-behaviour model design document of 2026-03-13 (kept under the untracked docs/plans, not in the tree) — INV-10 definition. Guaranteed by construction in `SessionManager.OnComplete`.

**Hypothesis family:** Scheduler invariants (safety/liveness) — causality chain for session rounds.

#### INV-11: Session Completeness

**Statement:** Every session reaches exactly one terminal state: completed (all rounds done), cancelled (a round timed out or was dropped), horizon-interrupted (simulation ended mid-session), or budget-exhausted (concurrency mode: global follow-up request cap reached). No session is silently abandoned.

**Verification:** `sim/workload/session_test.go` — tests cover all terminal paths: `TestSession_TimeoutCancels_NoMoreRounds` (cancelled), `TestSession_FinalRound_Completes` (completed), `TestSession_BeyondHorizon_NotGenerated` (horizon-interrupted), `TestSession_DroppedFollowUp_CancelsSession` (cancelled via drop). Budget-exhausted path verified via `TestConcurrencyMode_EndToEnd_SessionFollowUps` (budget exhaustion stops follow-up generation).

**Evidence:** Design doc INV-11 definition. The `SessionManager.OnComplete` method transitions sessions to exactly one terminal state before returning nil. Issue #1657 — a speculative-decoding step advanced `ProgressIndex` PAST the completion boundary, so `OnComplete` read `actualOutputLen > len(OutputTokens)` and cancelled an entire valid closed-loop session as accounting corruption. The fix caps the granted token count at the completion boundary in `FormBatch` (generation time), keeping the over-cap branch a genuine corruption detector. The `budget_exhausted` state is reached when the shared follow-up budget (set via `SetFollowUpBudget` for `--concurrency` mode) is depleted — the session's unlimited-rounds flag would otherwise continue generating follow-ups, but the global cap takes precedence.

**Hypothesis family:** Structural model — session lifecycle completeness.

### Agentic replay

These bind `blis replay --agentic-scenario inferencex-agentx-mvp` (#1937; driver
`sim/workload/agentx_replay.go`), which reproduces aiperf 0.12.0's session-tree replay. They
hold for any corpus, concurrency, window, grace period and service times; the behaviour they
constrain is aiperf's (the code cites its source), and `TestAgentXRuntimeMatchesAiperf`
checks it send for send against aiperf's own runtime.

#### INV-AX1: Agentic Request Conservation

**Statement:** every request the replay sends is injected into the cluster exactly once and
ends exactly once, with one outcome:

| outcome | how it ends | the stream then |
|---|---|---|
| `completed` | a response (non-P/D, or a P/D parent's completion, reported by ID) | continues |
| `error` | a client timeout (aiperf's 6 h default); a cluster refusal -- admission or routing rejection, flow-control rejection or shed, gateway TTL expiry, in-flight eviction, P/D decode-KV drop (`SetUnservedHook`); an engine refusal other than context length | continues (aiperf records an error and dispatches the next turn) |
| `context_overflow` | the engine refuses the prompt, or prompt plus output budget, past max_model_len | stops (non-final turn: trajectory death; a root's tree drains and recycles) |
| `cancelled` | still in flight -- queued, running, in transfer or in the gateway queue -- when the run stops at the end of the grace period | -- (aiperf keeps no record) |

A request the cluster re-injects while in flight (a REDIRECT drain) is the same request, not
a new one. A superseded send (a timer the idle cap moved, a send held behind a barrier, a
timer cancelled at the window end) is refused by the arrival gate before admission and is
never a request, so INV-1 holds over the sent requests unchanged. At the end, the replay's
in-flight count equals the cancelled count, which equals what the cluster still holds. No
profiling request ends after the grace end, and the profiling phase completes no earlier
than the window end (and, as aiperf's does, 10 s after the grace end when requests were
cancelled while branch work was pending).

**Enforced:** `AgentXReplay.Gate` (one confirmed send per dispatch; redirects pass),
`OnComplete` / `OnUnserved` (one outcome, matched by request ID), `Finish` (the cancelled
outcome); `ClusterSimulator.gateArrival` before `injectedByClass`, `notifyUnserved` in
`recordUnserved`.

**Verification:** `TestAgentXInvariantsHoldOverRandomCorpora` (rapid, harness, with random
timeouts, refusals and overflows, and a coverage check that every outcome occurs); through
the real cluster, `TestAgentXThroughPDDisaggregation`, `TestAgentXThroughFlowControlTTL`,
`TestAgentXThroughAdmissionRejection`, `TestAgentXThroughRedirectDrain`,
`TestAgentXContextOverflowEndsTheStream` (sim/cluster) and
`TestReplayAgentX_DeterministicConservingAndTagged` (cmd).

#### INV-AX2: Dependency Causality

**Statement:** a profiling send of turn k of a stream instance happens only after (a) the
same instance's turn k-1 completed (sends of one instance are consecutive turns, one in
flight at a time); (b) every recorded replay-barrier predecessor of the turn in its tree
completed, or was completed history at the lane's t*; and (c) for a root turn gated by
SPAWN_JOIN, every child instance of the gating branches sent its final turn and it
completed. A stream instance sends each turn at most once.

**Enforced:** `submit` / `barrierReady` (barrier), `maybeSuspend` / `childDone` (joins),
`dispatchNext` (closed loop).

**Verification:** `TestAgentXInvariantsHoldOverRandomCorpora`,
`TestAgentXServiceTimesDoNotReorderAStream` (rapid); hand-computed timelines in
`agentx_replay_test.go`.

#### INV-AX3: Lane Bound

**Statement:** each lane holds at most one session tree at a time: a lane's next tree sends
its first request no earlier than the last completion of the tree before it (the tree's root
and every descendant drained), so at most C trees are live, while requests in flight may
exceed C (subagents take no lane).

**Enforced:** `maybeDrain` (aiperf's SessionTreeRegistry) is the only path that recycles a
lane.

**Verification:** `TestAgentXInvariantsHoldOverRandomCorpora`.

#### INV-AX4: Sending Window

**Statement:** warm-up requests are sent with max_tokens 1 and only before the profiling
phase starts (the warm-up's last return); profiling requests are sent only in
[profile start, profile start + duration); every request carries `Phase` `warmup` or
`profile` (`grace` once it completes after the window end).

**Enforced:** `canSend`, `closeWindow`.

**Verification:** `TestAgentXInvariantsHoldOverRandomCorpora`;
`TestAgentXClosedLoopWarmupAndRecycle`.

### Latency model

#### INV-K1: No BLIS-side Draft Cost

**Statement:** For a speculating pool (`engine.speculative_config.num_speculative_tokens = K > 0`), the adapter's step time for a batch equals `max(1, NoOverlap)` of blis-latency-kernel's `StepTime` for the verify-width batch: each decode scheduling `1 + K`, each prefill chunk its own tokens, under a decode threshold of at least `1 + K`. BLIS adds no draft term: the kernel (v0.2.0+) prices the drafter's passes, context stack and head inside `StepTime`, and its weights and caches in `FixedBytes`, so any BLIS-side draft cost would count them twice.

**Enforced:** `engines/vllm/core/kernelmodel` `batchOf` (the only place a BLIS batch becomes a kernel batch) and `Model.StepTime`.

**Verification:** `TestNoDraftCostIsAddedOnTheBLISSide` (property test on the DeepSeek-V4.1-Flash DSpark scenario: BLIS's price equals the kernel's price of an independently built verify-width batch, and that price exceeds the same batch on the same deployment without a drafter); `TestTheDecodeThresholdCoversTheVerifyWidth`.

#### INV-K2: Rejected Drafts Do Not Advance Computed

**Statement:** After a speculative decode step, a request's `ProgressIndex` (the kernel's `ReqShape.Computed` on the next step) advances by the tokens granted as accepted (`1 <= g <= 1 + K`, the mean `1 + α·K` through the fractional carry), never by the verify width. The kernel reads `Computed` for KV reads, ring sizes, sparse selections and drafting eligibility, so a verify-width advance would price every later step at a context the engine rolled back.

**Enforced:** the engine's scheduler (`engines/vllm/core/sched/scheduler.go`, `Update`, vLLM's `update_from_output`), which advances `num_computed_tokens` by the accepted tokens and rolls rejected drafts back; the driver hands the kernel the verify width only in its `Scheduled`.

**Verification:** `TestASpeculativeDecodeIsPricedAtItsVerifyWidth` (`engines/vllm/core/kernelmodel`) and the scheduler's differential tests against vLLM (`engines/vllm/core/sched/diff_test.go`); the earlier simulator-level tests of the advance are no longer applicable.

#### INV-K5: The Recorded Acceptance Is the Simulated One

**Statement:** A speculating run's acceptance is exactly one `acceptance.Resolve` resolution (https://github.com/inference-sim/blis-schemas/issues/65) from the registry profile, the workload, the scenario pin and the CLI, highest layer winning, with AL in `[1, K+1]` for the deployment's K and no silent fallback; the results file's `acceptance.length` and `rate` are the `SpeculativeConfig` the simulator advanced requests by (`length = 1 + rate·K`), and `source_layer`/`entry` name where it came from. A run that does not speculate records none. Run and replay under the same flags resolve the same acceptance (INV-13).

**Enforced:** `engines/vllm/core/build` `ResolveAcceptance` (called by `resolveAcceptance` in `cmd/engine_build.go`), `cmd/speculative_acceptance.go` `acceptanceRecordOf`, `cmd/root.go` `resolveSpeculativeConfig`.

**Verification:** `TestAcceptancePrecedence`, `TestAcceptanceKSweepPicksTheProfileAtEachK`, `TestAcceptanceRefusals`, `TestAcceptanceIsAbsentWithoutSpeculation`, `TestAcceptanceRunReplayParity` (`cmd`).

#### INV-R1: Admission Demand Queues on the Shape the Engine States, in Arrival Order

**Statement:** An engine that states an admission queue in its plan (`plan.HostPlan.Admission`: `Servers` independent queues of `WorkersPerServer` servers; zero workers is no queue) has each request wait in it before the engine sees the request. The cost model gives the request's demand on it (`env.Environment.HostDemand`): `Service`, the time it holds one server, and `Delay`, the time it waits holding none; `Service + Delay` is the kernel's admission overhead. Arrivals join the queues in turn. Within a queue a request starts at `max(arrival, earliest server free)` in arrival order and holds that server for `Service`, so a queue never runs more than `WorkersPerServer` requests at once and a request waits only while all are busy (FIFO M/G/c). The request enters the engine at `end of service + Delay`. Every arrival is admitted exactly once. A stage with a server per request, or no queue, gives `arrival + Service + Delay`; one request alone always waits its whole overhead. The ranks of a replica behind one balancer share one stage (`sim.ShareAdmissionStage`); an external-balancer rank and a P/D pool rank each have their own. A P/D decode sub-request is not admitted again.

The host knows nothing of what the servers are. The engine resolves its own settings into the shape: for vLLM at the pin, `renderer_num_workers` threads on each of `api_server_count` servers (default 4 for a generative model, `vllm/config/model.py:86-87, 442-444, 754-757@3b3ffc97`), on which the tokenizer and the chat template run (the admission-split page of the blis-vllm documentation).

**Assumption:** The kernel's per-request term (40 ms, method `assumed`, a latency of unknown origin) is charged as `Delay`, not as `Service`. Charging it as `Service` caps a one-server queue at 1 / 40 ms = 25 requests a second; charging none of it as `Service` leaves the cap at the per-token term's rate. The truth lies between if part of it is work a server does.

**Limitation:** BLIS picks a replica's rank when the request reaches the endpoint, whereas vLLM's balancer picks it after admission. The cost itself stays in the kernel and registry.

**Enforced:** `sim.AdmissionStage.Admit` (called from the driver's arrival event); `sim.ShareAdmissionStage` from `cluster.buildDPReplicas`.

**Verification:** `TestAdmissionStage_EachServerIsAFIFOQueueOfItsThreads` (rapid), `TestAdmissionStage_FreeOrUncontendedRenderIsTheBareOverhead` (rapid, metamorphic), `TestEngineDriver_QueuesOnTheAdmissionQueueTheEngineStates`, `TestEngineDriver_ADelayDoesNotCapTheClosedLoop`, `TestEngineDriver_ServiceStillSerialisesOnTheServer`, `TestEngineDriver_ASingleRequestWaitsItsWholeAdmissionTime`, `TestEngineDriver_TheSaturatedRateScalesWithTheQueuesWidth` (`sim`); `TestAdmissionStage_BelongsToTheEndpoint`, `TestAdmissionStage_AReplicaAdmitsOnTheQueueItsEngineStates` (`sim/cluster`); `TestFrontendFlagsDefaultToVLLMs` (`cmd`).

#### Retired latency-model invariants

BLIS prices every step with `blis-latency-kernel`; the in-repo roofline and trained-physics backends were removed (kernel-exclusive change). The invariants below constrained those backends and are **retired**. Latency-pricing invariants now belong to `blis-latency-kernel`.

| ID | Statement (as it was) | Status |
|---|---|---|
| **INV-BC-DP1** | Dense DP=1 trained-physics step time byte-identical across the #1419 DP/EP refactor. | Retired: roofline/trained-physics removed. |
| **INV-L7** | Backend parity: roofline and trained-physics apply an identical LoRA adapter-overhead factor. | Retired: roofline/trained-physics removed; one backend remains. |

### LoRA control plane

The LoRA control-plane invariants are stated in full in §9 of the LoRA control-plane design, which remains **authoritative**. The design document is no longer tracked; the last commit that holds it is `0045b726`, and `specs/007-lora-control-plane/` keeps the durable record. They are listed here as pointer lines so an `INV-L*` citation in code can be resolved (the resolution rule at the top of this document).

| ID | Statement (abbreviated — the plan is authoritative) | Relationship | Code citations |
|---|---|---|---|
| **INV-L1** | No-op inertness: with an empty registry and unset adapter capacity, output is byte-identical to the pre-feature build. | specializes INV-6 | 2 |
| **INV-L2** | Capacity bound: for every instance at every point in the run, `\|resident adapters\| <= configured capacity`. | — | 1 |
| **INV-L3** | Cold-load charge: load latency is `>= 0`, charged exactly once per cold `(adapter, instance)` transition, never when the adapter is warm. | — | 6 |
| **INV-L4** | Memory conservation: per instance, `allocated_blocks + free_blocks + adapter_reserved == total`, with `adapter_reserved` fixed at startup. | extends INV-4 | 11 |
| **INV-L5** | No eviction of in-use: an adapter is *in use* from the moment a request referencing it enters the running batch until that request completes; an in-use adapter is never evicted, and this persists through preemption (a preempted request has not completed). Also covers the victim reserved at load-start, which is never in use. | — | 7 |
| **INV-L6** | Oracle boundary: adapter-aware routing/servability reads adapter id, rank and resident sets only — never `Request.OutputTokens`. | specializes INV-9 | 0 |
| INV-L7 (retired) | *Retired* — see [Retired latency-model invariants](#retired-latency-model-invariants). | — | 0 |

Counts are a snapshot over `sim/` and `cmd/` together with `engines/`, where the engine's citations moved (#2021). Re-derive any row with (and the same over `engines/**`):

```bash
git grep -o 'INV-L4' -- 'sim/**' 'cmd/**' | wc -l
```

**INV-L2's code anchor (#1721).** INV-L2 was documented in the plan and cited nowhere in code -- a declared capacity bound with nothing pointing at it. The bound is now kept by the engine's worker adapter cache (`engines/vllm/core/lora/cache.go`): `Cache.add` evicts the oldest registered adapter when a load would exceed `max_cpu_loras`, and `Cache.activate` frees the oldest GPU slot before it gives out one past `max_loras`, so neither resident set exceeds its capacity at any point; `TestCacheReplaysVLLMsAdapterLRU` and `TestCacheAgainstFuzzCorpus` (`engines/vllm/core/lora`) check it against vLLM's own LRU. The earlier commitment of the eviction victim at load start belonged to the retired engine and is no longer applicable.

**INV-L6 has no code anchor.** It is declared in the plan, and the servability paths carry no `OutputTokens` reference, but no test or production site names the ID. That is the *inverse* of the gap the resolution rule addresses (a declared promise with no citation, rather than a citation with no statement), so this registry records it rather than fixing it. Unlike INV-L2, it has no runtime message that would leave a reader stranded.

---

### PD disaggregation

#### INV-PD-1: KV Completeness

**Statement:** For every disaggregated request, `decode_enqueue_time >= kv_transfer_completion_time`. A decode sub-request must not be enqueued before its KV transfer completes.

**Verification:** `sim/cluster/disaggregation_test.go` — `TestDisaggregation_RequestCompletesFullPath` checks DecodeEnqueueTime >= TransferCompleteTime for every parent request. Runtime defensive check in `KVTransferCompletedEvent.Execute()`.

**Evidence:** Both `TransferCompleteTime` and `DecodeEnqueueTime` are set in `KVTransferCompletedEvent.Execute()` at the same simulation tick (`e.time`), so the invariant holds by construction.

**Push-model pairs (`DeploymentConfig.PDPush`, SGLang).** Both sub-requests are on their engines from dispatch, so the decode sub-request is enqueued before the transfer ends. INV-PD-1 then reads: the decode sub-request first runs no earlier than `transfer_complete_time` (the decode engine's first token follows the last WRITE's landing); INV-PD-4 reads `arrival <= prefill_enqueue = decode_enqueue <= transfer_start <= transfer_complete <= prefill_complete`. INV-PD-3 holds with a transfer started at the first WRITE and completed when the prefill leg ends or the pair is aborted. Verification: `sim/cluster/pd_push_test.go`.

#### INV-PD-2: Pool Exclusivity

**Statement:** Prefill sub-requests route only to prefill pool instances; decode sub-requests route only to decode pool instances. The llm-d router decides both placements, so the invariant holds for router configurations that filter by role (`prefill-filter` and `decode-filter` in the `prefill` and `decode` profiles, as in llm-d's P/D configurations); a configuration without them may place work on any pod, as it would in a deployment.

**Verification:** `sim/llmd/pd_test.go` checks the role of every parent request's prefill and decode instance under llm-d's P/D configuration. `sim/cluster/disaggregation_test.go` (`TestDisaggregation_PrefillRoutedToPrefillPool`, `TestDisaggregation_DecodeRoutedToDecodePool`) checks that the cluster executes a placement on the instances the gateway names.

**Evidence:** BLIS labels each pod with `llm-d.ai/role` from its pool (`cmd/router.go`, `podLabelFunc`), which the router's role filters read; the prefill placement is the endpoint the `disagg-profile-handler` names in `x-llm-d-prefiller-host-port`.

#### INV-PD-3: Transfer Conservation

**Statement:** `initiated_transfers == completed_transfers` at simulation end, provided all transfers complete within the simulation horizon. At bounded horizons, the difference (`initiated - completed`) represents in-flight transfers accounted for in the `pdInTransfer` conservation correction (see INV-1 PD correction in `cluster.go`).

**Verification:** `sim/cluster/disaggregation_test.go` — `TestDisaggregation_TransferConservation` asserts equality and expected count (uses unbounded horizon).

**Evidence:** `transfersInitiated` incremented on every entry to `KVTransferStartedEvent.Execute()` — both the happy path (via `scheduleTransferCompletion`) and the drop-at-start path (via `dropAtStart`, issue #1343). `transfersCompleted` incremented on every entry to `KVTransferCompletedEvent.Execute()`. Every started event schedules exactly one completed event — successful reservations schedule a real completion at `start + duration`; drop-at-start schedules a zero-duration degenerate completion at the same tick so the counters stay paired even when decode-side reservation fails.

#### INV-PD-4: Phase Causality

**Statement:** For every disaggregated request: `arrival <= prefill_enqueue <= prefill_complete <= transfer_start <= transfer_complete <= decode_enqueue <= completion`.

**Verification:** `sim/cluster/disaggregation_test.go` — `TestDisaggregation_PhaseCausality` checks the full causal chain for every parent request.

**Evidence:** Each phase transition is enforced by DES event ordering: earlier phases schedule later-phase events at `time >= current_time`.

#### INV-PD-5: Pool Stability

**Statement:** A pod's pool membership is fixed when it joins and never changes during simulation: the startup pods' at construction, and a pod an autoscaler adds to a prefill or decode pool when it is placed (#2826 H3b), with its pool's role. No pod's role is reassigned, and a run that never scales a P/D pool up has the membership it was constructed with.

**Verification:** `sim/cluster/disaggregation_test.go` — `TestDisaggregation_PoolStability` compares `PoolMembership()` before and after `Run()`. `sim/cluster/pd_ranks_test.go` — `TestPDScaleUp_PlacesOnLowestFreeRankWithRole` and `TestPDScaleUp_RandomSequencesKeepCapacityRanksAndOrder` check each added pod's role.

**Evidence:** `BuildPoolMembershipFromIndices` is called once in `NewClusterSimulator` and stored in `cs.poolMembership`. The one other writer is `addLivePDInstance` (`sim/cluster/pd_ranks.go`), which adds the entry of a new pod ID before the pod is built; no code path in `Run()` changes an existing entry.

#### INV-PD-6: Metric Map Parent Granularity

**Statement:** After `Run()` completes on a disaggregated cluster, every per-request metric map (`RequestE2Es`, `RequestTTFTs`, `RequestITLs`, `RequestSchedulingDelays`, `RequestCompletionTimes`, `Requests`) has only parent-level request IDs. A parent that served a token keeps its available output and first-token metrics, even if the request timed out or the run ended before it completed. For a timed-out or still-running parent, a stamped first token counts if it falls at or before the applicable deadline or run horizon. Only a completed decode contributes end-to-end latency and completion time. A parent that served no tokens has no projected metric entries (issue #1511). Its outcome is still recorded in the request fate ledger.

**Verification:** `TestDisaggregation_MetricProjection_NoSubRequestKeys` and `TestDisaggregation_MetricProjection_DroppedParent_NoSubRequestKeys` check the map keys. `TestDisaggregation_DroppedParent_NotInLatencyMaps` and `TestPDParentMetrics_NoTokenExcludedFromLatency` check parents that served no tokens. `TestPDParentMetrics_TimeoutFirstTokenBoundary` checks timestamps just before, at, and just after the deadline. `TestPDPeerResultKeepsTokensServedBeforeHorizon` covers partial output, the first-token boundary, and deadline replay through the CLI. `TestCompletionIndex_ATimeoutMidGenerationIsNotACompletion` verifies that timeouts get no completion index or end-to-end latency.

**Evidence:** `projectPDMetrics()` in `sim/cluster/cluster.go` deletes the prefill and decode keys for each parent. It uses the decoder's first-token stamp or inter-token gaps to establish that it served output. When a stamp exists, it compares the absolute first-token time with the parent deadline for a timeout or the configured horizon for a still-running parent. A one-token response can have a stamp and zero inter-token gaps. First-token statistics all come from the resulting parent-keyed `RequestTTFTs` map ([DEV-9](https://inference-sim.github.io/blis-design/v11.2.0/blis-target-design.html#s8-10)).

#### INV-PD-6b: CompletionTime Includes PostDecodeFixedOverhead

**Statement:** For all successfully decoded parent requests (`DecodeInstanceID != ""`), `parent.CompletionTime` equals the cluster clock at decode completion plus the decode instance's `PostDecodeFixedOverhead()`. The overhead is the decode pool kernel's `CompletionOverhead()` (a host overhead), so `CompletionTime` exceeds the raw clock by exactly that amount. `parent.CompletionTime` is a lifecycle field (it drives session follow-up scheduling and phase-causality checks); the decode instance's `PostDecodeFixedOverhead` is also carried by the decode sub-request's own recorded E2E (`recordRequestCompletion` adds it, matching the non-PD path).

Note (issue #1513): the client-visible parent E2E metric is **not** `parent.CompletionTime − ArrivalTime`. `parent.CompletionTime` is stamped on the cluster clock at the completion-*detection* tick and omits the decode step's own advance, so that formula under-counts E2E — below a single decode step (`ITL[0]`) and below TTFT for short outputs, violating INV-5. `projectPDMetrics()` instead reconstructs the arrival→last-token span from the decode sub-request's own per-instance metrics, in two clock frames:

- **Primary (non-preempted):** the decode sub-request never ran prefill (`FirstTokenTime == 0`), so its own E2E is schedule-relative → `E2E = decodeSchedulingDelay + decodeOwnE2E`. This guarantees INV-5 **by construction on the primary path** (`decodeOwnE2E ≥ ITL[0]`, so `E2E ≥ TTFT`).
- **Preempted-and-re-prefilled:** preemption resets `ProgressIndex` and re-prefill stamps an arrival-relative `FirstTokenTime`, so `decodeOwnE2E` is already the full arrival→completion span → `E2E = decodeOwnE2E` (discriminated on `FirstTokenTime != 0`; adding `decodeSchedulingDelay` would double-count the pre-decode wait — a regression the guard prevents).
- **Timed out mid-generation:** a parent that **served a token** but whose decode sub-request never recorded its own E2E — it emitted the first token and then timed out — did not complete, so it gets **no** E2E, completion time or `completion_index`, exactly as a non-PD request timed out mid-generation (`sim.EngineDriver` records E2E only on completion, `sim/engine_driver.go`). It keeps its TTFT, scheduling delay and request row, since the user did receive that token, and is counted in `TimedOutRequests`. (Before #1851 it took `parent.CompletionTime − ArrivalTime`, which put its deadline in the E2E distribution and gave the metrics file a row with an E2E but no completion index.) The three no-token terminal outcomes (decode-side drop at transfer start / transfer complete, decode-timeout-while-queued) are excluded from the projection entirely (issue #1511, INV-PD-6). With no fallback, INV-5 holds by construction for every parent that has an E2E.

`projectPDMetrics` also keeps `RequestCompletionTimes[parentID] = ArrivalTime + E2E` consistent with the projected E2E.

**Verification:** `sim/cluster/disaggregation_test.go` — `TestDisaggregation_CompletionTime_LifecycleField_IncludesOverhead` verifies the lifecycle field directly: `CompletionTime_with_overhead − CompletionTime_without_overhead == overhead` (this pins `parent.CompletionTime = c.clock + PostDecodeFixedOverhead()`; the E2E-metric differential below no longer does, since E2E stopped deriving from `parent.CompletionTime`). `TestDisaggregation_CompletionTime_IncludesNonZeroOverhead` verifies the overhead also flows into the E2E metric (`E2E_with − E2E_without == overhead`, because `decodeOwnE2E` carries the overhead while `decodeSchedulingDelay` is independent of it). `TestDisaggregation_CompletionTime_GeqAllPriorPhaseTimestamps` verifies `CompletionTime >= DecodeEnqueueTime` and `CompletionTime >= TransferCompleteTime` (phase causality preserved). `sim/cluster/pd_e2e_causality_test.go` (issue #1513) verifies the reconstructed E2E satisfies INV-5 (`E2E ≥ TTFT`) for short outputs, is `≥ ITL[0]` and `≥ decodeOwnE2E`, reconstructs the arrival→completion span, keeps `RequestCompletionTimes` consistent, is `≥` the non-PD baseline for 1-token requests, and (via `TestPDParentE2E_ProjectionBranches`) covers the primary/preempted/timed-out/negative-guard branches at unit granularity — including the preemption double-count guard.

**Evidence:** `detectDecodeCompletions()` in `sim/cluster/cluster.go` stamps `parent.CompletionTime = c.clock + inst.PostDecodeFixedOverhead()` (overhead fixed in issue #846). `projectPDMetrics()` computes the parent E2E metric as `decodeSchedulingDelay + decodeOwnE2E` (E2E under-count fixed in issue #1513).

#### INV-PD-7: Prefill KV Hold

**Statement:** With `DeploymentConfig.PDPrefillKVHold` (every kernel P/D run: a NIXL handoff), a finished prefill sub-request's KV blocks stay allocated on its prefill instance from prefill completion until one of these:

- **(a)** The decode side's pull completes (`KVTransferCompletedEvent`).
- **(b)** The decode engine aborts a request it had received: its prompt can never fit the decode KV, so the decode side rejects it. The blocks are freed at once.
- **(c)** The decode engine never received the request (decode instance missing or unroutable at transfer start). No notice comes and no heartbeat renews the lease, so the blocks are freed at `prefill_complete + lease`.
- **(d)** The decode engine had the request and vanished: unroutable mid-pull, or while the request waited for decode KV. The blocks are freed at `max(prefill_complete + lease, vanish + 2/3·lease)`.

In case (d), heartbeats go out every `lease/6` and each extends the lease to `2/3·lease` from its send. So the true expiry lies in `[vanish + lease/2, vanish + 2/3·lease]`, which is 15–20 s after the vanish at vLLM's 30 s default; BLIS takes the upper end.

A prompt that fits the decode KV but finds it full waits in the decode engine's FCFS queue (head-of-line, as vLLM's waiting queue), not dropped, and its prefill KV stays held meanwhile. Decode-side timeouts of a waiting request are not modelled.

The held KV is a subset of what the prefill instance has allocated, equal to it when nothing else is queued or running there. It never exceeds the instance's capacity, and it is fully released by the end of an unbounded run.

**Source:** vLLM at 3b3ffc97:

- `nixl/pull_scheduler.py:252-268`: `request_finished` returns `delay_free_blocks` with a lease deadline.
- `:218-237`: an abort on the decode side before the pull, with `do_remote_prefill` still set, notifies the prefill side to free; a request the decode engine never saw sends nothing.
- `nixl/base_worker.py:2465-2593`: `finished_sending` frees on pull completion.
- `:2629-2676`, `base_scheduler.py:87-93` and `base_worker.py:599-603` (`nixl/utils.py:81-83`): the 30 s lease, heartbeats every `lease//6`, each extending to `2/3·lease`.
- `sched/scheduler.py`: the waiting queue stops at the first request it cannot allocate.

**Verification:**

- `sim/cluster/pd_kv_hold_test.go`:
  - `TestPrefillKVHold_HeldFromPrefillEndUntilThePullCompletes`;
  - `TestPrefillKVHold_HeldBlocksGateTheNextPrefill` (the hold costs capacity);
  - `TestPrefillKVHold_DropAtTransferStartFreesAtOnce` (case b);
  - `TestPrefillKVHold_VanishedDecodeFreesAtLeaseExpiry` (case d, both terms);
  - `TestPrefillKVHold_AmpleCapacityChangesNoLatency` (metamorphic);
  - `TestPrefillKVHold_NeverLeaksAndNeverExceedsCapacity` (rapid: subset, equality, capacity, no leak, INV-1).
- `sim/cluster/pd_decode_kv_wait_test.go`:
  - `TestPDDecodeKVWait_FullDecodeKVWaitsRatherThanDrops`;
  - `TestPDDecodeKVWait_HeadOfLineBlocks`;
  - `TestPDDecodeKVWait_DecodeThatNeverHadTheRequestLeavesTheLease` (case c);
  - `TestPDDecodeKVWait_VanishedDecodeDropsItsWaiters` (case d, from the queue).

**Evidence:** `sim.Request.RetainKVOnFinish` makes `processCompletions` skip the release. `ClusterSimulator.startPrefillHold` and `releasePrefillHold` (`sim/cluster/pd_kv_hold.go`) count each held block once across the holds that share it. `serveDecodeKVWaiters` (`sim/cluster/pd_events.go`) runs the decode KV queue.

#### INV-PD-8: Decode-Side Load Path

**Statement:** A decode sub-request's reservation takes the decode instance's own GPU prefix-cache hit first -- never on blocks another pull is still filling, which join the prefix cache only when that pull lands (`delay_cache_blocks`, `sched/scheduler.py:1570, 3991-4025` at 3b3ffc97) -- (whole blocks, never the prompt's last token, none with prefix caching off) and the handoff moves and is priced for only the remaining blocks (`ParentRequest.PulledKVBlocks`). The decode instance's CPU offload tier is never consulted for that reservation, so under `--pd-decider always` a decode-pool CPU tier changes no latency.

**Source:** vLLM at 3b3ffc97 `v1/core/sched/scheduler.py:709-720, 1222-1224` (local hit, then `get_num_new_matched_tokens` for the rest), `v1/core/kv_cache_manager.py:345-351` (hit capped at `num_tokens - 1`), `nixl/pull_scheduler.py:151-182` (pull only the unhashed blocks), `multi_connector.py:142-149, 527-546` (the first connector reporting tokens loads them; NIXL, listed first, claims a remotely prefilled prompt).

**Verification:** `sim/cluster/pd_decode_load_test.go` — `TestPDDecodeLoad_PullsOnlyWhatTheDecodeCacheLacks`, `TestPDDecodeLoad_LocalHitStopsBeforeTheLastToken`, `TestPDDecodeLoad_DecodeCPUTierNeverServesAHandoff` (metamorphic), `TestPDDecodeLoad_InFlightBlocksAreNotAPrefixHit`; `sim/cluster/pd_offload_test.go` — `TestPDOffload_PrefillTierServesALaterTurnsPrefix` (the prefill pool's tier does serve its own prompts).

**Evidence:** `sim.EngineDriver.AddRemote` (`sim/engine_driver_handoff.go`) hands the decode sub-request to the engine as `RemotePrefill`; the engine reserves its KV in its own schedule (`engines/vllm/core/sched`, `WaitingForRemoteKVs`).

#### INV-PD-9: A Decode Engine Admits a Pull Only Where vLLM's Schedule Would

**Statement:** A P/D handoff's decode-side KV is allocated, and its pull starts, at one of two points:
- in the decode engine's schedule (the end of `scheduleBatch`); or
- on a decode engine with no running or waiting request, once its last step has ended (`BusyUntil`).

The schedule point requires all of the following:
- running requests have already taken this step's slots;
- the step preempted nothing;
- the wait queue ahead is empty;
- fewer than `max_num_seqs` requests run.

Admission follows the decode engine's own order and stops at the first handoff that does not fit. vLLM orders a priority pool's waiters by priority (`request_queue.py:258-259` at 3b3ffc97), which is https://github.com/inference-sim/blis-vllm/issues/30. It must leave free the reservation of the other admitted handoffs (pulls in flight, and landed ones not yet run) plus its own first-decode-step blocks.

Consequences:
- A handoff holding transferred KV is never preempted and keeps its whole prompt until its pull lands.
- No instance ever uses more blocks than it has.
- Waiting requests that hold KV are scheduled before the rest.
- Every new admission is gated on the whole prompt fitting (`full_sequence_must_fit`, every model).
- A saturated pool queues its handoffs rather than thrashing.

vLLM sources at 3b3ffc97:
- `sched/scheduler.py:1100-1142` (WAITING phase, the KV-holding queue first);
- `:1548-1588` (`reserved_blocks`, `delay_cache_blocks`, refusal breaks);
- `:1643-1669` (WAITING_FOR_REMOTE_KVS);
- `:3912-3945` (`_request_remaining_blocks`);
- `kv_cache_manager.py:577-653`;
- `config/scheduler.py:231` (`scheduler_reserve_full_isl` True).

**Limitation:** a BLIS preemption restarts a request's output, whereas vLLM keeps generated tokens. Under long outputs, some growth preemption therefore remains.

**Enforced:**
- `sim.EngineDriver.AddRemote` and `startTransfers` (`sim/engine_driver_handoff.go`), the engine admitting each pull in its own schedule (`engines/vllm/core/sched`);
- the engine's remote-KV admission in its scheduler (`engines/vllm/core/sched`: the `WAITING_FOR_REMOTE_KVS` queue, the KV-holding queue first, the full-prompt gate), whose admission order the pulls follow;
- the engine's KV cache manager admission cap (`engines/vllm/core/kv/manager.go`, INV-K9);
- `serveDecodeKVWaiters`, `admitDecodeKVIfIdle`, `decodeAdmitEvent` (`sim/cluster/pd_events.go`).

**Verification:** `TestPDDecodeKVWait_FullDecodeKVWaitsRatherThanDrops`, `TestPDDecodeKVWait_HeadOfLineBlocks`, `TestPDDecodeKVWait_StartsEveryHandoffTheEngineAdmits`, `TestPDDecodeKVWait_PulledBlocksAreTheEnginesNotTheHostWideArithmetic` (`sim/cluster`). The earlier random-saturation law test and its mutation checks belonged to the retired engine and are no longer applicable.

### Pools and KV transfer

#### INV-P2-1: Pool-Config Consistency

**Statement:** Per-pool hardware overrides produce a valid `SimConfig` for each pool role: zero-valued `PoolOverrides` is a no-op (backward-compatible), non-nil fields override only the specified fields, and the global `SimConfig` is never mutated.

**Verification:** `sim/cluster/pool_role_config_test.go` — `TestINV_P2_1_PoolConfigConsistency` verifies observable KV capacity differences between pools pre-simulation via `FreeKVBlocks()`; `TestINV_P2_1_RequestConservation` verifies INV-1 holds under heterogeneous pool configuration.

**Evidence:** `ResolvePoolConfig` performs a struct copy and applies only non-nil/non-zero overrides. `resolveConfigForRole` is called in the instance construction loop in `NewClusterSimulator`, before any simulation state is created. The simulator no longer derives KV capacity itself: on the CLI each pool's `TotalKVBlocks` (and `MaxModelLen`, `MaxNumSeqs`, `MaxNumBatchedTokens`) is the kernel's per-data-parallel-rank answer for that pool's engine, carried in as `PoolOverrides`, and a node-pool-placed instance keeps the block count it was configured with. The per-GPU KV re-sizing at placement (#1522) was removed with the in-repo KV auto-calculation (kernel-exclusive change).

#### INV-P2-2: KV Transfer Contention

**Statement:** With `--pd-transfer-contention` (`DeploymentConfig.PDTransferContention`), concurrent handoffs share the links they cross. Each handoff's demand -- payload, floor, and links with their full rates -- is the demand the host's Environment states for the move the decode engine reported (`env.DemandFor`; for a P/D pull the kernel's `PDTransferDemand`; blis-schemas `kernel.TransferDemand`); `kvtransfer.LinkArbiter` divides every link max-min fairly (progressive filling) among the undrained handoffs on it, re-dividing whenever one starts, drains or finishes. The floor is per handoff and never shared: a handoff completes at the later of start + floor and the tick its last byte drains. Laws: (1) a handoff alone completes at exactly its demand's `AloneTime` in ticks, rounded up (`cluster.AloneTicks`; the schemas law `PDTransferTime == PDTransferDemand.AloneTime()` holds the kernel to it, and `TestTransferEnvironment_APullIsTheRetiredHandoffDemand` checks the host's demand against it); (2) no link carries more than its rate, and every undrained handoff has a saturated bottleneck link on which none is faster (max-min fairness); (3) handoffs on links nobody else uses finish exactly as alone; (4) doubling every link's rate never delays a handoff; (5) on one shared link set (every 1P1D handoff), no handoff is faster than alone and one more handoff never makes another finish earlier; (6) INV-PD-3 and INV-1 hold, at any horizon; (7) deterministic (INV-6), and run → replay byte-identical (INV-13). Max-min fairness is not monotone across different link sets in general (more traffic on one link can speed a flow on another); `TestLinkArbiter_MaxMinIsNotMonotoneAcrossLinks` pins the counterexample so no law claims it. Off (the default), every handoff is priced as if alone, byte-identical to before.

**Verification:** `engines/vllm/core/kvtransfer/links_test.go` (laws 1-5, 7; rapid; `TestLinkArbiter_UnchangedRateKeepsItsAccounting` pins law 3's exactness by construction), `sim/cluster/pd_transfer_contention_test.go` (one-at-a-time identical, shared decode NIC doubles each, disjoint links identical, never faster than alone + INV-PD-3 + INV-1 at a horizon, refusals, wakes bounded by starts + finish ticks), `cmd/kernel_pd_fidelity_test.go` (CLI, run → replay).

**Evidence:** `scheduleTransferCompletion` starts the handoff in the arbiter; `PDLinkWakeEvent` completes finished handoffs through the same `KVTransferCompletedEvent` an uncontended one takes. The handoff's queueing delay is its duration minus `TransferAloneTicks`, reported per run (`pd.transfer_queue_delay_*`).

**Coverage limit:** the kernel's demand is one rank's pull at one rank's link rate, exact when the pools' TP widths match (blis-latency-kernel `pdTransferBytes`). NIXL's transfers do not share a LinkID with offload-tier I/O (the kernel prices those over the host link with `TierTime`), so handoffs and CPU-tier traffic do not contend.
