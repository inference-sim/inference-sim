# Original to blis-vllm.
"""Tier-5 derived oracle: vLLM's own TieringOffloadingManager metric series for a tiering scenario.

It drives an offloading-with-tiers scenario exactly as oracle/run_offloading.py's run_tiered does
(vLLM's real Scheduler, its real OffloadingConnector over a TieringOffloadingSpec manager with an
fs tier, the GPU and the CPU<->GPU worker mocked, oracle/mocks.json, nothing else replaced, FID-1),
and records the TieringOffloadingManager's OWN accumulated get_stats -- the series #2621 surfaces
into the engine's published metrics (core/vllm/offloadmetrics.go OffloadTieringMetrics, derived from
tiering/metrics.py). It captures exactly what the engine accumulates: on each step the connector's
scheduler side calls manager.on_step_end, whose StepResult carries get_stats() (manager.py:1662-1678,
1848-1871@3b3ffc97). This OBSERVES that get_stats' return with sys.monitoring (PEP 669), exactly as
oracle/tiering_interface.py and oracle/kv_interfaces.py observe the tiering interfaces -- a PY_RETURN
event on TieringOffloadingManager.get_stats' code object, writing into no vLLM object -- and folds each
step's payload into one OffloadingConnectorStats, as the engine's tiering connector folds
StepResult.Stats into its Sink each OnStepEnd (core/vllm/offloadtiers.go,
core/connector/tiering/metrics.go PublishedSamples). It watches the engine's OWN get_stats call rather
than calling get_stats itself, which resets the tracker (take_stats is consumptive) and would perturb
the run. Replacing no decision code, it needs no oracle/mocks.json entry (FID-1).

The golden records the accumulated series honestly for the simulator's virtual clock, exactly as the
engine's PublishedSamples does (core/connector/tiering/metrics.go), so the recorded series
deserialises into core/vllm's tieringMetricsGolden and the derived diff-test
(TestTieringMetricsAgainstVLLM) compares byte-for-decision:
  - only the 16 surfaced families appear; the keys-queried / sync-time counters (#2290), the
    backpressure families (#2484) and the external kvcr families (#2898) do not;
  - a clock histogram (lookup_sync_delay, lookup_async_delay, promotion_latency,
    deferred_release_hold; their names end _seconds) records its observation COUNT only -- its
    <family>_count sample -- never an elapsed value the virtual clock cannot reproduce;
  - the clock counters read_time and write_time are OMITTED: they carry a wall-clock duration the
    port derives no value for, so the engine publishes none and neither does the golden.
Each sample is keyed by the full Prometheus sample name (family + _total/_count suffix, with its
sorted label set) exactly as core/vllm's sampleKey renders it.

Usage: python -I oracle/run_tiering_metrics.py <vllm checkout> <scenario.json | dir> [out dir]
       python -I oracle/run_tiering_metrics.py <vllm checkout> <dir> <out dir> --check <golden dir>
(in directory mode, <name>.metrics.json beside each scenario or in [out dir]).
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SUFFIX = ".metrics.json"

# The 16 tiering families the engine surfaces (#2621), by their vLLM metric names
# (TieringOffloadingMetrics, vllm/v1/kv_offload/tiering/base.py:53-82@3b3ffc97). read_time and
# write_time are listed as surfaced but publish nothing (the clock rule drops a clock counter);
# the lookup keys-queried / sync-time (#2290), backpressure (#2484) and kvcr (#2898) families are
# NOT here, matching core/connector/tiering/metrics.go publishedFamilies.
_P = "vllm:kv_offload_tiering_"
PUBLISHED_FAMILIES = frozenset({
    _P + "active_cascade_jobs", _P + "active_promotion_jobs", _P + "cascade_job_failures",
    _P + "chunk_hits", _P + "chunk_queries", _P + "deferred_release_chunks",
    _P + "deferred_release_hold_seconds", _P + "lookup_async_delay_seconds",
    _P + "lookup_sync_delay_seconds", _P + "primary_read_usage_perc", _P + "primary_write_usage_perc",
    _P + "promotion_allocation_failures", _P + "promotion_job_failures",
    _P + "promotion_latency_seconds", _P + "read_bytes", _P + "read_time",
    _P + "write_bytes", _P + "write_time",
})

# Each family's Prometheus label names, in the value order the tracker observes them, exactly as
# core/connector/tiering/metrics.go publishedLabelNames: promotion_latency carries the tier and the
# promotion result, promotion_allocation_failures carries no label, every other family the tier
# alone (TIER_LABEL = "tier", tiering/base.py:42@3b3ffc97; the result label,
# tiering/metrics.py:304@3b3ffc97).
PUBLISHED_LABEL_NAMES = {
    _P + "promotion_latency_seconds": ("tier", "result"),
    _P + "promotion_allocation_failures": (),
}


def main() -> None:
    argv = sys.argv[1:]
    check = None
    if "--check" in argv:
        i = argv.index("--check")
        check, argv = argv[i + 1], argv[:i] + argv[i + 2:]
    vllm_root, path = argv[0], argv[1]
    if os.path.isdir(path):
        out_dir = argv[2] if len(argv) > 2 else path
        # Golden series are never overwritten without review (oracle/README.md).
        if "testdata/golden" in os.path.abspath(out_dir).replace(os.sep, "/") and \
                os.environ.get("BLIS_VLLM_ALLOW_GOLDEN_UPDATE") != "1":
            sys.exit("refusing to write golden series: set BLIS_VLLM_ALLOW_GOLDEN_UPDATE=1, and add "
                     "a golden-reviewed: <series>: <reason> trailer for each series the commit changes")
        os.makedirs(out_dir, exist_ok=True)
        names = []
        for name in sorted(f for f in os.listdir(path)
                           if f.endswith(".json") and not f.endswith((".trace.json", ".metrics.json",
                                                                       ".tiering.json"))):
            series = run_one(vllm_root, os.path.join(path, name))
            n = name[:-5] + SUFFIX
            with open(os.path.join(out_dir, n), "w") as f:
                json.dump(series, f, indent=1, sort_keys=True)
            names.append(n)
        if check:
            sys.exit(compare(out_dir, check, names))
        return
    if check:
        sys.exit("--check needs a scenario directory")
    print(json.dumps(run_one(vllm_root, path), indent=1, sort_keys=True))


def run_one(vllm_root: str, scenario_path: str) -> dict:
    if vllm_root not in sys.path:
        sys.path.append(vllm_root)
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")

    import run_offloading  # noqa: E402  (the tier-4 tiering runner this reuses whole)
    from run_scheduler import provenance  # noqa: E402

    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (  # noqa: E402
        OffloadingConnectorStats,
    )
    from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager  # noqa: E402

    # The manager's get_stats is defined on the class (tiering/manager.py:1848@3b3ffc97, @override is a
    # no-op); its code object is what the observer watches for PY_RETURN.
    get_stats_code = TieringOffloadingManager.__dict__["get_stats"].__code__

    with open(scenario_path) as f:
        sc = json.load(f)
    cfg = sc["config"]
    conn = cfg["connector"]
    extra = conn.get("extra_config") or {}
    if conn["name"] != "OffloadingConnector":
        sys.exit(f"{scenario_path}: run_tiering_metrics drives OffloadingConnector, not {conn['name']}")
    if extra.get("spec_name") != "TieringOffloadingSpec" or not extra.get("secondary_tiers"):
        sys.exit(f"{scenario_path}: run_tiering_metrics drives a TieringOffloadingSpec scenario with "
                 "secondary tiers (the surfaced series are the tiering manager's own)")

    # The capture: observe each per-step get_stats return and fold it into one payload, as the
    # engine's tiering connector folds StepResult.Stats into its Sink each OnStepEnd (offloadtiers.go).
    # sys.monitoring writes into no vLLM object, so run_tiered runs byte-for-byte as it does for the
    # step-by-step golden and the run is unperturbed (no extra, consumptive get_stats call).
    acc = OffloadingConnectorStats()
    with _ManagerStatsObserver(get_stats_code, acc):
        run_offloading.run_tiered(vllm_root, scenario_path, sc)

    prov = provenance(vllm_root, scenario_path)
    prov["tier"] = 5
    prov["kind"] = "tiering-metrics"
    return {"provenance": prov, "series": published_series(acc)}


class _ManagerStatsObserver:
    """Accumulate TieringOffloadingManager.get_stats' per-step return into one payload by OBSERVING
    it with sys.monitoring (PEP 669), exactly as oracle/kv_interfaces.py's Monitor and
    oracle/tiering_interface.py observe the tiering interfaces: a PY_RETURN event on the method's code
    object and nothing written into any vLLM object. It replaces no decision code and needs no
    oracle/mocks.json entry (FID-1). The engine's own get_stats call (inside on_step_end) produces each
    payload; watching its return leaves the run unperturbed, where a fresh get_stats call would reset
    the tracker (take_stats is consumptive). aggregate() copies the payload's values out, so a later
    reader of the returned object (the scheduler) is unaffected."""

    def __init__(self, code, acc):
        self._code = code
        self._acc = acc
        self._tool = None

    def __enter__(self):
        mon = sys.monitoring
        for tid in (mon.PROFILER_ID, 3, 4):
            if mon.get_tool(tid) is None:
                self._tool = tid
                break
        if self._tool is None:
            raise RuntimeError("run_tiering_metrics: no free sys.monitoring tool id")
        mon.use_tool_id(self._tool, "blis-vllm tiering metrics observer")
        mon.register_callback(self._tool, mon.events.PY_RETURN, self._on_return)
        mon.set_local_events(self._tool, self._code, mon.events.PY_RETURN)
        return self

    def _on_return(self, code, offset, retval) -> None:
        # get_stats returns an OffloadingConnectorStats or None (None when the step counted nothing).
        if code is self._code and retval is not None and not retval.is_empty():
            self._acc.aggregate(retval)

    def __exit__(self, *exc) -> bool:
        mon = sys.monitoring
        mon.set_local_events(self._tool, self._code, 0)
        mon.register_callback(self._tool, mon.events.PY_RETURN, None)
        mon.free_tool_id(self._tool)
        return False


def published_series(acc) -> dict:
    """The accumulated payload as the engine's published series: the sample key (family + suffix with
    its sorted label set) -> value, for the 16 surfaced families only, honest on the virtual clock.
    A clock histogram publishes its observation count (<family>_count); a clock counter (read_time,
    write_time) publishes nothing; a counter publishes <family>_total, a gauge the family itself.
    This mirrors core/connector/tiering/metrics.go PublishedSamples exactly."""
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import _MetricType  # noqa: E402

    types, values = acc.metric_sections()
    out: dict[str, float] = {}
    for name, by_label in values.items():
        if name not in PUBLISHED_FAMILIES:
            continue
        kind = types[name]
        clock = name.endswith("_seconds") or name.endswith("_time")
        label_names = PUBLISHED_LABEL_NAMES.get(name, ("tier",))
        for labelvalues, value in by_label.items():
            if kind == _MetricType.HISTOGRAM:
                suffix, v = "_count", float(len(value))
            elif clock:
                # A counter or gauge whose value is a wall-clock reading (read_time, write_time): no
                # honest value on virtual time, published by neither the engine nor the golden.
                continue
            elif kind == _MetricType.COUNTER:
                suffix, v = "_total", float(value)
            else:
                suffix, v = "", float(value)
            out[sample_key(name + suffix, label_names, labelvalues)] = v
    return dict(sorted(out.items()))


def sample_key(name: str, label_names, labelvalues) -> str:
    """The Prometheus sample name as core/vllm's sampleKey renders it: the name, then the label set
    as sorted key="value" pairs in braces, or the bare name when there is no label."""
    labels = {n: labelvalues[i] for i, n in enumerate(label_names) if i < len(labelvalues)}
    if not labels:
        return name
    body = ",".join('%s="%s"' % (k, labels[k]) for k in sorted(labels))
    return name + "{" + body + "}"


def pending(golden_dir: str) -> str | None:
    """<dir>.pending.json beside the golden directory, when the series wait for an issue: its reason,
    or None. It stands only for the vLLM release it names, and only while no series is committed
    beside it, as core/vllm/offloadtieringmetrics_test.go also checks."""
    path = os.path.normpath(golden_dir) + ".pending.json"
    if not os.path.exists(path):
        return None
    with open(path) as f:
        p = json.load(f)
    import vllm  # noqa: E402

    have = [f for f in os.listdir(golden_dir) if f.endswith(SUFFIX)] if os.path.isdir(golden_dir) else []
    if have:
        raise SystemExit("%s: %d series committed beside %s; remove it" % (golden_dir, len(have), path))
    if not vllm.__version__.startswith(p["release"].lstrip("v")):
        raise SystemExit(path + " defers the series for %s, and the oracle runs vLLM %s: record them (%s)"
                         % (p["release"], vllm.__version__, p["waits_for"]))
    return "%s (%s)" % (p["waits_for"], p["why"])


def compare(out_dir: str, golden_dir: str, names: list) -> int:
    """Each series written equals its golden, and every golden was written. While the series are
    pending (<golden_dir>.pending.json committed, no series beside it), the fresh series are written
    to the run's artifact and nothing is compared (the goldens bootstrap from the first green CI run)."""
    why = pending(golden_dir)
    if why is not None:
        print("%d tiering-metrics series written to %s; not compared: the goldens are pending until %s"
              % (len(names), out_dir, why))
        return 0
    bad = 0
    for n in names:
        with open(os.path.join(out_dir, n)) as f:
            got = json.load(f)
        gp = os.path.join(golden_dir, n)
        if not os.path.exists(gp):
            print("missing golden %s" % gp)
            bad += 1
            continue
        with open(gp) as f:
            want = json.load(f)
        if got.get("provenance", {}).get("scenario_sha256") != want.get("provenance", {}).get("scenario_sha256"):
            print("%s: the golden and vLLM's fresh series ran on different scenario files" % n)
            bad += 1
            continue
        if got["series"] != want["series"]:
            keys = sorted(k for k in set(got["series"]) | set(want["series"])
                          if got["series"].get(k) != want["series"].get(k))
            print("%s: series %s differ from vLLM's own" % (n, keys[:5]))
            bad += 1
    have = os.listdir(golden_dir) if os.path.isdir(golden_dir) else []
    extra = sorted(set(f for f in have if f.endswith(SUFFIX)) - set(names))
    for e in extra:
        print("golden %s was not produced by this run" % e)
        bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    # No fix_hash_seed: this reuses run_offloading.run_tiered whole, whose determinism comes from
    # order_finished (finished_req_ids by request id) and init_none_hash(sha256), exactly as the
    # step-by-step tiering golden is recorded (oracle/run_offloading.py's main fixes no seed either).
    main()
