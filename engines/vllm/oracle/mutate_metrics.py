# Original to blis-vllm.
"""Mutation sweep for blis-vllm's tier 5 (core/metrics): apply one mutant at a time to a
Go overlay, run the metrics unit, diff and fuzz tests, and report whether each is caught.

Each mutant breaks one rule vLLM's PrometheusStatLogger follows (vllm/v1/metrics/loggers.py,
stats.py@3b3ffc97).

Usage: python3 oracle/mutate_metrics.py <engines/vllm directory> <fuzz dir> <scratch dir> [X1,...]
(<fuzz dir> holds gen_fuzz.py scenarios with their run_metrics.py .metrics.json traces)
Exits non-zero if a mutant survives or breaks the build without a divergence.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# (id, the rule it breaks, file, exact old text, new text)
MUTANTS = [
    ("X1", "a resumed (preempted) request's prefix lookup is not counted again", "core/metrics/metrics.go",
     "\t\tif a.Preempted {\n\t\t\tcontinue\n\t\t}", "\t\tif false {\n\t\t\tcontinue\n\t\t}"),
    ("X2", "count preemptions on the step that preempts", "core/metrics/metrics.go",
     'm.counters["vllm:num_preemptions_total"] += float64(len(s.Preempted))',
     'm.counters["vllm:num_preemptions_total"] += 0'),
    ("X3", "prompt stats arrive with the first token", "core/metrics/metrics.go",
     "m.pending[a.ID] = prefill{",
     'm.counters["vllm:prompt_tokens_total"] += float64(a.PromptTokens)\n\t\tm.pending[a.ID] = prefill{'),
    ("X4", "cached prompt tokens include local and external hits", "core/metrics/metrics.go",
     'm.counters["vllm:prompt_tokens_cached_total"] += float64(cached)',
     'm.counters["vllm:prompt_tokens_cached_total"] += 0'),
    ("X5", "iteration tokens count the prefill tokens computed", "core/metrics/metrics.go",
     "m.observe(\"vllm:iteration_tokens_total\", float64(computed+generated))",
     "m.observe(\"vllm:iteration_tokens_total\", float64(generated))"),
    ("X6", "a histogram bucket is cumulative (v <= bound)", "core/metrics/metrics.go",
     "\t\tif v <= b {\n\t\t\th.counts[i]++", "\t\tif v < b {\n\t\t\th.counts[i]++"),
    ("X7", "the prefill KV computed is the prompt less its cached tokens", "core/metrics/metrics.go",
     "float64(f.PromptTokens-max(f.CachedTokens, 0))", "float64(f.PromptTokens)"),
    # SpecDecodingStats.observe_draft and SpecDecodingProm (vllm/v1/spec_decode/metrics.py).
    ("X8", "a draft is counted for each verifying request", "core/metrics/metrics.go",
     "m.counters[\"vllm:spec_decode_num_drafts_total\"]++", "m.counters[\"vllm:spec_decode_num_drafts_total\"] += 2"),
    ("X9", "the proposed draft tokens are the ones scheduled", "core/metrics/metrics.go",
     "m.counters[\"vllm:spec_decode_num_draft_tokens_total\"] += float64(d.Proposed)",
     "m.counters[\"vllm:spec_decode_num_draft_tokens_total\"] += float64(d.Proposed + 1)"),
    ("X10", "the accepted tokens are the drafts the target accepted", "core/metrics/metrics.go",
     "m.counters[\"vllm:spec_decode_num_accepted_tokens_total\"] += float64(d.Accepted)",
     "m.counters[\"vllm:spec_decode_num_accepted_tokens_total\"] += float64(d.Proposed)"),
    ("X11", "position i counts the requests that accepted more than i drafts", "core/metrics/metrics.go",
     "for i := 0; i < d.Accepted && i < m.specTokens; i++ {", "for i := 0; i < d.Accepted-1 && i < m.specTokens; i++ {"),
    ("X12", "one accepted-tokens counter is registered for every draft position", "core/metrics/metrics.go",
     "for i := range numSpecTokens {", "for i := range numSpecTokens - 1 {"),
    # The deferred side of vllm:num_requests_waiting_by_reason (loggers.py:561-581, 1168-1177), and
    # aborts (output_processor.py:637-698, core.py:2678-2688@3b3ffc97).
    ("X13", "capacity is the waiting requests less the deferred ones", "core/metrics/metrics.go",
     "float64(s.Waiting - s.Deferred)", "float64(s.Waiting)"),
    ("X14", "the deferred gauge is the deferred requests", "core/metrics/metrics.go",
     "m.gauges[\"vllm:num_requests_waiting_by_reason{reason=deferred}\"] = float64(s.Deferred)",
     "m.gauges[\"vllm:num_requests_waiting_by_reason{reason=deferred}\"] = 0"),
    ("X15", "a client-aborted request is in no finish-reason sample", "core/metrics/metrics.go",
     "\tfor _, id := range s.Forgotten {\n\t\tdelete(m.pending, id)",
     "\tfor _, id := range s.Forgotten {\n\t\tm.counters[\"vllm:request_success_total{finished_reason=abort}\"]++\n\t\tdelete(m.pending, id)"),
    ("X16", "a request the engine aborts is counted with reason abort", "core/metrics/metrics.go",
     "m.counters[\"vllm:request_success_total{finished_reason=\"+f.Reason+\"}\"]++",
     "if f.Reason != \"abort\" {\n\t\t\tm.counters[\"vllm:request_success_total{finished_reason=\"+f.Reason+\"}\"]++\n\t\t}"),
    ("X17", "an engine-sent abort output is an iteration of the logger", "core/metrics/metrics.go",
     "\tif s.EngineAborts > 0 {\n\t\tm.observe(\"vllm:iteration_tokens_total\", 0)\n\t}", "\t_ = s.EngineAborts"),
    # vllm/v1/metrics/loggers.py:1241-1253@3b3ffc97 publishes the tracked adapter names.
    ("X18", "publish LoRA activity on each scheduler report", "core/metrics/metrics.go",
     "m.recordLoRA(s)", ""),
]

TESTS = "TestCountersFollowTheSteps|TestAResumedRequestIsNotCountedAgain|TestNoLookupNoPrefixCacheQueries|" \
        "TestPromptStatsArriveWithTheFirstToken|TestMetricsAgainstVLLM|TestMetricsFuzzCorpusAgainstVLLM"


def main() -> int:
    src, scratch = Path(sys.argv[1]).resolve(), Path(sys.argv[3]).resolve()
    # go test runs each package in its own directory, so the corpus path must be absolute.
    fuzz = os.path.abspath(sys.argv[2])
    if not any(f.endswith(".metrics.json") for f in os.listdir(fuzz)):
        print(f"no metrics traces in {fuzz}")
        return 1
    only = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None
    env = dict(os.environ, BLIS_VLLM_METRICS_FUZZ_DIR=fuzz)
    os.makedirs(scratch, exist_ok=True)
    bad = 0
    for mid, row, path, old, new in MUTANTS:
        if only and mid not in only:
            continue
        target = src / path
        text = target.read_text()
        if text.count(old) != 1:
            print(f"BROKEN   {mid:3} {row}: pattern found {text.count(old)} times in {path}")
            bad += 1
            continue
        # engines/vllm has no go.mod of its own. Overlay one file in the real module.
        try:
            with tempfile.TemporaryDirectory(dir=scratch) as tmp:
                mutant = Path(tmp) / target.name
                mutant.write_text(text.replace(old, new))
                overlay = Path(tmp) / "overlay.json"
                overlay.write_text(json.dumps({"Replace": {str(target): str(mutant)}}))
                r = subprocess.run(["go", "test", "-overlay", str(overlay), "-count=1", "-run",
                                    TESTS, "./core/metrics/"], cwd=src, env=env, capture_output=True,
                                   text=True, timeout=900)
        except subprocess.TimeoutExpired:
            # A timeout is not a divergence: a mutant that hangs the tests proves nothing.
            print(f"BROKEN   {mid:3} {row}: the tests timed out")
            bad += 1
            continue
        out = r.stdout + r.stderr
        if r.returncode == 0:
            print(f"SURVIVED {mid:3} {row}")
            bad += 1
        elif "build failed" in out or "[setup failed]" in out:
            print(f"BROKEN   {mid:3} {row}: the mutant does not build")
            bad += 1
        elif mid == "X18" and "LoRA samples: vLLM" not in out:
            print(f"BROKEN   {mid:3} {row}: no LoRA sample divergence")
            bad += 1
        elif "--- FAIL" in out:
            print(f"CAUGHT   {mid:3} {row}")
        else:
            tail = out.strip().splitlines()[-3:]
            print(f"BROKEN   {mid:3} {row}: failed without a test failure: {' | '.join(tail)[:200]}")
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
