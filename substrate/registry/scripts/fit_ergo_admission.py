#!/usr/bin/env python3
"""Ergo's per-prompt-token admission cost on GB200, from the serving engine's own render timer.

    python scripts/fit_ergo_admission.py                    # print, rewrite the host set
    python scripts/fit_ergo_admission.py --check            # exit 1 if the set would change
    python scripts/fit_ergo_admission.py --extract-anchor <run-dir>
        # re-derive the anchor from a local copy of the run's client and server exports

Owns one entry of cost-model-host-overheads.yaml:

  host_admission_per_token  {hardware: [gb200-nvl72], tokenizer: [TOKENIZER], host_cpu: [grace]}
      measured, fitted: the Python frontend's render time (chat template + tokenize) per prompt
      token, on the Grace hosts of an Ergo GB200 NVL72 deployment

THE INPUT IS VENDORED (validator/testdata/anchors/ergo_gb200_render_duration.json), not retyped.
It holds what the fit reads from an internal Ergo GB200 AgentX replay at three concurrency levels,
and nothing else: per level and per engine, the count, sum and buckets of the engine's
request-render histogram over the measured window; the prompt-token total of the requests that
window counts; and the client-side front time and prompt length of the requests that stalled for
longer than the histogram's top finite bucket. The run's exports are not redistributed.
--extract-anchor derives the file from a local copy.

THE FIT. Per level, the window's render time over its prompt tokens. Requests rendered whole
in more than the top finite bucket (10 s) are a stall, not a per-token cost: each is removed, at
a duration between the bucket bound (low) and its client front time, which contains the render
(high), with its prompt tokens. The value is the pooled rate over the three levels at the midpoint
of that bound; the interval is the range of the per-level rates.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import code_keys  # noqa: E402
import coefficient_blocks as cb  # noqa: E402

REPO = HERE.parent
HOST_PATH = REPO / "coefficients" / "cost-model-host-overheads.yaml"
ANCHOR_JSON = REPO / "validator" / "testdata" / "anchors" / "ergo_gb200_render_duration.json"
CPUS = code_keys.chip_host_cpus()
CODE_IDS = code_keys.engine_code_ids()
# The SHA-256 of Amazon-FMR/Ergo's tokenizer.json at the revision the catalog pins
# (6c3135eb42c8ef2ae46eb693e1a503f57432ff26; the catalog's model.yaml pins it).
TOKENIZER = "c93b11a3d64e1cd925d2264178fce1741f31bf44d20ee1f2259ea2bdd01f8282"
PART = "gb200-nvl72"
LEVELS = (8, 16, 32)
METRIC = "vllm:request_render_duration_seconds"
PROMPT_METRIC = "vllm:request_prompt_tokens"
# The run's engine build is 147 commits past the engine pin. Its host code path hashes differently
# only in Scheduler.update_from_output (tools/codepaths/gen_code_paths.py on both trees); every
# admission function of the path is unchanged, so the entry is keyed to the pin's host CodeID.
CODE_NOTE = ("KEYED to the pinned engine's host CodeID: tools/codepaths/gen_code_paths.py over the "
             "run's build (3016170b) and the pin (3b3ffc97) hashes every admission function of the "
             "host path the same; the one function that differs is the scheduler's "
             "update_from_output, which admission does not run")
PROVENANCE = ("vLLM's request_render_duration on an Ergo GB200 AgentX replay, vLLM main 3016170b, "
              "Python frontend, 2026-12-09")


def extract_anchor(run: Path) -> int:
    """The anchor from the run directory: concurrency_<c>/server_metrics_export.json and
    profile_export.jsonl. Engines are named by the engine label of their prompt-token series,
    never by host."""
    levels = []
    for c in LEVELS:
        d = json.loads((run / f"concurrency_{c}" / "server_metrics_export.json").read_text())
        rows = [json.loads(x) for x in (run / f"concurrency_{c}" / "profile_export.jsonl").open()]
        by_url = {}
        for s in d["metrics"][PROMPT_METRIC]["series"]:
            by_url.setdefault(s["endpoint_url"], set()).add(s["labels"]["engine"])
        # An endpoint that reports more than one engine re-exports the engines' own series.
        engine_of = {u: e.pop() for u, e in by_url.items() if len(e) == 1}
        engines = []
        for s in d["metrics"][METRIC]["series"]:
            if s["endpoint_url"] not in engine_of:
                continue
            st = s["stats"]
            engines.append({"engine": engine_of[s["endpoint_url"]], "count": st["count"],
                            "sum_s": round(st["sum"], 6),
                            "buckets": {k: v for k, v in s["buckets"].items()}})
        engines.sort(key=lambda e: e["engine"])
        n = sum(e["count"] for e in engines)
        isl = lambda r: r["metrics"]["input_sequence_length"]["value"]  # noqa: E731
        sets = {"all": rows, "profiling": [r for r in rows
                                           if r["metadata"]["benchmark_phase"] == "profiling"]}
        match = [k for k, v in sets.items() if len(v) == n]
        if not match:
            raise SystemExit(f"c{c}: the render window counts {n} requests; no request set has that size")
        counted = sets[match[0]]
        front = sorted(((r["metadata"]["request_ack_ns"] - r["metadata"]["request_start_ns"]) / 1e9,
                        isl(r)) for r in counted)
        top = max(float(k) for k in engines[0]["buckets"] if k != "+Inf")
        stalled = [{"front_s": round(f, 6), "prompt_tokens": t} for f, t in front if f > top]
        ph = d["summary"]["phase_time_ranges"]["profiling"]
        levels.append({"concurrency": c, "requests": n, "request_set": match[0],
                       "window_s": round((ph["end_ns"] - ph["start_ns"]) / 1e9, 3),
                       "prompt_tokens": sum(isl(r) for r in counted),
                       "prompt_tokens_min": min(isl(r) for r in counted),
                       "prompt_tokens_max": max(isl(r) for r in counted),
                       "engines": engines, "stalled_over_top_bucket": stalled[::-1]})
    doc = {"source": PROVENANCE + "; an internal run, its exports not redistributed",
           "metric": METRIC + " (time from the start of the chat render to its end: chat "
                     "template, tokenization and multimodal preprocessing), per engine, over the "
                     "measured window",
           "units": {"sum_s": "s", "front_s": "s, client request start to response headers",
                     "prompt_tokens": "prompt tokens"},
           "levels": levels}
    ANCHOR_JSON.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"anchor -> {ANCHOR_JSON}")
    return 0


def fit(anchor: dict) -> dict:
    per, tot_s, tot_tok, tot_n = [], 0.0, 0, 0
    for lv in anchor["levels"]:
        r_s = sum(e["sum_s"] for e in lv["engines"])
        top = max(float(k) for k in lv["engines"][0]["buckets"] if k != "+Inf")
        over = sum(e["count"] - e["buckets"][next(k for k in e["buckets"] if k != "+Inf"
                                                   and float(k) == top)] for e in lv["engines"])
        stalled = sorted(lv["stalled_over_top_bucket"], key=lambda s: -s["front_s"])
        if over > len(stalled):
            raise SystemExit(f"c{lv['concurrency']}: {over} renders over {top} s but "
                             f"{len(stalled)} client fronts over it")
        # The longest client fronts hold the longest renders; their render is at least the bound
        # and at most the front that contains it.
        out = stalled[:over]
        lo_cut, hi_cut = top * over, sum(s["front_s"] for s in out)
        tok = lv["prompt_tokens"] - sum(s["prompt_tokens"] for s in out)
        mid = (lo_cut + hi_cut) / 2
        per.append({"c": lv["concurrency"], "n": lv["requests"] - over, "stalls": over,
                    "rate": (r_s - mid) / tok * 1e6, "lo": (r_s - hi_cut) / tok * 1e6,
                    "hi": (r_s - lo_cut) / tok * 1e6, "raw": r_s / lv["prompt_tokens"] * 1e6,
                    "mean_tok": tok / (lv["requests"] - over),
                    "tok_lo": lv["prompt_tokens_min"], "tok_hi": lv["prompt_tokens_max"],
                    "removed": [s["prompt_tokens"] for s in out],
                    "busy": max(e["sum_s"] for e in lv["engines"]) / lv["window_s"]})
        tot_s += r_s - mid
        tot_tok += tok
        tot_n += lv["requests"] - over
    value = round(tot_s / tot_tok * 1e6, 2)
    # The fixed part: a line through the per-level mean render against the per-level mean prompt.
    xs = [p["mean_tok"] for p in per]
    ys = [p["rate"] * p["mean_tok"] for p in per]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return {"value": value, "per": per, "n": tot_n,
            "ci": [round(min(p["lo"] for p in per), 2), round(max(p["hi"] for p in per), 2)],
            "resid": [(p["rate"] - value) / value * 100 for p in per],
            "busy": max(p["busy"] for p in per),
            "removed": [t for p in per for t in p["removed"]],
            "slope": slope, "icpt_ms": (my - slope * mx) / 1e3, "xs": xs,
            "tok_lo": min(p["tok_lo"] for p in per), "tok_hi": max(p["tok_hi"] for p in per)}


def entry(f: dict) -> list[str]:
    xs = f["xs"]
    per = "; ".join(f"c{p['c']} {p['rate']:.2f} ({p['n']} requests, mean prompt "
                    f"{p['mean_tok'] / 1e3:.0f}k tokens{', ' + str(p['stalls']) + ' stalled renders removed, bound ' + format(p['lo'], '.2f') + '-' + format(p['hi'], '.2f') if p['stalls'] else ''})"
                    for p in f["per"])
    raw = ", ".join(f"{p['raw']:.2f}" for p in f["per"])
    resid = ", ".join(f"{r:+.0f}%" for r in f["resid"])
    rationale = (
        f"MEASURED on the serving node: the Python frontend's render time per prompt token for the "
        f"Ergo tokenizer (scope: the SHA-256 of Amazon-FMR/Ergo's tokenizer.json, which the catalog's "
        f"model.yaml pins) on the Grace hosts of GB200 NVL72. Source: {PROVENANCE}. WHAT IT IS: the "
        f"engine's request-render histogram, which times the chat render from its start to its end -- "
        f"chat template, tokenization and multimodal preprocessing -- before the request reaches the "
        f"engine core. That is what this coefficient prices (CPU time per prompt token before a request "
        f"can be scheduled, held on a render thread as admission Service). WHAT IT IS NOT: the client's "
        f"time before the render -- the gateway proxy and endpoint picker, the HTTP and JSON parse -- "
        f"which is not in the histogram and is not charged here; the proxy and picker hop is the "
        f"deployment's gateway_latency, not admission. FIT: per level, the measured window's render "
        f"time over its prompt tokens; pooled over the three levels = {f['value']} us/token over "
        f"{f['n']} requests. Per level, us/token: {per}. Residual of each level against the pooled "
        f"value: {resid}. The {sum(p['stalls'] for p in f['per'])} renders above the histogram's top "
        f"finite bucket (10 s; taken as the requests with the longest client front times, prompts "
        f"{', '.join(format(t, ',') for t in f['removed'])} tokens) are a frontend stall, not a per-token cost, and are removed at the midpoint of their bound (10 s "
        f"each to their client front time); left in, the per-level rates are {raw}. The interval is "
        f"the range of the per-level rates with the stall bound, not a confidence interval of a fit. FIXED PART: a line "
        f"through the per-level mean render against the mean prompt gives {f['slope']:.2f} "
        f"us/token plus {f['icpt_ms']:.0f} ms per request. Three points over mean prompts of "
        f"{min(xs) / 1e3:.0f}k-{max(xs) / 1e3:.0f}k tokens fix that intercept poorly, so no per-request "
        f"term is taken from this run and host_admission_per_request keeps its entry; the pooled rate "
        f"is the through-origin fit, which is within "
        f"{max(abs(f['value'] * x - f['slope'] * x - f['icpt_ms'] * 1e3) for x in xs) / 1e3:.0f} ms "
        f"of the line at each level's mean prompt and charges a "
        f"short prompt less than the line would. CAVEATS: render time includes any wait for a "
        f"render thread and contention with the API server's other work; at these rates the render "
        f"time per engine is at most {f['busy'] * 100:.0f}% of the window even on one thread, so it is "
        f"the render itself. One run, in-sample; prompts "
        f"{f['tok_lo']:,}-{f['tok_hi']:,} tokens. Every checkpoint shipping this tokenizer.json is "
        f"covered where the catalog pins it. {CODE_NOTE}. Reproduce with scripts/fit_ergo_admission.py.")
    scope = f"{{hardware: [{PART}], tokenizer: [{TOKENIZER}]}}"
    return [
        "  - host_admission_per_token:",
        f"      value: {f['value']}",
        "      units: us_per_token",
        "      # engine: vllm",
        "      method: measured",
        "      fitted: true",
        code_keys.keyed_scope(f"      scope: {scope}", CPUS),
        code_keys.code_ids_line("host_admission_per_token", CODE_IDS, ["vllm"]),
        "      measures:",
        "        time: device_and_host",
        "        execution: eager",
        f'        harness: "the serving engine\'s own request-render histogram (chat template, tokenization and '
        f'multimodal preprocessing), per engine over each measured window, against the prompt tokens of the '
        f'requests it counts; {PROVENANCE} (scripts/fit_ergo_admission.py)"',
        "      fit_range:",
        f"        - {{dim: tokens, low: {float(f['tok_lo'])}, high: {float(f['tok_hi'])}}}",
        f"      ci95: [{f['ci'][0]}, {f['ci'][1]}]",
        "      sources:",
        f'        - {{kind: discussion, cite: "{PROVENANCE}; derived inputs in validator/testdata/'
        f'anchors/{ANCHOR_JSON.name}: per level and engine, the render histogram over the measured '
        f'window and the prompt tokens of the requests it counts", role: primary}}',
        "      rationale: >",
        f"        {rationale}",
    ]


def render(text: str, new: list[str]) -> str:
    blocks = cb.split(text)
    cb.upsert(blocks, new, after=lambda b: cb.name_of(b) == "host_admission_per_token")
    return cb.join(blocks)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--extract-anchor", metavar="RUN_DIR")
    args = ap.parse_args(argv[1:])
    if args.extract_anchor:
        return extract_anchor(Path(args.extract_anchor))
    f = fit(json.loads(ANCHOR_JSON.read_text()))
    for p in f["per"]:
        print(f"c{p['c']:<3} {p['rate']:.3f} us/token (raw {p['raw']:.3f}, stall bound "
              f"{p['lo']:.3f}-{p['hi']:.3f}, {p['n']} requests)")
    print(f"pooled {f['value']} us/token, range {f['ci']}, line {f['slope']:.3f} us/token "
          f"+ {f['icpt_ms']:.1f} ms")
    t0 = HOST_PATH.read_text(encoding="utf-8")
    t1 = render(t0, entry(f))
    if args.check:
        if t0 != t1:
            print(f"would change: {HOST_PATH.name}", file=sys.stderr)
            return 1
        print("the host set already matches")
        return 0
    HOST_PATH.write_text(t1, encoding="utf-8")
    print("the host set written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
