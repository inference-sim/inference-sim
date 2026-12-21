#!/usr/bin/env python3
"""Fit component-wise, two-checkpoint B60 memory interpolation experiments."""

import argparse
import json
import math
from pathlib import Path

from b60_batch_memory import geometry
from b60_startup import IMAGE_VERSION, kv_budget


def memory_terms(initial, after):
    live = after["allocated_bytes"] - initial["allocated_bytes"]
    reserved = after["reserved_bytes"] - initial["reserved_bytes"]
    consumed = initial["free_bytes"] - after["free_bytes"]
    return {
        "live_bytes": live,
        "cached_bytes": reserved - live,
        "driver_untracked_bytes": consumed - reserved,
    }


def breakdown(rank):
    profile = rank["profile"]
    after = profile["after_cleanup"]
    terms = memory_terms(profile["initial"], after)
    terms["headroom_bytes"] = after["peak_bytes"] - after["allocated_bytes"]
    if terms["headroom_bytes"] < 0 or sum(terms.values()) != rank["requested_bytes"] - rank["kv_bytes"]:
        raise ValueError("profile snapshots do not reconcile with the native KV budget")
    return terms


def calibrate(config, samples, reference_seqs, sequence_anchor):
    if not samples:
        raise ValueError("each calibration checkpoint needs startup samples")
    shape = geometry(config, 1)
    metadata = {
        (s["catalog_model"], s["model_revision"], s["max_model_len"],
         s["block_size"], s["ranks"][0]["total_bytes"])
        for s in samples if s["tp"] == 1
    }
    if len(metadata) != 1 or any(s["tp"] != 1 for s in samples):
        raise ValueError("calibrate one TP1 checkpoint, context, page size and device size at a time")
    name, revision, context, block_size, total_bytes = metadata.pop()
    curves, sequence_points = {}, {}
    for sample in samples:
        kv_budget(sample)
        terms = breakdown(sample["ranks"][0])
        terms["live_bytes"] -= shape["weights_bytes"]
        seqs, tokens = sample["max_num_seqs"], sample["max_num_batched_tokens"]
        selected, key = (curves, tokens) if seqs == reference_seqs else (sequence_points, seqs)
        if key in selected or (seqs != reference_seqs and tokens != sequence_anchor):
            raise ValueError("duplicate token anchor or non-reference sequence outside the sequence anchor")
        selected[key] = terms
    if sequence_anchor not in curves or len(curves) < 2 or len(sequence_points) != 2:
        raise ValueError("need at least two token anchors and a pair of sequence endpoints")
    lo, hi = sorted(sequence_points)
    if not lo < reference_seqs < hi:
        raise ValueError("sequence endpoints must bracket reference sequences")
    return {
        "checkpoint": name,
        "revision": revision,
        "context": context,
        "block_size": block_size,
        "total_bytes": total_bytes,
        "geometry": shape,
        "token_anchors": {str(k): v for k, v in curves.items()},
        "seq_limits": [lo, hi],
        "bytes_per_seq": {
            key: (sequence_points[hi][key] - sequence_points[lo][key]) / (hi - lo)
            for key in curves[sequence_anchor]
        },
    }


def fit(config_a, samples_a, config_b, samples_b, reference_seqs, sequence_anchor):
    curves = sorted(
        (calibrate(cfg, rows, reference_seqs, sequence_anchor)
         for cfg, rows in ((config_a, samples_a), (config_b, samples_b))),
        key=lambda curve: curve["geometry"]["token_width"],
    )
    a, b = curves
    if (
        a["checkpoint"] == b["checkpoint"]
        or a["geometry"]["token_width"] == b["geometry"]["token_width"]
        or any(a[k] != b[k] for k in ("context", "block_size", "total_bytes", "seq_limits"))
        or a["token_anchors"].keys() != b["token_anchors"].keys()
    ):
        raise ValueError("need distinct checkpoints with matching device, context and batch anchors")
    return {"version": 1, "vllm_version": IMAGE_VERSION, "reference_seqs": reference_seqs, "curves": curves}


def fit_batch_track(config_a, samples_a, config_b, samples_b):
    """Calibrate one TP width on a measured track of joint sequence/token bounds."""
    curves = []
    for config, samples in ((config_a, samples_a), (config_b, samples_b)):
        if not samples:
            raise ValueError("each calibration checkpoint needs startup samples")
        identities = {
            (s["catalog_model"], s["model_revision"], s["tp"], s["max_model_len"], s["block_size"])
            for s in samples
        }
        totals = {r["total_bytes"] for s in samples for r in s["ranks"]}
        if len(identities) != 1 or len(totals) != 1:
            raise ValueError("hold checkpoint, TP, context, page size and device size fixed")
        name, revision, tp, context, block_size = identities.pop()
        shape = geometry(config, tp)
        anchors = []
        for sample in sorted(samples, key=lambda row: row["max_num_batched_tokens"]):
            kv_budget(sample)
            # vLLM allocates a common block count using the limiting rank.
            limiting = min(sample["ranks"], key=lambda r: r["kv_bytes"])
            terms = breakdown(limiting)
            terms["live_bytes"] -= shape["weights_bytes"]
            anchors.append({
                "seqs": sample["max_num_seqs"], "tokens": sample["max_num_batched_tokens"],
                "terms": terms,
            })
        if len(anchors) < 2 or any(
            a["tokens"] >= b["tokens"] or a["seqs"] >= b["seqs"]
            for a, b in zip(anchors, anchors[1:])
        ):
            raise ValueError("batch track needs at least two distinct, increasing points")
        curves.append({
            "checkpoint": name, "revision": revision, "tp": tp, "context": context,
            "block_size": block_size, "total_bytes": totals.pop(), "geometry": shape,
            "anchors": anchors,
        })

    a, b = sorted(curves, key=lambda c: c["geometry"]["token_width"])
    if (
        a["checkpoint"] == b["checkpoint"]
        or a["geometry"]["token_width"] == b["geometry"]["token_width"]
        or any(a[k] != b[k] for k in ("tp", "context", "block_size", "total_bytes"))
        or [(p["seqs"], p["tokens"]) for p in a["anchors"]]
        != [(p["seqs"], p["tokens"]) for p in b["anchors"]]
    ):
        raise ValueError("batch-track calibration needs matching points on distinct checkpoints")
    return {"version": 1, "vllm_version": IMAGE_VERSION, "batch_tracks": [a, b]}


def interpolate(a, b, fraction):
    return {key: a[key] + fraction * (b[key] - a[key]) for key in a}


def at_batch(curve, reference_seqs, seqs, tokens):
    grid = curve["token_anchors"]
    points = sorted(map(int, grid))
    lo, hi = curve["seq_limits"]
    if not points[0] <= tokens <= points[-1] or not lo <= seqs <= hi:
        raise ValueError("batch is outside the calibrated interpolation range")
    if str(tokens) in grid:
        terms = grid[str(tokens)]
    else:
        upper_index = next(i for i, value in enumerate(points) if value > tokens)
        left, right = points[upper_index - 1:upper_index + 1]
        terms = interpolate(grid[str(left)], grid[str(right)], (tokens - left) / (right - left))
    return {k: terms[k] + curve["bytes_per_seq"][k] * (seqs - reference_seqs) for k in terms}


def on_batch_track(curve, seqs, tokens):
    for a, b in zip(curve["anchors"], curve["anchors"][1:]):
        if a["tokens"] <= tokens <= b["tokens"]:
            span = b["tokens"] - a["tokens"]
            if (seqs - a["seqs"]) * span != (b["seqs"] - a["seqs"]) * (tokens - a["tokens"]):
                break
            return interpolate(a["terms"], b["terms"], (tokens - a["tokens"]) / span)
    raise ValueError("batch is outside the calibrated joint sequence/token track")


def predict(model, config, seqs, tokens, length, utilization):
    if model["version"] != 1 or model["vllm_version"] != IMAGE_VERSION:
        raise ValueError("unsupported B60 component model version")
    max_position = config["max_position_embeddings"]
    if (min(seqs, tokens, length) <= 0 or not 0 < utilization <= 1
        or length > max_position or tokens > length * min(tokens, seqs)):
        raise ValueError("invalid context, batch or memory utilization")
    if "batch_tracks" in model:
        a, b = model["batch_tracks"]
        shape = geometry(config, a["tp"])
        left, right = (on_batch_track(curve, seqs, tokens) for curve in (a, b))
    else:
        a, b = model["curves"]
        shape = geometry(config, 1)
        left, right = (at_batch(curve, model["reference_seqs"], seqs, tokens) for curve in (a, b))
    lo, hi = (curve["geometry"]["token_width"] for curve in (a, b))
    if not lo <= shape["token_width"] <= hi:
        raise ValueError("target checkpoint is outside the calibrated width range")
    terms = interpolate(left, right, (shape["token_width"] - lo) / (hi - lo))
    block_size = a["block_size"]
    budget = math.ceil(a["total_bytes"] * utilization) - math.ceil(shape["weights_bytes"] + sum(terms.values()))
    blocks = max(0, budget // (block_size * shape["kv_bytes_per_token"]))
    capacity = min(max_position, max(0, blocks - 1) * block_size)
    return {
        **terms, "weights_bytes": shape["weights_bytes"], "kv_bytes": budget,
        "num_gpu_blocks": blocks, "max_context": capacity, "starts": length <= capacity,
        "kv_concurrency": blocks / ((length + block_size - 1) // block_size),
    }


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit")
    track = commands.add_parser("fit-track")
    for command in (train, track):
        for suffix in ("a", "b"):
            command.add_argument(f"--config-{suffix}", type=Path, required=True)
            command.add_argument(f"--samples-{suffix}", type=Path, nargs="+", required=True)
    train.add_argument("--reference-seqs", type=int, required=True)
    train.add_argument("--sequence-anchor", type=int, required=True)
    use = commands.add_parser("predict")
    for path in ("fit", "config"):
        use.add_argument(f"--{path}", type=Path, required=True)
    for name in ("seqs", "tokens", "context"):
        use.add_argument(f"--{name}", type=int, required=True)
    use.add_argument("--utilization", type=float, required=True)
    args = parser.parse_args()
    try:
        if args.command in ("fit", "fit-track"):
            inputs = (
                read(args.config_a), list(map(read, args.samples_a)),
                read(args.config_b), list(map(read, args.samples_b)),
            )
            if args.command == "fit":
                result = fit(*inputs, args.reference_seqs, args.sequence_anchor)
            else:
                result = fit_batch_track(*inputs)
        else:
            result = predict(read(args.fit), read(args.config),
                             args.seqs, args.tokens, args.context, args.utilization)
        print(json.dumps(result, indent=2, sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
