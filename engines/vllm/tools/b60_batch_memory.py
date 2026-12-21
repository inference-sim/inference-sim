#!/usr/bin/env python3
"""Fit and evaluate an experimental B60 startup-memory model; not a BLIS default."""

import argparse
import json
import math
from pathlib import Path

from b60_startup import IMAGE_VERSION, kv_budget


def geometry(config, tp):
    if (
        config["model_type"] != "qwen2"
        or config.get("quantization_config")
        or config.get("layer_types")
        or config.get("use_sliding_window", False)
    ):
        raise ValueError("this experiment requires dense full-attention Qwen2 BF16")
    hidden = config["hidden_size"]
    intermediate = config["intermediate_size"]
    vocab = config["vocab_size"]
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    layers = config["num_hidden_layers"]
    if any(type(x) is not int or x <= 0 for x in (hidden, intermediate, vocab, heads, kv_heads, layers)):
        raise ValueError("model dimensions must be positive integers")
    if (
        tp not in (1, 2, 4)
        or heads % tp or hidden % heads or heads % kv_heads
        or max(tp, kv_heads) % min(tp, kv_heads)
        or intermediate % tp
    ):
        raise ValueError("model dimensions do not support the requested tensor parallelism")

    head_dim = config.get("head_dim", hidden // heads)
    if type(head_dim) is not int or head_dim <= 0:
        raise ValueError("head_dim must be a positive integer")
    q = head_dim * (heads // tp)
    kv = head_dim * max(1, kv_heads // tp)
    ffn = intermediate // tp
    # QKV weights and biases, output projection, gated MLP and two RMSNorms.
    layer_params = (hidden + 1) * (q + 2 * kv) + hidden * (q + 3 * ffn + 2)
    padded_vocab = ((vocab + 63) // 64) * 64
    embedding_params = hidden * (padded_vocab // tp) * (1 if config["tie_word_embeddings"] else 2)
    return {
        "weights_bytes": 2 * (layer_params * layers + embedding_params + hidden),
        "token_width": hidden + ffn,
        "vocab": vocab,
        "kv_bytes_per_token": 4 * kv * layers,
    }


def fit_factorial(cells):
    seqs = sorted({s for s, _ in cells})
    tokens = sorted({t for _, t in cells})
    if len(seqs) != 2 or len(tokens) != 2 or set(cells) != {(s, t) for s in seqs for t in tokens}:
        raise ValueError("each TP needs a complete two-by-two sequence/token training grid")
    # The two centered regressors are orthogonal in a balanced factorial grid.
    s0, s1 = seqs
    t0, t1 = tokens
    per_seq = max(0, sum(cells[s1, t] - cells[s0, t] for t in tokens) / (2 * (s1 - s0)))
    per_token = max(0, sum(cells[s, t1] - cells[s, t0] for s in seqs) / (2 * (t1 - t0)))
    fixed = (sum(cells.values()) - 2 * per_seq * (s0 + s1) - 2 * per_token * (t0 + t1)) / 4
    if fixed < 0:
        raise ValueError("fitted memory has a negative fixed component")
    return {
        "fixed_bytes": fixed,
        "bytes_per_seq": per_seq,
        "bytes_per_token": per_token,
        "max_num_seqs_range": seqs,
        "max_num_batched_tokens_range": tokens,
    }


def fit(config, samples):
    if not samples:
        raise ValueError("at least one TP training grid is required")
    identity = {
        (
            s["catalog_model"], s["model_revision"], s["max_model_len"],
            s["block_size"], s["gpu_memory_utilization"],
        )
        for s in samples
    }
    if len(identity) != 1:
        raise ValueError("hold checkpoint, context, page size and utilization fixed for batch fitting")
    visible = {r["total_bytes"] for s in samples for r in s["ranks"]}
    if len(visible) != 1 or next(iter(visible)) <= 0:
        raise ValueError("batch fit requires one common positive driver-visible device size")
    visible_bytes = next(iter(visible))
    groups = {}
    for sample in samples:
        budget = kv_budget(sample)
        tp = sample["tp"]
        requested = math.ceil(visible_bytes * sample["gpu_memory_utilization"])
        if any(r["requested_bytes"] != requested for r in sample["ranks"]):
            raise ValueError("sample requested bytes disagree with visible device memory and utilization")
        cell = sample["max_num_seqs"], sample["max_num_batched_tokens"]
        group = groups.setdefault(tp, {})
        if cell in group:
            raise ValueError(f"duplicate TP{tp} training point {cell}")
        group[cell] = requested - budget - geometry(config, tp)["weights_bytes"]
    return {
        "version": 1,
        "vllm_version": IMAGE_VERSION,
        "visible_bytes": visible_bytes,
        "training_checkpoint": samples[0]["catalog_model"],
        "training_revision": samples[0]["model_revision"],
        "by_tp": {
            str(tp): {**fit_factorial(cells), "geometry": geometry(config, tp)}
            for tp, cells in groups.items()
        },
    }


def predict(model, config, tp, seqs, tokens, utilization):
    if model["version"] != 1 or model["vllm_version"] != IMAGE_VERSION:
        raise ValueError("unsupported B60 batch model version")
    if str(tp) not in model["by_tp"]:
        raise ValueError(f"no batch calibration for TP{tp}")
    if seqs <= 0 or tokens <= 0 or not 0 < utilization <= 1:
        raise ValueError("positive batch dimensions and utilization in (0, 1] are required")
    baseline = model["by_tp"][str(tp)]
    shape = geometry(config, tp)
    token_scale = shape["token_width"] / baseline["geometry"]["token_width"]
    seq_scale = shape["vocab"] / baseline["geometry"]["vocab"]
    runtime_bytes = math.ceil(
        baseline["fixed_bytes"]
        + baseline["bytes_per_token"] * tokens * token_scale
        + baseline["bytes_per_seq"] * seqs * seq_scale
    )
    requested = math.ceil(model["visible_bytes"] * utilization)
    return {
        "weights_bytes": shape["weights_bytes"],
        "runtime_bytes": runtime_bytes,
        "requested_bytes": requested,
        "kv_bytes": requested - shape["weights_bytes"] - runtime_bytes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit")
    train.add_argument("--config", type=Path, required=True, help="training checkpoint config.json")
    train.add_argument("samples", type=Path, nargs="+", help="native JSON samples from the training grid")
    estimate = commands.add_parser("predict")
    estimate.add_argument("--config", type=Path, required=True, help="target checkpoint config.json")
    estimate.add_argument("--fit", type=Path, required=True)
    estimate.add_argument("--tp", type=int, choices=(1, 2, 4), required=True)
    estimate.add_argument("--max-num-seqs", type=int, required=True)
    estimate.add_argument("--max-num-batched-tokens", type=int, required=True)
    estimate.add_argument("--gpu-memory-utilization", type=float, required=True)
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text())
        if args.command == "fit":
            result = fit(config, [json.loads(p.read_text()) for p in args.samples])
        else:
            model = json.loads(args.fit.read_text())
            result = predict(
                model, config, args.tp, args.max_num_seqs,
                args.max_num_batched_tokens, args.gpu_memory_utilization,
            )
        print(json.dumps(result, indent=2, sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
