#!/usr/bin/env python3
"""Build the AISimulate tree the registry's writers read, from its two pinned homes.

    aisim_view.py <dataset op-latency dir> <aisim_core dir> <out dir> [--list <file>]

The sweep tables are in the Hugging Face dataset ai-dynamo/aisim-data
(data/op-latency/<system>/<op>/<backend>/<version>/) at the revision the ledger pins
(catalog/ledger/sources.yaml, source aisimulate). What the dataset does not carry, the
AISimulate source (sdk/, model_configs/, systems/<sku>.yaml), stays in the code repository
ai-dynamo/aisim at rederive.yml's AISIMULATE_SHA. The writers read the layout of a
code-repository checkout: tables under <aisim_core>/systems/data/, the source beside them. So
the out directory gets that layout, with one symbolic link per file:

    <out>/sdk/, <out>/model_configs/     the code repository's, linked whole
    <out>/systems/<sku>.yaml             the code repository's
    <out>/systems/data/<collection>/     the dataset's, for each listed collection only

Only the collections in registry/inputs/aisim-collections.txt are in the view. The pinned
revision also holds collections no committed value was fitted on, and several writers read the
newest collection under a directory (relane_gemm_envelope.py, relane_moe_imbalance.py,
fit_collectives.py and others), so a new collection changes a fit only when a change adds it to
the list, under its pre-registration (registry/gates). A listed collection the dataset lacks is
refused. Directories are real and files are links, so pathlib's rglob and find see every table;
nothing is written outside the out directory.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_LIST = HERE.parent / "inputs" / "aisim-collections.txt"
# The code repository's directories the writers read: emit_memory.py reads sdk/backends,
# fit_deepseek_v41_h200.py model_configs/.
CORE_DIRS = ("sdk", "model_configs")


def collections(path: Path) -> list[str]:
    """The listed collection directories, in file order, each once."""
    out, seen = [], set()
    for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split("/")
        if len(parts) != 4 or any(p in ("", ".", "..") for p in parts):
            raise SystemExit(f"{path}:{n}: {line!r} is not <system>/<op>/<backend>/<version>")
        if line in seen:
            raise SystemExit(f"{path}:{n}: {line} is listed twice")
        seen.add(line)
        out.append(line)
    return out


def link_files(src: Path, dst: Path) -> int:
    """Link every file of src into dst, keeping its subdirectories as real directories."""
    n = 0
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.iterdir()):
        if f.is_dir():
            n += link_files(f, dst / f.name)
        elif f.is_file():
            os.symlink(f.resolve(), dst / f.name)
            n += 1
    return n


def build(data: Path, core: Path, out: Path, listed: list[str]) -> tuple[int, int]:
    source = 0
    for d in CORE_DIRS:
        if not (core / d).is_dir():
            raise SystemExit(f"{core / d}: absent; AISIM_CORE must be aisim_core of ai-dynamo/aisim at AISIMULATE_SHA")
        source += link_files(core / d, out / d)
    systems = out / "systems"
    systems.mkdir(parents=True, exist_ok=True)
    for f in sorted((core / "systems").glob("*.yaml")):
        os.symlink(f.resolve(), systems / f.name)
        source += 1
    tables = 0
    for rel in listed:
        src = data / rel
        if not src.is_dir():
            raise SystemExit(f"{src}: listed in the collection list but absent from the dataset")
        dst = systems / "data" / rel
        if dst.exists():
            raise SystemExit(f"{dst}: built twice")
        tables += link_files(src, dst)
    return source, tables


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path, help="the dataset's data/op-latency directory")
    ap.add_argument("core", type=Path, help="python/aisim/src/aisim_core of ai-dynamo/aisim")
    ap.add_argument("out", type=Path, help="the tree to create (must not exist)")
    ap.add_argument("--list", type=Path, default=DEFAULT_LIST)
    args = ap.parse_args(argv[1:])
    if args.out.exists():
        raise SystemExit(f"{args.out}: exists; the view is built into a new directory")
    listed = collections(args.list)
    source, tables = build(args.data, args.core, args.out, listed)
    print(f"AISimulate view: {len(listed)} collections ({tables} files) and {source} source "
          f"files, at {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
