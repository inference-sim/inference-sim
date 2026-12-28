"""Contract SUB-15 and SUB-3: the deriver reads the checkpoint and nothing else.

A graph holds only what the checkpoint states. So the deriver must produce every committed
graph.yaml from the entry's own files (config.json, model.yaml and the pinned headers) with no
engine package importable, no network, no file under engines/ readable, and no earlier graph.yaml
to start from. These tests run the deriver as a user would, under those conditions, and compare
what it writes with what is committed, byte for byte.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
MODELS = ROOT / "models"
DERIVER = ROOT / "scripts" / "derive_graph.py"

# Packages that hold an engine's rules or a checkpoint's tensors. The deriver works from the
# configuration and the pinned headers alone, so none may be imported, whether or not the machine
# has it installed.
ENGINE_PACKAGES = ("vllm", "sglang", "torch", "transformers", "safetensors", "huggingface_hub", "tensorrt_llm")

# Run first in the deriver's process: refuse the engine packages, the network and any file under
# engines/, then run the deriver as its own __main__ with the arguments that follow.
GUARD = r"""
import builtins, importlib.abc, io, os, runpy, socket, sys
blocked, engines = tuple(sys.argv[1].split(",")), os.path.realpath(sys.argv[2]) + os.sep
class Refuse(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in blocked:
            raise ImportError(f"contract: the deriver imported {name}")
        return None
sys.meta_path.insert(0, Refuse())
def no_network(*a, **k):
    raise OSError("contract: the deriver opened a network connection")
socket.socket.connect = no_network
socket.socket.connect_ex = no_network
socket.create_connection = no_network
socket.getaddrinfo = no_network
real_open = io.open
def guarded_open(file, *a, **k):
    if isinstance(file, (str, bytes, os.PathLike)):
        p = os.path.realpath(os.fsdecode(file))
        if p.startswith(engines):
            raise PermissionError(f"contract: the deriver opened {p}, a file of an engine")
    return real_open(file, *a, **k)
builtins.open = io.open = guarded_open
script = sys.argv[3]
sys.argv = [script] + sys.argv[4:]
runpy.run_path(script, run_name="__main__")
"""


def run_isolated(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", "-c", GUARD, ",".join(ENGINE_PACKAGES), str(REPO / "engines"), str(DERIVER), *args],
        cwd=cwd, capture_output=True, text=True, timeout=1800)


def has_config(d: Path) -> bool:
    return (d / "config.json").is_file() or (d / "config.json.gz").is_file()


def card(d: Path) -> dict:
    return yaml.safe_load((d / "model.yaml").read_text()) or {}


def test_the_guard_refuses_what_it_names(tmp_path):
    """The isolation is real: a script that imports an engine package, opens an engine's file
    or connects to the network fails under it."""
    probes = {
        "import vllm": "the deriver imported vllm",
        f"open({str(REPO / 'engines' / 'vllm' / 'fields.json.gz')!r})": "a file of an engine",
        "import socket; socket.create_connection(('huggingface.co', 443))": "network connection",
    }
    for body, said in probes.items():
        script = tmp_path / "probe.py"
        script.write_text(body + "\n")
        r = subprocess.run([sys.executable, "-I", "-c", GUARD, ",".join(ENGINE_PACKAGES), str(REPO / "engines"), str(script)],
                           capture_output=True, text=True, timeout=60)
        assert r.returncode != 0 and said in r.stderr, (body, r.stderr[-500:])


def test_every_graph_rederives_with_no_engine_no_network_and_no_engine_file():
    r = run_isolated("--check", cwd=ROOT)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert " 0 stale, 0 failed" in r.stdout, r.stdout[-2000:]


def test_every_graph_is_written_byte_identical_from_its_checkpoint_alone(tmp_path):
    """The deriver, run in a copy of the catalog whose graphs are deleted, writes each graph it can
    derive offline byte for byte as committed: no field of a graph comes from the graph before it."""
    root = tmp_path / "catalog"
    shutil.copytree(ROOT, root, ignore=shutil.ignore_patterns("tests", "__pycache__", "ledger", "measurements"))
    derivable = []
    for d in sorted((root / "models").iterdir()):
        c = card(d)
        if d.is_dir() and has_config(d) and not c.get("headers") and not (c.get("config") or {}).get("sha256"):
            (d / "graph.yaml").unlink()
            derivable.append(d.name)
    assert derivable, "no catalog entry commits its config.json"
    r = run_isolated(str(root), cwd=tmp_path)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    differ = [m for m in derivable
              if not (root / "models" / m / "graph.yaml").is_file()
              or (root / "models" / m / "graph.yaml").read_bytes() != (MODELS / m / "graph.yaml").read_bytes()]
    assert not differ, f"written differently from the committed graph (or not at all): {differ}"


def test_an_entry_left_unchecked_offline_is_one_whose_checkpoint_files_are_pinned():
    """The offline check skips only an entry whose config.json or shard headers are pinned by hash
    for the fetch jobs (X12); every other entry is re-derived."""
    r = run_isolated("--check", cwd=ROOT)
    skipped = []
    for line in r.stdout.splitlines():
        if line.startswith("not re-derived: "):
            skipped = [s.strip() for s in line[len("not re-derived: "):].split(",")]
    for m in skipped:
        c = card(MODELS / m)
        assert (c.get("config") or {}).get("sha256") or c.get("headers"), \
            f"{m} is not re-derived offline, and pins neither its config.json nor its headers"
    every = sorted(d.name for d in MODELS.iterdir() if d.is_dir())
    assert f"checked {len(every)} model(s)" in r.stdout, r.stdout[-500:]
