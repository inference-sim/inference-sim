# Diagnostic for issue #2765, on a branch only: not for merge.
"""Does SGLang's start-up rendezvous hang on this runner, and why?

The oracle's scheduler process hung twice in torch.distributed's TCPStore constructor
(rendezvous.py _create_c10d_store) for the single-rank tcp://127.0.0.1:<nccl_port> rendezvous. The
port comes from SGLang's get_free_port_below_ephemeral (python/sglang/srt/utils/network.py:205@297e54fd),
which probes a port and closes it; the TCPStore binds it again later. This script prints what that
depends on (the ephemeral port range, the listeners) and then repeats exactly that sequence, port
pick then rendezvous, many times, in one process and in fresh processes, one at a time and several
at once, and reports every attempt that failed or was slow, with the sockets on its port.

    python -I oracle/diag_rendezvous.py <sglang checkout>
"""
import faulthandler
import importlib.util
import multiprocessing
import os
import socket
import subprocess
import sys
import time
from datetime import timedelta

TIMEOUT_S = 20
SLOW_S = 2.0
TCP_STATES = {"01": "ESTABLISHED", "02": "SYN_SENT", "03": "SYN_RECV", "04": "FIN_WAIT1", "05": "FIN_WAIT2",
              "06": "TIME_WAIT", "07": "CLOSE", "08": "CLOSE_WAIT", "09": "LAST_ACK", "0A": "LISTEN", "0B": "CLOSING"}


def load_network(src: str):
    """SGLang's network.py alone (its imports are the standard library, psutil and zmq)."""
    path = os.path.join(src, "python", "sglang", "srt", "utils", "network.py")
    spec = importlib.util.spec_from_file_location("sglang_network", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sglang_network"] = mod  # its dataclasses look their module up
    spec.loader.exec_module(mod)
    return mod


def read(path: str) -> str:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError as e:
        return f"<{e}>"


def sockets_on(port: int) -> list:
    """Every socket in /proc/net/tcp{,6} whose local or remote port is port, with its state."""
    out = []
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(table) as f:
                lines = f.readlines()[1:]
        except OSError:
            continue
        for line in lines:
            cols = line.split()
            local, remote, state = cols[1], cols[2], cols[3]
            lport, rport = int(local.rsplit(":", 1)[1], 16), int(remote.rsplit(":", 1)[1], 16)
            if port in (lport, rport):
                out.append(f"{table[10:]} local={local} remote={remote} {TCP_STATES.get(state, state)} inode={cols[9]}")
    return out


def report_environment() -> None:
    print("== environment", flush=True)
    for p in ("/proc/sys/net/ipv4/ip_local_port_range", "/proc/sys/net/ipv4/ip_local_reserved_ports",
              "/proc/sys/net/ipv6/bindv6only", "/proc/sys/net/ipv4/tcp_tw_reuse"):
        print(f"{p}: {read(p)}")
    print(f"hostname: {socket.gethostname()}")
    for host in ("localhost", socket.gethostname()):
        try:
            print(f"getaddrinfo({host}): {sorted({a[4][0] for a in socket.getaddrinfo(host, None)})}")
        except OSError as e:
            print(f"getaddrinfo({host}): {e}")
    print(f"nproc: {os.cpu_count()}, cgroup cpu.max: {read('/sys/fs/cgroup/cpu.max')}")
    import torch
    print(f"torch {torch.__version__}, TORCH_*/GLOO_*/MASTER_* env: "
          f"{ {k: v for k, v in os.environ.items() if k.startswith(('TORCH_', 'GLOO_', 'MASTER_', 'USE_LIBUV'))} }")
    try:
        print(subprocess.run(["ss", "-tanp"], capture_output=True, text=True, timeout=10).stdout)
    except (OSError, subprocess.SubprocessError) as e:
        print(f"ss: {e}; listeners from /proc/net/tcp:")
        for table in ("/proc/net/tcp", "/proc/net/tcp6"):
            for line in read(table).splitlines()[1:]:
                if line.split()[3] == "0A":
                    print(f"  {table[10:]} {line.split()[1]}")
    sys.stdout.flush()


def attempt(net, timeout_s: int) -> tuple:
    """One start-up as SGLang makes it: pick the port, then the single-rank gloo rendezvous."""
    import torch.distributed as dist

    port = net.get_free_port_below_ephemeral()
    t0 = time.monotonic()
    try:
        dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", world_size=1, rank=0,
                                timeout=timedelta(seconds=timeout_s))
        dist.destroy_process_group()
        outcome = "ok"
    except Exception as e:  # noqa: BLE001 - every failure is the datum
        outcome = f"{type(e).__name__}: {str(e)[:400]}"
    return port, time.monotonic() - t0, outcome


def note(tag: str, i: int, port: int, dt: float, outcome: str) -> None:
    if outcome != "ok" or dt > SLOW_S:
        print(f"[{tag}] attempt {i}: port {port} took {dt:.2f}s: {outcome}", flush=True)
        for s in sockets_on(port):
            print(f"[{tag}]   {s}", flush=True)


def loop_worker(tag: str, src: str, n: int, q) -> None:
    faulthandler.dump_traceback_later(n * (TIMEOUT_S + 5), exit=True)
    net = load_network(src)
    times, bad = [], 0
    for i in range(n):
        port, dt, outcome = attempt(net, TIMEOUT_S)
        times.append(dt)
        bad += outcome != "ok"
        note(tag, i, port, dt, outcome)
    q.put((tag, n, bad, max(times), sorted(times)[len(times) // 2]))


def fresh_one(src: str) -> None:
    """One attempt in a fresh interpreter, as each oracle run is."""
    faulthandler.dump_traceback_later(TIMEOUT_S + 30, exit=True)
    port, dt, outcome = attempt(load_network(src), TIMEOUT_S)
    print(f"{port} {dt:.3f} {outcome}")


def fresh_worker(tag: str, src: str, n: int, q) -> None:
    times, bad = [], 0
    for i in range(n):
        p = subprocess.run([sys.executable, "-I", __file__, src, "--one"], capture_output=True, text=True)
        last = (p.stdout.strip().splitlines() or ["0 0 <no output>"])[-1].split(" ", 2)
        port, dt, outcome = int(last[0]), float(last[1]), last[2]
        if p.returncode != 0:
            outcome = f"exit {p.returncode}: {outcome}; stderr tail: {p.stderr[-3000:]}"
        times.append(dt)
        bad += outcome != "ok"
        note(tag, i, port, dt, outcome)
    q.put((tag, n, bad, max(times), sorted(times)[len(times) // 2]))


def run(worker, label: str, procs: int, n: int, src: str) -> None:
    print(f"== {label}: {procs} process(es) x {n} attempts", flush=True)
    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(f"{label}-{k}", src, n, q)) for k in range(procs)]
    t0 = time.monotonic()
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    while not q.empty():
        tag, total, bad, worst, median = q.get()
        print(f"   {tag}: {bad}/{total} failed, median {median:.3f}s, worst {worst:.3f}s")
    print(f"   exit codes {[p.exitcode for p in ps]}, {time.monotonic() - t0:.0f}s", flush=True)


def main() -> int:
    src = os.path.abspath(sys.argv[1])
    if "--one" in sys.argv:
        fresh_one(src)
        return 0
    report_environment()
    net = load_network(src)
    print(f"== 20 ports get_free_port_below_ephemeral picks: {[net.get_free_port_below_ephemeral() for _ in range(20)]}")
    run(loop_worker, "loop", 1, 2000, src)
    run(loop_worker, "loop-par", 4, 2000, src)
    run(fresh_worker, "fresh", 1, 100, src)
    run(fresh_worker, "fresh-par", 4, 100, src)
    return 0


if __name__ == "__main__":
    sys.exit(main())
