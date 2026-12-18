# Original to blis-vllm.
"""The CPUs this process may use, for sizing a pool of oracle workers.

cpus() is the fewest of the cgroup's CPU quota (cgroup v2 cpu.max, or v1 cpu.cfs_quota_us over
cpu.cfs_period_us, rounded up), the process's CPU affinity and os.cpu_count(), and at least 1. In a
Kubernetes pod a CPU limit is a quota, not a CPU set, so os.cpu_count() and the affinity report the
node's CPUs: CI's oracle runner pods have 4 CPUs on 224-CPU nodes, and a pool sized from
os.cpu_count() spawned 223 workers, each importing vLLM, until the pod could not fork.
(engines/sglang/oracle/forkpool.py sizes SGLang's children the same way.)

Usage: python3 -I oracle/cpus.py prints cpus().
"""
import os


def _quota(cgroup):
    """The cgroup's CPU quota in CPUs, rounded up, or None when it states none."""
    try:
        with open(os.path.join(cgroup, "cpu.max")) as f:
            quota, period = f.read().split()[:2]
        return -(-int(quota) // int(period)) if quota != "max" else None
    except (OSError, ValueError):
        pass
    try:
        with open(os.path.join(cgroup, "cpu", "cpu.cfs_quota_us")) as f:
            quota = int(f.read())
        with open(os.path.join(cgroup, "cpu", "cpu.cfs_period_us")) as f:
            period = int(f.read())
        if quota > 0 and period > 0:
            return -(-quota // period)
    except (OSError, ValueError):
        pass
    return None


def cpus(cgroup="/sys/fs/cgroup"):
    """The CPUs this process may use: the fewest of the cgroup quota, the affinity and the count."""
    n = [os.cpu_count() or 1]
    try:
        n.append(len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass  # macOS has no affinity call
    q = _quota(cgroup)
    if q:
        n.append(q)
    return max(1, min(n))


if __name__ == "__main__":
    print(cpus())
