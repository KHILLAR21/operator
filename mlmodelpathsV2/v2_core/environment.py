"""V2 fixed environment: exact software versions, fixed worker / thread counts, and the machine lock.

    preflight_checks(check, workers, threads)   inside every parent preflight (all checks hard)
    worker_checks(threads)                      at the start of every fold worker process
    fingerprint(workers, threads)               machine + software + code hash, written into fold records
    write_lock(...) / require_lock(...)         repeat_test.py writes the lock only when it passes; every full run
                                                refuses to start without a lock that matches this machine and code
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import os
import platform
import time
from pathlib import Path

from mlmodelpathsV2.v2_core import settings as S


# ------------------------------------------------------------------ facts about this machine ---
def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def usable_cpus() -> int:
    """CPUs this process may run on (affinity), further limited by a cgroup CPU quota if one is set."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            n = min(n, int(int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return n


def versions(pkgs: dict) -> dict:
    out = {}
    for p in pkgs:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = "missing"
    return out


def code_hash() -> str:
    """sha256 over every .py file of the V2 code and the original code it imports (path + content)."""
    h = hashlib.sha256()
    files: list[Path] = []
    for p in S.LOCK_CODE:
        if p.is_dir():
            files += [f for f in p.rglob("*.py") if "__pycache__" not in f.parts
                      and S.REPEAT_DIR not in f.parents]
        elif p.exists():
            files.append(p)
        else:
            raise RuntimeError(f"code file missing: {p}")
    for f in sorted(set(files)):
        h.update(str(f.relative_to(S.ROOT)).encode())
        h.update(b"\0")
        h.update(f.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def xgb_build() -> dict:
    import xgboost as xgb
    info = xgb.build_info()
    return {k: info[k] for k in sorted(info) if k in ("USE_OPENMP", "USE_CUDA", "COMPILER", "BUILTIN_PREFETCH",
                                                      "DEBUG", "GCC_VERSION", "CLANG_VERSION", "MM_PREFETCH")}


def fingerprint(workers: int = S.WORKERS, threads: int = S.THREADS) -> dict:
    return {"host": platform.node(), "cpu_model": cpu_model(), "logical_cpus": os.cpu_count(),
            "usable_cpus": usable_cpus(), "python": platform.python_version(), "packages": versions(S.PINNED),
            "xgboost_build": xgb_build(), "workers": workers, "threads_per_fold": threads,
            "code_sha256": code_hash()}


# ------------------------------------------------------------------ checks ---
def problems(workers: int, threads: int) -> list[str]:
    bad = []
    if platform.python_version() != S.PYTHON:
        bad.append(f"python {platform.python_version()} (required {S.PYTHON})")
    for p, have in versions(S.PINNED).items():
        if have != S.PINNED[p]:
            bad.append(f"{p} {have} (required {S.PINNED[p]})")
    if (workers, threads) != (S.WORKERS, S.THREADS):
        bad.append(f"{workers} folds x {threads} threads (V2 is fixed at {S.WORKERS} x {S.THREADS})")
    if usable_cpus() < workers * threads:
        bad.append(f"{workers} x {threads} = {workers * threads} threads needed, this process may use "
                   f"{usable_cpus()} CPUs")
    return bad


def preflight_checks(check, workers: int, threads: int) -> None:
    """V2 environment checks inside a parent preflight. Every one is hard."""
    check(platform.python_version() == S.PYTHON, f"V2: python {platform.python_version()} (required {S.PYTHON})")
    for p, have in versions(S.PINNED).items():
        check(have == S.PINNED[p], f"V2: {p} {have} (required exactly {S.PINNED[p]})")
    check((workers, threads) == (S.WORKERS, S.THREADS),
          f"V2: fixed {S.WORKERS} folds at a time x {S.THREADS} threads (asked {workers} x {threads})")
    check(usable_cpus() >= workers * threads,
          f"V2: {workers * threads} threads needed, {usable_cpus()} CPUs usable by this process")


def worker_checks(threads: int) -> None:
    """At the start of a fold worker: the thread limit really is in place. Stops otherwise."""
    bad = []
    if os.environ.get("OMP_NUM_THREADS") != str(threads):
        bad.append(f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')!r} (required {threads})")
    if usable_cpus() < threads:
        bad.append(f"{usable_cpus()} CPUs usable, {threads} threads required")
    for p, have in versions(S.PINNED).items():
        if have != S.PINNED[p]:
            bad.append(f"{p} {have} (required {S.PINNED[p]})")
    if platform.python_version() != S.PYTHON:
        bad.append(f"python {platform.python_version()} (required {S.PYTHON})")
    if bad:
        raise RuntimeError("V2 ENVIRONMENT CHECK FAILED in the fold worker: " + "; ".join(bad))


# ------------------------------------------------------------------ machine lock ---
LOCK_FIELDS = ("host", "cpu_model", "logical_cpus", "python", "packages", "xgboost_build", "workers",
               "threads_per_fold", "code_sha256")


def write_lock(summary: dict) -> None:
    fp = fingerprint()
    S.LOCK_FILE.write_text(json.dumps({"written": time.strftime("%Y-%m-%d %H:%M:%S"), "fingerprint": fp,
                                       "repeat_test": summary}, indent=2), encoding="utf-8")


def require_lock(workers: int = S.WORKERS, threads: int = S.THREADS) -> dict:
    """A full run starts only on the machine, software and code that passed repeat_test.py."""
    bad = problems(workers, threads)
    if bad:
        raise SystemExit("V2 ENVIRONMENT CHECK FAILED:\n  - " + "\n  - ".join(bad))
    if not S.LOCK_FILE.exists():
        raise SystemExit(f"{S.LOCK_FILE.relative_to(S.ROOT)} is missing: run the repeat-run test first "
                         f"(mlmodelpathsV2/repeat_test.py, see mlmodelpathsV2/README.md step 3).")
    lock = json.loads(S.LOCK_FILE.read_text(encoding="utf-8"))["fingerprint"]
    now = fingerprint(workers, threads)
    diff = [f"{k}: lock {lock.get(k)!r} vs now {now.get(k)!r}" for k in LOCK_FIELDS if lock.get(k) != now.get(k)]
    if diff:
        raise SystemExit("V2 MACHINE LOCK MISMATCH - this machine, its software or the code differs from the one "
                         "that passed the repeat-run test. Run repeat_test.py again (after deleting "
                         "mlmodelpathsV2/repeat_test/ and machine_lock.json) before any full run:\n  - "
                         + "\n  - ".join(diff))
    print(f"V2 machine lock OK ({S.LOCK_FILE.name}: {now['host']}, {now['cpu_model']}, "
          f"{workers} x {threads} threads, code {now['code_sha256'][:12]})", flush=True)
    return now
