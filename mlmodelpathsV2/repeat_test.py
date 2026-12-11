"""V2 repeat-run test - run once on the machine that will do the full runs, before any of them.

    python -B -u mlmodelpathsV2/repeat_test.py                   # default cases (about 1 to 1.5 hours)
    python -B -u mlmodelpathsV2/repeat_test.py --add 3.12:13     # also Path 3.12 fold 13 (adds 2-3 hours)

Each case (path, fold) is trained TWICE, from scratch, in fresh processes, with the fixed V2 settings (2 runs at a
time x 6 threads), using the path's own unchanged fold procedure (run_fold). The two runs must agree bit for bit:
every model file, every prediction / state / period table, the Block 4 thresholds and the fold record (timings
excepted). Each run also does all of its own V2 checks (starting score carried by the model; Path 3.1: the original
Path 1 model's outputs reproduced exactly; Path 3.12: every saved original tree rebuilt).

Default cases (fold 2 is small; it is a fold where the automatic starting score depended on the thread count):

    1.0  fold 2   V2 Path 1 control                    1.1  fold 2   time weights
    2.1  fold 2   48-day cap rule
    3.1  fold 2   original model reused + refit        3.12 fold 2   original trees rebuilt + rolling smoother
    4.1  fold 2   time weights + cap

Only when every case passes, the machine lock mlmodelpathsV2/machine_lock.json is written (machine, software,
fixed counts and a hash of the code). Every full run checks it and refuses to start without it or on a mismatch.
Outputs: mlmodelpathsV2/repeat_test/<path>_fold<NN>/run_a|run_b/ and repeat_test/report.json.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlmodelpathsV2.v2_core import settings as S  # noqa: E402

GROUP_DIR = {"1": "Path1", "2": "path2", "3": "path3", "4": "path4"}
DEFAULT_CASES = [("1.0", 2), ("1.1", 2), ("2.1", 2), ("3.1", 2), ("3.12", 2), ("4.1", 2)]
VOLATILE = ("resources", "peak_rss_gb_process")               # timing / memory: may differ between two runs


def folder(pid: str) -> Path:
    return S.V2 / GROUP_DIR[pid.split(".")[0]] / f"path_{pid}"


def runner_file(pid: str) -> Path:
    return folder(pid) / f"run_path_{pid.replace('.', '_')}.py"


def child_env() -> dict:
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(S.THREADS)
    for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[v] = "1"
    return env


# ------------------------------------------------------------------ one run (child process) ---
def one(pid: str, fold: int, out: str) -> None:
    """Train one fold with the path's own run_fold, writing into `out` instead of the path's results/."""
    f = runner_file(pid)
    spec = importlib.util.spec_from_file_location(f.stem, f)
    PR = importlib.util.module_from_spec(spec)
    sys.modules[f.stem] = PR
    spec.loader.exec_module(PR)
    PR.OUT = Path(out)
    PR.run_fold(fold, S.THREADS, S.WORKERS)


# ------------------------------------------------------------------ comparison ---
def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items() if k not in VOLATILE and not k.startswith("seconds")}
    if isinstance(x, list):
        return [_clean(v) for v in x]
    return x


def compare_runs(a: Path, b: Path) -> list[str]:
    import pandas as pd
    from mlmodelpathsV2.v2_core.compare import first_difference
    fa = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    fb = sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    diffs = []
    if fa != fb:
        diffs.append(f"different files: only in run_a {sorted(set(fa) - set(fb))}, only in run_b "
                     f"{sorted(set(fb) - set(fa))}")
    for rel in sorted(set(fa) & set(fb)):
        pa, pb = a / rel, b / rel
        if rel.name == "console.txt":
            continue
        if rel.suffix == ".parquet":
            d = first_difference(pd.read_parquet(pa), pd.read_parquet(pb))
        elif rel.name == "fold_record.json":
            ja, jb = (_clean(json.loads(p.read_text(encoding="utf-8"))) for p in (pa, pb))
            d = None if ja == jb else "fold records differ (timings excluded)"
        else:                                                   # models, thresholds, manifests, importance
            d = None if pa.read_bytes() == pb.read_bytes() else "file contents differ"
        if d:
            diffs.append(f"{rel}: {d}")
    if not any(p.name in ("model.json", "states.parquet") for p in fa):
        diffs.append("no model / states written - the run did not complete")
    return diffs


# ------------------------------------------------------------------ driver ---
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--add", nargs="*", default=[], metavar="PATH:FOLD", help="extra cases, e.g. 3.12:13")
    ap.add_argument("--one", nargs=3, metavar=("PATH", "FOLD", "OUT"), help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        one(a.one[0], int(a.one[1]), a.one[2])
        return

    from mlmodelpathsV2.v2_core import environment as ENV
    bad = ENV.problems(S.WORKERS, S.THREADS)
    if bad:
        raise SystemExit("V2 ENVIRONMENT CHECK FAILED:\n  - " + "\n  - ".join(bad))
    if S.LOCK_FILE.exists() or (S.REPEAT_DIR.exists() and any(S.REPEAT_DIR.iterdir())):
        raise SystemExit(f"Start clean: delete {S.LOCK_FILE.relative_to(ROOT)} and {S.REPEAT_DIR.relative_to(ROOT)}/ "
                         f"first (rm -rf mlmodelpathsV2/repeat_test mlmodelpathsV2/machine_lock.json).")
    cases = list(DEFAULT_CASES)
    for c in a.add:
        p, f = c.split(":")
        if not runner_file(p).exists() or not 1 <= int(f) <= 15:
            raise SystemExit(f"unknown case {c}: use a parent id and a fold 1-15, e.g. 3.12:13")
        cases.append((p, int(f)))
    S.REPEAT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"V2 REPEAT-RUN TEST: {len(cases)} cases x 2 runs, {S.WORKERS} at a time x {S.THREADS} threads", flush=True)

    print("\n1. preflight of every path involved", flush=True)
    for pid in dict.fromkeys(p for p, _ in cases):
        rc = subprocess.call([sys.executable, "-B", "-u", str(folder(pid) / "preflight.py")], env=child_env())
        if rc != 0:
            raise SystemExit(f"preflight of {pid} failed - fix it before the repeat test")

    print("\n2. training each case twice", flush=True)
    report = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "cases": {}}
    ok_all = True
    for pid, fold in cases:
        name = f"{pid}_fold{fold:02d}"
        dirs = [S.REPEAT_DIR / name / r for r in ("run_a", "run_b")]
        t1 = time.time()
        print(f"   {name}: run_a and run_b (in parallel) ...", flush=True)

        def launch(d: Path) -> int:
            d.mkdir(parents=True)
            with open(d.parent / f"{d.name}_launcher.txt", "w", encoding="utf-8") as log:
                return subprocess.call([sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--one", pid,
                                        str(fold), str(d)], env=child_env(), stdout=log, stderr=subprocess.STDOUT)

        with ThreadPoolExecutor(max_workers=S.WORKERS) as ex:
            rcs = list(ex.map(launch, dirs))
        if any(rcs):
            diffs = [f"run {r} failed (exit {rc}): see {d}/fold_{fold:02d}/console.txt and {d.name}_launcher.txt"
                     for r, rc, d in zip("ab", rcs, dirs) if rc]
        else:
            diffs = compare_runs(*dirs)
        ok = not diffs
        ok_all &= ok
        report["cases"][name] = {"status": "SAME (bit for bit)" if ok else "FAILED", "differences": diffs,
                                 "minutes": round((time.time() - t1) / 60, 1)}
        print(f"   {name}: {'SAME (bit for bit)' if ok else 'FAILED'} in {(time.time() - t1) / 60:.0f} min"
              + "".join(f"\n      - {d}" for d in diffs), flush=True)
        if not ok:
            break                                             # stop at the first failure
    report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    report["passed"] = ok_all
    (S.REPEAT_DIR / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not ok_all:
        raise SystemExit(f"\nREPEAT-RUN TEST FAILED - no machine lock written. Do not start the full runs; report "
                         f"{S.REPEAT_DIR.relative_to(ROOT)}/report.json.")
    ENV.write_lock(report)
    print(f"\nREPEAT-RUN TEST PASSED in {(time.time() - t0) / 60:.0f} min: every case reproduced bit for bit. "
          f"Machine lock written: {S.LOCK_FILE.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
