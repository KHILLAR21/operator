"""Path 1.1 - preflight checks (about 1 minute). Run on its own before launching, and run again automatically
by run_path_1_1.py at the start of the run (the run refuses to start if any check fails).

    python -u mlmodelpathsV2/Path1/path_1.1/preflight.py [--workers 2 --threads 6]

Checks: software versions, CPU / RAM for the chosen parallelism, every input in place, the original code
imported from the Operator project, the cache complete, labels join, the exact fold plan (15 folds; train,
validation, embargo and test identical to Path 1) and the time weights (formula, average 1). Prints both tables.
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
import platform
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common11 as G  # noqa: E402
from mlmodelpathsV2.v2_core import environment as ENV  # noqa: E402  V2: fixed environment checks

import numpy as np  # noqa: E402

from core.block3_model import config as C  # noqa: E402
from core.block3_model import dataset as D  # noqa: E402
from core.block3_model import features as F  # noqa: E402
from core.block3_model.folds import make_folds, val_split, validate_folds  # noqa: E402

FAILED: list[str] = []
N_PASS = 0


def check(ok: bool, msg: str, hard: bool = True) -> None:
    global N_PASS
    if ok:
        N_PASS += 1
        print(f"  PASS  {msg}", flush=True)
    elif hard:
        FAILED.append(msg)
        print(f"  FAIL  {msg}", flush=True)
    else:
        print(f"  WARN  {msg}", flush=True)


def mem_available_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return float("nan")


def run_checks(workers: int = G.WORKERS, threads: int = G.THREADS):
    print("PATH 1.1 PREFLIGHT", flush=True)

    print("\n1. software and machine", flush=True)
    check(platform.python_version() == G.PYTHON, f"python {platform.python_version()} (pinned {G.PYTHON})")
    for pkg, want in G.PINNED.items():
        try:
            have = md.version(pkg)
        except md.PackageNotFoundError:
            have = "missing"
        check(have == want, f"{pkg} {have} (pinned {want})", hard=True)
    cpus = os.cpu_count() or 0
    check(workers >= 1 and threads >= 1 and workers * threads <= cpus,
          f"{workers} folds at a time x {threads} threads = {workers * threads} threads, machine has {cpus} CPUs",
          hard=True)
    ENV.preflight_checks(check, workers, threads)     # V2: exact versions, fixed 2 x 6, usable CPUs
    need = 22.0 if workers >= 2 else 12.0
    avail = mem_available_gb()
    check(avail >= need, f"available RAM {avail:.1f} GB >= {need:.0f} GB needed for {workers} folds at a time "
                         f"(V2 is fixed at 2 folds x 6 threads: free memory first)")

    print("\n2. original code comes from this Operator project", flush=True)
    import core.block3_model as cb3
    check(Path(cb3.__file__).resolve().is_relative_to(G.CORE_DIR), f"core = {G.CORE_DIR}")
    check(Path(G.CH.__file__).resolve() == (G.CHAIN_DIR / "chain.py").resolve(), f"chain.py = {G.CH.__file__}")
    check(Path(G.A.__file__).resolve() == (G.ATM15_DIR / "atm15.py").resolve(), f"atm15.py = {G.A.__file__}")
    check(Path(G.A.CACHE).resolve() == (G.ATM15_DIR / "atm15_cache").resolve(), f"chain cache = {G.A.CACHE}")
    try:
        from core.block4_state import fit as F4
        b4_ok = F4.min_challenger_minutes("STICKY") == F4.min_challenger_minutes("SLOW_TREND") == 15
    except Exception:
        b4_ok = False
    check(b4_ok, "core/ is the 2026-10-28 version (Block 4 confirm minutes STICKY/SLOW = 15); "
                 "if this fails, copy the latest Operator/core/ to this machine")
    check(C.LABEL_WINDOW == 20 and C.VAL_FRACTION == 0.20 and C.EMBARGO_DAYS == 20 and C.TEST_MONTHS == 4
          and C.TRAIN_MONTHS_MIN == 4 and C.EXPANDING_TRAIN and C.NUM_ROUNDS == 800
          and C.EARLY_STOPPING_ROUNDS == 50 and C.XGB_PARAMS["max_depth"] == 5
          and C.XGB_PARAMS["learning_rate"] == 0.05 and C.SEED == 42 and C.WEIGHT_MODE == "inverse_frequency",
          "core settings unchanged (20D labels, 20% validation, 20-day embargo, 4-month test, 800 rounds, "
          "early stop 50, depth 5, lr 0.05, seed 42, inverse-frequency class weights)")

    print("\n3. inputs", flush=True)
    for p in (G.B1_FILE, G.B2_FILE, G.A.CACHE, G.ATM15_DIR / "atm15_layout.json"):
        check(Path(p).exists(), f"exists: {Path(p).relative_to(G.ROOT)}")
    for d, what in ((G.BASELINE, "33-feature baseline"), (G.ATM15_DIR, "Path 1 ATM+-15")):
        n = len(list(d.glob("fold_*/fold_record.json")))
        check(n == 15, f"{what} fold records: {n} of 15 in {d.relative_to(G.ROOT)}")
    if FAILED:
        return finish()

    print("\n4. data", flush=True)
    G.patch_core()
    dates = G.matched_dates()
    check(len(dates) == 1293 and dates[0] == "2021-07-01" and dates[-1] == "2026-10-09",
          f"{len(dates)} trading days with both Block 1 features and Block 2 labels, {dates[0]}..{dates[-1]}")
    missing = [d for d in dates if not (Path(G.A.CACHE) / f"{d}.npz").exists()]
    check(not missing, f"chain cache: one file per trading day ({len(dates) - len(missing)}/{len(dates)})")
    lay = G.A.layout()
    ref_lay = json.loads((G.ATM15_DIR / "atm15_layout.json").read_text())
    p1_feats = json.loads((G.ATM15_DIR / "fold_01" / "feature_manifest.json").read_text())["included"]
    base = G.baseline_features()
    check(lay.n_cols == ref_lay["n_cols"] == 1054 and base + lay.names == p1_feats,
          f"features: {len(base)} base + {lay.n_cols} ATM+-15 chain columns = {len(base) + lay.n_cols}, "
          f"same names and order as Path 1")
    F.assert_clean(base + lay.names)
    check(True, "leakage guard: no future- or target-derived feature name")
    mk = G.market_frame()
    mk = mk[mk["Date"].isin(dates)]
    labels = G.load_block2_labels()
    labels = labels[labels["Date"].isin(dates)]
    j = D.join(mk, labels)
    check(len(j) == len(mk) == len(labels) == 484875 and j["regime_label"].notna().all()
          and j.groupby("Date").size().eq(375).all()
          and set(j["regime_label"].unique()) == set(C.CLASSES),
          "label join: 484,875 minutes = 1,293 days x 375, one label each, 4 classes")
    day = dates[-1]
    one = j[j["Date"] == day]
    X = np.hstack([one[base].to_numpy(dtype=np.float32),
                   G.CH.dense_day(G.A.load_day(day), len(one), np.arange(lay.n_cols), lay.n_cols)])
    check(X.shape == (375, 1087), f"one-day feature matrix builds ({day}: {X.shape[0]} x {X.shape[1]})")
    del mk, labels, j, one, X

    print("\n5. fold plan (must be identical to Path 1)", flush=True)
    folds = make_folds(dates)
    for line in validate_folds(folds):
        check(True, line)
    check(len(folds) == 15, f"{len(folds)} folds")
    rows, ok_plan = [], True
    for f in folds:
        b = json.loads((G.BASELINE / f"fold_{f.idx:02d}" / "fold_record.json").read_text())
        p1 = json.loads((G.ATM15_DIR / f"fold_{f.idx:02d}" / "fold_record.json").read_text())
        fit, val = val_split(f.train_dates)
        same = all((r["train"]["start"], r["train"]["end"], r["test"]["start"], r["test"]["end"])
                   == (f.train_start, f.train_end, f.test_start, f.test_end) for r in (b, p1))
        same &= (p1["embargo"]["start"], p1["embargo"]["end"]) == (f.embargo_dates[0], f.embargo_dates[-1])
        same &= (p1["validation"]["start"], p1["validation"]["end"], p1["validation"]["n_days"]) == \
                (val[0], val[-1], len(val))
        ok_plan &= same
        rows.append((f.idx, f"{fit[0]} -> {fit[-1]}", len(fit), f"{val[0]} -> {val[-1]}", len(val),
                     f"{f.test_start} -> {f.test_end}", len(f.test_dates), "OK" if same else "MISMATCH"))
    print("\n  fold | fit (trees learn)          | days | validation (= Path 1)        | days | "
          "test (= Path 1)              | days |", flush=True)
    for r in rows:
        print(f"  {r[0]:4d} | {r[1]} | {r[2]:4d} | {r[3]} | {r[4]:4d} | {r[5]} | {r[6]:4d} | {r[7]}", flush=True)
    check(ok_plan, "every fold: train, validation (20%), embargo and test identical to Path 1")

    print("\n6. time weights (the Path 1.1 change)", flush=True)
    ok_w = True
    print("\n  fold | fit days | newest weight | oldest weight | newest/oldest | effective days | "
          "share of weight on the last 250 fit days", flush=True)
    for f in folds:
        fit, _ = val_split(f.train_dates)
        tw = G.time_weights(fit)
        w = np.array([tw[d] for d in fit])
        ok = (abs(w.mean() - 1.0) < 1e-9 and bool((np.diff(w) > 0).all()) and bool((w > 0).all())
              and set(tw) == set(fit))
        if len(fit) > G.HALF_LIFE_DAYS:
            ok &= bool(np.isclose(w[-1] / w[-1 - G.HALF_LIFE_DAYS], 2.0))      # one half-life older = half
        ok_w &= ok
        s = G.time_weight_summary(fit)
        last = w[-G.HALF_LIFE_DAYS:].sum() / w.sum() * 100
        print(f"  {f.idx:4d} | {len(fit):8d} | {s['newest_weight']:13.3f} | {s['oldest_weight']:13.3f} | "
              f"{s['newest_over_oldest']:13.2f} | {s['effective_days']:14.1f} | {last:.1f}%", flush=True)
    check(ok_w, f"time weights: average exactly 1 in every fold, rising with date, a day {G.HALF_LIFE_DAYS} "
                f"trading days older weighs exactly half")
    s15 = G.time_weight_summary(val_split(folds[-1].train_dates)[0])
    print(f"  fold 15 weight share by year (%): {s15['weight_share_pct_by_year']}", flush=True)

    print("\n7. output folder", flush=True)
    check(not (G.OUT.exists() and any(G.OUT.iterdir())), f"{G.OUT.relative_to(G.ROOT)} is empty or absent "
                                                          f"(the run always starts from scratch)")
    check(os.access(G.HERE, os.W_OK), f"{G.HERE.relative_to(G.ROOT)} is writable")
    return finish(folds)


def finish(folds=None):
    if FAILED:
        print(f"\nPREFLIGHT FAILED: {len(FAILED)} check(s) failed:", flush=True)
        for m in FAILED:
            print(f"  - {m}", flush=True)
        raise SystemExit(1)
    print(f"\nPREFLIGHT PASSED ({N_PASS} checks)", flush=True)
    return folds


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=G.WORKERS)
    ap.add_argument("--threads", type=int, default=G.THREADS)
    a = ap.parse_args()
    run_checks(a.workers, a.threads)
