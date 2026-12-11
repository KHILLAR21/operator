"""Path 1.1 - Block 3 ATM +-15 walk-forward with time-weighted training (half-life 250 trading days). All 15 folds,
from scratch.

Copy of Path 1 (output/block3_no_vega_atm15_2026-10-15/run_atm15.py). Every function below is the original's,
unchanged, except the lines marked "PATH 1.1 CHANGE":

  1. model change   training weight of a minute = Path 1 class weight x time weight,
                    time weight = 0.5 ** (age / 250), age = trading days before the fold's last training day,
                    scaled to an average of 1 per fold (train_fold). Validation (last 20%, unweighted scoring),
                    early stopping, Block 4 thresholds, embargo and test windows are exactly Path 1's.
  2. speed only     folds run in parallel worker processes (default 2 at a time; folds 1-2 first as a quick
                    end-to-end smoke test, then the rest biggest first), each with its own XGBoost thread count
                    (default 6); each fold is independent and seeded (seed 42), so running order and parallelism
                    do not change any fold's model
  3. bookkeeping    results go to mlmodelpathsV2/Path1/path_1.1/results/; each fold's console goes to its own
                    results/fold_XX/console.txt; the fold record gains a "path_1_1" entry; all 15 folds always
                    run (no fold selection, no resume, no disk-cache mode)

Run from anywhere (paths are resolved from this file):

    python -u mlmodelpathsV2/Path1/path_1.1/run_path_1_1.py              # see README.md for the full procedure

Preflight checks run first and the run refuses to start if any fails or if results/ is not empty.

V2 INIT FIX (mlmodelpathsV2, 4 November 2026): XGBoost's starting score (base_score) is calculated from
this model's own training rows and final weights (v2_core/starting_score.py) and passed to XGBoost, so
XGBoost's thread-dependent automatic estimate is never used; the model must carry exactly that value.
Worker / thread counts (2 x 6) and software versions are fixed and checked, a full run needs the machine
lock written by repeat_test.py, and every reproduction check stops the run. See mlmodelpathsV2/README.md.

"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import resource
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common11 as G  # noqa: E402  (paths, original code wiring, loaders, time weights)
from mlmodelpathsV2.v2_core import environment as ENV  # noqa: E402  V2: fixed environment + machine lock
from mlmodelpathsV2.v2_core import starting_score as SS  # noqa: E402  V2 INIT FIX: calculated starting score

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402

from core.block3_model import config as C  # noqa: E402
from core.block3_model import dataset as D  # noqa: E402
from core.block3_model import evaluate as E  # noqa: E402
from core.block3_model import features as F  # noqa: E402
from core.block3_model import predict as P  # noqa: E402
from core.block3_model import train as T  # noqa: E402
from core.block3_model.folds import Fold, make_folds, val_split, validate_folds  # noqa: E402
from core.block4_state import fit as F4  # noqa: E402
from core.block4_state import periods as P4  # noqa: E402
from core.block4_state import run as R4  # noqa: E402

A, CH = G.A, G.CH
OUT = G.OUT                                   # PATH 1.1 CHANGE: output folder (Path 1: its own folder)
RUN_INFO: dict = {}                           # PATH 1.1 CHANGE: worker settings, written into each fold record


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


class Days:
    """Per-date row blocks of a joined frame (sorted by Date, stamp) + the cached chain of each date."""

    def __init__(self, frame: pd.DataFrame, base_feats: list[str], lay: CH.Layout, cols: np.ndarray):
        self.frame, self.lay, self.cols = frame, lay, cols
        self.base = frame[base_feats].to_numpy(dtype=np.float32)
        self.dates = list(dict.fromkeys(frame["Date"]))
        starts = np.flatnonzero(np.r_[True, frame["Date"].to_numpy()[1:] != frame["Date"].to_numpy()[:-1]])
        self.bounds = dict(zip(self.dates, zip(starts, np.r_[starts[1:], len(frame)])))

    def matrix(self, date: str) -> np.ndarray:
        """Base features + chain block of every minute of `date`. The frame holds every Block 1 minute of
        the date (D.join), sorted by stamp - the same row order the cache was built in."""
        a, b = self.bounds[date]
        chain = CH.dense_day(A.load_day(date), b - a, self.cols, self.lay.n_cols)
        return np.hstack([self.base[a:b], chain])


class DayIter(xgb.DataIter):
    def __init__(self, days: Days, dates: list[str], y: dict | None, w: dict | None, batch_days: int,
                 feats: list[str], cache_prefix: str | None = None):
        self.days, self.y, self.w, self.feats = days, y, w, feats
        self.batches = [dates[i:i + batch_days] for i in range(0, len(dates), batch_days)]
        self.i = 0
        super().__init__(release_data=True, cache_prefix=cache_prefix)

    def next(self, input_data) -> bool:
        if self.i >= len(self.batches):
            return False
        ds = self.batches[self.i]
        X = np.vstack([self.days.matrix(d) for d in ds])
        kw = {}
        if self.y is not None:
            kw["label"] = np.concatenate([self.y[d] for d in ds])
            kw["weight"] = np.concatenate([self.w[d] for d in ds])
        input_data(data=X, feature_names=self.feats, **kw)
        self.i += 1
        return True

    def reset(self) -> None:
        self.i = 0


def predict_days(booster: xgb.Booster, days: Days, dates: list[str], batch_days: int) -> np.ndarray:
    out = []
    for i in range(0, len(dates), batch_days):
        X = np.vstack([days.matrix(d) for d in dates[i:i + batch_days]])
        out.append(booster.inplace_predict(X, iteration_range=(0, booster.best_iteration + 1), missing=np.nan))
    return np.vstack(out)


def chain_columns(dates: list[str], lay: CH.Layout) -> tuple[np.ndarray, dict[str, int]]:
    """Chain columns with >= 2 distinct values over `dates` (training window only)."""
    cnt = np.zeros(lay.n_cols); mn = np.full(lay.n_cols, np.inf); mx = np.full(lay.n_cols, -np.inf)
    for d in dates:
        st = A.load_day(d)["stats"]
        cnt += st[0]; mn = np.minimum(mn, st[1]); mx = np.maximum(mx, st[2])
    allnan = cnt == 0
    const = ~allnan & (mx <= mn)
    keep = np.flatnonzero(~allnan & ~const)
    return keep, {"all_missing_in_training_window": int(allnan.sum()), "constant_in_training_window": int(const.sum())}


def train_fold(fold: Fold, labels: pd.DataFrame, mk: pd.DataFrame, base_feats: list[str], lay: CH.Layout,
               batch_days: int, extmem: bool = False) -> dict:
    t0 = time.time()
    fold_dir = OUT / f"fold_{fold.idx:02d}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    # steps 1-3 (core prepare_fold): join, eligibility, manifest, sanity checks
    train_all = D.join(mk, D.label_dates(labels, list(fold.train_dates)))
    test_all = D.join(mk, D.label_dates(labels, list(fold.test_dates)))
    train, test = D.eligible(train_all), D.eligible(test_all)
    for name, fr in (("train", train_all), ("test", test_all)):
        if fr.groupby("Date").size().ne(375).any() or len(fr) != len(D.eligible(fr)):
            raise RuntimeError(f"fold {fold.idx} {name}: a day without 375 labelled minutes")
    checks = D.sanity_checks(train, test, base_feats)
    cols, screen = chain_columns(list(fold.train_dates), lay)
    feats = base_feats + [lay.names[c] for c in cols]
    F.assert_clean(feats)
    if len(set(feats)) != len(feats):
        raise RuntimeError("duplicate feature names")
    checks.append(f"chain block: {len(cols)} of {lay.n_cols} columns have >= 2 distinct values in the training "
                  f"window ({screen})")
    manifest = {"version": "b3-atm15-v1", "included": feats, "n_included": len(feats),
                "n_base": len(base_feats), "n_chain": int(len(cols)), "chain_screen": screen,
                "chain_layout": lay.as_dict()}
    (fold_dir / "feature_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    days_tr = Days(train_all, base_feats, lay, cols)
    days_te = Days(test_all, base_feats, lay, cols)

    # step 4-5: validation tail, class weights from the training subset only
    tr_dates, va_dates = val_split(fold.train_dates)
    tr = train_all[train_all["Date"].isin(tr_dates)]
    va_all = train_all[train_all["Date"].isin(va_dates)]
    y_tr = D.encode(tr[C.TARGET])
    w = T.class_weights(y_tr)
    y_by = {d: D.encode(g[C.TARGET]) for d, g in tr.groupby("Date", sort=False)}
    w_by = {d: T._weights(v, w) for d, v in y_by.items()}
    # PATH 1.1 CHANGE: training weight = Path 1 class weight x time weight (half-life G.HALF_LIFE_DAYS trading days)
    tw = G.time_weights(list(tr_dates))
    w_by = {d: v * tw[d] for d, v in w_by.items()}
    scorer = P4.PeriodScorer(va_all["Date"].to_numpy(), va_all["pos"].to_numpy(),
                             D.encode_or_missing(va_all[C.TARGET]), class_weight=w)

    # step 6: train on training minutes, early stopping on validation PERIOD log loss
    t1 = time.time()
    if extmem:
        cache = OUT / "_extmem_cache" / f"fold_{fold.idx:02d}"
        shutil.rmtree(cache, ignore_errors=True)
        cache.mkdir(parents=True)
        dtr = xgb.ExtMemQuantileDMatrix(DayIter(days_tr, list(tr_dates), y_by, w_by, batch_days, feats,
                                                cache_prefix=str(cache / "tr")), nthread=C.XGB_PARAMS["nthread"])
        dva = xgb.ExtMemQuantileDMatrix(DayIter(days_tr, list(va_dates), None, None, batch_days, feats,
                                                cache_prefix=str(cache / "va")), ref=dtr, nthread=C.XGB_PARAMS["nthread"])
    else:
        dtr = xgb.QuantileDMatrix(DayIter(days_tr, list(tr_dates), y_by, w_by, batch_days, feats), nthread=C.XGB_PARAMS["nthread"])
        dva = xgb.QuantileDMatrix(DayIter(days_tr, list(va_dates), None, None, batch_days, feats), ref=dtr, nthread=C.XGB_PARAMS["nthread"])
    if dtr.num_row() != len(tr) or dva.num_row() != len(va_all) or dtr.num_col() != len(feats):
        raise RuntimeError("DMatrix shape does not match the frames")
    t_dm = time.time() - t1
    params = dict(C.XGB_PARAMS)
    params.pop("eval_metric", None)
    params["disable_default_eval_metric"] = 1
    history: dict = {}
    t2 = time.time()
    # V2 INIT FIX: starting score from this model's own training rows and final weights, passed to XGBoost
    ss = SS.compute(y_by, w_by, list(tr_dates))
    params = SS.pin(params, ss)
    booster = xgb.train(params, dtr, num_boost_round=C.NUM_ROUNDS, evals=[(dva, "val")],
                        custom_metric=T.period_metric(scorer, dva), maximize=False,
                        early_stopping_rounds=C.EARLY_STOPPING_ROUNDS, evals_result=history, verbose_eval=100)
    t_train = time.time() - t2
    SS.check_model(booster, ss, f"fold {fold.idx} model")       # V2: exactly the value passed
    del dtr, dva
    if extmem:
        shutil.rmtree(cache, ignore_errors=True)
    val_curve = history["val"][C.ES_METRIC]

    val_proba = predict_days(booster, days_tr, list(va_dates), batch_days)
    val_periods = T.period_frame(va_all, val_proba)
    val_m = P4.period_metrics(val_periods)
    if not np.isclose(val_m["log_loss"], val_curve[booster.best_iteration], atol=1e-4):
        raise RuntimeError(f"validation re-prediction {val_m['log_loss']} != ES curve {val_curve[booster.best_iteration]}")
    th4, th4_source = F4.fit_thresholds(va_all, val_proba, before=fold.test_start)
    F4.save(th4, th4_source, fold_dir)
    R4.apply_layer(T.minute_output(va_all, val_proba, fold.idx), th4).to_parquet(
        fold_dir / "validation_states.parquet", index=False)

    # step 7: every test minute, then the same period procedure
    proba = predict_days(booster, days_te, days_te.dates, batch_days)
    pred = proba.argmax(axis=1)
    y_te_all = D.encode_or_missing(test_all[C.TARGET])
    out = T.minute_output(test_all, proba, fold.idx)
    out.to_parquet(fold_dir / "predictions.parquet", index=False)
    states = R4.apply_layer(out, th4)
    states.to_parquet(fold_dir / "states.parquet", index=False)
    test_periods = R4.aggregate_periods(states)
    test_periods.to_parquet(fold_dir / "periods.parquet", index=False)
    check_sm = T.period_frame(test_all, proba)
    if not np.allclose(check_sm[list(P4.C.SMOOTH_COLS)].to_numpy(float),
                       test_periods[list(P4.C.SMOOTH_COLS)].to_numpy(float), equal_nan=True):
        raise RuntimeError("Block 4 machine stream and period smoothing disagree")
    m = P4.period_metrics(test_periods)
    lab = y_te_all >= 0
    m_minute = E.metrics(y_te_all[lab], pred[lab], proba[lab])

    imp = booster.get_score(importance_type=C.IMPORTANCE_TYPE)
    booster.save_model(str(fold_dir / "model.json"))
    (fold_dir / "importance.json").write_text(json.dumps(imp, indent=2), encoding="utf-8")

    record = {
        "fold": fold.idx, "manifest_version": manifest["version"], "n_features": len(feats),
        "n_base_features": len(base_feats), "n_chain_features": int(len(cols)), "chain_screen": screen,
        "train": {"start": fold.train_start, "end": fold.train_end, "n_days": len(fold.train_dates),
                  "n_rows": int(len(tr))},
        "validation": {"start": va_dates[0], "end": va_dates[-1], "n_days": len(va_dates),
                       "n_minute_rows": int(len(va_all)), "n_periods_scored": scorer.n_periods},
        "embargo": {"start": fold.embargo_dates[0], "end": fold.embargo_dates[-1], "n_days": len(fold.embargo_dates)},
        "test": {"start": fold.test_start, "end": fold.test_end, "n_days": len(fold.test_dates),
                 "n_minute_rows": int(len(test_all)), "n_labelled_minutes": int(lab.sum()),
                 "n_periods_scored": m["n_periods"]},
        "block4_thresholds": {"values": th4, "source": th4_source},
        "class_weights": {C.CLASSES[i]: round(v, 4) for i, v in w.items()},
        "train_class_counts": {C.CLASSES[i]: int((y_tr == i).sum()) for i in range(len(C.CLASSES))},
        "xgb_params": {**C.XGB_PARAMS, "custom_metric": C.ES_METRIC},
        "num_boost_round": C.NUM_ROUNDS, "early_stopping_rounds": C.EARLY_STOPPING_ROUNDS,
        "early_stopping_metric": {"name": C.ES_METRIC, "class_weighted": C.ES_CLASS_WEIGHTED,
                                  "best_value": float(val_curve[booster.best_iteration]),
                                  "rounds_evaluated": len(val_curve)},
        "best_iteration": int(booster.best_iteration), "seed": C.SEED,
        "v2_starting_score": {"model": ss.record()},
        "sanity_checks_passed": checks,
        "data_container": f"xgboost.{'ExtMemQuantileDMatrix (disk page cache)' if extmem else 'QuantileDMatrix'} "
                          f"streamed from atm15_cache/ in {batch_days}-day batches",
        "resources": {"seconds_dmatrix": round(t_dm, 1), "seconds_train": round(t_train, 1),
                      "seconds_fold": round(time.time() - t0, 1), "peak_rss_gb_process": round(rss_gb(), 2)},
        "validation_period_metrics": val_m, "metrics": m, "minute_metrics": m_minute,
        # PATH 1.1 CHANGE: what differs from Path 1, recorded with every fold
        "path_1_1": {"time_weights": G.time_weight_summary(list(tr_dates)), "fit_end": tr_dates[-1], **RUN_INFO},
    }
    (fold_dir / "fold_record.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    print(f"  {E.fold_line(fold.idx, f'{fold.test_start}..{fold.test_end}', m)}  best_it={booster.best_iteration}"
          f"  feats={len(feats)}  dm={t_dm:.0f}s train={t_train:.0f}s rss={rss_gb():.2f}GB", flush=True)
    return record


# ------------------------------------------------------------------ PATH 1.1 CHANGE: parallel driver ---
def run_fold(idx: int, threads: int, workers: int) -> dict:
    """One fold in its own worker process: Path 1 main()'s data preparation, then train_fold, unchanged."""
    t0 = time.time()
    fold_dir = OUT / f"fold_{idx:02d}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    log = open(fold_dir / "console.txt", "w", encoding="utf-8")
    os.dup2(log.fileno(), 1)                          # this fold's Python and XGBoost output -> its console.txt
    os.dup2(log.fileno(), 2)
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)

    C.XGB_PARAMS["nthread"] = threads                 # V2: fixed (v2_core/settings.py)
    ENV.worker_checks(threads)                        # V2: thread limit and versions really in place
    RUN_INFO.update({"xgb_nthread": threads, "parallel_folds": workers, "host_cpus": os.cpu_count()})
    RUN_INFO["v2_environment"] = ENV.fingerprint(workers, threads)

    # Path 1 main(), step for step
    G.patch_core()
    lay = A.layout()
    base_feats = G.baseline_features()
    dates = G.matched_dates()
    mk = G.market_frame()
    mk = mk[mk["Date"].isin(dates)]
    labels = G.load_block2_labels()
    labels = labels[labels["Date"].isin(dates)]
    folds = make_folds(dates)
    validate_folds(folds)
    fold = next(f for f in folds if f.idx == idx)
    print(f"=== {fold.describe()}", flush=True)
    rec = train_fold(fold, labels, mk, base_feats, lay, G.BATCH_DAYS)
    return {"fold": idx, "line": E.fold_line(idx, f"{fold.test_start}..{fold.test_end}", rec["metrics"]),
            "best_iteration": rec["best_iteration"], "test_log_loss": rec["metrics"]["log_loss"],
            "validation_days": rec["validation"]["n_days"],
            "fit_end": rec["path_1_1"]["fit_end"], "time_weights": rec["path_1_1"]["time_weights"],
            "minutes": round((time.time() - t0) / 60, 1),
            "rss_gb": rec["resources"]["peak_rss_gb_process"]}


def stamp(t0: float) -> str:
    s = int(time.time() - t0)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = ap.parse_args()
    a.workers, a.threads = G.WORKERS, G.THREADS       # V2: fixed worker / thread counts (v2_core/settings.py)
    ENV.require_lock(a.workers, a.threads)            # V2: only on the machine + code that passed repeat_test.py

    if OUT.exists() and any(OUT.iterdir()):
        raise SystemExit(f"{OUT} is not empty. Path 1.1 always runs from scratch: delete it first "
                         f"(rm -rf {OUT}) and start again.")
    try:
        os.setpgrp()                                  # own process group: `kill -- -<pid>` stops every worker
    except OSError:
        pass
    (G.HERE / "run.pid").write_text(str(os.getpid()))

    import preflight as PF
    folds = PF.run_checks(a.workers, a.threads)       # raises SystemExit if any check fails

    OUT.mkdir(parents=True, exist_ok=True)
    # folds 1-2 first: small, they finish in ~5 min - a quick end-to-end smoke test of the whole fold procedure;
    # then the rest biggest first, so the longest folds do not end up running alone at the end
    order = [f for f in folds if f.idx in (1, 2)] + sorted(
        (f for f in folds if f.idx not in (1, 2)), key=lambda f: len(f.train_dates), reverse=True)
    for v in ("OMP_NUM_THREADS",):
        os.environ[v] = str(a.threads)
    for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    t0 = time.time()
    plan = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "workers": a.workers, "threads_per_fold": a.threads,
            "order": [f.idx for f in order], "host": platform.node(), "cpus": os.cpu_count(),
            "python": platform.python_version(), "xgboost": xgb.__version__}
    (OUT / "run_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(f"\nRUN START {plan['started']}: 15 folds, {a.workers} at a time x {a.threads} threads, "
          f"order {plan['order']}", flush=True)
    print("progress of a fold: tail -f mlmodelpathsV2/Path1/path_1.1/results/fold_XX/console.txt\n", flush=True)

    done: dict[int, dict] = {}
    ex = ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=1)
    futs = {ex.submit(run_fold, f.idx, a.threads, a.workers): f.idx for f in order}
    current = None
    try:
        for fut in as_completed(futs):
            current = futs[fut]
            r = fut.result()
            done[current] = r
            print(f"[{stamp(t0)}] fold {current:2d} DONE ({len(done)}/15)  {r['minutes']:.0f} min  "
                  f"val={r['validation_days']}d fit_end={r['fit_end']}  best_it={r['best_iteration']}  "
                  f"rss={r['rss_gb']:.1f}GB\n      {r['line'].strip()}", flush=True)
            t = r["time_weights"]
            print(f"      time weights: newest {t['newest_weight']} / oldest {t['oldest_weight']} "
                  f"(x{t['newest_over_oldest']}), mean {t['mean']}, effective {t['effective_days']} of "
                  f"{t['fit_days']} days, share by year {t['weight_share_pct_by_year']}", flush=True)
    except BaseException as e:                        # a fold failed, a worker died, or Ctrl-C
        where = f"fold {current} (results/fold_{current:02d}/console.txt)" if current else "the run"
        print(f"\n[{stamp(t0)}] RUN FAILED in {where}: {e!r}\nStopping every worker. Fix the cause, delete "
              f"results/ and start again from scratch.", flush=True)
        procs = list((getattr(ex, "_processes", None) or {}).values())    # taken before shutdown clears it
        ex.shutdown(wait=False, cancel_futures=True)
        for p in procs:
            p.terminate()
        raise SystemExit(1)
    ex.shutdown(wait=True)

    # same pooled outputs as Path 1
    if sorted(done) != list(range(1, 16)):
        raise SystemExit(f"expected folds 1..15, finished {sorted(done)}")
    P.collect_predictions(OUT).to_parquet(OUT / "predictions_all_folds.parquet", index=False)
    P.collect_periods(OUT).to_parquet(OUT / "periods_all_folds.parquet", index=False)
    print("wrote pooled predictions / periods", flush=True)
    plan.update({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "wall_hours": round((time.time() - t0) / 3600, 2),
                 "folds": {str(k): done[k] for k in sorted(done)}})
    (OUT / "run_summary.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")

    import compare_with_path1 as CMP
    CMP.main()
    print(f"\n[{stamp(t0)}] RUN COMPLETE: results in {OUT}; read results/comparison.md", flush=True)


if __name__ == "__main__":
    main()
