"""Block 3.a2 - block3.a1 with class weights: each of the 4 binary models balances its 1s and 0s.                # A2 CHANGE

A2 CHANGE (lines marked "A2 CHANGE"; everything else is block3.a1, unchanged):                                   # A2 CHANGE
  weights      Path 1's rule core/block3_model/train.py class_weights() on each binary target: inverse          # A2 CHANGE
               frequency, mean-normalised, clip 10 -> 1s and 0s carry equal total weight; base_score = the       # A2 CHANGE
               weighted share of 1s (0.5); outputs in results_a2/, evaluation_a2/. Early stopping unweighted.    # A2 CHANGE

Block 3.a1 description (still valid except the weights):                                                        # A2 CHANGE

A1 CHANGES (lines marked "A1 CHANGE"; everything else is Block 3.1 AMP, unchanged):                              # A1 CHANGE
  a. regimes      every fold is trained 4 times, once per regime (common_amp.set_positive): <regime> = 1,       # A1 CHANGE
                  the other three = 0. Each model has its own base_score (that regime's training-subset share),  # A1 CHANGE
                  its own early stopping and its own folder results_a1/<regime>/, evaluation_a1/<regime>/        # A1 CHANGE
  b. output       results_a1/predictions_4regimes.parquet: p_sticky, p_slow_trend, p_amplification,             # A1 CHANGE
                  p_uncertain per test minute, left as they are (independent models: they do not sum to 1)      # A1 CHANGE
  c. names        prob_amp -> prob_pos (probability of the model's own regime)                                  # A1 CHANGE

Block 3.1 AMP description, still valid per regime model (read AMPLIFICATION as <regime>):                       # A1 CHANGE

Copy of Path 1 (Operator/output/block3_no_vega_atm15_2026-10-15/run_atm15.py). Everything is the original's
(features: 33 Block 1 market features + ATM +-15 chain block with the per-fold training-window screen; folds,
validation tail, embargo and test dates; XGBoost hist params, seed, 800 rounds, early stopping patience 50; data
container; validation EWMA smoothing and 30-minute period scoring) except the lines marked "AMP CHANGE":

  1. target       AMPLIFICATION = 1, STICKY / SLOW_TREND / UNCERTAIN = 0; minutes Path 1 excludes stay excluded
  2. labels       Block 2 V4 (common_amp.B2_FILE)
  3. objective    binary:logistic (num_class removed), NO class weights (every training minute weight 1)
  4. base_score   = AMP share of the fold's TRAINING SUBSET minutes (the validation tail is not counted)
  5. ES metric    period binary log loss -[y ln p + (1-y) ln(1-p)] of the validation tail (same EWMA, same
                  end-of-period rule, unweighted), see metrics_amp.py
  6. Block 4      the 4-class Block 4 state machine (threshold fit, validation_states, states) is not run: it is
                  defined for the four-regime vector only
  7. outputs      written under "block3.1 amp/results" and "block3.1 amp/evaluation"; the multiclass Path 1
                  folder is never written

    python -u "block3.1 amp/code/run_amp.py" [--folds 1,2] [--batch-days 10] [--extmem] [--collect]
        --extmem    train / validation matrices as xgboost.ExtMemQuantileDMatrix, pages cached on disk
                    (results/_extmem_cache/, removed after each fold); same trees, about a third of the RAM
        --collect   only pool results/fold_*/ into the pooled files and write the evaluation
"""

from __future__ import annotations

import argparse
import json
import resource
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_amp as G  # noqa: E402  (paths, original code wiring, loaders, AMP encoding)
import metrics_amp as M  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402

from core.block3_model import config as C  # noqa: E402
from core.block3_model import dataset as D  # noqa: E402
from core.block3_model import features as F  # noqa: E402
from core.block3_model import predict as P  # noqa: E402
from core.block3_model import train as T  # noqa: E402                              # A2 CHANGE
from core.block3_model.folds import Fold, make_folds, val_split, validate_folds  # noqa: E402

A, CH = G.A, G.CH
OUT = G.RESULTS                               # AMP CHANGE: output folder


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
    def __init__(self, days: Days, dates: list[str], y: dict | None, batch_days: int,
                 feats: list[str], cache_prefix: str | None = None, w: dict | None = None):  # A2 CHANGE
        self.days, self.y, self.feats = days, y, feats
        self.w = w                                                                  # A2 CHANGE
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
            kw["label"] = np.concatenate([self.y[d] for d in ds])    # AMP CHANGE: no weight (no class weights)
        if self.w is not None:                                                      # A2 CHANGE
            kw["weight"] = np.concatenate([self.w[d] for d in ds])                  # A2 CHANGE
        input_data(data=X, feature_names=self.feats, **kw)
        self.i += 1
        return True

    def reset(self) -> None:
        self.i = 0


def predict_days(booster: xgb.Booster, days: Days, dates: list[str], batch_days: int) -> np.ndarray:
    """P(AMP) of every minute of `dates`, at the early-stopped iteration."""
    out = []
    for i in range(0, len(dates), batch_days):
        X = np.vstack([days.matrix(d) for d in dates[i:i + batch_days]])
        out.append(booster.inplace_predict(X, iteration_range=(0, booster.best_iteration + 1), missing=np.nan))
    return np.concatenate(out).reshape(-1)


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


def minute_output(frame: pd.DataFrame, p_amp: np.ndarray, fold_idx: int) -> pd.DataFrame:
    """Raw minute P(AMP) + the Block 2 minute label context of each minute."""
    pred = G.two_col(p_amp).argmax(axis=1)
    out = frame[["Date", "stamp", "pos", "period"]].copy()
    out["fold"] = fold_idx
    out["actual_label"] = frame[C.TARGET].to_numpy(dtype=object)     # 4-class Block 2 label (or None)
    out["label_reason"] = frame["label_reason"].to_numpy(dtype=object)
    out["predicted_label"] = [G.BIN_CLASSES[i] for i in pred]
    out["prob_pos"] = p_amp                                                           # A1 CHANGE
    out["y_true"] = G.encode_amp_or_missing(frame[C.TARGET])         # 1 AMP / 0 NOT-AMP / -1 excluded
    out["y_pred"] = pred
    return out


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

    # step 4-5: validation tail; AMP CHANGE: binary target, no class weights, base_score from the training subset
    tr_dates, va_dates = val_split(fold.train_dates)
    tr = train_all[train_all["Date"].isin(tr_dates)]
    va_all = train_all[train_all["Date"].isin(va_dates)]
    y_tr = G.encode_amp(tr[C.TARGET])
    w = T.class_weights(y_tr)                                         # A2 CHANGE: Path 1 rule on the 0 / 1 target
    w_tr = T._weights(y_tr, w)                                        # A2 CHANGE
    base_score = float((w_tr * y_tr).sum() / w_tr.sum())              # A2 CHANGE: weighted share of 1s (0.5)
    if not 0.0 < base_score < 1.0:
        raise RuntimeError(f"fold {fold.idx}: training subset {G.POSITIVE} share {base_score} is not inside (0, 1)")  # A1 CHANGE
    y_by = {d: G.encode_amp(g[C.TARGET]) for d, g in tr.groupby("Date", sort=False)}
    w_by = {d: T._weights(v, w) for d, v in y_by.items()}             # A2 CHANGE
    scorer = M.AmpPeriodScorer(va_all["Date"].to_numpy(), va_all["pos"].to_numpy(),
                               G.encode_amp_or_missing(va_all[C.TARGET]))

    # step 6: train on training minutes, early stopping on validation PERIOD binary log loss
    t1 = time.time()
    if extmem:
        cache = OUT / "_extmem_cache" / f"fold_{fold.idx:02d}"
        shutil.rmtree(cache, ignore_errors=True)
        cache.mkdir(parents=True)
        dtr = xgb.ExtMemQuantileDMatrix(DayIter(days_tr, list(tr_dates), y_by, batch_days, feats,
                                                cache_prefix=str(cache / "tr"), w=w_by))  # A2 CHANGE
        dva = xgb.ExtMemQuantileDMatrix(DayIter(days_tr, list(va_dates), None, batch_days, feats,
                                                cache_prefix=str(cache / "va")), ref=dtr)
    else:
        dtr = xgb.QuantileDMatrix(DayIter(days_tr, list(tr_dates), y_by, batch_days, feats, w=w_by))  # A2 CHANGE
        dva = xgb.QuantileDMatrix(DayIter(days_tr, list(va_dates), None, batch_days, feats), ref=dtr)
    if dtr.num_row() != len(tr) or dva.num_row() != len(va_all) or dtr.num_col() != len(feats):
        raise RuntimeError("DMatrix shape does not match the frames")
    t_dm = time.time() - t1
    params = dict(C.XGB_PARAMS)
    params.pop("eval_metric", None)
    params.pop("num_class", None)                                     # AMP CHANGE
    params["objective"] = G.OBJECTIVE                                 # AMP CHANGE
    params["base_score"] = base_score                                 # AMP CHANGE
    params["disable_default_eval_metric"] = 1
    history: dict = {}
    t2 = time.time()
    booster = xgb.train(params, dtr, num_boost_round=C.NUM_ROUNDS, evals=[(dva, "val")],
                        custom_metric=M.period_metric(scorer, dva), maximize=False,
                        early_stopping_rounds=C.EARLY_STOPPING_ROUNDS, evals_result=history, verbose_eval=100)
    t_train = time.time() - t2
    del dtr, dva
    if extmem:
        shutil.rmtree(cache, ignore_errors=True)
    val_curve = history["val"][G.ES_METRIC]
    saved_bs = float(json.loads(booster.save_config())["learner"]["learner_model_param"]["base_score"].strip("[]"))
    if not np.isclose(saved_bs, base_score, rtol=1e-5):
        raise RuntimeError(f"booster base_score {saved_bs} != training-subset AMP share {base_score}")

    val_p = predict_days(booster, days_tr, list(va_dates), batch_days)
    val_periods = M.period_frame(va_all, val_p)
    val_m = M.period_metrics(val_periods)
    if not np.isclose(val_m["period_log_loss"], val_curve[booster.best_iteration], atol=1e-4):
        raise RuntimeError(f"validation re-prediction {val_m['period_log_loss']} != ES curve "
                           f"{val_curve[booster.best_iteration]}")

    # step 7: every test minute, then the same period procedure
    p_te = predict_days(booster, days_te, days_te.dates, batch_days)
    y_te_all = G.encode_amp_or_missing(test_all[C.TARGET])
    out = minute_output(test_all, p_te, fold.idx)
    out.to_parquet(fold_dir / "predictions.parquet", index=False)
    test_periods = M.period_frame(test_all, p_te)
    test_periods.insert(2, "fold", fold.idx)
    test_periods.to_parquet(fold_dir / "periods.parquet", index=False)
    m = M.period_metrics(test_periods)
    m_minute = M.minute_metrics(y_te_all, p_te)
    lab = y_te_all >= 0

    imp = booster.get_score(importance_type=C.IMPORTANCE_TYPE)
    booster.save_model(str(fold_dir / "model.json"))
    (fold_dir / "importance.json").write_text(json.dumps(imp, indent=2), encoding="utf-8")

    xgb_params = {k: v for k, v in params.items()}
    record = {
        "fold": fold.idx, "model": f"block3.a2 (one-vs-rest binary {G.POSITIVE} / {G.NEGATIVE}, balanced weights, Block 2 V4 labels)",  # A2 CHANGE
        "label_file": str(G.B2_FILE), "manifest_version": manifest["version"], "n_features": len(feats),
        "n_base_features": len(base_feats), "n_chain_features": int(len(cols)), "chain_screen": screen,
        "train": {"start": fold.train_start, "end": fold.train_end, "n_days": len(fold.train_dates),
                  "n_rows": int(len(tr))},
        "validation": {"start": va_dates[0], "end": va_dates[-1], "n_days": len(va_dates),
                       "n_minute_rows": int(len(va_all)), "n_periods_scored": scorer.n_periods},
        "embargo": {"start": fold.embargo_dates[0], "end": fold.embargo_dates[-1], "n_days": len(fold.embargo_dates)},
        "test": {"start": fold.test_start, "end": fold.test_end, "n_days": len(fold.test_dates),
                 "n_minute_rows": int(len(test_all)), "n_labelled_minutes": int(lab.sum()),
                 "n_periods_scored": m["n_periods"]},
        "target": {"positive": G.POSITIVE, "negative": f"{G.NEGATIVE} = " + " / ".join(
                   c for c in C.CLASSES if c != G.POSITIVE)},
        "class_weights": {G.NEGATIVE: round(w[0], 6), G.POSITIVE: round(w[1], 6)},  # A2 CHANGE
        "base_score": {"value": base_score, "source": "weighted share of 1s in the training subset (validation "  # A2 CHANGE
                                                      "tail excluded)", "booster_config": saved_bs},  # A2 CHANGE
        "train_class_counts": {G.NEGATIVE: int((y_tr == 0).sum()), G.POSITIVE: int((y_tr == 1).sum())},
        "validation_period_counts": {G.NEGATIVE: int((scorer.y == 0).sum()), G.POSITIVE: int((scorer.y == 1).sum())},
        "xgb_params": {**xgb_params, "custom_metric": G.ES_METRIC},
        "num_boost_round": C.NUM_ROUNDS, "early_stopping_rounds": C.EARLY_STOPPING_ROUNDS,
        "early_stopping_metric": {"name": G.ES_METRIC, "class_weighted": False,
                                  "best_value": float(val_curve[booster.best_iteration]),
                                  "rounds_evaluated": len(val_curve)},
        "best_iteration": int(booster.best_iteration), "seed": C.SEED,
        "sanity_checks_passed": checks,
        "data_container": f"xgboost.{'ExtMemQuantileDMatrix (disk page cache)' if extmem else 'QuantileDMatrix'} "
                          f"streamed from atm15_cache/ in {batch_days}-day batches",
        "resources": {"seconds_dmatrix": round(t_dm, 1), "seconds_train": round(t_train, 1),
                      "seconds_fold": round(time.time() - t0, 1), "peak_rss_gb_process": round(rss_gb(), 2)},
        "validation_period_metrics": val_m, "metrics": m, "minute_metrics": m_minute,
    }
    (fold_dir / "fold_record.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    print(f"  {M.fold_line(fold.idx, f'{fold.test_start}..{fold.test_end}', m)}  best_it={booster.best_iteration}"
          f"  base_score={base_score:.4f}  feats={len(feats)}  dm={t_dm:.0f}s train={t_train:.0f}s"
          f"  rss={rss_gb():.2f}GB", flush=True)
    return record


def collect() -> None:
    P.collect_predictions(OUT).to_parquet(OUT / "predictions_all_folds.parquet", index=False)
    P.collect_periods(OUT).to_parquet(OUT / "periods_all_folds.parquet", index=False)
    print("wrote pooled predictions / periods")
    import evaluate_amp
    evaluate_amp.main()


def combine() -> None:                                                                                # A1 CHANGE
    """The 4 regime models' pooled test predictions side by side, one row per test minute."""         # A1 CHANGE
    key = ["Date", "stamp", "pos", "period", "fold", "actual_label"]                                  # A1 CHANGE
    out = None                                                                                        # A1 CHANGE
    for regime in G.REGIMES:                                                                          # A1 CHANGE
        f = G.RESULTS / regime.lower() / "predictions_all_folds.parquet"                              # A1 CHANGE
        if not f.exists():                                                                            # A1 CHANGE
            print(f"combine skipped: {f} missing")                                                    # A1 CHANGE
            return                                                                                    # A1 CHANGE
        p = pd.read_parquet(f, columns=key + ["prob_pos"]).rename(columns={"prob_pos": f"p_{regime.lower()}"})  # A1 CHANGE
        out = p if out is None else out.merge(p, on=key, how="outer", validate="one_to_one")          # A1 CHANGE
    if out[[f"p_{r.lower()}" for r in G.REGIMES]].isna().any().any():                                 # A1 CHANGE
        raise RuntimeError("the 4 regime models do not cover the same test minutes")                  # A1 CHANGE
    out.to_parquet(G.RESULTS / "predictions_4regimes.parquet", index=False)                          # A1 CHANGE
    print(f"wrote {G.RESULTS / 'predictions_4regimes.parquet'} ({len(out)} minutes)")                 # A1 CHANGE


def main() -> None:
    global OUT                                                                                        # A1 CHANGE
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default=None)
    ap.add_argument("--batch-days", type=int, default=10)
    ap.add_argument("--extmem", action="store_true")
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args()
    if a.collect:
        for regime in G.REGIMES:                                                                      # A1 CHANGE
            G.set_positive(regime)                                                                    # A1 CHANGE
            OUT = G.results_dir()                                                                     # A1 CHANGE
            collect()                                                                                 # A1 CHANGE
        combine()                                                                                     # A1 CHANGE
        return
    G.patch_core()
    lay = A.layout()
    base_feats = G.baseline_features()
    dates = G.matched_dates()
    mk = G.market_frame()
    mk = mk[mk["Date"].isin(dates)]
    labels = G.load_block2_labels()
    labels = labels[labels["Date"].isin(dates)]
    folds = make_folds(dates)
    for line in validate_folds(folds):
        print("  fold check PASS:", line)
    base_rec = {json.loads(p.read_text())["fold"]: json.loads(p.read_text())
                for p in sorted(G.BASELINE.glob("fold_*/fold_record.json"))}
    for f in folds:
        b = base_rec[f.idx]
        if (b["train"]["start"], b["train"]["end"], b["test"]["start"], b["test"]["end"]) != \
                (f.train_start, f.train_end, f.test_start, f.test_end):
            raise RuntimeError(f"fold {f.idx} differs from the baseline fold")
    print(f"{len(folds)} folds identical to the baseline; {len(base_feats)} base + chain layout {lay.n_cols} columns")
    want = None if a.folds is None else {int(x) for x in a.folds.split(",")}
    for regime in G.REGIMES:                                                                          # A1 CHANGE
        G.set_positive(regime)                                                                        # A1 CHANGE
        OUT = G.results_dir()                                                                         # A1 CHANGE
        OUT.mkdir(parents=True, exist_ok=True)                                                        # A1 CHANGE
        print(f"\n##### regime model: {G.POSITIVE} = 1, {G.NEGATIVE} = 0", flush=True)                # A1 CHANGE
        for f in folds:                                                                               # A1 CHANGE
            if want is None or f.idx in want:                                                         # A1 CHANGE
                print(f"\n=== {G.POSITIVE} | {f.describe()}", flush=True)                             # A1 CHANGE
                train_fold(f, labels, mk, base_feats, lay, a.batch_days, a.extmem)                    # A1 CHANGE
        if want is None:                                                                              # A1 CHANGE
            collect()                                                                                 # A1 CHANGE
    if want is None:                                                                                  # A1 CHANGE
        combine()                                                                                     # A1 CHANGE


if __name__ == "__main__":
    main()
