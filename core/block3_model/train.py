"""Block 3 - per-fold training of the XGBoost regime classifier.

Fold order of operations, deliberately in this sequence:

  1. take Block 2's MINUTE labels (window C.LABEL_WINDOW) for the train and test dates -
     each day's references read only the trading days before it, and the label at minute
     T reads the spot path only on [T, T + 30]
  2. (no per-fold threshold refit: the references are causal by construction)
  3. join Block 1 minute features (each minute gets its own minute's label), apply the
     feature manifest, run the sanity checks
  4. split a chronological validation tail off the end of the training window
  5. class weights from the training distribution only
  6. train on labelled training MINUTES; early stopping on the validation tail's
     PERIOD-LEVEL log loss:
        every validation-session minute -> XGBoost probabilities
        -> Block 4 causal EWMA per session (core/block4_state/periods.py)
        -> smoothed vector at each period's last minute -> one sample per period
        -> multiclass log loss against Block 2's label of that same last minute
  7. predict EVERY test-session minute (raw minute probabilities are saved unchanged),
     then score the test window with exactly the same period procedure

Nothing in steps 5-7 sees a test row, and no test statistic reaches steps 1-4. The
validation smoothing runs over validation sessions only (reset per Date), so it never
reads a test minute.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from core.block3_model import config as C
from core.block3_model import dataset as D
from core.block3_model import evaluate as E
from core.block3_model import features as F
from core.block3_model.folds import Fold, val_split
from core.block4_state import fit as F4
from core.block4_state import periods as P4
from core.block4_state import run as R4


def class_weights(y: np.ndarray) -> dict[int, float]:
    """Inverse-frequency weights, mean-normalized and clipped. Training rows only."""
    n = len(y)
    counts = np.array([(y == i).sum() for i in range(len(C.CLASSES))], dtype=float)
    if C.WEIGHT_MODE == "none" or (counts == 0).all():
        return {i: 1.0 for i in range(len(C.CLASSES))}
    with np.errstate(divide="ignore"):
        raw = np.where(counts > 0, (n / np.maximum(counts, 1)) ** C.WEIGHT_POWER, 0.0)
    raw = raw / raw[counts > 0].mean()                 # mean weight 1 across present classes
    raw = np.clip(raw, 0.0, C.WEIGHT_CLIP)
    return {i: float(raw[i]) for i in range(len(C.CLASSES))}


def _weights(y: np.ndarray, w: dict[int, float]) -> np.ndarray:
    return np.array([w[int(v)] for v in y], dtype=float)


def prepare_fold(fold: Fold, labels: pd.DataFrame, b1: pd.DataFrame, fold_dir: Path
                 ) -> tuple[pd.DataFrame, pd.DataFrame, dict, list[str]]:
    """Steps 1-3. Returns EVERY minute of the train and test sessions (label may be missing)."""
    train_all = D.join(b1, D.label_dates(labels, list(fold.train_dates)))
    test_all = D.join(b1, D.label_dates(labels, list(fold.test_dates)))
    train, test = D.eligible(train_all), D.eligible(test_all)

    manifest = F.build_manifest(train, pre_join_dropped=D.metric_columns_dropped())
    feats = manifest["included"]
    F.assert_clean(feats)
    checks = D.sanity_checks(train, test, feats)
    return train_all, test_all, manifest, checks


def period_metric(scorer: P4.PeriodScorer, dval: xgb.DMatrix, weighted: bool = C.ES_CLASS_WEIGHTED):
    """XGBoost custom_metric: period-level log loss of the validation DMatrix.

    XGBoost hands over the softmax probabilities of `dval` (rows in the frame's order)
    after each round. Any other DMatrix is refused rather than silently scored per minute.
    """
    def metric(predt: np.ndarray, dmat: xgb.DMatrix) -> tuple[str, float]:
        if dmat is not dval:
            raise RuntimeError("the period metric is defined only for the validation sessions")
        proba = np.asarray(predt, dtype=float).reshape(scorer.layout.n, len(C.CLASSES))
        return C.ES_METRIC, scorer.log_loss(proba, weighted=weighted)
    return metric


def fit_booster(X_tr: pd.DataFrame, y_tr: np.ndarray, w_tr: np.ndarray,
                X_va: pd.DataFrame, scorer: P4.PeriodScorer, feats: list[str],
                params: dict | None = None, num_rounds: int = C.NUM_ROUNDS,
                early_stopping_rounds: int = C.EARLY_STOPPING_ROUNDS,
                verbose: bool | int = False) -> tuple[xgb.Booster, dict]:
    """Train on labelled minutes; early-stop on the validation PERIOD log loss only.

    `X_va` must hold every minute of the validation sessions, in the row order `scorer`
    was built with. The built-in mlogloss is disabled, so the period metric is the only
    evaluation metric and therefore the one early stopping reads.
    """
    params = dict(C.XGB_PARAMS if params is None else params)
    params.pop("eval_metric", None)
    params["disable_default_eval_metric"] = 1
    dtr = xgb.DMatrix(X_tr[feats], label=y_tr, weight=w_tr, feature_names=feats)
    dva = xgb.DMatrix(X_va[feats], feature_names=feats)
    history: dict = {}
    booster = xgb.train(
        params, dtr, num_boost_round=num_rounds,
        evals=[(dva, "val")],
        custom_metric=period_metric(scorer, dva),
        maximize=False,
        early_stopping_rounds=early_stopping_rounds,
        evals_result=history,
        verbose_eval=verbose,
    )
    return booster, history


def predict_minutes(booster: xgb.Booster, frame: pd.DataFrame, feats: list[str]) -> np.ndarray:
    """Raw minute probabilities at the early-stopped iteration. No smoothing, no persistence."""
    d = xgb.DMatrix(frame[feats], feature_names=feats)
    return booster.predict(d, iteration_range=(0, booster.best_iteration + 1))


def period_frame(minutes: pd.DataFrame, proba: np.ndarray) -> pd.DataFrame:
    """Session minutes -> Block 4 causal smoothing -> one end-of-period row per period."""
    lay = P4.Layout(minutes["Date"].to_numpy(), minutes["pos"].to_numpy())
    sm = P4.smooth_sessions(proba, lay)
    m = minutes[["Date", "stamp"]].copy()
    m["actual_label"] = minutes[C.TARGET].to_numpy(dtype=object)
    for j, col in enumerate(P4.C.SMOOTH_COLS):
        m[col] = sm[:, j]
    return P4.aggregate_period_predictions(m, prob_cols=P4.C.SMOOTH_COLS,
                                           truth_col="actual_label", state_col=None)


def minute_output(frame: pd.DataFrame, proba: np.ndarray, fold_idx: int) -> pd.DataFrame:
    """Raw minute predictions + the Block 2 minute label context of each minute."""
    pred = proba.argmax(axis=1)
    out = frame[["Date", "stamp", "pos", "period"]].copy()
    out["fold"] = fold_idx
    out["actual_label"] = frame[C.TARGET].to_numpy(dtype=object)     # 4 classes, STRICT_UNCERTAIN or None
    out["label_reason"] = frame["label_reason"].to_numpy(dtype=object)
    if "no_trading" in frame:
        out["no_trading"] = frame["no_trading"].to_numpy(dtype=object)
    out["predicted_label"] = [C.CLASSES[i] for i in pred]
    for i, cls in enumerate(C.CLASSES):
        out[f"prob_{cls.lower()}"] = proba[:, i]
    out["confidence"] = proba.max(axis=1)
    out["y_true"] = D.encode_or_missing(frame[C.TARGET])             # -1 = no 4-class target
    out["y_pred"] = pred
    return out


def label_breakdown(frame: pd.DataFrame) -> dict:
    """Counts of every Block 2 regime value (incl. non-classes) over all minutes and over the
    period-end minutes that the period scores compare against."""
    lab = frame[C.TARGET].astype(object).where(frame[C.TARGET].notna(), "NONE")
    lay = P4.Layout(frame["Date"].to_numpy(), frame["pos"].to_numpy())
    per = pd.Series(lab.to_numpy()[lay.period_end_row])
    return {"minutes": {str(k): int(v) for k, v in lab.value_counts().items()},
            "period_end_minutes": {str(k): int(v) for k, v in per.value_counts().items()}}


def train_fold(fold: Fold, labels: pd.DataFrame, b1: pd.DataFrame, out_dir: Path,
               verbose: bool = True) -> dict:
    fold_dir = out_dir / f"fold_{fold.idx:02d}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    train_all, test_all, manifest, checks = prepare_fold(fold, labels, b1, fold_dir)
    feats = manifest["included"]
    F.save_manifest(manifest, fold_dir / "feature_manifest.json")

    tr_dates, va_dates = val_split(fold.train_dates)
    tr = D.eligible(train_all[train_all["Date"].isin(tr_dates)])      # labelled training minutes
    va_all = train_all[train_all["Date"].isin(va_dates)]               # every validation minute

    y_tr = D.encode(tr[C.TARGET])
    w = class_weights(y_tr)                            # training-subset distribution only
    scorer = P4.PeriodScorer(va_all["Date"].to_numpy(), va_all["pos"].to_numpy(),
                             D.encode_or_missing(va_all[C.TARGET]), class_weight=w)

    booster, history = fit_booster(tr, y_tr, _weights(y_tr, w), va_all, scorer, feats,
                                   verbose=100 if verbose else False)
    val_curve = history["val"][C.ES_METRIC]
    val_proba = predict_minutes(booster, va_all, feats)
    val_periods = period_frame(va_all, val_proba)
    val_m = P4.period_metrics(val_periods)
    # Block 4 thresholds: fitted on the validation sessions only (they end before the embargo and
    # the test window); every test minute below is run with exactly these values
    th4, th4_source = F4.fit_thresholds(va_all, val_proba, before=fold.test_start)
    F4.save(th4, th4_source, fold_dir)
    val_states = R4.apply_layer(minute_output(va_all, val_proba, fold.idx), th4)   # in-sample for th4: diagnostic only
    val_states.to_parquet(fold_dir / "validation_states.parquet", index=False)

    # ---- test: every session minute, then the same period procedure ----------
    proba = predict_minutes(booster, test_all, feats)
    pred = proba.argmax(axis=1)
    y_te_all = D.encode_or_missing(test_all[C.TARGET])

    out = minute_output(test_all, proba, fold.idx)
    out.to_parquet(fold_dir / "predictions.parquet", index=False)

    # Block 4 (existing machine, unchanged) over EVERY test minute; the period table is the
    # end-minute snapshot of that same stream
    states = R4.apply_layer(out, th4)
    states.to_parquet(fold_dir / "states.parquet", index=False)
    test_periods = R4.aggregate_periods(states)
    if "no_trading" in test_all:                                         # Block 2 value at the period's end minute
        lay = P4.Layout(test_all["Date"].to_numpy(), test_all["pos"].to_numpy())
        nt = dict(zip(zip(lay.periods["Date"], lay.periods["period"].astype(int)),
                      test_all["no_trading"].to_numpy(dtype=object)[lay.period_end_row]))
        test_periods["no_trading"] = [nt.get((d, int(p))) for d, p in zip(test_periods["Date"], test_periods["period"])]
    test_periods.to_parquet(fold_dir / "periods.parquet", index=False)
    check_sm = period_frame(test_all, proba)
    if not np.allclose(check_sm[list(P4.C.SMOOTH_COLS)].to_numpy(float),
                       test_periods[list(P4.C.SMOOTH_COLS)].to_numpy(float), equal_nan=True):
        raise RuntimeError("Block 4 machine stream and period smoothing disagree")
    m = P4.period_metrics(test_periods)                                  # PRIMARY
    lab = y_te_all >= 0
    m_minute = E.metrics(y_te_all[lab], pred[lab], proba[lab])           # secondary diagnostic

    imp = booster.get_score(importance_type=C.IMPORTANCE_TYPE)
    booster.save_model(str(fold_dir / "model.json"))
    (fold_dir / "importance.json").write_text(json.dumps(imp, indent=2), encoding="utf-8")

    record = {
        "fold": fold.idx,
        "manifest_version": manifest["version"],
        "n_features": len(feats),
        "train": {"start": fold.train_start, "end": fold.train_end,
                  "n_days": len(fold.train_dates), "n_rows": int(len(tr))},
        "validation": {"start": va_dates[0], "end": va_dates[-1],
                       "n_days": len(va_dates), "n_minute_rows": int(len(va_all)),
                       "n_periods_scored": scorer.n_periods},
        "embargo": {"start": fold.embargo_dates[0], "end": fold.embargo_dates[-1],
                    "n_days": len(fold.embargo_dates)},
        "test": {"start": fold.test_start, "end": fold.test_end,
                 "n_days": len(fold.test_dates), "n_minute_rows": int(len(test_all)),
                 "n_labelled_minutes": int(lab.sum()), "n_periods_scored": m["n_periods"]},
        "block2_labels": {"window_days": C.LABEL_WINDOW, "file": D.block2_label_file().name,
                          "unit": "minute: one regime_<W>d label per minute (1-minute detection and "
                                  "confirmation); period scores use the label at each period's end minute",
                          "reference": "rolling causal DTE-aware (0.4 same-DTE + 0.6 other-DTE)"},
        "evaluation_unit": f"30-minute period: Block 4 EWMA (lambda {P4.C.SMOOTH_LAMBDA}, reset per "
                           f"session) read at the period's last minute",
        "block4_thresholds": {"values": th4, "source": th4_source},
        "class_weights": {C.CLASSES[i]: round(v, 4) for i, v in w.items()},
        "train_class_counts": {C.CLASSES[i]: int((y_tr == i).sum()) for i in range(len(C.CLASSES))},
        "validation_period_counts": {C.CLASSES[i]: int((scorer.y == i).sum()) for i in range(len(C.CLASSES))},
        "test_period_counts": {k: v["support"] for k, v in m["per_class"].items()},
        "xgb_params": {**C.XGB_PARAMS, "custom_metric": C.ES_METRIC},
        "num_boost_round": C.NUM_ROUNDS,
        "early_stopping_rounds": C.EARLY_STOPPING_ROUNDS,
        "early_stopping_metric": {"name": C.ES_METRIC, "class_weighted": C.ES_CLASS_WEIGHTED,
                                  "best_value": float(val_curve[booster.best_iteration]),
                                  "rounds_evaluated": len(val_curve)},
        "best_iteration": int(booster.best_iteration),
        "seed": C.SEED,
        "sanity_checks_passed": checks,
        "max_input_date": {"train_all": str(train_all["Date"].max()), "validation": str(va_all["Date"].max()),
                           "test": str(test_all["Date"].max())},
        "label_breakdown": {"train_subset": label_breakdown(train_all[train_all["Date"].isin(tr_dates)]),
                            "validation": label_breakdown(va_all), "test": label_breakdown(test_all)},
        "validation_period_metrics": val_m,
        "test_predicted_period_counts": {str(k): int(v) for k, v in
                                         P4.scored_periods(test_periods)["predicted_regime"].value_counts().items()},
        "metrics": m,
        "minute_metrics": m_minute,
    }
    (fold_dir / "fold_record.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    if verbose:
        print("  " + E.fold_line(fold.idx, f"{fold.test_start}..{fold.test_end}", m))
    return record
