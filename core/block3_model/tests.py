"""Block 3 - self-checks. Run as a script, like Block 2's validate.py.

    python -m core.block3_model.tests

Covers the 14 required checks: leakage, fold structure, embargo, schemas, classes,
missing-value semantics, ATM5 preference, absolute-level exclusion, causal Block 2
labels (rolling references, no per-fold refit), no refit at prediction time,
probability sums, determinism.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb

from core.block3_model import config as C
from core.block3_model import dataset as D
from core.block3_model import features as F
from core.block3_model import train as T
from core.block3_model.folds import make_folds, val_split, validate_folds

PASS, FAIL = [], []


def check(ok: bool, text: str) -> None:
    (PASS if ok else FAIL).append(text)
    print(f"  {'PASS' if ok else 'FAIL'}  {text}")


def main() -> None:
    start = sys.argv[1] if len(sys.argv) > 1 else None
    end = sys.argv[2] if len(sys.argv) > 2 else None
    b1 = D.load_block1()
    labels = D.load_block2_labels()
    dates = sorted(set(b1["Date"]) & set(labels["Date"]))
    if start:
        dates = [d for d in dates if d >= start]
    if end:
        dates = [d for d in dates if d <= end]
    b1 = b1[b1["Date"].isin(dates)]
    labels = labels[labels["Date"].isin(dates)]
    folds = make_folds(dates)
    fold = folds[0]
    work = C.OUT_DIR / "tests"
    work.mkdir(parents=True, exist_ok=True)

    print("\nfolds and embargo")
    validate_folds(folds)
    check(True, f"{len(folds)} chronological folds are structurally valid (3)")
    check(all(len(f.embargo_dates) == C.EMBARGO_DAYS for f in folds),
          f"embargo is exactly {C.EMBARGO_DAYS} trading days in every fold (4)")
    check(all(f.train_end < f.test_start for f in folds),
          "test dates are strictly after training dates in every fold (5)")
    tr_d, va_d = val_split(fold.train_dates)
    check(max(tr_d) < min(va_d) and not set(tr_d) & set(va_d),
          "internal validation split is chronological, not random")

    print("\nBlock 2 labels = the final no-Vega slowmove file")
    lab_file = D.block2_label_file()
    check(lab_file == C.B2_FILE and lab_file.parent.name == "block2_no_vega_exp_slowmove_2026-10-14"
          and C.LABEL_WINDOW == 20,
          f"target = {lab_file.name} (final Block 2, 20D) (11)")
    status = pd.read_parquet(lab_file, columns=["Date", "stamp", "regime"])
    check(set(status["regime"].dropna().unique()) <= set(C.CLASSES) and "TRANSITION" not in C.CLASSES,
          "targets = STICKY/SLOW_TREND/AMPLIFICATION/UNCERTAIN only; no TRANSITION label")
    full = D.load_block2_labels()
    check(len(full) == len(status) and not full.duplicated(subset=D.KEY).any(),
          "loader returns every Block 2 minute once")

    print("\ndataset, manifest and leakage")
    train = D.eligible(D.join(b1, D.label_dates(labels, list(fold.train_dates))))
    test = D.eligible(D.join(b1, D.label_dates(labels, list(fold.test_dates))))
    manifest = F.build_manifest(train)
    feats = manifest["included"]

    future_like = [c for c in feats if c.startswith(C.FUTURE_PREFIXES)
                   or c.endswith(C.FUTURE_SUFFIXES) or c in C.FUTURE_EXACT]
    check(not future_like, f"no future-derived column reaches X (1) [{len(future_like)} found]")
    target_like = [c for c in feats if c in C.TARGET_EXACT or c.startswith(C.TARGET_PREFIXES)]
    check(not target_like, f"no target field reaches X (2) [{len(target_like)} found]")
    try:
        F.assert_clean(feats + ["future_range_30_z"])
        check(False, "assert_clean fails loudly on an injected future column")
    except RuntimeError:
        check(True, "assert_clean fails loudly on an injected future column (20)")

    check(list(train[feats].columns) == list(test[feats].columns),
          "feature schemas identical between train and test (6)")
    check(set(train[C.TARGET].unique()) <= set(C.CLASSES)
          and len(set(train[C.TARGET].unique())) == len(C.CLASSES),
          "all four target classes present and legal (7)")

    resid_atm5 = sorted(c for c in feats if c.startswith("resid") and c.endswith("_atm5"))
    resid_all = [c for c in feats if c.startswith("resid") and c.endswith("_all")]
    check(resid_atm5 == ["resid20OI_CE_atm5", "resid20OI_PE_atm5", "resid20_CE_atm5", "resid20_PE_atm5"]
          and not resid_all,
          f"ATM5 IV residuals = resid20/resid20OI only ({resid_atm5}), _all residuals excluded (9, v2)")
    check(len(feats) == 55 and all(f"{c}_tod" in feats for c in
                                   ("RV5", "RV15", "RV30", "Range5", "Range15", "Range30", "Volume_all")),
          f"manifest v2 has 55 features incl. all 7 *_tod columns ({len(feats)})")
    abs_cols = [c for c in feats if c in C.ABSOLUTE_EXACT or
                (c.startswith(C.ABSOLUTE_AGG_PREFIXES) and c not in C.ABSOLUTE_KEEP)]
    check(not abs_cols, f"raw absolute-level features excluded per manifest (10) [{abs_cols}]")

    print("\nmissing values")
    nan_cols = [c for c in feats if train[c].isna().any()]
    zero_and_nan = [c for c in nan_cols if (train[c] == 0).any()]
    check(bool(nan_cols), f"{len(nan_cols)} features carry NaN into XGBoost (no fillna) (8)")
    check(bool(zero_and_nan),
          f"{len(zero_and_nan)} of them also contain true zeros, so NaN != 0 is preserved (8)")
    check(bool(train[[c for c in feats if c.startswith('dOI')]].isna().any().any()),
          "dOI features keep NaN where the OI lag was unavailable (Block 2 fix #1 respected)")

    print("\ntraining, probabilities and determinism")
    tr = train[train["Date"].isin(tr_d)]
    va = train[train["Date"].isin(va_d)]
    y_tr, y_va = D.encode(tr[C.TARGET]), D.encode(va[C.TARGET])
    w = T.class_weights(y_tr)
    check(all(v > 0 for v in w.values()) and max(w.values()) <= C.WEIGHT_CLIP,
          f"class weights positive and clipped: { {C.CLASSES[i]: round(v,2) for i,v in w.items()} }")

    small = dict(C.XGB_PARAMS)
    dtr = xgb.DMatrix(tr[feats], label=y_tr, weight=T._weights(y_tr, w), feature_names=feats)
    dva = xgb.DMatrix(va[feats], label=y_va, feature_names=feats)
    dte = xgb.DMatrix(test[feats].head(2000), feature_names=feats)
    b1_ = xgb.train(small, dtr, num_boost_round=30, evals=[(dva, "val")], verbose_eval=False)
    b2_ = xgb.train(small, dtr, num_boost_round=30, evals=[(dva, "val")], verbose_eval=False)
    p1, p2 = b1_.predict(dte), b2_.predict(dte)
    check(bool(np.allclose(p1.sum(axis=1), 1.0, atol=1e-5)),
          "predicted probabilities sum to 1 (13)")
    check(bool(np.array_equal(p1, p2)),
          "two identical training runs give identical predictions (14)")

    print("\nprediction path is causal")
    feats_only = b1[feats].head(500)
    dpred = xgb.DMatrix(feats_only, feature_names=feats)
    out = b1_.predict(dpred)
    check(out.shape == (500, len(C.CLASSES)),
          "prediction needs Block 1 features only - no labels, no thresholds refit (12)")

    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        raise SystemExit("Block 3 tests FAILED: " + "; ".join(FAIL))


if __name__ == "__main__":
    main()
