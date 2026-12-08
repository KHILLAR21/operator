"""Block 3 - causal prediction from a saved fold model.

This is the path a live or backtest caller uses. It takes Block 1 features only -
the same columns the fold's manifest recorded - and returns the four regime
probabilities. It cannot see a label, a Block 2 metric or any future row: the
function signature does not accept them and the manifest is enforced.

    X_t (Block 1, causal)  ->  XGBoost  ->  P(STICKY), P(SLOW_TREND),
                                            P(AMPLIFICATION), P(UNCERTAIN)

These are raw MINUTE probabilities. Smoothing / persistence and the 30-minute period
view belong to Block 4 (core/block4_state/periods.py), never to the model.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from core.block3_model import config as C
from core.block3_model import features as F

PROB_COLS = [f"prob_{c.lower()}" for c in C.CLASSES]


def load_fold(fold_dir: Path) -> tuple[xgb.Booster, list[str]]:
    manifest = json.loads((fold_dir / "feature_manifest.json").read_text(encoding="utf-8"))
    feats = manifest["included"]
    F.assert_clean(feats)                       # a tampered manifest fails here, not silently
    booster = xgb.Booster()
    booster.load_model(str(fold_dir / "model.json"))
    return booster, feats


def predict_frame(booster: xgb.Booster, feats: list[str], b1: pd.DataFrame) -> pd.DataFrame:
    """Probabilities for every row of a Block 1 feature frame."""
    missing = [c for c in feats if c not in b1.columns]
    if missing:
        raise RuntimeError(f"Block 1 frame is missing model features: {missing}")
    d = xgb.DMatrix(b1[feats], feature_names=feats)
    proba = booster.predict(d)
    out = b1[["Date", "stamp"]].copy() if "stamp" in b1 else pd.DataFrame(index=b1.index)
    for i, cls in enumerate(C.CLASSES):
        out[f"prob_{cls.lower()}"] = proba[:, i]
    out["predicted_label"] = [C.CLASSES[i] for i in proba.argmax(axis=1)]
    out["confidence"] = proba.max(axis=1)
    return out


def predict_at(fold_dir: Path, b1_row: pd.DataFrame) -> dict:
    """One timestamp. `b1_row` must be a single-row Block 1 feature frame at t."""
    if len(b1_row) != 1:
        raise ValueError("predict_at expects exactly one row")
    booster, feats = load_fold(fold_dir)
    out = predict_frame(booster, feats, b1_row).iloc[0]
    return {
        "predicted_label": out["predicted_label"],
        "confidence": float(out["confidence"]),
        **{c: float(out[c]) for c in PROB_COLS},
    }


def collect_periods(out_dir: Path) -> pd.DataFrame:
    """Every fold's end-of-period smoothed test rows, stacked in chronological order."""
    files = sorted(out_dir.glob("fold_*/periods.parquet"))
    if not files:
        raise FileNotFoundError(f"no fold period files under {out_dir}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.sort_values(["Date", "period"], kind="mergesort").reset_index(drop=True)


def collect_predictions(out_dir: Path) -> pd.DataFrame:
    """Every fold's test predictions, stacked in chronological order."""
    files = sorted(out_dir.glob("fold_*/predictions.parquet"))
    if not files:
        raise FileNotFoundError(f"no fold predictions under {out_dir}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.sort_values(["Date", "stamp"], kind="mergesort").reset_index(drop=True)
