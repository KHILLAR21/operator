"""Block 3 - evaluation. Class metrics plus probability quality.

Accuracy is deliberately not the headline: per-class recall and F1 (AMPLIFICATION and
UNCERTAIN in the fold line) are reported for every fold, next to the class distribution
of that fold's test set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,
                             precision_recall_fscore_support)

from core.block3_model import config as C

LABELS = list(range(len(C.CLASSES)))


def multiclass_brier(y: np.ndarray, proba: np.ndarray) -> float:
    """Mean squared error between the probability vector and the one-hot truth."""
    onehot = np.zeros_like(proba)
    onehot[np.arange(len(y)), y] = 1.0
    return float(((proba - onehot) ** 2).sum(axis=1).mean())


def metrics(y: np.ndarray, pred: np.ndarray, proba: np.ndarray) -> dict:
    p, r, f1, support = precision_recall_fscore_support(
        y, pred, labels=LABELS, zero_division=0)
    per_class = {
        C.CLASSES[i]: {"precision": float(p[i]), "recall": float(r[i]),
                       "f1": float(f1[i]), "support": int(support[i]),
                       "share_of_test": float(support[i] / max(len(y), 1)),
                       "predicted": int((pred == i).sum())}
        for i in LABELS
    }
    return {
        "n_test": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, labels=LABELS, average="weighted", zero_division=0)),
        "log_loss": float(log_loss(y, proba, labels=LABELS)),
        "brier": multiclass_brier(y, proba),
        "per_class": per_class,
        "confusion": confusion_matrix(y, pred, labels=LABELS).tolist(),
    }


def confusion_frame(conf: list[list[int]]) -> pd.DataFrame:
    return pd.DataFrame(conf, index=[f"true_{c}" for c in C.CLASSES],
                        columns=[f"pred_{c}" for c in C.CLASSES])


def fold_line(fold_idx: int, test_range: str, m: dict) -> str:
    a = m["per_class"]["AMPLIFICATION"]
    u = m["per_class"]["UNCERTAIN"]
    return (f"fold {fold_idx} {test_range}  n={m['n_test']:6d}  acc={m['accuracy']:.3f}  "
            f"macroF1={m['macro_f1']:.3f}  wF1={m['weighted_f1']:.3f}  "
            f"logloss={m['log_loss']:.3f}  brier={m['brier']:.3f}  |  "
            f"AMP P/R/F1={a['precision']:.2f}/{a['recall']:.2f}/{a['f1']:.2f}  "
            f"UNC P/R/F1={u['precision']:.2f}/{u['recall']:.2f}/{u['f1']:.2f}")


def per_class_table(m: dict) -> pd.DataFrame:
    rows = {k: v for k, v in m["per_class"].items()}
    df = pd.DataFrame(rows).T
    df["support"] = df["support"].astype(int)
    df["predicted"] = df["predicted"].astype(int)
    return df[["precision", "recall", "f1", "support", "share_of_test", "predicted"]]


def aggregate(preds: pd.DataFrame) -> dict:
    """Pooled MINUTE metrics over every fold's labelled test minutes (secondary diagnostic)."""
    preds = preds[preds["y_true"] >= 0]
    y = preds["y_true"].to_numpy(dtype=int)
    pred = preds["y_pred"].to_numpy(dtype=int)
    proba = preds[[f"prob_{c.lower()}" for c in C.CLASSES]].to_numpy(dtype=float)
    return metrics(y, pred, proba)


def aggregate_periods(periods: pd.DataFrame) -> dict:
    """Pooled PERIOD metrics (primary): end-of-period smoothed vector vs Block 2 end-minute label."""
    from core.block4_state.periods import period_metrics
    return period_metrics(periods)


def importance_frame(models: dict[int, dict[str, float]], top: int = 20) -> pd.DataFrame:
    """Mean importance across folds, plus each fold's rank, for the top features."""
    df = pd.DataFrame(models).fillna(0.0)
    df.columns = [f"fold{c}" for c in df.columns]
    df["mean"] = df.mean(axis=1)
    share = df["mean"] / df["mean"].sum() * 100
    df["share_pct"] = share.round(2)
    return df.sort_values("mean", ascending=False).head(top)
