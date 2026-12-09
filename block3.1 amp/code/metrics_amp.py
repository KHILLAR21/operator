"""Block 3.b1 - early-stopping metric and evaluation for the 4-regime softmax model.   # B1 CHANGE: whole file rewritten

The parent's version of this file was for the binary AMP / NOT-AMP model; block3.b1 predicts 4 regimes, so the file
is rewritten. Path 1's own code does the work wherever it can:

    core/block4_state/periods.py   causal EWMA per session (lambda 0.25, reset each Date), value at each 30-minute
                                   period's END minute, a period is scored only if its end minute is present and
                                   carries one of the four Block 2 classes (PeriodScorer, period_metrics)
    core/block3_model/evaluate.py  accuracy, macro / weighted F1, multiclass log loss, Brier, per-class P/R/F1

Added on top: the SUMMED BINARY log loss (softbin.py), the b1 training loss. On the validation periods it is the
early-stopping metric (unweighted, one term per scored period, as Path 1's period log loss).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import common_amp as G
import softbin as SB
from core.block3_model import config as C
from core.block3_model import evaluate as E3
from core.block4_state import periods as P4

PROB_COLS = tuple(f"prob_{c.lower()}" for c in C.CLASSES)          # minute predictions (Path 1 names)
SMOOTH_COLS = tuple(P4.C.SMOOTH_COLS)                              # period predictions (Path 1 names)
CODE = {c: i for i, c in enumerate(C.CLASSES)}


class SoftBinPeriodScorer:
    """Period-level summed binary log loss for a FIXED minute frame (the validation sessions), built once.

    Wraps Path 1's P4.PeriodScorer: same layout, EWMA, end-minute rule and unlabelled-minute handling
    (unlabelled minutes feed the EWMA but are never scored), no class weights.
    """

    def __init__(self, dates: np.ndarray, pos: np.ndarray, y_minute: np.ndarray):
        self.inner = P4.PeriodScorer(dates, pos, y_minute, class_weight=None)

    @property
    def layout(self) -> P4.Layout:
        return self.inner.layout

    @property
    def n_periods(self) -> int:
        return self.inner.n_periods

    @property
    def y(self) -> np.ndarray:
        return self.inner.y

    def loss(self, minute_proba: np.ndarray) -> float:
        P = self.inner.period_proba(minute_proba)
        return float(SB.sum_binary_logloss(SB.one_hot(self.inner.y), P).mean())


def period_metric(scorer: SoftBinPeriodScorer, dval):
    """XGBoost custom_metric. With a custom objective XGBoost hands over the RAW scores, so softmax is applied here."""
    def metric(predt: np.ndarray, dmat) -> tuple[str, float]:
        if dmat is not dval:
            raise RuntimeError("the period metric is defined only for the validation sessions")
        z = np.asarray(predt, dtype=float).reshape(-1, len(C.CLASSES))
        if len(z) != scorer.layout.n:
            raise RuntimeError("validation prediction length differs from the scorer's minute frame")
        return G.ES_METRIC, scorer.loss(SB.softmax(z))
    return metric


def period_metrics(periods: pd.DataFrame) -> dict:
    """PRIMARY score: Path 1's period metrics + the summed binary log loss, one sample per scored period."""
    m = P4.period_metrics(periods, prob_cols=SMOOTH_COLS)
    s = P4.scored_periods(periods)
    y = s["actual_label"].map(CODE).to_numpy(dtype=int)
    P = s[list(SMOOTH_COLS)].to_numpy(dtype=float)
    m["period_sum_binary_log_loss"] = float(SB.sum_binary_logloss(SB.one_hot(y), P).mean())
    m["unit"] = "30-minute period, end-of-period smoothed 4-regime vector vs the end minute's Block 2 label"
    return m


def minute_metrics(y_minute: np.ndarray, proba: np.ndarray) -> dict:
    """Secondary diagnostic: every labelled minute, raw (unsmoothed) probabilities."""
    lab = np.asarray(y_minute) >= 0
    y, P = np.asarray(y_minute)[lab].astype(int), np.asarray(proba, dtype=float)[lab]
    m = E3.metrics(y, P.argmax(axis=1), P)
    m["sum_binary_log_loss"] = float(SB.sum_binary_logloss(SB.one_hot(y), P).mean())
    return m


def fold_line(fold_idx: int, test_range: str, m: dict) -> str:
    a, u = m["per_class"]["AMPLIFICATION"], m["per_class"]["UNCERTAIN"]
    return (f"fold {fold_idx} {test_range}  n={m['n_test']:6d}  periodSumBinLL={m['period_sum_binary_log_loss']:.4f}  "
            f"periodLL={m['period_log_loss']:.4f}  acc={m['accuracy']:.3f}  macroF1={m['macro_f1']:.3f}  |  "
            f"AMP P/R/F1={a['precision']:.2f}/{a['recall']:.2f}/{a['f1']:.2f}  "
            f"UNC P/R/F1={u['precision']:.2f}/{u['recall']:.2f}/{u['f1']:.2f}")
