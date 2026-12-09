"""Block 3.a1 - validation smoothing, 30-minute period aggregation and metrics for each binary regime model.  # A1 CHANGE
(Text below says AMP / P(AMP): in block3.a1 read it as the current regime, common_amp.POSITIVE.)            # A1 CHANGE

The smoothing and the period rule are the original Block 4 / Block 3 ones (core/block4_state/periods.py), applied
to the two-column vector [P(NOT_AMP), P(AMP)]:

    minute P(AMP) -> causal EWMA per session (lambda 0.25, reset each Date)
                  -> value at each 30-minute clock period's END minute
                  -> compared with the AMP / NOT-AMP code of the Block 2 label at that same end minute

A period is scored only if its end minute is present and carries one of the four Block 2 classes (as in Path 1).
For two columns the EWMA of P(NOT_AMP) and P(AMP) still sums to 1, so the renormalisation in smooth_sessions
changes nothing, and the original period log loss (clip at 1e-15, one term per period, unweighted) is exactly
the binary log loss  -[y ln p + (1 - y) ln(1 - p)].
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,
                             precision_recall_fscore_support)

import common_amp as G
from core.block3_model import config as C
from core.block4_state import config as C4
from core.block4_state import periods as P4

LABELS = [0, 1]


class AmpPeriodScorer:
    """Period-level binary log loss for a FIXED minute frame (the validation sessions), built once.

    Wraps the original P4.PeriodScorer: same layout, same end-minute rule, same unlabelled-minute handling
    (unlabelled minutes feed the EWMA but are never scored), no class weights.
    """

    def __init__(self, dates: np.ndarray, pos: np.ndarray, y_amp_minute: np.ndarray):
        self.inner = P4.PeriodScorer(dates, pos, y_amp_minute, class_weight=None)

    @property
    def layout(self) -> P4.Layout:
        return self.inner.layout

    @property
    def n_periods(self) -> int:
        return self.inner.n_periods

    @property
    def y(self) -> np.ndarray:
        return self.inner.y

    def log_loss(self, p_amp_minute: np.ndarray) -> float:
        return self.inner.log_loss(G.two_col(p_amp_minute), weighted=False)


def period_metric(scorer: AmpPeriodScorer, dval):
    """XGBoost custom_metric: period binary log loss of the validation DMatrix (binary:logistic hands over P(AMP))."""
    def metric(predt: np.ndarray, dmat) -> tuple[str, float]:
        if dmat is not dval:
            raise RuntimeError("the period metric is defined only for the validation sessions")
        p = np.asarray(predt, dtype=float).reshape(-1)
        if len(p) != scorer.layout.n:
            raise RuntimeError("validation prediction length differs from the scorer's minute frame")
        return G.ES_METRIC, scorer.log_loss(p)
    return metric


def period_frame(minutes: pd.DataFrame, p_amp: np.ndarray) -> pd.DataFrame:
    """Session minutes -> causal EWMA -> one end-of-period row per Date x 30-minute period (every period)."""
    lay = P4.Layout(minutes["Date"].to_numpy(), minutes["pos"].to_numpy())
    sm = P4.smooth_sessions(G.two_col(p_amp), lay)[:, 1]
    end = lay.period_end_row
    out = lay.periods.copy()
    out["smooth_prob_pos"] = sm[end]                                                  # A1 CHANGE
    pred = G.two_col(sm[end]).argmax(axis=1)                 # argmax of [P(NOT_AMP), P(AMP)], as Path 1
    out["predicted_label"] = [G.BIN_CLASSES[i] for i in pred]
    out["actual_label"] = minutes[C.TARGET].astype(object).to_numpy()[end]        # 4-class Block 2 label
    out["y_true"] = G.encode_amp_or_missing(minutes[C.TARGET])[end]               # 1 / 0 / -1
    out["y_pred"] = pred
    return out.reset_index(drop=True)


def scored_periods(periods: pd.DataFrame) -> pd.DataFrame:
    keep = periods["y_true"].to_numpy() >= 0
    if C4.PERIOD_REQUIRE_END_MINUTE:
        keep &= periods["end_minute_present"].astype(bool).to_numpy()
    return periods[keep]


def metrics(y: np.ndarray, p_amp: np.ndarray) -> dict:
    """Binary metrics; the predicted class is the argmax of [P(NOT_AMP), P(AMP)] (P(AMP) > 0.5)."""
    y = np.asarray(y, dtype=int)
    proba = G.two_col(p_amp)
    pred = proba.argmax(axis=1)
    p, r, f1, support = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
    per_class = {
        G.BIN_CLASSES[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]),
                           "support": int(support[i]), "share_of_test": float(support[i] / max(len(y), 1)),
                           "predicted": int((pred == i).sum())}
        for i in LABELS
    }
    return {
        "n_test": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, labels=LABELS, average="weighted", zero_division=0)),
        "log_loss": float(log_loss(y, proba, labels=LABELS)),
        "brier": float(((proba[:, 1] - y) ** 2).mean()),
        "per_class": per_class,
        "confusion": confusion_matrix(y, pred, labels=LABELS).tolist(),
        "confusion_layout": f"rows = true [{G.NEGATIVE}, {G.POSITIVE}], columns = predicted [{G.NEGATIVE}, {G.POSITIVE}]",  # A1 CHANGE
    }


def period_metrics(periods: pd.DataFrame) -> dict:
    """PRIMARY score: one sample per scored period, end-of-period smoothed P(AMP) vs the end minute's label."""
    s = scored_periods(periods)
    y = s["y_true"].to_numpy(dtype=int)
    p = s["smooth_prob_pos"].to_numpy(dtype=float)                                    # A1 CHANGE
    m = metrics(y, p)
    m["n_periods"] = m["n_test"]
    m["period_log_loss"] = P4.period_log_loss(y, G.two_col(p))
    m["unit"] = (f"30-minute period, end-of-period smoothed P({G.POSITIVE}) vs the end minute's "  # A1 CHANGE
                 f"{G.POSITIVE} / {G.NEGATIVE} label")                                              # A1 CHANGE
    return m


def minute_metrics(y_minute: np.ndarray, p_amp: np.ndarray) -> dict:
    """Secondary diagnostic: every labelled minute, raw (unsmoothed) P(AMP)."""
    lab = np.asarray(y_minute) >= 0
    return metrics(np.asarray(y_minute)[lab], np.asarray(p_amp)[lab])


def fold_line(fold_idx: int, test_range: str, m: dict) -> str:
    a = m["per_class"][G.POSITIVE]
    return (f"fold {fold_idx} {test_range}  n={m['n_test']:6d}  periodLL={m['period_log_loss']:.4f}  "
            f"acc={m['accuracy']:.3f}  macroF1={m['macro_f1']:.3f}  brier={m['brier']:.4f}  |  "
            f"{G.POSITIVE} P/R/F1={a['precision']:.2f}/{a['recall']:.2f}/{a['f1']:.2f}  "  # A1 CHANGE
            f"{G.POSITIVE} share={a['share_of_test']:.3f}")                                # A1 CHANGE
