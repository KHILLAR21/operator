"""Block 4 - 30-minute period view of the smoothed Block 3 probabilities.

Pipeline (strictly causal):

    Block 3 minute probabilities p_t
        -> finite EWMA over the previous HISTORY_MINUTES plus current minute
           (same formula as machine.smooth; reset each Date; see smoothing.py)
        -> fixed 30-minute clock period  q = pos // PERIOD_MINUTES   (pos 0 = 09:15)
        -> period vector = p_bar at the period's END minute (pos = q*30 + 29)
        -> compared with Block 2's MINUTE regime label at that same END minute

Block 2 labels every minute (1-minute detection and confirmation), so the label may change
inside a period; the period sample is the end minute's prediction against the end minute's
label, both of which refer to the same moment.

The end-of-period vector reads only minutes <= the period end of the same session, so
no later minute and no other session can change it. It is NOT an average of the
period's minutes.

Period log loss (one term per scored period, never per minute):

    LL = - sum_i w_i * log( clip(P_i[y_i], eps, 1) ) / sum_i w_i       w_i = 1 unless weighted

Used by Block 3 for early stopping (`PeriodScorer`) and by Block 4 for its period
report (`aggregate_period_predictions`, `period_metrics`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.block1_slice.slice import stamps
from mlmodelpathsV2.rolling_core import config as C

if C.PERIOD_MINUTES != 30:
    raise RuntimeError("Block 4 PERIOD_MINUTES differs from Block 2's 30-minute buckets")

STAMPS = stamps()
POS = {s: i for i, s in enumerate(STAMPS)}
EPS = 1e-15


# ------------------------------------------------------------ clock periods ---
def pos_of(stamp: pd.Series | np.ndarray) -> np.ndarray:
    """Minute index on the 09:15..15:29 grid. An off-grid stamp is an error, not a guess."""
    s = pd.Series(np.asarray(stamp, dtype=object))
    pos = s.map(POS)
    if pos.isna().any():
        raise ValueError(f"stamps not on the 1-minute grid: {s[pos.isna()].unique()[:5].tolist()}")
    return pos.to_numpy(dtype=np.int64)


def period_of(pos: np.ndarray) -> np.ndarray:
    return np.asarray(pos, dtype=np.int64) // C.PERIOD_MINUTES


def period_end_pos(period: np.ndarray) -> np.ndarray:
    return np.minimum(np.asarray(period, dtype=np.int64) * C.PERIOD_MINUTES + C.PERIOD_MINUTES - 1,
                      len(STAMPS) - 1)


def period_bounds(period: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """'HH:MM' start and end of each period - identical to Block 2 classify.period_labels."""
    p = np.asarray(period, dtype=np.int64)
    start = np.array([STAMPS[i * C.PERIOD_MINUTES][:5] for i in p], dtype=object)
    end = np.array([STAMPS[i][:5] for i in period_end_pos(p)], dtype=object)
    return start, end


# ---------------------------------------------------------------- layout ---
class Layout:
    """Chronological session layout of a minute frame, computed once.

    Rows may arrive in any order; everything is computed on the (Date, pos) sort and
    mapped back. Within a session the EWMA uses only present observations inside
    the configured clock-minute window, exactly like machine.smooth with positions.
    """

    def __init__(self, dates: np.ndarray, pos: np.ndarray):
        dates = np.asarray(dates, dtype=object)
        pos = np.asarray(pos, dtype=np.int64)
        if len(dates) != len(pos):
            raise ValueError("dates and pos differ in length")
        frame = pd.DataFrame({"Date": dates, "pos": pos})
        if frame.duplicated().any():
            raise ValueError("duplicate Date+pos rows")
        self.order = np.lexsort((pos, dates))                  # sorted row -> original row
        d_sorted = dates[self.order]
        p_sorted = pos[self.order]
        self.positions = p_sorted
        new_sess = np.r_[True, d_sorted[1:] != d_sorted[:-1]] if len(pos) else np.array([], dtype=bool)
        self.sess = np.cumsum(new_sess) - 1
        starts = np.flatnonzero(new_sess)
        self.step = np.arange(len(pos)) - starts[self.sess]
        self.n_sess = int(new_sess.sum())
        self.max_len = int(self.step.max()) + 1 if len(pos) else 0
        self.n = len(pos)

        per = period_of(p_sorted)
        last_in_period = np.r_[(d_sorted[1:] != d_sorted[:-1]) | (per[1:] != per[:-1]), True] \
            if len(pos) else np.array([], dtype=bool)
        first_in_period = np.r_[True, (d_sorted[1:] != d_sorted[:-1]) | (per[1:] != per[:-1])] \
            if len(pos) else np.array([], dtype=bool)
        ends = np.flatnonzero(last_in_period)
        firsts = np.flatnonzero(first_in_period)
        start, end = period_bounds(per[ends])
        self.periods = pd.DataFrame({
            "Date": d_sorted[ends],
            "period": per[ends].astype(np.int16),
            "period_start": start,
            "period_end": end,
            "end_stamp": np.array([STAMPS[i] for i in p_sorted[ends]], dtype=object),
            "n_minutes": (ends - firsts + 1).astype(np.int16),
            "end_minute_present": p_sorted[ends] == period_end_pos(per[ends]),
        })
        self.period_end_row = self.order[ends]                   # original row of each period's end
        self.period_first_sorted = firsts
        self.period_last_sorted = ends


from .smoothing import smooth_sessions


def period_log_loss(y: np.ndarray, proba: np.ndarray, weight: np.ndarray | None = None,
                    eps: float = EPS) -> float:
    """Multiclass log loss over PERIODS (one term per period)."""
    y = np.asarray(y, dtype=np.int64)
    p = np.clip(np.asarray(proba, dtype=float), eps, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    terms = -np.log(p[np.arange(len(y)), y])
    if weight is None:
        return float(terms.mean())
    w = np.asarray(weight, dtype=float)
    return float((terms * w).sum() / w.sum())


# ------------------------------------------------------ period aggregation ---
def aggregate_period_predictions(minutes: pd.DataFrame,
                                 prob_cols: tuple[str, ...] = C.SMOOTH_COLS,
                                 truth_col: str | None = "actual_label",
                                 state_col: str | None = "state") -> pd.DataFrame:
    """One row per Date x 30-minute period from minute-level SMOOTHED probabilities.

    Columns: Date, period, period_start, period_end, end_stamp, n_minutes,
    end_minute_present, the smoothed vector at the period's end minute, predicted_regime
    (its argmax), confidence, state_at_end (Block 4 state at that minute, if present) and
    the Block 2 minute label at that same end minute (`actual_label`, if present).
    """
    lay = Layout(minutes["Date"].to_numpy(), pos_of(minutes["stamp"]))
    out = lay.periods.copy()
    end = lay.period_end_row
    P = minutes[list(prob_cols)].to_numpy(dtype=float)[end]
    for j, col in enumerate(prob_cols):
        out[col] = P[:, j]
    ok = ~np.isnan(P).any(axis=1)
    arg = np.where(ok, np.nan_to_num(P, nan=-1.0).argmax(axis=1), -1)
    out["predicted_regime"] = [C.CLASSES[i] if i >= 0 else None for i in arg]
    out["confidence"] = np.where(ok, np.nan_to_num(P, nan=0.0).max(axis=1), np.nan)
    if state_col and state_col in minutes:
        out["state_at_end"] = minutes[state_col].to_numpy(dtype=object)[end]
    if truth_col and truth_col in minutes:
        out["actual_label"] = minutes[truth_col].astype(object).to_numpy()[end]
    return out.reset_index(drop=True)


def scored_periods(periods: pd.DataFrame, truth_col: str = "actual_label") -> pd.DataFrame:
    """Periods that are validated: legal Block 2 class and (by default) end minute present."""
    keep = periods[truth_col].isin(C.CLASSES)
    if C.PERIOD_REQUIRE_END_MINUTE:
        keep &= periods["end_minute_present"].astype(bool)
    return periods[keep]


def period_metrics(periods: pd.DataFrame, prob_cols: tuple[str, ...] = C.SMOOTH_COLS,
                   truth_col: str = "actual_label") -> dict:
    """Log loss, accuracy, macro F1, per-class P/R/F1 and confusion, one sample per period."""
    from core.block3_model import evaluate as E3          # same metric definitions as Block 3

    s = scored_periods(periods, truth_col)
    y = s[truth_col].map({c: i for i, c in enumerate(C.CLASSES)}).to_numpy(dtype=int)
    proba = s[list(prob_cols)].to_numpy(dtype=float)
    m = E3.metrics(y, proba.argmax(axis=1), proba)
    m["n_periods"] = m["n_test"]
    m["period_log_loss"] = period_log_loss(y, proba)
    m["unit"] = "30-minute period, end-of-period smoothed probability vs the end minute's label"
    return m


class PeriodScorer:
    """Period-level log loss for a FIXED minute frame (e.g. Block 3's validation sessions).

    Built once from the frame's Date, pos and per-minute Block 2 label code (-1 =
    unlabelled). Each call takes minute probabilities in the same row order, smooths them
    causally per session, reads each period's end-minute vector and returns the period log
    loss against the label of that end minute (periods whose end minute is unlabelled are not
    scored). Minutes without a label still feed the EWMA (they are real, causal market
    minutes) but are never scored.
    """

    def __init__(self, dates: np.ndarray, pos: np.ndarray, y_minute: np.ndarray,
                 class_weight: dict[int, float] | None = None, lam: float = C.SMOOTH_LAMBDA):
        self.layout = Layout(dates, pos)
        self.lam = lam
        y_per = np.asarray(y_minute, dtype=np.int64)[self.layout.period_end_row]   # label AT the end minute
        keep = y_per >= 0
        if C.PERIOD_REQUIRE_END_MINUTE:
            keep &= self.layout.periods["end_minute_present"].to_numpy(dtype=bool)
        self.end_rows = self.layout.period_end_row[keep]
        self.y = y_per[keep]
        self.weight = (None if class_weight is None
                       else np.array([class_weight[int(v)] for v in self.y], dtype=float))
        if len(self.y) == 0:
            raise RuntimeError("no labelled 30-minute period to score")

    @property
    def n_periods(self) -> int:
        return int(len(self.y))

    def period_proba(self, minute_proba: np.ndarray) -> np.ndarray:
        return smooth_sessions(minute_proba, self.layout, self.lam)[self.end_rows]

    def log_loss(self, minute_proba: np.ndarray, weighted: bool = True) -> float:
        return period_log_loss(self.y, self.period_proba(minute_proba),
                               self.weight if weighted else None)
