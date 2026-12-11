"""N-minute scoring periods (15 / 10 / 5) - the only change the children make to their parent.

The parents score the model once per fixed 30-minute clock period: minute probabilities -> the parent's own
smoother (core full-session EWMA, or rolling_core's 60 / 30-minute window) -> the smoothed vector at the
period's LAST minute -> compared with Block 2's label at that same minute -> one log-loss term per period.
The children do exactly the same with N-minute periods:

    period q   = pos // N                          (pos 0 = 09:15)
    end minute = min(q*N + N - 1, 374)             (the last period of a day can be shorter: 10 min -> 15:25-15:29)

Every function below is the parent's code (core/block4_state/periods.py Layout / PeriodScorer /
aggregate_period_predictions, core/block3_model/train.py period_frame, core/block4_state/run.py
aggregate_periods) with the period length as a parameter. Nothing in core/ or rolling_core/ is modified, so
Block 4's threshold fit and state machine keep reading core's 30-minute layout (reference incumbent = 30 min).
Preflight (checks.py) proves that N = 30 reproduces the parent's own functions exactly.

`P4` is always the parent's own periods module (core.block4_state.periods or mlmodelpathsV2.rolling_core.periods),
so the smoothing is always the parent's.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ALLOWED_MINUTES = (30, 15, 10, 5)


def _check_minutes(minutes: int) -> int:
    if minutes not in ALLOWED_MINUTES:
        raise ValueError(f"scoring period must be one of {ALLOWED_MINUTES} minutes, got {minutes}")
    return int(minutes)


class PeriodGrid:
    """The N-minute clock periods of a minute frame: core Layout's period table and period_end_row, for N minutes.

    Rows may arrive in any order; everything is computed on the (Date, pos) sort and mapped back, exactly as
    core Layout does. `period_end_row` = original row of each period's last present minute.
    """

    def __init__(self, dates: np.ndarray, pos: np.ndarray, minutes: int, stamps: list[str]):
        n_min = _check_minutes(minutes)
        dates = np.asarray(dates, dtype=object)
        pos = np.asarray(pos, dtype=np.int64)
        if len(dates) != len(pos):
            raise ValueError("dates and pos differ in length")
        if pd.DataFrame({"Date": dates, "pos": pos}).duplicated().any():
            raise ValueError("duplicate Date+pos rows")
        grid = len(stamps)
        order = np.lexsort((pos, dates))
        d_sorted = dates[order]
        p_sorted = pos[order]
        per = p_sorted // n_min
        if len(pos):
            change = (d_sorted[1:] != d_sorted[:-1]) | (per[1:] != per[:-1])
            last_in_period = np.r_[change, True]
            first_in_period = np.r_[True, change]
        else:
            last_in_period = first_in_period = np.array([], dtype=bool)
        ends = np.flatnonzero(last_in_period)
        firsts = np.flatnonzero(first_in_period)
        q = per[ends]
        end_pos = np.minimum(q * n_min + n_min - 1, grid - 1)
        self.minutes = n_min
        self.periods = pd.DataFrame({
            "Date": d_sorted[ends],
            "period": q.astype(np.int16),
            "period_start": np.array([stamps[i * n_min][:5] for i in q], dtype=object),
            "period_end": np.array([stamps[i][:5] for i in end_pos], dtype=object),
            "end_stamp": np.array([stamps[i] for i in p_sorted[ends]], dtype=object),
            "n_minutes": (ends - firsts + 1).astype(np.int16),
            "end_minute_present": p_sorted[ends] == end_pos,
        })
        self.period_end_row = order[ends]


class FamilyScorer:
    """Early-stopping scores of one validation frame, for several period lengths at once.

    The parent's PeriodScorer.log_loss(proba, weighted=False), computed for every requested period length:
    the minute probabilities are smoothed ONCE with the parent's smoother (parent's Layout + smooth_sessions),
    then each period length reads its own end minutes. Periods whose end minute is unlabelled (or absent) are not
    scored, exactly as in the parent. `metrics` = {xgboost metric name: minutes}.
    """

    def __init__(self, P4, dates: np.ndarray, pos: np.ndarray, y_minute: np.ndarray, metrics: dict[str, int]):
        self.P4 = P4
        self.layout = P4.Layout(dates, pos)              # the parent's own layout: input of the parent's smoother
        self.lam = P4.C.SMOOTH_LAMBDA
        self.k = len(P4.C.CLASSES)
        y = np.asarray(y_minute, dtype=np.int64)
        self.targets: dict[str, tuple[int, np.ndarray, np.ndarray]] = {}
        for name, minutes in metrics.items():
            g = PeriodGrid(dates, pos, minutes, P4.STAMPS)
            y_per = y[g.period_end_row]                  # label AT the end minute
            keep = y_per >= 0
            if P4.C.PERIOD_REQUIRE_END_MINUTE:
                keep &= g.periods["end_minute_present"].to_numpy(dtype=bool)
            if not keep.any():
                raise RuntimeError(f"no labelled {minutes}-minute period to score")
            self.targets[name] = (int(minutes), g.period_end_row[keep], y_per[keep])

    def n_periods(self, name: str) -> int:
        return int(len(self.targets[name][2]))

    def log_losses(self, minute_proba: np.ndarray) -> list[tuple[str, float]]:
        sm = self.P4.smooth_sessions(minute_proba, self.layout, self.lam)
        return [(name, self.P4.period_log_loss(y, sm[rows])) for name, (_, rows, y) in self.targets.items()]

    def metric(self, dval):
        """XGBoost custom_metric for the validation DMatrix: one (name, value) per period length."""
        def metric(predt: np.ndarray, dmat) -> list[tuple[str, float]]:
            if dmat is not dval:
                raise RuntimeError("the period metric is defined only for the validation sessions")
            proba = np.asarray(predt, dtype=float).reshape(self.layout.n, self.k)
            return self.log_losses(proba)
        return metric


def aggregate(P4, minutes_df: pd.DataFrame, minutes: int, prob_cols: tuple[str, ...] | None = None,
              truth_col: str | None = "actual_label", state_col: str | None = "state") -> pd.DataFrame:
    """core aggregate_period_predictions for N-minute periods (one row per Date x N-minute period)."""
    prob_cols = tuple(P4.C.SMOOTH_COLS if prob_cols is None else prob_cols)
    g = PeriodGrid(minutes_df["Date"].to_numpy(), P4.pos_of(minutes_df["stamp"]), minutes, P4.STAMPS)
    out = g.periods.copy()
    end = g.period_end_row
    P = minutes_df[list(prob_cols)].to_numpy(dtype=float)[end]
    for j, col in enumerate(prob_cols):
        out[col] = P[:, j]
    ok = ~np.isnan(P).any(axis=1)
    arg = np.where(ok, np.nan_to_num(P, nan=-1.0).argmax(axis=1), -1)
    out["predicted_regime"] = [P4.C.CLASSES[i] if i >= 0 else None for i in arg]
    out["confidence"] = np.where(ok, np.nan_to_num(P, nan=0.0).max(axis=1), np.nan)
    if state_col and state_col in minutes_df:
        out["state_at_end"] = minutes_df[state_col].to_numpy(dtype=object)[end]
    if truth_col and truth_col in minutes_df:
        out["actual_label"] = minutes_df[truth_col].astype(object).to_numpy()[end]
    return out.reset_index(drop=True)


def aggregate_states(P4, states: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Block 4 run.aggregate_periods for N-minute periods: the end-of-period smoothed vector (+ state) of the
    minute-level state stream, with the fold column in front. Adds `period_minutes`."""
    per = aggregate(P4, states, minutes, prob_cols=P4.C.SMOOTH_COLS, truth_col="actual_label", state_col="state")
    if "fold" in states:
        fold = states.groupby("Date")["fold"].first()
        per.insert(0, "fold", per["Date"].map(fold).to_numpy())
    per["period_minutes"] = np.int16(minutes)
    return per


def period_frame(P4, frame: pd.DataFrame, proba: np.ndarray, minutes: int, target_col: str) -> pd.DataFrame:
    """Block 3 train.period_frame for N-minute periods: session minutes -> the parent's smoother -> one
    end-of-period row per N-minute period (no states). Adds `period_minutes`."""
    lay = P4.Layout(frame["Date"].to_numpy(), frame["pos"].to_numpy())
    sm = P4.smooth_sessions(proba, lay)
    m = frame[["Date", "stamp"]].reset_index(drop=True).copy()
    m["actual_label"] = frame[target_col].astype(object).to_numpy()
    for j, col in enumerate(P4.C.SMOOTH_COLS):
        m[col] = sm[:, j]
    per = aggregate(P4, m, minutes, prob_cols=P4.C.SMOOTH_COLS, truth_col="actual_label", state_col=None)
    per["period_minutes"] = np.int16(minutes)
    return per


def period_metrics(P4, periods: pd.DataFrame, minutes: int) -> dict:
    """The parent's period_metrics (same definitions, one sample per period) on an N-minute period table."""
    m = P4.period_metrics(periods)
    m["unit"] = f"{minutes}-minute period, end-of-period smoothed probability vs the end minute's label"
    m["period_minutes"] = int(minutes)
    return m
