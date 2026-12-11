"""Apply rolling smoothing and the original state rules to a variant's predictions.

Variant runners call apply_layer/aggregate_periods and explicitly write to their
own results folders. Legacy official-file convenience functions are unused.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from mlmodelpathsV2.rolling_core import config as C
from mlmodelpathsV2.rolling_core.machine import run_session
from mlmodelpathsV2.rolling_core.periods import aggregate_period_predictions, period_metrics, pos_of

KEY = ["Date", "stamp"]
# columns carried through for evaluation only - the machine never reads them.
# actual_label is Block 2's MINUTE label of that same minute.
LABEL_COLS = ["period", "actual_label", "label_reason", "no_trading", "predicted_label", "confidence", "fold"]


def assert_official(path: Path) -> None:
    """Refuse anything but the official Block 3 artefact."""
    text = str(path).replace("\\", "/")
    bad = [f for f in C.FORBIDDEN_SOURCES if f in text]
    if bad:
        raise RuntimeError(f"Block 4 may only read the official Block 3 model; refused: {bad}")
    if "output/block3/" not in text:
        raise RuntimeError(f"not the official Block 3 artefact: {path}")
    if not path.exists():
        raise FileNotFoundError(path)


def load_block3(path: Path = C.B3_PREDICTIONS) -> pd.DataFrame:
    assert_official(path)
    df = pd.read_parquet(path)
    missing = [c for c in C.PROB_COLS if c not in df.columns]
    if missing:
        raise RuntimeError(f"Block 3 predictions missing probability columns: {missing}")
    return df.sort_values(KEY, kind="mergesort").reset_index(drop=True)


def apply_layer(df: pd.DataFrame, th: dict, lam: float = C.SMOOTH_LAMBDA) -> pd.DataFrame:
    """Run the machine session by session, in chronological order.

    `th` is either one fold's fitted thresholds ({name: value}) or {fold: thresholds}, in which
    case every session is run with the thresholds of its own `fold` (fitted on that fold's
    validation sessions, before its test window). There is no default.
    """
    per_fold = not set(C.FITTED_THRESHOLDS) <= set(th)
    out = []
    for date, g in df.groupby("Date", sort=True):
        g = g.sort_values("stamp", kind="mergesort")
        if per_fold:
            folds = g["fold"].unique()
            if len(folds) != 1:
                raise RuntimeError(f"{date}: session spans folds {folds.tolist()}")
            th_s = th[int(folds[0])]
        else:
            th_s = th
        cols = run_session(g[list(C.PROB_COLS)].to_numpy(dtype=float), th_s, lam, pos=pos_of(g["stamp"]))
        part = g[KEY + [c for c in LABEL_COLS if c in g.columns]].copy()
        for name, values in cols.items():
            part[name] = values
        out.append(part)
    res = pd.concat(out, ignore_index=True)
    res["state_is_stable"] = res["state"].isin(C.STABLE)
    return res.sort_values(KEY, kind="mergesort").reset_index(drop=True)


def aggregate_periods(res: pd.DataFrame) -> pd.DataFrame:
    """B. one row per Date x 30-minute period: the END-OF-PERIOD smoothed vector (+ state).

    `res` is the minute-level output of apply_layer (A), which is left untouched.
    """
    per = aggregate_period_predictions(res, prob_cols=C.SMOOTH_COLS,
                                       truth_col="actual_label", state_col="state")
    if "fold" in res:
        fold = res.groupby("Date")["fold"].first()
        per.insert(0, "fold", per["Date"].map(fold).to_numpy())
    return per


def period_validation(periods: pd.DataFrame) -> dict:
    """Period-level metrics against Block 2's label at each period's end minute (evaluation only)."""
    return period_metrics(periods, prob_cols=C.SMOOTH_COLS, truth_col="actual_label")


def write(res: pd.DataFrame, out_dir: Path = C.OUT_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "states_all_folds.parquet"
    res.to_parquet(path, index=False)
    return path


def write_periods(periods: pd.DataFrame, out_dir: Path = C.OUT_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "periods_all_folds.parquet"
    periods.to_parquet(path, index=False)
    return path
