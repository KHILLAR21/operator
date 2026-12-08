"""Block 3 - dataset assembly: Block 1 minute features + Block 2 MINUTE regime labels.

Block 1 output (`output/block1/market_*.parquet`) is causal by construction.
Block 2 (C.B2_FILE = output/block2_no_vega_exp_slowmove_2026-10-14/minute_by_minute_*.parquet, the
final no-Vega output) carries ONE regime label per Date x minute, 20D reference only. Columns read:
regime, minute_status_30, reason (-> regime_label, label_status, label_reason).

Minute -> label: joined one-to-one on (Date, stamp), so every training minute carries its
OWN minute's label. pos = index of the stamp on the 09:15..15:29 grid and period = pos // 30
are added for the period-level validation and test scores, which compare each 30-minute
clock period's end-of-period smoothed vector with the label of that end minute
(core/block4_state/periods.py). `join` keeps every Block 1 minute of the requested dates
(unlabelled minutes get a missing label) so Block 4's EWMA can run over the complete
session without gaps.

Block 2 labels come from rolling references that read only the trading days before
each labelled day, so a training day's target can never depend on a test-period
distribution. There is no per-fold threshold refit.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from core.block3_model import config as C
from core.block4_state.periods import period_of, pos_of

KEY = ["Date", "stamp"]
B2_WINDOW = 20                                   # the final Block 2 file holds the 20D labels only
B2_COLUMNS = ["Date", "stamp", "regime", "minute_status_30", "reason"]
RENAME = {"regime": "regime_label", "minute_status_30": "label_status", "reason": "label_reason"}


def _read_dir(folder: Path, prefix: str) -> pd.DataFrame:
    """All <prefix>_*.parquet in the folder, oldest file first so the NEWEST wins.

    Date ranges overlap (earlier experiments wrote narrower files), and an older
    file can predate an upstream fix. Ordering by modification time and keeping
    the last duplicate means the most recently built rows are the ones used.
    """
    files = sorted(folder.glob(f"{prefix}_*.parquet"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"no {prefix}_*.parquet in {folder}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.drop_duplicates(subset=KEY, keep="last")


def load_block1(dates: list[str] | None = None) -> pd.DataFrame:
    df = _read_dir(C.B1_DIR, "market")
    return df[df["Date"].isin(dates)].copy() if dates is not None else df


def block2_label_file(window: int | None = None) -> Path:
    """The final Block 2 label file (C.B2_FILE). Only the 20D window exists."""
    window = C.LABEL_WINDOW if window is None else window
    if window != B2_WINDOW:
        raise ValueError(f"the final Block 2 file has {B2_WINDOW}D labels only, not {window}D")
    if not C.B2_FILE.exists():
        raise FileNotFoundError(C.B2_FILE)
    return C.B2_FILE


def load_block2_labels(dates: list[str] | None = None, window: int | None = None) -> pd.DataFrame:
    """Block 2's MINUTE labels, one row per Date x stamp: regime_label, label_status, label_reason."""
    window = C.LABEL_WINDOW if window is None else window
    f = block2_label_file(window)
    df = pd.read_parquet(f, columns=B2_COLUMNS)
    if not df["stamp"].str.fullmatch(r"\d{2}:\d{2}").all():
        raise RuntimeError(f"{f.name}: unexpected stamp format")
    df["stamp"] = df["stamp"] + ":00"                       # Block 2 writes HH:MM, Block 1 HH:MM:SS
    df = df.rename(columns=RENAME)
    for c in ("regime_label", "label_reason", "label_status"):
        df[c] = df[c].astype(object).where(df[c].notna(), None)
    df["label_window"] = window
    if df.duplicated(subset=KEY).any():
        raise RuntimeError(f"{f.name}: more than one {window}D label row for a Date x stamp")
    return df[df["Date"].isin(dates)].reset_index(drop=True) if dates is not None else df


def label_dates(labels: pd.DataFrame, dates: list[str]) -> pd.DataFrame:
    return labels[labels["Date"].isin(dates)].copy()


def add_period(b1: pd.DataFrame) -> pd.DataFrame:
    """pos on the 1-minute grid and the 30-minute clock period of every Block 1 minute."""
    out = b1.copy()
    out["pos"] = pos_of(out["stamp"])
    out["period"] = period_of(out["pos"])
    return out


def join(b1: pd.DataFrame, labelled: pd.DataFrame) -> pd.DataFrame:
    """Every Block 1 minute of `labelled`'s dates, with its OWN minute's label (missing if none).

    One minute -> one label row, matched on (Date, stamp). Block 1 wins any column name clash.
    """
    keep = KEY + ["label_status", "label_window", "regime_label", "label_reason"]
    extra = [c for c in ("no_trading",) if c in labelled]
    right = labelled[keep + extra].copy()
    left = add_period(b1[b1["Date"].isin(set(labelled["Date"]))])
    out = left.merge(right, on=KEY, how="left", validate="one_to_one", suffixes=("", "_b2"))
    out = out.drop(columns=[c for c in out.columns if c.endswith("_b2")])
    return out.sort_values(KEY, kind="mergesort").reset_index(drop=True)


def metric_columns_dropped(window: int | None = None) -> dict[str, str]:
    """Block 2 columns that never reach the feature frame (only the label columns are read).

    Defence in depth: the loader reads label columns only and the join whitelists
    them, so future-path metrics, percentiles and bands never reach X; the manifest
    blacklist is a second independent guard. This records them for the audit report.
    """
    names = pq.read_schema(block2_label_file(window)).names
    return {c: "future" for c in names if c not in (*KEY, "pos")}


def eligible(df: pd.DataFrame) -> pd.DataFrame:
    """Only rows Block 2 actually labelled. Missing targets are never turned into a class."""
    return df[df["regime_label"].notna() & df["regime_label"].isin(C.CLASSES)].copy()


def encode(y: pd.Series) -> np.ndarray:
    idx = {c: i for i, c in enumerate(C.CLASSES)}
    return y.map(idx).to_numpy(dtype=int)


def encode_or_missing(y: pd.Series) -> np.ndarray:
    """Class code, or -1 for a minute whose period has no legal Block 2 label."""
    idx = {c: i for i, c in enumerate(C.CLASSES)}
    return y.map(idx).fillna(-1).to_numpy(dtype=int)


def sanity_checks(train: pd.DataFrame, test: pd.DataFrame, feats: list[str]) -> list[str]:
    """Hard checks run before every fold. Returns the list of checks that passed."""
    done = []

    for name, part in (("train", train), ("test", test)):
        if part.duplicated(subset=KEY).any():
            raise RuntimeError(f"{name}: duplicate Date+stamp rows")
        if part["regime_label"].isna().any():
            raise RuntimeError(f"{name}: missing target after eligibility filter")
        illegal = set(part["regime_label"].unique()) - set(C.CLASSES)
        if illegal:
            raise RuntimeError(f"{name}: illegal target classes {illegal}")
    done.append("no duplicate Date+stamp, no missing target, only the four legal classes "
                "(no TRANSITION, no STRICT_UNCERTAIN)")

    if set(feats) & set(C.TARGET_EXACT):
        raise RuntimeError("target column present in X")
    done.append("no target column in X")

    missing = [c for c in feats if c not in test.columns]
    if missing:
        raise RuntimeError(f"features present in train but absent in test: {missing}")
    if list(train[feats].columns) != list(test[feats].columns):
        raise RuntimeError("feature order differs between train and test")
    done.append("feature schemas identical between train and test")

    non_numeric = [c for c in feats if not pd.api.types.is_numeric_dtype(train[c])]
    if non_numeric:
        raise RuntimeError(f"non-numeric features in X: {non_numeric}")
    done.append("all X columns numeric")

    allnan = [c for c in feats if train[c].isna().all()]
    if allnan:
        raise RuntimeError(f"features that are 100% missing in train: {allnan}")
    const = [c for c in feats if train[c].nunique(dropna=True) <= 1]
    if const:
        raise RuntimeError(f"constant features in train: {const}")
    done.append("no all-missing and no constant feature")

    if train["Date"].max() >= test["Date"].min():
        raise RuntimeError("train dates do not precede test dates")
    done.append("train dates strictly precede test dates")
    return done
