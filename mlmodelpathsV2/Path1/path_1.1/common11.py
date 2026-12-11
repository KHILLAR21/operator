"""Path 1.1 - shared inputs and code wiring.

Path 1.1 = the original ATM +-15 XGBoost run (Path 1:
output/block3_no_vega_atm15_2026-10-15/run_atm15.py) with ONE model change:

    training weight of a minute = Path 1 class weight x time weight
    time weight = 0.5 ** (age / 250), age = trading days before the fold's last training (fit) day,
                  scaled to an average of 1 over the fold's training days

Validation (last 20% of the training window, unweighted scoring), early stopping, Block 4 thresholds,
embargo and test windows are exactly Path 1's.

Nothing is copied into this folder. Every input is read where it lives in the Operator project, and the
original model code is imported from where it lives, unchanged:

    core/block3_model, core/block4_state, core/block1_slice                    model, Block 4, time grid
    mlmodel/output/block3_no_vega_all_strikes_2026-10-14/chain.py              chain layout + dense day matrix
    output/block3_no_vega_atm15_2026-10-15/atm15.py                            ATM +-15 layout + cache reader

The five loaders below are copied verbatim from the original's common.py
(mlmodel/output/block3_no_vega_all_strikes_2026-10-14/common.py); only the file locations are spelled out,
because the original located them from its own folder position.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True          # never write __pycache__ into the original folders

HERE = Path(__file__).resolve().parent                  # .../Operator/mlmodelpathsV2/path_1.1
ROOT = HERE.parents[2]                                  # .../Operator (project root)

# ---------------------------------------------------------------- inputs (read only) ---
B1_FILE = ROOT / "output" / "block1" / "market_2021-07-01_2026-10-09.parquet"
B2_FILE = (ROOT / "output" / "block2_no_vega_exp_slowmove_2026-10-14"
           / "minute_by_minute_2021-06-01_2026-10-09.parquet")
BASELINE = ROOT / "output" / "block3_no_vega_exp_2026-10-14"            # 33-feature list + fold plan reference
ATM15_DIR = ROOT / "output" / "block3_no_vega_atm15_2026-10-15"         # Path 1: atm15.py, atm15_cache/, fold_*/
CHAIN_DIR = ROOT / "mlmodel" / "output" / "block3_no_vega_all_strikes_2026-10-14"   # chain.py
CORE_DIR = ROOT / "core"

# ---------------------------------------------------------------- outputs ---
OUT = HERE / "results"                                  # fold_01 .. fold_15, pooled files, comparison

# ---------------------------------------------------------------- settings ---
WINDOW = 20                       # Block 2 label window (unchanged)
HALF_LIFE_DAYS = 250              # PATH 1.1 CHANGE: the only model change (time-weight half-life, trading days)
BATCH_DAYS = 10                   # days per DataIter batch (unchanged: Path 1 default)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from mlmodelpathsV2.v2_core import settings as S  # noqa: E402  V2: fixed counts and versions
WORKERS = S.WORKERS               # V2: fixed (v2_core/settings.py), not a command-line option
THREADS = S.THREADS               # V2: fixed (v2_core/settings.py), not a command-line option
PINNED = S.PINNED
PYTHON = S.PYTHON

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))                       # `core` = Operator/core (as the original did)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from core.block3_model import config as C  # noqa: E402
from core.block3_model import dataset as D  # noqa: E402


def _load(name: str, path: Path):
    """Import an original module from its own file, under its original name."""
    if name in sys.modules:
        return sys.modules[name]
    if not path.exists():
        raise FileNotFoundError(f"original code not found: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CH = _load("chain", CHAIN_DIR / "chain.py")     # loaded first, so atm15's own `import chain` gets this module
A = _load("atm15", ATM15_DIR / "atm15.py")       # A.CACHE = output/block3_no_vega_atm15_2026-10-15/atm15_cache


# ------------------------------------------------- loaders: verbatim from the original common.py ---
def market_frame(columns: list[str] | None = None) -> pd.DataFrame:
    df = pd.read_parquet(B1_FILE, columns=columns)
    if df.duplicated(subset=D.KEY).any():
        raise RuntimeError(f"{B1_FILE.name}: duplicate Date+stamp rows")
    return df.sort_values(D.KEY, kind="mergesort").reset_index(drop=True)


def load_block2_labels() -> pd.DataFrame:
    df = pd.read_parquet(B2_FILE, columns=["Date", "stamp", "regime", "minute_status_30", "reason"])
    if not df["stamp"].str.fullmatch(r"\d{2}:\d{2}").all():
        raise RuntimeError(f"{B2_FILE.name}: unexpected stamp format")
    df["stamp"] = df["stamp"] + ":00"                       # Block 2 writes HH:MM, Block 1 HH:MM:SS
    df = df.rename(columns={"regime": "regime_label", "minute_status_30": "label_status", "reason": "label_reason"})
    for c in ("regime_label", "label_reason", "label_status"):
        df[c] = df[c].astype(object).where(df[c].notna(), None)
    df["label_window"] = WINDOW
    if df.duplicated(subset=D.KEY).any():
        raise RuntimeError(f"{B2_FILE.name}: more than one label row for a Date x stamp")
    return df


def matched_dates() -> list[str]:
    b1 = set(pd.read_parquet(B1_FILE, columns=["Date"])["Date"])
    b2 = set(pd.read_parquet(B2_FILE, columns=["Date"])["Date"])
    return sorted(b1 & b2)


def patch_core() -> None:
    C.LABEL_WINDOW = WINDOW


def baseline_features() -> list[str]:
    """The baseline's 33 manifest features (identical in every baseline fold)."""
    sets = {tuple(json.loads(p.read_text())["included"]) for p in sorted(BASELINE.glob("fold_*/feature_manifest.json"))}
    if len(sets) != 1:
        raise RuntimeError("baseline folds disagree on the feature list")
    return list(sets.pop())


# ------------------------------------------------- PATH 1.1 CHANGE: time weights ---
def time_weights(fit_dates: list[str], half_life: float = HALF_LIFE_DAYS) -> dict[str, float]:
    """Time weight of every training (fit) day: 0.5 ** (age / half_life), age = trading days before the last fit
    day (newest day = 0), scaled to an average of 1 over the fit days. Every fit day has exactly 375 minutes
    (train_fold refuses any other day), so this is also an average of 1 over the fit minutes."""
    dates = list(fit_dates)
    if dates != sorted(dates) or len(set(dates)) != len(dates):
        raise RuntimeError("fit dates must be unique and in date order")
    age = np.arange(len(dates) - 1, -1, -1, dtype=float)
    w = 0.5 ** (age / half_life)
    return dict(zip(dates, w / w.mean()))


def time_weight_summary(fit_dates: list[str], half_life: float = HALF_LIFE_DAYS) -> dict:
    """What the time weights do in one fold: newest / oldest weight, effective days, weight share by year."""
    tw = time_weights(fit_dates, half_life)
    s = pd.Series(tw)
    raw = 0.5 ** (np.arange(len(s) - 1, -1, -1, dtype=float) / half_life)
    share = (s.groupby(s.index.str[:4]).sum() / s.sum() * 100).round(1)
    return {"half_life_days": half_life, "fit_days": len(s), "mean": round(float(s.mean()), 6),
            "newest_weight": round(float(s.iloc[-1]), 4), "oldest_weight": round(float(s.iloc[0]), 4),
            "newest_over_oldest": round(float(s.iloc[-1] / s.iloc[0]), 2),
            "effective_days": round(float(raw.sum()), 1), "weight_share_pct_by_year": share.to_dict()}
