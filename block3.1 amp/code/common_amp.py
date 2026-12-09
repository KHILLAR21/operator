"""Block 3.a2 - shared inputs, original-code wiring and the one-vs-rest binary target (a1 + balanced weights).  # A2 CHANGE

Block 3.a1 = Block 3.1 AMP run once per regime: 4 independent binary models, each <regime> = 1 and the other     # A1 CHANGE
three = 0 (set_positive), trained on the Block 2 V4 labels, no class weights.                                   # A1 CHANGE

Nothing is copied from the Operator project. Every input is read where it lives, and the original model code is
imported from where it lives, unchanged:

    Operator/core/block3_model, core/block4_state, core/block1_slice          folds, dataset, EWMA, periods
    Operator/mlmodel/output/block3_no_vega_all_strikes_2026-10-14/chain.py    chain layout + dense day matrix
    Operator/output/block3_no_vega_atm15_2026-10-15/atm15.py                  ATM +-15 layout + cache reader

The five loaders below are copied verbatim from the original's common.py
(mlmodel/output/block3_no_vega_all_strikes_2026-10-14/common.py); only the file locations are spelled out.
B2_FILE is the Block 2 V4 label file of the V4 retrain package (block2_V4 output with 2022-03-07 removed, as it
has no chain-cache file, and the 4 V4 helper columns removed).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True          # never write __pycache__ into the original folders

HERE = Path(__file__).resolve().parent                  # .../block3.1 amp/code
BASE = HERE.parent                                      # .../block3.1 amp
ROOT = BASE.parent / "Operator"                         # Operator project root

# ---------------------------------------------------------------- inputs (read only) ---
B1_FILE = ROOT / "output" / "block1" / "market_2021-07-01_2026-10-09.parquet"
B2_FILE = ROOT / "xgb_retrain_V4" / "data" / "block2" / "V4" / "minute_by_minute_2021-06-01_2026-10-09.parquet"
BASELINE = ROOT / "output" / "block3_no_vega_exp_2026-10-14"            # 33-feature list + fold plan reference
ATM15_DIR = ROOT / "output" / "block3_no_vega_atm15_2026-10-15"         # Path 1: atm15.py, atm15_cache/
CHAIN_DIR = ROOT / "mlmodel" / "output" / "block3_no_vega_all_strikes_2026-10-14"   # chain.py

# ---------------------------------------------------------------- outputs ---
RESULTS = BASE / "results_a2"           # <regime>/fold_01 .. fold_15 + pooled files; predictions_4regimes  # A2 CHANGE
EVALUATION = BASE / "evaluation_a2"     # <regime>/ pooled + per-fold evaluation                            # A2 CHANGE

# ---------------------------------------------------------------- settings ---
WINDOW = 20                             # Block 2 label window (unchanged)

# ---------------------------------------------------------------- binary target ---
POSITIVE = "AMPLIFICATION"              # y = 1
NEGATIVE = "NOT_AMP"                    # y = 0  (STICKY, SLOW_TREND, UNCERTAIN)
BIN_CLASSES = (NEGATIVE, POSITIVE)      # code 0, 1
OBJECTIVE = "binary:logistic"
ES_METRIC = "period_binary_logloss"     # early-stopping metric name reported by XGBoost

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))                       # `core` = Operator/core (as the original did)

import pandas as pd  # noqa: E402

from core.block3_model import config as C  # noqa: E402
from core.block3_model import dataset as D  # noqa: E402

REGIMES = tuple(C.CLASSES)              # the 4 one-vs-rest models, in Block 2 class order          # A1 CHANGE


def set_positive(regime: str) -> None:                                                            # A1 CHANGE
    """Select the regime the binary model learns: <regime> = 1, the other three = 0."""           # A1 CHANGE
    global POSITIVE, NEGATIVE, BIN_CLASSES                                                        # A1 CHANGE
    if regime not in REGIMES:                                                                     # A1 CHANGE
        raise ValueError(f"unknown regime {regime!r}; expected one of {REGIMES}")                 # A1 CHANGE
    POSITIVE, NEGATIVE = regime, f"NOT_{regime}"                                                  # A1 CHANGE
    BIN_CLASSES = (NEGATIVE, POSITIVE)                                                            # A1 CHANGE


def results_dir() -> Path:                                                                        # A1 CHANGE
    return RESULTS / POSITIVE.lower()                                                             # A1 CHANGE


def evaluation_dir() -> Path:                                                                     # A1 CHANGE
    return EVALUATION / POSITIVE.lower()                                                          # A1 CHANGE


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


# ------------------------------------------------------------- AMP / NOT-AMP encoding ---
def encode_amp(y: pd.Series) -> np.ndarray:
    """Eligible minutes only (one of the four Block 2 classes): AMPLIFICATION -> 1, the other three -> 0."""
    if not y.isin(C.CLASSES).all():
        raise RuntimeError("encode_amp got a minute outside the four Block 2 classes")
    return (y == POSITIVE).to_numpy(dtype=int)


def encode_amp_or_missing(y: pd.Series) -> np.ndarray:
    """1 / 0 as encode_amp, -1 for a minute with no legal Block 2 label (excluded, exactly as in Path 1)."""
    legal = y.isin(C.CLASSES).to_numpy()
    return np.where(legal, (y == POSITIVE).to_numpy(dtype=int), -1)


def two_col(p_amp: np.ndarray) -> np.ndarray:
    """P(AMP) -> [P(NOT_AMP), P(AMP)], the vector form the original Block 4 EWMA / period code works on."""
    p = np.asarray(p_amp, dtype=float).reshape(-1)
    return np.column_stack([1.0 - p, p])
