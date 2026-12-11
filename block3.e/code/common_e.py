"""Block 3.e - shared inputs, settings and wiring.

V3 CHANGE (period): v3.e2c.133 - v3.e2c.13 with the log loss over 10-minute periods (early stopping and reports, 30-minute report kept; smoother: 30-minute rolling (Path 1.13)); training unchanged.

V3 CHANGE (smoother): v3.e2c.13 - block3.e2c with Path 1.13's 30-minute rolling smoother (early-stopping score and reports); training unchanged.

E2B CHANGE: block3.e2b = block3.e1b with rounds picked by early stopping (ES_LAST_DAY; lines marked "E2B CHANGE").
E2C CHANGE: block3.e2c = block3.e2b + time weights (HALF_LIFE_DAYS, time_weights; lines marked "E2C CHANGE").

Block 3.e is Path 1's XGBoost regime model (4 regimes, multi:softprob, Path 1 params and class weights,
33 market + ATM +-15 chain features) trained as ONE model that walks forward through time:

    fold 1   learn the first 4 calendar months (all of it, no validation tail)
             validation: 30 trading days, one day at a time (predict the day, then learn it)
             test:       next 30 trading days, predict only (no embargo anywhere)
    fold k+1 keep the trees, learn fold k's 30 test days, then 30 validation days + 30 test days as above

Nothing is copied from the Operator project. Every input is read where it lives, and the original model code is
imported from where it lives, unchanged:

    Operator/core/block3_model, core/block4_state (period scoring only)     dataset, weights, period log loss
    Operator/mlmodel/output/block3_no_vega_all_strikes_2026-10-14/chain.py    chain layout + dense day matrix
    Operator/output/block3_no_vega_atm15_2026-10-15/atm15.py                  ATM +-15 layout + cache reader

The loaders below are copied verbatim from block3.b2's common_amp.py (themselves verbatim from the original
common.py); only the file locations are spelled out. B2_FILE is the Block 2 V4 label file.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True          # never write __pycache__ into the original folders

HERE = Path(__file__).resolve().parent                  # .../block3.e/code
BASE = HERE.parent                                      # .../block3.e
ROOT = BASE.parent / "Operator"                         # Operator project root

# ---------------------------------------------------------------- inputs (read only) ---
B1_FILE = ROOT / "output" / "block1" / "market_2021-07-01_2026-10-09.parquet"
B2_FILE = ROOT / "xgb_retrain_V4" / "data" / "block2" / "V4" / "minute_by_minute_2021-06-01_2026-10-09.parquet"
BASELINE = ROOT / "output" / "block3_no_vega_exp_2026-10-14"            # 33-feature list
ATM15_DIR = ROOT / "output" / "block3_no_vega_atm15_2026-10-15"         # Path 1: atm15.py, atm15_cache/
CHAIN_DIR = ROOT / "mlmodel" / "output" / "block3_no_vega_all_strikes_2026-10-14"   # chain.py

# ---------------------------------------------------------------- outputs ---
RESULTS = BASE / "results_v3_e2c_133"          # fold_01 .. fold_NN + pooled  # V3 CHANGE (period)
PATH_NAME = "v3.e2c.133"  # V3 CHANGE (period)

# ---------------------------------------------------------------- settings ---
WINDOW = 20                             # Block 2 label window (unchanged)
INIT_MONTHS = 4                         # fold 1 learns the first 4 calendar months of the calendar
VAL_DAYS = 30                           # validation: 30 trading days, one day at a time
TEST_DAYS = 30                          # test: 30 trading days, predict only
ES_LAST_DAY = 20                        # E2B CHANGE: validation days 1-20 pick their rounds by early stopping;  # E2B CHANGE
                                        # days 21-30 each add day 20's count (its exam was 10 days)  # E2B CHANGE
BATCH_DAYS = 10                         # days per DataIter batch (Path 1 default; speed only)
HALF_LIFE_DAYS = 250                    # E2C CHANGE: time weight halves every 250 trading days (Path 1.1)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))                       # `core` = Operator/core (as the original did)

import numpy as np  # noqa: E402  # E2C CHANGE
import pandas as pd  # noqa: E402

from core.block3_model import config as C  # noqa: E402
from core.block3_model import dataset as D  # noqa: E402
SCORE_MINUTES = 10  # V3 CHANGE (period): log loss over N-minute periods (Path 1: 30)
ES_NAME = f"period{SCORE_MINUTES}min_mlogloss"  # V3 CHANGE (period): early-stopping metric name
from mlmodelpaths.rolling_core import configure  # noqa: E402  # V3 CHANGE (smoother): Path 1.13's smoother
HISTORY_MINUTES = 30  # V3 CHANGE (smoother): rolling window, minutes (Path 1.12: 60, Path 1.13: 30)
SMOOTHING = configure(HISTORY_MINUTES)  # V3 CHANGE (smoother)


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


# ------------------------------------------------- loaders: verbatim from block3.b2 common_amp.py ---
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


def time_weights(dates: list[str], half_life: float = HALF_LIFE_DAYS) -> dict[str, float]:  # E2C CHANGE
    """Path 1.1's time weight (its common11.py, unchanged) of every learned day: 0.5 ** (age / half_life),  # E2C CHANGE
    age = trading days before the newest learned day (newest = 0), scaled to an average of 1 over the days."""  # E2C CHANGE
    dates = list(dates)  # E2C CHANGE
    if dates != sorted(dates) or len(set(dates)) != len(dates):  # E2C CHANGE
        raise RuntimeError("learned dates must be unique and in date order")  # E2C CHANGE
    age = np.arange(len(dates) - 1, -1, -1, dtype=float)  # E2C CHANGE
    w = 0.5 ** (age / half_life)  # E2C CHANGE
    return dict(zip(dates, w / w.mean()))  # E2C CHANGE


def baseline_features() -> list[str]:
    """The baseline's 33 manifest features (identical in every baseline fold)."""
    sets = {tuple(json.loads(p.read_text())["included"]) for p in sorted(BASELINE.glob("fold_*/feature_manifest.json"))}
    if len(sets) != 1:
        raise RuntimeError("baseline folds disagree on the feature list")
    return list(sets.pop())
