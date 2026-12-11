"""V2 fixed settings - the single place for worker / thread counts and software versions.

Every V2 runner, the scoring engine, the repeat-run test and the machine lock read these values. They are not
command-line options any more: a run with other values refuses to start.
"""

from __future__ import annotations

from pathlib import Path

V2 = Path(__file__).resolve().parents[1]                 # .../Operator/mlmodelpathsV2
ROOT = V2.parent                                          # .../Operator

# ---------------------------------------------------------------- fixed worker and thread counts ---
WORKERS = 2                 # folds trained at the same time (the 12-vCPU run machine: 12 vCPUs, 30 GB RAM)
THREADS = 6                 # XGBoost threads per fold (training and every data matrix)

# ---------------------------------------------------------------- fixed software versions ---
PYTHON = "3.14.4"
PINNED = {"xgboost": "3.4.1", "numpy": "2.5.3", "pandas": "3.0.6", "pyarrow": "25.0.1",
          "scikit-learn": "1.9.1", "scipy": "1.18.1"}
BACKTEST_PINNED = {"matplotlib": "3.11.2", "openpyxl": "3.1.5"}     # tradeenginemain report / workbook only

# ---------------------------------------------------------------- inputs and V2 files ---
ORIGINAL_PATH1 = ROOT / "output" / "block3_no_vega_atm15_2026-10-15"   # the original Path 1 run (fold_XX/)
LOCK_FILE = V2 / "machine_lock.json"                     # written only when repeat_test.py passes
REPEAT_DIR = V2 / "repeat_test"                          # repeat_test.py outputs (two runs per case)

# code whose hash goes into the machine lock: a change after the repeat test invalidates the lock
LOCK_CODE = [
    V2,                                                              # every V2 .py file
    ROOT / "core" / "block3_model",
    ROOT / "core" / "block4_state",
    ROOT / "core" / "block1_slice",
    ROOT / "mlmodel" / "output" / "block3_no_vega_all_strikes_2026-10-14" / "chain.py",
    ORIGINAL_PATH1 / "atm15.py",
]
