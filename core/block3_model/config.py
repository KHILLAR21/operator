"""Block 3 - every knob of the XGBoost regime classifier in one place.

Block 3 is a modelling layer only: it reads Block 1 features (X_t, causal) and
Block 2 labels (Y_t, retrospective) and learns P(Y_t = k | X_t). It recalculates
no feature, no greek and no label definition.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
B1_DIR = ROOT / "output" / "block1"          # market_<start>_<end>.parquet from Block 1
B2_DIR = ROOT / "output" / "block2_no_vega_exp_slowmove_2026-10-14"   # final Block 2 output (no Vega, 20D only)
B2_FILE = B2_DIR / "minute_by_minute_2021-06-01_2026-10-09.parquet"   # one regime label per Date x minute
OUT_DIR = ROOT / "output" / "block3"         # fold artefacts, predictions, reports

MANIFEST_VERSION = "b3-features-v2"   # v2 (2026-09-16): resid16/resid4 -> resid20 (20-day 4+16 reference)
SEED = 42

# ----------------------------------------------------------------- target ---
TARGET = "regime_label"     # = Block 2 regime_<LABEL_WINDOW>d of the minute itself (1-minute resolution)
CLASSES = ("STICKY", "SLOW_TREND", "AMPLIFICATION", "UNCERTAIN")    # label -> 0,1,2,3
# UNCERTAIN = Block 2's UNCERTAIN minutes, which include its confirmed TRANSITION runs (Block 2 has
# no TRANSITION label since 2026-10-07). STRICT_UNCERTAIN (the no-trading lockout) is NOT a class.
# Must equal core/block4_state/config.CLASSES (the probability-vector order Block 4 reads).
LABEL_WINDOW = 20           # which Block 2 rolling-reference window's label is the target (20/40/60/120)
                            # one window only - the four windows are never combined or averaged

# ---------------------------------------------------- validation unit ---
# The model is trained on and predicts every MINUTE. Validation, early stopping and the test
# report sample one point per 30-minute clock PERIOD: minute probabilities -> Block 4 causal
# EWMA (per session) -> smoothed vector at the period's last minute -> compared with Block 2's
# minute label AT that same last minute (labels may change inside a period).
PERIOD_MINUTES = 30
ES_METRIC = "period_mlogloss"       # early-stopping metric name reported by XGBoost
ES_CLASS_WEIGHTED = False           # every labelled validation PERIOD counts equally in early stopping
                                    # (2026-09-17: set to False by explicit user order; does not touch
                                    # XGBoost TRAINING class weights - those stay WEIGHT_MODE-driven, see below)

# ------------------------------------------------- walk-forward structure ---
TRAIN_MONTHS_MIN = 4        # first fold trains on this much history
TEST_MONTHS = 4             # each test window
EMBARGO_DAYS = 20           # TRADING days between train end and test start
MIN_TEST_DAYS = 20          # a shorter trailing window is dropped rather than reported as a fold
EXPANDING_TRAIN = True      # later folds keep all earlier history
VAL_FRACTION = 0.20         # chronological tail of the training window, for early stopping

# ----------------------------------------------------------- class weights ---
WEIGHT_MODE = "inverse_frequency"   # "inverse_frequency" | "none"
WEIGHT_POWER = 1.0                  # 0 = flat, 1 = full inverse frequency
WEIGHT_CLIP = 10.0                  # no class may exceed this multiple of the mean weight

# --------------------------------------------------------- XGBoost params ---
XGB_PARAMS = {
    "objective": "multi:softprob",
    "num_class": len(CLASSES),
    "disable_default_eval_metric": 1,   # the only eval metric is the custom period log loss (train.py)
    "tree_method": "hist",
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 20.0,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "seed": SEED,
    "nthread": 4,
}
NUM_ROUNDS = 800
EARLY_STOPPING_ROUNDS = 50
IMPORTANCE_TYPE = "gain"

# ------------------------------------------------------------- exclusions ---
# Future-derived: produced by Block 2 from the path AFTER t. Never an input.
FUTURE_PREFIXES = (
    "future_return", "abs_future_return", "future_range", "future_rv",
    "future_persistence", "future_accel", "avail_", "label_available",
    "future_minutes", "tod_obs",
)
FUTURE_SUFFIXES = ("_z", "_sig")            # z / sig forms exist only on future metrics
FUTURE_EXACT = (
    "amp_groups", "g_move", "g_rngrv", "g_per", "g_acc",
    "near_hi_groups", "far_hi_groups", "near_contained", "far_contained",
    "n_move_hi", "n_rngrv_hi", "n_per_hi", "n_acc_hi",
    "n_move_ok", "n_rngrv_ok", "n_per_ok", "n_move_dir", "n_per_dir",
    "n_rules_matched", "prev_state", "next_state", "resolve_minutes",
)
TARGET_EXACT = ("regime_label", "sticky_strict", "label_reason", "y", "y_true", "regime", "no_trading")
TARGET_PREFIXES = ("rule_", "regime_", "label_reason_", "pattern_")

# Absolute price / size levels (audit finding B-2): they drift with the index
# level and the OI base, so a split learned in one era does not transfer.
ABSOLUTE_EXACT = (
    "S", "S_open", "ORH", "ORL", "ORWidth", "F_t",
    "DailyOpenDist", "DORH", "DORL",
    "Range5", "Range15", "Range30",
    "Volume_all",
    "atm_StrikePrice_CE", "atm_StrikePrice_PE",
    # per-unit greeks still scale with the index level: gamma ~ 1/(S sigma sqrt(T)),
    # vega ~ S sqrt(T). Their IV counterparts (atm_iv, d_atm_iv_*) are scale-free.
    "atm_gamma_CE", "atm_gamma_PE", "atm_vega_CE", "atm_vega_PE",
)
# level-carrying aggregate families, any leg / any scope
ABSOLUTE_AGG_PREFIXES = ("OI_", "Volume_", "gamma_CE", "gamma_PE", "gammaOI_",
                         "deltaOI_", "vegaOI_", "n_CE", "n_PE")
# ...except these ratio/normalized members, which are scale-free
ABSOLUTE_KEEP = ("gamma_skew_all", "gamma_skew_atm5", "Volume_all_tod")

# `_all`-scope IV level and residual aggregates (audit finding B-5): dominated by
# unreliable deep ITM/OTM stored IV and by how wide the day's ladder is.
ALL_SCOPE_EXACT = (
    "iv_CE_all", "iv_PE_all", "ivOI_CE_all", "ivOI_PE_all",
    "resid16_CE_all", "resid16_PE_all", "resid4_CE_all", "resid4_PE_all",
    "resid16OI_CE_all", "resid16OI_PE_all",
    "resid20_CE_all", "resid20_PE_all", "resid20OI_CE_all", "resid20OI_PE_all",
    "pcr_oi_all", "pcr_vol_all",
)

# Group residuals superseded as model inputs by resid20 / resid20OI (manifest v2,
# approved 2026-09-16). Still written by Block 1 as diagnostics.
DIAGNOSTIC_EXACT = (
    "resid16_CE_atm5", "resid16_PE_atm5", "resid4_CE_atm5", "resid4_PE_atm5",
    "resid16OI_CE_atm5", "resid16OI_PE_atm5",
)
# dOI is an OI *change*, not an OI level - kept, but only the ATM5 scope
ALL_SCOPE_PREFIXES = ("dOI1_", "dOI5_", "dOI15_")      # keep _atm5, drop _all

# Keys, bookkeeping and data-availability counters - not market state
TECHNICAL = ("Date", "stamp", "pos", "Time", "bucket", "tod_days",
             "period", "period_start", "period_end", "period_status", "label_status", "label_window")

# Kept on purpose, with the reason recorded in the manifest:
#   dOI*_atm5  - an OI *change* in contracts. The contract base drifts (B-2), but
#                this is the only OI-activity signal Block 1 exposes and the drift
#                inside the modelling span is modest. Watched in the importance
#                report; the `_all` scope is still dropped.
#   DTE, T     - causal expiry distance. 0DTE behaves nothing like 4DTE, and both
#                are known at t from the calendar, so they are market state, not level.
RETAINED_WITH_REASON = {
    "DTE": "causal expiry distance, known at t",
    "T": "causal time to expiry, known at t",
}
