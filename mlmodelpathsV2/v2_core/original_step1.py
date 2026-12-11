"""V2 - Path 3's first stage is the ORIGINAL Path 1 model (output/block3_no_vega_atm15_2026-10-15/fold_XX/).

    Path 3.1                 loads the saved original model and uses its selected round count; every output the
                             original wrote (validation states, Block 4 thresholds, test predictions, states,
                             periods) is recomputed and must be identical to the saved file.
    Path 3.12 / 3.13 and the trains step 1 again with the original model's own saved starting score (so the
    3.x scoring families     original's trees are rebuilt), lets it choose its own round count and keeps
                             training beyond the saved trees when it needs more. Every round the original saved
                             must come out bit for bit the same; any difference stops the run.
"""

from __future__ import annotations

import json
from pathlib import Path

from mlmodelpathsV2.v2_core import compare as CMP
from mlmodelpathsV2.v2_core import settings as S
from mlmodelpathsV2.v2_core import starting_score as SS

FILES = ("model.json", "fold_record.json", "feature_manifest.json", "block4_thresholds.json",
         "validation_states.parquet", "predictions.parquet", "states.parquet", "periods.parquet")


def fold_dir(idx: int) -> Path:
    return S.ORIGINAL_PATH1 / f"fold_{idx:02d}"


def record(idx: int) -> dict:
    return json.loads((fold_dir(idx) / "fold_record.json").read_text(encoding="utf-8"))


def model_file(idx: int) -> Path:
    return fold_dir(idx) / "model.json"


def preflight(check) -> None:
    """Every file of the 15 original folds that Path 3 reuses or compares against is present."""
    missing = [str((fold_dir(i) / f).relative_to(S.ROOT)) for i in range(1, 16) for f in FILES
               if not (fold_dir(i) / f).exists()]
    check(not missing, f"V2: original Path 1 fold files present for all 15 folds ({', '.join(FILES)})"
                       + (f"; missing: {missing[:5]}{' ...' if len(missing) > 5 else ''}" if missing else ""))
    if not missing:
        bad = [i for i in range(1, 16) if SS.from_model_file(model_file(i)).vector.shape != (4,)]
        check(not bad, "V2: every original model carries a 4-value starting score" + (f"; bad folds {bad}" if bad else ""))


def check_fold_plan(fold, tr_dates: list[str], va_dates: list[str], feats: list[str]) -> None:
    """This fold's windows and feature list are exactly the original Path 1 fold's. Stops otherwise."""
    r = record(fold.idx)
    want = (fold.train_start, fold.train_end, len(fold.train_dates), va_dates[0], va_dates[-1], len(va_dates),
            fold.embargo_dates[0], fold.embargo_dates[-1], fold.test_start, fold.test_end, len(fold.test_dates))
    have = (r["train"]["start"], r["train"]["end"], r["train"]["n_days"], r["validation"]["start"],
            r["validation"]["end"], r["validation"]["n_days"], r["embargo"]["start"], r["embargo"]["end"],
            r["test"]["start"], r["test"]["end"], r["test"]["n_days"])
    if want != have or tr_dates[-1] >= va_dates[0]:
        raise RuntimeError(f"fold {fold.idx}: windows {want} differ from the original Path 1 fold {have}")
    manifest = json.loads((fold_dir(fold.idx) / "feature_manifest.json").read_text(encoding="utf-8"))
    if manifest["included"] != feats:
        raise RuntimeError(f"fold {fold.idx}: feature list differs from the original Path 1 fold's manifest")


def starting_score(idx: int) -> SS.StartingScore:
    ss = SS.from_model_file(model_file(idx))
    ss.source = f"original Path 1 model {model_file(idx).relative_to(S.ROOT)} (its own saved starting score)"
    return ss


def load_model(idx: int, feats: list[str], threads: int):
    """The saved original model, checked against its record. Returns (booster, record)."""
    import xgboost as xgb
    rec = record(idx)
    b = xgb.Booster(model_file=str(model_file(idx)))
    b.set_param({"nthread": threads})
    if list(b.feature_names or []) != list(feats):
        raise RuntimeError(f"fold {idx}: original model feature names differ from this fold's features")
    if b.best_iteration != int(rec["best_iteration"]):
        raise RuntimeError(f"fold {idx}: original model best_iteration {b.best_iteration} != record "
                           f"{rec['best_iteration']}")
    if b.num_boosted_rounds() != int(rec["early_stopping_metric"]["rounds_evaluated"]):
        raise RuntimeError(f"fold {idx}: original model has {b.num_boosted_rounds()} rounds, record says "
                           f"{rec['early_stopping_metric']['rounds_evaluated']}")
    return b, rec


def check_thresholds(idx: int, th4: dict, th4_source: dict) -> None:
    saved = json.loads((fold_dir(idx) / "block4_thresholds.json").read_text(encoding="utf-8"))
    if saved["thresholds"] != th4 or saved["source"] != json.loads(json.dumps(th4_source)):
        raise RuntimeError(f"TABLE CHECK FAILED (fold {idx} Block 4 thresholds): recomputed thresholds differ from "
                           f"the original {fold_dir(idx) / 'block4_thresholds.json'}. Stop and report.")


def check_file(idx: int, name: str, df, what: str) -> None:
    CMP.check_same_frame(df, fold_dir(idx) / name, f"fold {idx} {what}")


def check_same_trees(booster, idx: int, what: str) -> dict:
    return CMP.check_same_trees(booster, model_file(idx), f"fold {idx} {what} vs the original Path 1 model")
