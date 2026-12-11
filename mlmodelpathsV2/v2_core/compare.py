"""V2 exact comparisons: trees of two XGBoost models, and two output tables. Any difference stops the run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


# ------------------------------------------------------------------ models ---
def _learner(source) -> dict:
    if isinstance(source, (str, Path)):
        return json.loads(Path(source).read_text(encoding="utf-8"))["learner"]
    return json.loads(source.save_raw(raw_format="json"))["learner"]


def model_summary(source) -> dict:
    L = _learner(source)
    k = int(L["learner_model_param"]["num_class"]) or 1
    trees = L["gradient_booster"]["model"]["trees"]
    return {"rounds": len(trees) // k, "num_class": k, "base_score": L["learner_model_param"]["base_score"],
            "best_iteration": L.get("attributes", {}).get("best_iteration")}


def check_same_trees(model, reference, what: str, full: bool = False) -> dict:
    """The trees of `model` and `reference` (a Booster or a JSON model file) must be identical, bit for bit, over
    every boosting round both have (full=True: both must also have the same number of rounds). Feature names,
    class count and starting score must match too. Returns what was compared; raises on any difference."""
    a, b = _learner(model), _learner(reference)
    ref_name = str(reference) if isinstance(reference, (str, Path)) else "reference model"
    for key in ("num_class", "num_feature", "base_score"):
        if a["learner_model_param"][key] != b["learner_model_param"][key]:
            raise RuntimeError(f"TREE CHECK FAILED ({what}): {key} {a['learner_model_param'][key]} vs "
                               f"{b['learner_model_param'][key]} in {ref_name}. Stop and report.")
    if a.get("feature_names") != b.get("feature_names"):
        raise RuntimeError(f"TREE CHECK FAILED ({what}): feature names differ from {ref_name}. Stop and report.")
    k = int(a["learner_model_param"]["num_class"]) or 1
    ta, tb = a["gradient_booster"]["model"]["trees"], b["gradient_booster"]["model"]["trees"]
    ia, ib = a["gradient_booster"]["model"]["tree_info"], b["gradient_booster"]["model"]["tree_info"]
    ra, rb = len(ta) // k, len(tb) // k
    if full and ra != rb:
        raise RuntimeError(f"TREE CHECK FAILED ({what}): {ra} rounds vs {rb} in {ref_name}. Stop and report.")
    n = min(ra, rb) * k
    if n == 0:
        raise RuntimeError(f"TREE CHECK FAILED ({what}): nothing to compare ({ra} vs {rb} rounds)")
    if ia[:n] != ib[:n]:
        raise RuntimeError(f"TREE CHECK FAILED ({what}): tree_info differs from {ref_name}. Stop and report.")
    for i in range(n):
        if ta[i] != tb[i]:
            raise RuntimeError(f"TREE CHECK FAILED ({what}): tree {i} (round {i // k}, class {i % k}) differs from "
                               f"{ref_name}; {n // k} rounds compared. Stop and report.")
    return {"status": "SAME (bit for bit)", "rounds_compared": n // k, "rounds_model": ra, "rounds_reference": rb,
            "reference": ref_name}


# ------------------------------------------------------------------ tables ---
def _values(s: pd.Series) -> list:
    return [None if (x is None or (np.ndim(x) == 0 and pd.isna(x))) else x for x in s.tolist()]


def first_difference(a: pd.DataFrame, b: pd.DataFrame) -> str | None:
    """None if the tables have the same columns (same order), rows and values - floats bit for bit, NaN = NaN.
    Otherwise a description of the first difference. Dtype labels are not compared."""
    if list(a.columns) != list(b.columns):
        return f"columns {list(a.columns)} vs {list(b.columns)}"
    if len(a) != len(b):
        return f"{len(a)} rows vs {len(b)}"
    for c in a.columns:
        x, y = a[c].reset_index(drop=True), b[c].reset_index(drop=True)
        if pd.api.types.is_float_dtype(x) or pd.api.types.is_float_dtype(y):
            xa, ya = x.to_numpy(float), y.to_numpy(float)
            if not np.array_equal(xa, ya, equal_nan=True):
                i = int(np.flatnonzero(~((xa == ya) | (np.isnan(xa) & np.isnan(ya))))[0])
                return f"column {c!r} row {i}: {xa[i]!r} vs {ya[i]!r}"
        else:
            xv, yv = _values(x), _values(y)
            if xv != yv:
                i = next(j for j, (p, q) in enumerate(zip(xv, yv)) if p != q)
                return f"column {c!r} row {i}: {xv[i]!r} vs {yv[i]!r}"
    return None


def check_same_frame(df: pd.DataFrame, reference: Path, what: str) -> None:
    d = first_difference(df, pd.read_parquet(reference))
    if d is not None:
        raise RuntimeError(f"TABLE CHECK FAILED ({what}) vs {reference}: {d}. Stop and report.")
