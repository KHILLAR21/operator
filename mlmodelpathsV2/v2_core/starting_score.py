"""V2 INIT FIX - the XGBoost starting score (base_score), calculated by us and passed to XGBoost.

Why: for multi:softprob, XGBoost 3.4.1 estimates the starting score itself when none is given. The last step of
that estimate (the mean of the four log class shares) is added up in float32 in per-thread pieces, so the result
depends on the number of CPU threads by up to one float32 step (2^-23). That tiny difference changed trees in
Path 3.1 fold 13 (validation/path3_fold13_cause_20261104_v1/report.md).

What this module does - XGBoost's own formula, done in float64 with exact sums:

    w      = each training row's final weight, rounded to float32 (XGBoost stores weights as float32)
    s_k    = exact sum of w over the rows of class k          (math.fsum: the order does not matter)
    p_k    = s_k / sum of all w
    l_k    = log(p_k + 1e-6)                                    (1e-6 is XGBoost's own constant in this formula)
    start  = l_k - mean(l)                                      (one rounding to float32 at the end)

The rows and weights are exactly the ones the model trains on (DayIter's labels and weights), so each model keeps
its own starting score: time weights (1.x / 4.x), the 48-day cap (2.x / 4.x) and the 3.x refit's own rows all
count. Passing base_score makes XGBoost skip its own estimate; check_model() then proves the model carries exactly
the value passed. The value no longer depends on the thread count or the machine.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

EPS = 1e-6                        # XGBoost 3.4.1 multiclass starting-score formula: log(share + 1e-6)
METHOD = ("float64 exact sums of the float32 training weights per class, share = class sum / total, "
          "log(share + 1e-6), minus the mean of the four logs; rounded once to float32 "
          "(XGBoost 3.4.1's formula without its thread-dependent float32 averaging)")


@dataclass
class StartingScore:
    vector: np.ndarray                         # float32, one value per class (C.CLASSES order)
    source: str                                # "computed" or the model file it was read from
    rows: int | None = None
    class_rows: list[int] = field(default_factory=list)
    class_weight_sums: list[float] = field(default_factory=list)
    total_weight: float | None = None

    @property
    def param(self) -> str:
        return as_param(self.vector)

    def record(self) -> dict:
        """What goes into the fold record."""
        out = {"source": self.source, "vector": [repr(float(v)) for v in self.vector], "base_score_param": self.param,
               "xgboost_automatic_estimate_used": False}
        if self.rows is not None:
            out.update({"method": METHOD, "rows": self.rows, "class_rows": self.class_rows,
                        "class_weight_sums": self.class_weight_sums, "total_weight": self.total_weight})
        return out


def as_param(vector: np.ndarray) -> str:
    """base_score parameter text: each float32 value written so it reads back as exactly that float32
    (shortest float64 text of the exact float32 value - exact whether parsed as float32 or float64)."""
    vals = [repr(float(np.float32(v))) for v in np.asarray(vector, dtype=np.float32)]
    for txt, v in zip(vals, np.asarray(vector, dtype=np.float32)):
        if np.float32(float(txt)) != v:
            raise RuntimeError(f"base_score text {txt} does not read back as {v!r}")
    return "[" + ",".join(vals) + "]"


def parse(text: str) -> np.ndarray:
    """A base_score text as XGBoost writes it ("[2.2625923E-4,...]") -> float32 vector."""
    return np.asarray(json.loads(text), dtype=np.float32).reshape(-1)


def compute(y_by: dict, w_by: dict, dates: list[str], num_class: int = 4) -> StartingScore:
    """The starting score of a model trained on `dates` with labels y_by[date] and final weights w_by[date]."""
    if not dates or len(set(dates)) != len(dates):
        raise RuntimeError("starting score: dates must be a non-empty list without repeats")
    y = np.concatenate([np.asarray(y_by[d]).reshape(-1) for d in dates])
    w = np.concatenate([np.asarray(w_by[d], dtype=np.float64).reshape(-1) for d in dates])
    if len(y) != len(w) or len(y) == 0:
        raise RuntimeError(f"starting score: {len(y)} labels vs {len(w)} weights")
    if not np.array_equal(y, np.round(y)) or y.min() < 0 or y.max() >= num_class:
        raise RuntimeError(f"starting score: labels must be integers 0..{num_class - 1}")
    if not np.isfinite(w).all() or (w < 0).any():
        raise RuntimeError("starting score: weights must be finite and >= 0")
    y = y.astype(np.int64)
    w32 = w.astype(np.float32).astype(np.float64)          # the weights exactly as XGBoost stores them
    sums = [math.fsum(w32[y == k]) for k in range(num_class)]
    total = math.fsum(w32)
    if total <= 0:
        raise RuntimeError("starting score: total weight is 0")
    logs = [math.log(s / total + EPS) for s in sums]
    mean = math.fsum(logs) / num_class
    vec = np.array([lg - mean for lg in logs], dtype=np.float64).astype(np.float32)
    return StartingScore(vector=vec, source="computed from this model's training rows and final weights",
                         rows=int(len(y)), class_rows=[int((y == k).sum()) for k in range(num_class)],
                         class_weight_sums=sums, total_weight=total)


def from_model_file(path: Path) -> StartingScore:
    """The starting score saved in an XGBoost JSON model file (used for the original Path 1 models)."""
    learner = json.loads(Path(path).read_text(encoding="utf-8"))["learner"]
    return StartingScore(vector=parse(learner["learner_model_param"]["base_score"]), source=f"saved in {path}")


def from_record(entry: dict) -> np.ndarray:
    """The vector of a fold record's starting-score entry (StartingScore.record())."""
    return np.asarray([float(v) for v in entry["vector"]], dtype=np.float32)


def pin(params: dict, ss: StartingScore) -> dict:
    """XGBoost parameters with this starting score; XGBoost then does not estimate its own."""
    out = dict(params)
    out["base_score"] = ss.param
    return out


def saved_vector(booster) -> np.ndarray:
    return parse(json.loads(booster.save_config())["learner"]["learner_model_param"]["base_score"])


def check_model(booster, ss: StartingScore, what: str) -> None:
    """The trained model must carry exactly the starting score that was passed (bit for bit). Stops otherwise."""
    have = saved_vector(booster)
    if have.shape != ss.vector.shape or not np.array_equal(have, ss.vector):
        raise RuntimeError(f"STARTING SCORE CHECK FAILED ({what}): model has {have.tolist()}, "
                           f"passed {ss.vector.tolist()}. Stop and report.")
