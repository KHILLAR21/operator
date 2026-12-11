"""V2 reproduction checks between paths, run by the parent drivers after folds 1 and 2.

Folds 1 and 2 have a validation tail under 48 days, so some paths train exactly the same model there:

    Path 2.1   folds 1-2 = Path 1's training      -> V2 Path 1.0 (the V2 Path 1 control): exact, hard
    Path 1.0   every fold = the original Path 1's training, except the starting score -> exact (hard) when the two
               starting scores are equal; when they differ the difference is the effect of the fix and is reported
               (the original used XGBoost's automatic, thread-dependent estimate; Path 3.12 / 3.13 rebuild the
               original's trees from its own starting score in every fold, a hard check)
    Path 4.1   folds 1-2 = V2 Path 1.1's training  -> exact, hard
    Path 4.12  folds 1-2 = V2 Path 1.12's training -> exact, hard
    Path 4.13  folds 1-2 = V2 Path 1.13's training -> exact, hard
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mlmodelpathsV2.v2_core import compare as CMP
from mlmodelpathsV2.v2_core import original_step1 as O1
from mlmodelpathsV2.v2_core import settings as S
from mlmodelpathsV2.v2_core import starting_score as SS


def _rec(fold_dir: Path) -> dict:
    return json.loads((fold_dir / "fold_record.json").read_text(encoding="utf-8"))


def require_results(results: Path, what: str, folds=(1, 2)) -> None:
    """Before a run starts: the reference folds it will be compared with exist."""
    missing = [str(results / f"fold_{i:02d}" / n) for i in folds for n in ("fold_record.json", "model.json")
               if not (results / f"fold_{i:02d}" / n).exists()]
    if missing:
        raise SystemExit(f"{what} results needed for the folds {list(folds)} reproduction check are missing "
                         f"({missing[0]} ...). Run {what} first (README order).")


def check_same_model(new_dir: Path, ref_dir: Path, what: str) -> str:
    """Same training -> same model: starting score, every tree, best round and rounds trained. Stops otherwise."""
    rn, rr = _rec(new_dir), _rec(ref_dir)
    vn, vr = SS.from_record(rn["v2_starting_score"]["model"]), SS.from_record(rr["v2_starting_score"]["model"])
    if not np.array_equal(vn, vr):
        raise RuntimeError(f"REPRODUCTION CHECK FAILED vs {what} ({ref_dir}): starting score {vn.tolist()} vs "
                           f"{vr.tolist()}. Stop and report.")
    t = CMP.check_same_trees(new_dir / "model.json", ref_dir / "model.json", f"reproduction vs {what}", full=True)
    if rn["best_iteration"] != rr["best_iteration"]:
        raise RuntimeError(f"REPRODUCTION CHECK FAILED vs {what}: best_iteration {rn['best_iteration']} vs "
                           f"{rr['best_iteration']}. Stop and report.")
    return (f"reproduction check vs {what}: SAME (starting score, all {t['rounds_compared']} rounds of trees, "
            f"best_it {rn['best_iteration']})")


def check_vs_original(new_dir: Path, idx: int) -> str:
    """Path 1.0 fold vs the original Path 1 fold: exact (hard) when the starting scores are equal."""
    rn = _rec(new_dir)
    vn = SS.from_record(rn["v2_starting_score"]["model"])
    vo = O1.starting_score(idx).vector
    if not np.array_equal(vn, vo):
        return (f"vs original Path 1: starting scores differ ({vn.tolist()} calculated vs {vo.tolist()} XGBoost's "
                f"automatic estimate) - the models may differ; that difference is the effect of the fix "
                f"(see results/comparison.md)")
    t = CMP.check_same_trees(new_dir / "model.json", O1.model_file(idx), "reproduction vs original Path 1",
                             full=True)
    if rn["best_iteration"] != O1.record(idx)["best_iteration"]:
        raise RuntimeError(f"REPRODUCTION CHECK FAILED vs original Path 1 fold {idx}: best_iteration "
                           f"{rn['best_iteration']} vs {O1.record(idx)['best_iteration']}. Stop and report.")
    return (f"reproduction check vs original Path 1: SAME (equal starting score, all {t['rounds_compared']} rounds "
            f"of trees, best_it {rn['best_iteration']})")


def v2_results(group_dir: str, path_id: str) -> Path:
    return S.V2 / group_dir / f"path_{path_id}" / "results"
