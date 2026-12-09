"""Block 3.a1 - evaluation of one regime model's pooled walk-forward test predictions.              # A1 CHANGE
(block3.a2: reads results_a2/<regime>/, writes evaluation_a2/<regime>/; amp columns are named pos.)  # A2 CHANGE

Reads results/fold_*/fold_record.json, results/periods_all_folds.parquet and results/predictions_all_folds.parquet
and writes, under "block3.1 amp/evaluation":

    summary.json   pooled PERIOD metrics (primary: end-of-period smoothed P(AMP) vs the end minute's label),
                   pooled MINUTE metrics (secondary: raw P(AMP) on every labelled test minute), fold list
    by_fold.csv    one row per fold: dates, best iteration, base_score, period + minute scores

    python "block3.1 amp/code/evaluate_amp.py"          (run_amp.py calls it after a full run / --collect)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_amp as G  # noqa: E402
import metrics_amp as M  # noqa: E402

import pandas as pd  # noqa: E402


def by_fold(records: list[dict]) -> pd.DataFrame:
    rows = []
    for r in records:
        m, mm = r["metrics"], r["minute_metrics"]
        a, am = m["per_class"][G.POSITIVE], mm["per_class"][G.POSITIVE]
        rows.append({
            "fold": r["fold"], "train_start": r["train"]["start"], "train_end": r["train"]["end"],
            "val_start": r["validation"]["start"], "val_end": r["validation"]["end"],
            "test_start": r["test"]["start"], "test_end": r["test"]["end"],
            "best_iteration": r["best_iteration"], "base_score": r["base_score"]["value"],
            "val_period_log_loss": r["early_stopping_metric"]["best_value"],
            "n_periods": m["n_periods"], "period_log_loss": m["period_log_loss"], "period_accuracy": m["accuracy"],
            "period_macro_f1": m["macro_f1"], "period_brier": m["brier"],
            "period_pos_precision": a["precision"], "period_pos_recall": a["recall"], "period_pos_f1": a["f1"],  # A1 CHANGE
            "period_pos_share": a["share_of_test"],                                                          # A1 CHANGE
            "n_minutes": mm["n_test"], "minute_log_loss": mm["log_loss"], "minute_accuracy": mm["accuracy"],
            "minute_macro_f1": mm["macro_f1"], "minute_brier": mm["brier"],
            "minute_pos_precision": am["precision"], "minute_pos_recall": am["recall"], "minute_pos_f1": am["f1"],  # A1 CHANGE
            "minute_pos_share": am["share_of_test"],                                                         # A1 CHANGE
        })
    return pd.DataFrame(rows).sort_values("fold").reset_index(drop=True)


def main() -> None:
    res, out = G.results_dir(), G.evaluation_dir()                                    # A1 CHANGE
    files = sorted(res.glob("fold_*/fold_record.json"))
    if not files:
        raise FileNotFoundError(f"no fold records under {res}")
    records = [json.loads(p.read_text()) for p in files]
    periods = pd.read_parquet(res / "periods_all_folds.parquet")
    preds = pd.read_parquet(res / "predictions_all_folds.parquet")
    fold_sets = (set(periods["fold"].astype(int)), set(preds["fold"].astype(int)), {int(r["fold"]) for r in records})
    if not fold_sets[0] == fold_sets[1] == fold_sets[2]:
        raise RuntimeError("pooled files and fold records cover different folds")

    pooled_period = M.period_metrics(periods)
    pooled_minute = M.minute_metrics(preds["y_true"].to_numpy(), preds["prob_pos"].to_numpy())  # A1 CHANGE
    out.mkdir(parents=True, exist_ok=True)
    table = by_fold(records)
    table.to_csv(out / "by_fold.csv", index=False)
    summary = {
        "model": f"block3.a2 (one-vs-rest binary {G.POSITIVE} / {G.NEGATIVE}, balanced weights, Block 2 V4 labels)",  # A2 CHANGE
        "folds": [int(r["fold"]) for r in records],
        "test_span": {"start": str(preds["Date"].min()), "end": str(preds["Date"].max()),
                      "n_days": int(preds["Date"].nunique())},
        "pooled_period_metrics": pooled_period,
        "pooled_minute_metrics": pooled_minute,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(M.fold_line(0, f"pooled {summary['test_span']['start']}..{summary['test_span']['end']}", pooled_period))
    print(f"wrote {out / 'summary.json'} and {out / 'by_fold.csv'}")


if __name__ == "__main__":
    main()
