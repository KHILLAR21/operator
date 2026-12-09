"""Block 3.b1 - evaluation of the pooled walk-forward test predictions of the 4-regime softmax model.  # B1 CHANGE
(block3.b2: reads results_b2/, writes evaluation_b2/; scores are 4-class, plus the summed binary log loss.)  # B2 CHANGE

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
        rows.append({
            "fold": r["fold"], "train_start": r["train"]["start"], "train_end": r["train"]["end"],
            "val_start": r["validation"]["start"], "val_end": r["validation"]["end"],
            "test_start": r["test"]["start"], "test_end": r["test"]["end"],
            "best_iteration": r["best_iteration"],  # B1 CHANGE
            **{f"start_{c.lower()}": v for c, v in zip(r["target"]["classes"], r["base_score"]["softmax"])},  # B1 CHANGE
            "val_period_log_loss": r["early_stopping_metric"]["best_value"],
            "n_periods": m["n_periods"], "period_sum_binary_log_loss": m["period_sum_binary_log_loss"],  # B1 CHANGE
            "period_log_loss": m["period_log_loss"], "period_accuracy": m["accuracy"],  # B1 CHANGE
            "period_macro_f1": m["macro_f1"], "period_brier": m["brier"],
            **{f"period_{c.lower()}_f1": v["f1"] for c, v in m["per_class"].items()},  # B1 CHANGE
            "n_minutes": mm["n_test"], "minute_sum_binary_log_loss": mm["sum_binary_log_loss"],  # B1 CHANGE
            "minute_log_loss": mm["log_loss"], "minute_accuracy": mm["accuracy"],  # B1 CHANGE
            "minute_macro_f1": mm["macro_f1"], "minute_brier": mm["brier"],
            **{f"minute_{c.lower()}_f1": v["f1"] for c, v in mm["per_class"].items()},  # B1 CHANGE
        })
    return pd.DataFrame(rows).sort_values("fold").reset_index(drop=True)


def main() -> None:
    res, out = G.RESULTS, G.EVALUATION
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
    pooled_minute = M.minute_metrics(preds["y_true"].to_numpy(), preds[list(M.PROB_COLS)].to_numpy())  # B1 CHANGE
    out.mkdir(parents=True, exist_ok=True)
    table = by_fold(records)
    table.to_csv(out / "by_fold.csv", index=False)
    summary = {
        "model": "block3.b2 (4-regime softmax, summed binary log loss, Path 1 class weights, Block 2 V4 labels)",  # B2 CHANGE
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
