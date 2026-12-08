"""Run the Block 3 walk-forward pipeline.

    python -m core.block3_model                          # full run over the built data
    python -m core.block3_model --audit                  # feature audit + fold plan only
    python -m core.block3_model --start 2024-01-01 --end 2026-09-09

Artefacts land in output/block3/: one directory per fold (model, manifest,
predictions, metrics) plus the pooled report. --label-window picks which Block 2
rolling window's label is the target (default config.LABEL_WINDOW).
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from core.block3_model import config as C
from core.block3_model import dataset as D
from core.block3_model import evaluate as E
from core.block3_model import features as F
from core.block3_model import predict as P
from core.block3_model import train as T
from core.block3_model.folds import make_folds, validate_folds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--audit", action="store_true", help="print the column audit and fold plan, then stop")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--no-weights", action="store_true", help="WEIGHT_MODE=none, for the weighting comparison")
    ap.add_argument("--out", default=None, help="write fold artefacts here instead of output/block3")
    ap.add_argument("--label-window", type=int, default=None, help="Block 2 window whose label is the target")
    a = ap.parse_args()

    if a.no_weights:
        C.WEIGHT_MODE = "none"
    if a.label_window is not None:
        C.LABEL_WINDOW = a.label_window
    out_dir = C.OUT_DIR if a.out is None else __import__("pathlib").Path(a.out)

    b1 = D.load_block1()
    labels = D.load_block2_labels()
    dates = sorted(set(b1["Date"]) & set(labels["Date"]))
    if a.start:
        dates = [d for d in dates if d >= a.start]
    if a.end:
        dates = [d for d in dates if d <= a.end]
    if not dates:
        raise SystemExit("no dates common to Block 1 and Block 2 in that range")
    b1 = b1[b1["Date"].isin(dates)]
    labels = labels[labels["Date"].isin(dates)]
    if a.end and (b1["Date"].max() > a.end or labels["Date"].max() > a.end):
        raise SystemExit(f"HARD CUTOFF violated: a row after {a.end} would enter Block 3")
    print(f"Block 1 rows {len(b1)} | Block 2 label rows {len(labels)} ({C.LABEL_WINDOW}D window, "
          f"{D.block2_label_file().name}) | {len(dates)} trading days {dates[0]}..{dates[-1]}")

    folds = make_folds(dates)
    if not folds:
        raise SystemExit("not enough history for a single walk-forward fold")
    for line in validate_folds(folds):
        print(f"  fold check PASS: {line}")
    for f in folds:
        print("  " + f.describe())

    if a.audit:
        thr_dir = out_dir / "audit"
        joined = D.eligible(D.join(b1, D.label_dates(labels, list(folds[0].train_dates))))
        manifest = F.build_manifest(joined, pre_join_dropped=D.metric_columns_dropped())
        F.assert_clean(manifest["included"])
        F.save_manifest(manifest, thr_dir / "feature_manifest.json")
        print()
        print(F.audit_report(manifest))
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    records, importances = [], {}
    for fold in folds:
        print(f"\n=== {fold.describe()}")
        rec = T.train_fold(fold, labels, b1, out_dir, verbose=not a.quiet)
        records.append(rec)
        importances[fold.idx] = json.loads(
            (out_dir / f"fold_{fold.idx:02d}" / "importance.json").read_text(encoding="utf-8"))

    preds = P.collect_predictions(out_dir)
    preds.to_parquet(out_dir / "predictions_all_folds.parquet", index=False)
    periods = P.collect_periods(out_dir)
    periods.to_parquet(out_dir / "periods_all_folds.parquet", index=False)
    pooled = E.aggregate_periods(periods)          # PRIMARY: one sample per 30-minute period
    pooled_minute = E.aggregate(preds)             # secondary diagnostic

    print("\n" + "=" * 100, "\nFOLD RESULTS (30-minute periods, end-of-period smoothed probability)")
    for rec in records:
        print(E.fold_line(rec["fold"], f"{rec['test']['start']}..{rec['test']['end']}", rec["metrics"])
              + f"  best_it={rec['best_iteration']}")
    print("\nPOOLED OUT-OF-SAMPLE - PERIODS")
    print(E.fold_line(0, f"{preds.Date.min()}..{preds.Date.max()}", pooled))
    print("POOLED OUT-OF-SAMPLE - minutes (diagnostic only)")
    print(E.fold_line(0, f"{preds.Date.min()}..{preds.Date.max()}", pooled_minute))
    print()
    print(E.per_class_table(pooled).to_string(float_format=lambda x: f"{x:8.4f}"))
    print()
    print(E.confusion_frame(pooled["confusion"]).to_string())
    print("\nTOP 20 FEATURES (mean gain across folds)")
    print(E.importance_frame(importances).to_string(float_format=lambda x: f"{x:10.2f}"))

    summary = {
        "manifest_version": C.MANIFEST_VERSION,
        "label_window_days": C.LABEL_WINDOW,
        "dates": {"start": dates[0], "end": dates[-1], "n_days": len(dates)},
        "folds": [rec for rec in records],
        "evaluation_unit": "30-minute period, Block 4 smoothed probability at the period's last minute",
        "early_stopping_metric": C.ES_METRIC,
        "pooled_metrics": pooled,
        "pooled_minute_metrics": pooled_minute,
        "top_features": E.importance_frame(importances).index.tolist(),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\nwrote {out_dir / 'run_summary.json'} and per-fold artefacts")


if __name__ == "__main__":
    main()
