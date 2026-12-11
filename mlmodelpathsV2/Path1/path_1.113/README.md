> **V2 (mlmodelpathsV2, 4 November 2026).** This folder is part of the V2 copy with the starting-score fix. **The run procedure, order and commands are in [../../README.md](../../README.md) - they replace any run commands below** (V2 has no `--workers` / `--threads` options, no `--skip-parent-check`, no 50-point backtest script, and needs the repeat-run test first). The description of what this path changes is still valid.

# Path 1.113: 10-minute scoring periods (parent 1.1)

**What it is:** Path 1.1 with one change. The log loss used for early stopping and for the test scores is
calculated over **10-minute** clock periods instead of 30-minute ones (38 periods a day: 09:15–09:24, 09:25–09:34, … 15:15–15:24, and a last 5-minute period 15:25–15:29). In each period, the
smoothed probability at the last minute is compared with Block 2's label at that minute.

**Same as 1.1:**

- time-weighted training (a day 250 trading days older counts half), validation = last 20% of the training window;
- smoother: full-day EWMA (the original Block 4 smoother);
- features, labels, folds and XGBoost settings;
- Block 4 threshold fit and states, still on **30-minute** periods (reference incumbent).

## How to run

1.113 is trained **together with 1.112 and 1.114**. One training per fold serves all three; each keeps
the trees up to its own early-stopping round, which are the same trees a separate run would build. From the
Operator folder on the 12-core machine:

```bash
MODEL_PY=~/venv_path21/bin/python      # or any environment used for the parent runs
"$MODEL_PY" -B -u mlmodelpathsV2/scoring_core/run.py 1.1 --preflight-only      # checks, ~2-3 min, no training
nohup "$MODEL_PY" -B -u mlmodelpathsV2/scoring_core/run.py 1.1 > mlmodelpathsV2/scoring_core/run_1.1.txt 2>&1 &
```

The preflight must end with `SCORING CHECKS PASSED`. Expected run time for the family:
about 2–2.5 hours (2 folds at a time × 6 threads).
To run all 36 paths one family after another, use `run.py all`. Full instructions are in
[../../scoring_core/README.md](../../scoring_core/README.md).

## Results

After the run, `results/` holds:

- `summary.md`: pooled and per-fold test log loss, accuracy and F1 at 10 minutes, and at 30 minutes;
- `fold_01/` … `fold_15/`: model, predictions, Block 4 states, `periods.parquet` (30-minute) and
  `periods_10min.parquet`, thresholds and fold record;
- `predictions_all_folds.parquet`, `periods_all_folds.parquet` and `periods_10min_all_folds.parquet`.

## Code

The code is in `mlmodelpathsV2/scoring_core/` (shared by all 36 paths). The parent's own files in
`../path_1.1/` are imported and used as they are; nothing in them, in `core/` or in `rolling_core/` is changed.
