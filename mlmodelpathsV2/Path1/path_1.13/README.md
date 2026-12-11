> **V2 (mlmodelpathsV2, 4 November 2026).** This folder is part of the V2 copy with the starting-score fix. **The run procedure, order and commands are in [../../README.md](../../README.md) - they replace any run commands below** (V2 has no `--workers` / `--threads` options, no `--skip-parent-check`, no 50-point backtest script, and needs the repeat-run test first). The description of what this path changes is still valid.

# Path 1.13: 30-minute rolling regime probability

This version derives from `../path_1.1/` and preserves time-weighted training with a 250-trading-day half-life.
It replaces the original full-session probability smoother with a rolling smoother.

## Calculation

For each regime at minute `t`:

1. Select available raw XGBoost probability vectors from the **same session** in `[t - 30 minutes, t)`. The current minute is excluded from this historical calculation.
2. Seed the historical smoother with the oldest retained raw vector. Moving forward through the remaining historical minutes, apply `history = 0.75 * history + 0.25 * raw_probability`.
3. Compute `result = 0.75 * history + 0.25 * current_raw_probability` and normalize the probability vector, as in the original pipeline.

09:45 uses 09:15–09:44; 09:46 uses 09:16–09:45.

Before 30 completed minutes are available, use all available history from that session. At 09:15, with no history, initialize with the current raw vector. Reset each day. On a complete grid, a full window reads **30 historical vectors plus one current vector**.

The calculation is recomputed from retained raw vectors. Stored smoothed values are not reused, so an expired minute cannot retain indirect influence. This is the user-approved existing smoothing method, not an arithmetic average. Missing timestamps are handled by elapsed minutes rather than by counting rows; duplicate and invalid timestamps fail. Full training still requires the original complete 375-minute daily input grid.

The existing 30-minute **evaluation periods** remain separate from this 30-minute **historical smoothing window**. State-machine warmup, dwell, transition rules, labels, features and the path’s training split/weights/refit procedure retain their original settings.

Smoothing is used consistently for early stopping, validation, threshold fitting, test period metrics and final states. As a result, selected tree counts, thresholds and results may differ from the original .1 version. Baseline comparisons are descriptive. Because the original exponential smoother already discounts older minutes strongly, changes from a 30/60-minute cutoff may be small.

## Files and machine transfer

Copy the **Operator project with its existing data**, including:

- this variant folder, `mlmodelpathsV2/rolling_core/`, `mlmodelpathsV2/validate_rolling.py`, and `mlmodelpathsV2/rolling_original_sha256.json`;
- `core/` and the original four `.1` folders (the latter are also used by the preservation tests);
- `output/block1/market_2021-07-01_2026-10-09.parquet`;
- `output/block2_no_vega_exp_slowmove_2026-10-14/minute_by_minute_2021-06-01_2026-10-09.parquet`;
- `output/block3_no_vega_exp_2026-10-14/` (15 fold manifests/records);
- `output/block3_no_vega_atm15_2026-10-15/` (ATM layout, `atm15.py`, all 1,293 daily cache files and original fold outputs for comparisons);
- `mlmodel/output/block3_no_vega_all_strikes_2026-10-14/chain.py`.

The folder is an entry point within Operator, not a standalone data/model bundle. Keep the nested paths and capitalization (`Path1`, `path2`, `path3`, `path4`). Paths are resolved relative to the code, so the project may be moved to another machine. Create the Python environment on that machine.

| File | Purpose |
|---|---|
| `run_path_1_13.py` | Train all 15 folds from scratch, then write pooled outputs and comparison |
| `common113.py` | Original input wiring, path-specific settings and fixed 30-minute configuration |
| `preflight.py` | Environment/data/fold checks plus a small independent smoothing check |
| `compare_with_path1.py` | Compare completed folds against the original Path 1 baseline |
| `requirements.txt` | Original pinned package versions, plus matplotlib for strategy charts |
| `run_backtest_50pt.py` | Existing 50-point rebalance strategy on this version’s saved states |
| `../../rolling_core/` | Shared, isolated rolling smoothing, scoring, threshold and state pipeline |

## Setup on the training machine

Use Linux and Python **3.14.4**. The original package versions are pinned; XGBoost must be **3.4.1**. The intended setup is 12 CPU cores and about 30 GB RAM, with 2 folds × 6 threads. Preflight requires at least 22 GB **available** RAM for two workers, or 12 GB for one worker. These are inherited checks, not newly measured peak-memory guarantees. Run one variant at a time.

CPU allocation is **2 workers × 6 XGBoost threads = 12 threads**. Both quantile-matrix construction and training receive the per-worker thread limit. BLAS and NumExpr use one thread per worker to avoid extra competing thread pools. Cached input data is streamed in 10-day batches, and larger remaining folds are scheduled first after folds 1–2 to reduce idle time. The rolling smoother is vectorized across sessions and caches window indices for repeated early-stopping evaluations. Actual CPU utilization and runtime depend on data loading and the fold; this configuration has not been benchmarked on your target machine.

From the copied Operator project root:

```bash
cd /path/to/Operator
python3.14 -m venv .venv-rolling
.venv-rolling/bin/python -m pip install -r mlmodelpathsV2/Path1/path_1.13/requirements.txt
MODEL_PY="$PWD/.venv-rolling/bin/python"
```

The same environment can serve all eight versions. Matplotlib is included for the optional strategy backtest.

## Validate and preflight

```bash
"$MODEL_PY" -B mlmodelpathsV2/validate_rolling.py --variant path_1.13
"$MODEL_PY" -B -u mlmodelpathsV2/Path1/path_1.13/preflight.py --workers 2 --threads 6
```

Validation runs small correctness fixtures, including a tiny XGBoost integration check; it does not train the 15 production folds. It checks independent replay, startup, exact boundaries, expired/future influence, session reset, timestamp gaps, normalization, scorer/threshold/state agreement, original source hashes and preservation of the training functions.

Preflight must end with `PREFLIGHT PASSED`. It also checks the original data paths, feature layout, pinned software, label join, folds and machine capacity. Do not bypass failures.

## Run the model

Run **this one version** in the foreground:

```bash
"$MODEL_PY" -B -u mlmodelpathsV2/Path1/path_1.13/run_path_1_13.py --workers 2 --threads 6
```

Or run it in the background with a log:

```bash
nohup "$MODEL_PY" -B -u mlmodelpathsV2/Path1/path_1.13/run_path_1_13.py --workers 2 --threads 6 > mlmodelpathsV2/Path1/path_1.13/run_console.txt 2>&1 &
tail -f mlmodelpathsV2/Path1/path_1.13/run_console.txt
```

For one fold at a time, use `--workers 1 --threads 12` on a 12-core machine. Choose a thread count that fits the actual CPU count. All 15 folds still run, with folds 1 and 2 first and the remaining folds largest first.

Each variant writes only its own `results/` (and `run.pid`/console log). The runner refuses a nonempty results directory and does not resume. To retry, preserve the existing results by moving them to a uniquely named archive before running again. A failed fold is identified in `run_console.txt`; its details are in `results/fold_XX/console.txt`.

For a run started by this runner, stop its process group with:

```bash
kill -- -$(cat mlmodelpathsV2/Path1/path_1.13/run.pid)
```

## Outputs

Completion is reported as `RUN COMPLETE`. Under `mlmodelpathsV2/Path1/path_1.13/results/`:

- `fold_01/` through `fold_15/`: model, raw predictions, smoothed states, periods, validation states, fitted thresholds, feature manifest, fold record and console log;
- `predictions_all_folds.parquet`, `periods_all_folds.parquet`;
- `run_plan.json`, `run_summary.json`, `comparison.md`, `comparison.json`.

Path 3 additionally saves its step-1 model/predictions/periods before the refit. Raw probability columns remain raw; `smooth_*` columns contain the new rolling results. The window/formula metadata is saved in run plans, fold records and `block4_thresholds.json`. Loading thresholds through the rolling pipeline rejects a mismatched smoothing configuration. Do not pass these results through the original full-session Block 4 smoother again.

To refresh the comparison for completed folds:

```bash
"$MODEL_PY" -B mlmodelpathsV2/Path1/path_1.13/compare_with_path1.py
```

## Run the 50-point strategy after model training

Use this version’s completed `results/fold_XX/states.parquet` files:

```bash
"$MODEL_PY" -B -u mlmodelpathsV2/Path1/path_1.13/run_backtest_50pt.py --option-dir /path/to/NIFTY/Weekly
```

The wrapper uses the existing strategy in `core/50pointrebalance/50pointreb.py` through `compare_mlpaths.py`. It requires all 15 state files, the NIFTY monthly option pickles, the original Path 1 fold states, and `tradeengine2/results/baseline_50point_20261027/daily_summary.csv` for the control check. Copy those inputs to the other machine as well. The strategy rules are inherited from Path 4.1’s backtest; no trading parameters were tuned for these variants.

Outputs go to this version’s `backtest_50pt/`, including `report.md`, comparison files, equity/drawdown chart and trade records. The backtest reads one option month at a time and runs its event stream sequentially to preserve trading-state order; the 2 × 6 thread allocation applies to model training. Re-running the backtest overwrites that backtest output folder.

## Verification record

The change plan, completed changes and final validation results are in `../../29_10_26.log`. Local verification covers implementation correctness; full 15-fold training and full backtests are left for the separate training machine. This change does not claim improved predictive performance.
