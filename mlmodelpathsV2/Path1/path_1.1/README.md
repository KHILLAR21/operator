> **V2 (mlmodelpathsV2, 4 November 2026).** This folder is part of the V2 copy with the starting-score fix. **The run procedure, order and commands are in [../../README.md](../../README.md) - they replace any run commands below** (V2 has no `--workers` / `--threads` options, no `--skip-parent-check`, no 50-point backtest script, and needs the repeat-run test first). The description of what this path changes is still valid.

# Path 1.1: XGBoost regime model with recent days weighted more

## What this is

Path 1.1 is the original ATM ±15 XGBoost model (**Path 1**: `output/block3_no_vega_atm15_2026-10-15/`, 15 folds) with **one model change**:

| | Path 1 (original) | Path 1.1 |
|---|---|---|
| Weight of a training minute | class weight | class weight **× time weight** |

- **time weight** = `0.5 ^ (age / 250)`, where age is the number of trading days before the fold's last training day (the newest day = 0). A day 250 trading days older counts half as much.
- The time weights are **scaled to an average of 1 in every fold**. This changes only the balance between old and new days, not the total weight, so XGBoost's other settings act exactly as in Path 1.
- The class weights are Path 1's, unchanged (inverse frequency, from plain label counts).

**Why:** today a minute from 2021 teaches the model as much as a minute from 2025. Markets change: OI levels, expiry rules, volatility. Giving recent days more say should make the model fit the market it will actually trade.

**Unchanged from Path 1:**
- the same Block 2 labels and 1,087 features (33 market + ATM ±15 chain)
- the same XGBoost settings
- **validation is the last 20% of the training window, scored without time weights**, with the same early stopping and Block 4 thresholds
- the same 20-day embargo and 15 test windows, and the same evaluation

The model code is the original, **imported from the Operator project, not rewritten**. In `run_path_1_1.py` every line that differs from Path 1's `run_atm15.py` is marked `PATH 1.1 CHANGE`:

1. **Model:** 3 lines multiply the time weight onto the class weight. A diff against `run_atm15.py` shows only these lines plus the record entry.
2. **Speed only:** 2 folds train at the same time, with 6 XGBoost threads each (Path 1 used 1 fold × 4 threads). Each fold is independent and seeded, so this changes no fold's model.
3. **Bookkeeping:** results go to `results/`, each fold writes its own log, and the fold record gets a `path_1_1` entry. All 15 folds always run from scratch: no fold selection and no resume.

---

## Files in this folder

| File | What it does |
|---|---|
| `run_path_1_1.py` | The run: preflight, then all 15 folds, then pooled files and the comparison |
| `preflight.py` | Checks before the run (about 1 min); `run_path_1_1.py` also runs it automatically |
| `compare_with_path1.py` | Path 1.1 vs Path 1. Works on finished folds, so it can also be used during the run |
| `common11.py` | Input paths, wiring to the original code, the time weights |
| `requirements.txt` | Pinned package versions (the same as Path 1) |

---

## What it needs from the Operator project

Nothing is copied into this folder. The whole `Operator` folder must be on the machine **as of 2026-10-28 or later** (the preflight checks that `core/` is current), with these paths (all relative to the `Operator` folder):

**Data (read only)**

| What | Path | Size |
|---|---|---|
| Block 1 market features | `output/block1/market_2021-07-01_2026-10-09.parquet` | 235 MB |
| Block 2 labels (final) | `output/block2_no_vega_exp_slowmove_2026-10-14/minute_by_minute_2021-06-01_2026-10-09.parquet` | 36 MB |
| ATM ±15 chain cache (1,293 day files) | `output/block3_no_vega_atm15_2026-10-15/atm15_cache/` | 3.3 GB |
| ATM ±15 layout | `output/block3_no_vega_atm15_2026-10-15/atm15_layout.json` | small |
| 33-feature list + fold plan reference | `output/block3_no_vega_exp_2026-10-14/fold_01 … fold_15/` (`feature_manifest.json`, `fold_record.json`) | small |
| Path 1 results (for the comparison) | `output/block3_no_vega_atm15_2026-10-15/fold_01 … fold_15/` (`fold_record.json`, `periods.parquet`, `feature_manifest.json`) | small |

**Code (imported, unchanged)**

| What | Path |
|---|---|
| Block 3 model code | `core/block3_model/` |
| Block 4 state code | `core/block4_state/` |
| Time grid | `core/block1_slice/` |
| Chain layout + day matrix | `mlmodel/output/block3_no_vega_all_strikes_2026-10-14/chain.py` |
| ATM ±15 layout + cache reader | `output/block3_no_vega_atm15_2026-10-15/atm15.py` |

The preflight checks every one of these and stops with a clear message if anything is missing.

---

## Machine and software

- Built for **12 CPU cores and 30 GB RAM**: 2 folds at a time × 6 threads, about 9 GB RAM per big fold. Don't run it on the 2-core / 7 GB development machine.
- **Run Path 2.1 and Path 1.1 one after the other, never at the same time.** Each one uses the whole machine.
- **Python 3.14.4** with the pinned packages. If the environment from Path 2.1 (`~/venv_path21`) already exists on this machine, reuse it: the packages are the same. Otherwise:

```bash
cd /path/to/Operator
python3.14 -m venv ~/venv_path21
~/venv_path21/bin/pip install -r mlmodelpathsV2/path_1.1/requirements.txt
```

The xgboost version must be exactly 3.4.1, because a different version can build different trees. The preflight fails if it isn't.

**Setup check:** Path 2.1's folds 1–2 reproduce Path 1 and print `SAME (OK)`. If that passed on this machine, the setup is proven correct for Path 1.1 too, since it uses the same code, data and packages. In Path 1.1 every fold is weighted, so no fold can reproduce Path 1 by itself.

All commands below are run from the `Operator` folder with `PY=~/venv_path21/bin/python`.

---

## Step 1: preflight (about 1 minute)

```bash
PY=~/venv_path21/bin/python
$PY -u mlmodelpathsV2/path_1.1/preflight.py
```

It must end with **`PREFLIGHT PASSED`**. It checks:
- versions, CPU and RAM (at least 22 GB available)
- that every input is in place and `core/` is current
- the cache is complete (1,293 days)
- the label join (484,875 minutes)
- that the fold plan is identical to Path 1
- the time weights: average exactly 1, rising with date, half weight per 250 days

It prints two tables that must match this one:

| Fold | Fit (trees learn) | Days | Validation (= Path 1) | Days | Test (= Path 1) | Newest / oldest weight | Effective days |
|---|---|---|---|---|---|---|---|
| 1 | 2021-07-01 → 2021-10-05 | 66 | 2021-10-06 → 2021-10-28 | 16 | 2021-12-01 → 2022-03-31 | 1.093 / 0.913 | 60.4 |
| 2 | 2021-07-01 → 2022-01-11 | 132 | 2022-01-12 → 2022-02-28 | 33 | 2022-04-01 → 2022-07-29 | 1.193 / 0.829 | 110.7 |
| 3 | 2021-07-01 → 2022-04-21 | 198 | 2022-04-22 → 2022-07-01 | 50 | 2022-08-01 → 2022-11-30 | 1.298 / 0.752 | 152.6 |
| 4 | 2021-07-01 → 2022-07-22 | 263 | 2022-07-25 → 2022-11-01 | 66 | 2022-12-01 → 2023-03-31 | 1.407 / 0.680 | 187.0 |
| 5 | 2021-07-01 → 2022-11-02 | 330 | 2022-11-03 → 2023-02-28 | 82 | 2023-04-03 → 2023-07-31 | 1.524 / 0.612 | 216.5 |
| 6 | 2021-07-01 → 2023-02-02 | 394 | 2023-02-03 → 2023-07-03 | 98 | 2023-08-01 → 2023-11-30 | 1.641 / 0.552 | 240.0 |
| 7 | 2021-07-01 → 2023-05-16 | 459 | 2023-05-17 → 2023-10-31 | 115 | 2023-12-01 → 2024-03-28 | 1.765 / 0.496 | 260.0 |
| 8 | 2021-07-01 → 2023-08-16 | 523 | 2023-08-17 → 2024-02-27 | 131 | 2024-04-01 → 2024-07-31 | 1.892 / 0.445 | 276.5 |
| 9 | 2021-07-01 → 2023-11-21 | 588 | 2023-11-22 → 2024-07-02 | 147 | 2024-08-01 → 2024-11-29 | 2.025 / 0.398 | 290.4 |
| 10 | 2021-07-01 → 2024-02-27 | 654 | 2024-02-28 → 2024-10-29 | 163 | 2024-12-02 → 2025-03-28 | 2.164 / 0.354 | 302.3 |
| 11 | 2021-07-01 → 2024-06-07 | 719 | 2024-06-10 → 2025-02-27 | 180 | 2025-04-01 → 2025-07-31 | 2.305 / 0.315 | 312.0 |
| 12 | 2021-07-01 → 2024-09-13 | 786 | 2024-09-16 → 2025-07-03 | 196 | 2025-08-01 → 2025-11-28 | 2.454 / 0.278 | 320.3 |
| 13 | 2021-07-01 → 2024-12-18 | 850 | 2024-12-19 → 2025-10-30 | 212 | 2025-12-01 → 2026-03-30 | 2.600 / 0.247 | 327.0 |
| 14 | 2021-07-01 → 2025-03-21 | 914 | 2025-03-24 → 2026-02-26 | 229 | 2026-04-01 → 2026-07-31 | 2.749 / 0.219 | 332.5 |
| 15 | 2021-07-01 → 2025-07-01 | 980 | 2025-07-02 → 2026-07-03 | 245 | 2026-08-03 → 2026-10-09 | 2.905 / 0.193 | 337.3 |

Each fold also has a 20-trading-day embargo between validation and test, the same as Path 1.

"Effective days" is how many equally weighted days the weighting is worth. In fold 15, the weight share by year is 2021 2.9%, 2022 9.8%, 2023 19.0%, 2024 37.5%, 2025 30.7%. With equal weights, each full year would be about 25%.

---

## Step 2: start the run

```bash
PY=~/venv_path21/bin/python
rm -rf mlmodelpathsV2/path_1.1/results            # only if an earlier attempt left results behind
setsid nohup $PY -u mlmodelpathsV2/path_1.1/run_path_1_1.py > mlmodelpathsV2/path_1.1/run_console.txt 2>&1 &
```

- It runs in the background and survives closing the terminal or SSH session.
- It runs the preflight again, then all 15 folds: **folds 1 and 2 first** (about 5 min, as a smoke test of the whole fold procedure), then the rest biggest first (15, 14, 13, …).
- **Expected time: roughly 4–6 hours.** This is an estimate: Path 1 took 13.8 h on 4 threads with less RAM. Folds 15 and 14 run together and take the longest.

---

## Step 3: checks while it runs

Only these checks are needed.

**A. In the first minute**, `cat mlmodelpathsV2/path_1.1/run_console.txt` must show:
- `PREFLIGHT PASSED`
- `RUN START …: 15 folds, 2 at a time x 6 threads, order [1, 2, 15, 14, 13, …]`

**B. Smoke test (after about 5–10 minutes).** Folds 1 and 2 print `DONE`. That proves the whole fold procedure works end to end with the weights: training, early stopping, Block 4 thresholds, test and records.

**C. Every finished fold** prints two lines like:
```
[02:41:10] fold 15 DONE (5/15)  150 min  val=245d fit_end=2025-07-01  best_it=…  rss=7.9GB
      time weights: newest 2.9053 / oldest 0.1925 (x15.09), mean 1.0, effective 337.3 of 980 days, share by year {…}
```
- `val` and `fit_end` must match the table above (they are Path 1's).
- `mean` must be **1.0**.
- `newest` / `oldest` must match the table.

**D. Machine load** (any time):
- `free -g`: used memory stays below about 25 GB
- `top`: two python processes at about 600% CPU each

**E. Live progress of a fold** (optional):
```bash
tail -f mlmodelpathsV2/path_1.1/results/fold_15/console.txt
```
A line `[100] val-period_mlogloss:…` appears every 100 boosting rounds.

**Checks built into every fold** (from Path 1, no action needed). The run stops by itself if any of these fails:
- every day has 375 labelled minutes
- no duplicates, no missing or illegal labels, train dates before test dates
- no all-missing or constant features, no leakage
- data shape matches the frames
- re-predicting validation reproduces the early-stopping score
- the Block 4 state stream equals the period smoothing
- the time weights are defined for every training day (otherwise the run stops)

If a fold fails, `run_console.txt` says `RUN FAILED in fold N`, all workers are stopped, and the error is in `results/fold_N/console.txt`.

---

## Step 4: when it finishes

`run_console.txt` ends with **`RUN COMPLETE`**. Then read **`mlmodelpathsV2/path_1.1/results/comparison.md`**:

| Section | What it shows |
|---|---|
| A. Fold plan check | every fold `OK` (train, validation, embargo and test identical to Path 1, weights average 1) and the weight share of 2025 / 2026 |
| B. Per fold | test log loss, accuracy, macro F1 and recall per regime, Path 1 vs 1.1 |
| C. Pooled | all folds, and **calendar 2026** separately |
| D. Bootstrap | whether the log-loss difference is real (95% range below 0 = Path 1.1 better) |

The 2026 section is the one to look at:
- log loss lower
- STICKY recall up
- "called / actual" closer for STICKY and SLOW

`compare_with_path1.py` can also be run during the run to see the folds finished so far:
```bash
$PY -u mlmodelpathsV2/path_1.1/compare_with_path1.py
```

**Outputs in `results/`**, the same layout as Path 1:

| File | Contents |
|---|---|
| `fold_01 … fold_15/` | `model.json`, `fold_record.json`, `feature_manifest.json`, `importance.json`, `predictions.parquet`, `periods.parquet`, `states.parquet`, `validation_states.parquet`, `block4_thresholds.json`, `console.txt` |
| `predictions_all_folds.parquet`, `periods_all_folds.parquet` | pooled test minutes and periods |
| `run_plan.json`, `run_summary.json` | settings, order, time per fold, wall time |
| `comparison.md`, `comparison.json` | Path 1.1 vs Path 1 |

---

## Stopping, failure, restart

- **Stop everything** (the main process and both workers):
  ```bash
  kill -- -$(cat mlmodelpathsV2/path_1.1/run.pid)
  ```
- **Out of memory**: if `RUN FAILED … BrokenProcessPool` appears, or the preflight RAM check fails, run one fold at a time with all threads:
  ```bash
  rm -rf mlmodelpathsV2/path_1.1/results
  setsid nohup $PY -u mlmodelpathsV2/path_1.1/run_path_1_1.py --workers 1 --threads 12 > mlmodelpathsV2/path_1.1/run_console.txt 2>&1 &
  ```
  This is slower (about one fold's RAM, about 9 GB), and the model setup is the same.
- **Restart**: there is no resume, by design. Delete `results/` and start again from Step 2.
