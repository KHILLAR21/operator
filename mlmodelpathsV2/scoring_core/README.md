> **V2 (mlmodelpathsV2, 4 November 2026).** This folder is part of the V2 copy with the starting-score fix. **The run procedure, order and commands are in [../README.md](../README.md) - they replace any run commands below** (V2 has no `--workers` / `--threads` options, no `--skip-parent-check`, no 50-point backtest script, and needs the repeat-run test first). The description of what this path changes is still valid.

# Scoring-period paths: 36 children of the 12 model paths

Each existing path (parent) gets three children. A child is its parent with **one change**: the log loss used
for early stopping and for the test scores is calculated over **15, 10 or 5-minute** clock periods instead of
30-minute ones. A child gets credit for predicting the right regime at more points in the day.

| Parent | 15 min | 10 min | 5 min | What the parent changes vs Path 1 | Smoother |
|---|---|---|---|---|---|
| 1.1 | 1.112 | 1.113 | 1.114 | time-weighted training | full-day EWMA |
| 2.1 | 2.112 | 2.113 | 2.114 | validation capped at 48 days | full-day EWMA |
| 3.1 | 3.112 | 3.113 | 3.114 | refit on train + validation | full-day EWMA |
| 4.1 | 4.112 | 4.113 | 4.114 | time weights + 48-day cap | full-day EWMA |
| 1.12 | 1.122 | 1.123 | 1.124 | time-weighted training | rolling 60 min |
| 2.12 | 2.122 | 2.123 | 2.124 | validation capped at 48 days | rolling 60 min |
| 3.12 | 3.122 | 3.123 | 3.124 | refit on train + validation | rolling 60 min |
| 4.12 | 4.122 | 4.123 | 4.124 | time weights + 48-day cap | rolling 60 min |
| 1.13 | 1.132 | 1.133 | 1.134 | time-weighted training | rolling 30 min |
| 2.13 | 2.132 | 2.133 | 2.134 | validation capped at 48 days | rolling 30 min |
| 3.13 | 3.132 | 3.133 | 3.134 | refit on train + validation | rolling 30 min |
| 4.13 | 4.132 | 4.133 | 4.134 | time weights + 48-day cap | rolling 30 min |

Child folders: `mlmodelpathsV2/Path1/path_1.112/`, `mlmodelpathsV2/path2/path_2.122/`, and so on (each has a README
and, after the run, `results/`). The code for all 36 is in this folder.

## What changes, what does not

| | In the children |
|---|---|
| Early-stopping score (picks the number of trees) | **15 / 10 / 5-minute periods** (parent: 30) |
| Reported test log loss / accuracy / F1 | **15 / 10 / 5-minute periods** (the 30-minute numbers are saved too) |
| Features, labels, folds, embargo, test windows | same as parent |
| Validation split, class weights, time weights, refit | same as parent |
| Smoother (how much earlier minutes count) | same as parent |
| Block 4 threshold fit (reference incumbent) and states | same as parent: **30-minute** periods |
| XGBoost settings (800 rounds, early stop 50, depth 5, lr 0.05, seed 42) | same as parent |

Periods per day (09:15 to 15:29, 375 minutes):

- **15 min:** 25 periods, 09:15–09:29, 09:30–09:44, … 15:15–15:29.
- **10 min:** 38 periods, 09:15–09:24, … 15:15–15:24. The last one, 15:25–15:29, is 5 minutes long.
- **5 min:** 75 periods, 09:15–09:19, … 15:25–15:29.

Each period is scored the same way as today. The smoothed probability at the period's **last minute** is
compared with Block 2's label at that same minute, giving one log-loss term per period.

## How the run is made fast

1. **The three children of a parent train together.** Their training data and settings are identical; only
   the early-stopping score differs, and trees never depend on that score. So each fold is trained **once**,
   while the 15, 10 and 5-minute scores are all logged. Each child stops by XGBoost's own early-stopping rule
   (50 rounds without improvement), and keeps the trees up to its own stopping round. Those are exactly the
   trees a separate run would have built. One family run costs about one parent run instead of three.
2. **3.x refit is trained once.** Paths 3.x refit a new model on train + validation with step 1's tree count.
   One refit with the largest of the three counts is trained, and each child keeps its first *n* trees. This
   is identical to three separate refits.
3. **Machine use:** 2 folds at a time × 6 XGBoost threads = 12 cores (peak memory per fold was about 8.4 GB in
   the parent runs, so about 17–20 GB in total). Folds 1–2 run first as an early check (about 5–10 minutes),
   then the rest biggest first, so the longest folds don't end up running alone. Feature matrices for
   prediction are built once per batch and shared by the three children.

**Time (estimate from the parent runs, not measured):** about 2–2.5 hours per family for 1.x, 2.x and 4.x,
about 4–4.5 hours for 3.x. All 12 families take about **30–36 hours**. Training the 36 paths one by one would
take about 90 hours.

## Setup on the 12-core machine

Use the same Operator copy and Python environment as the parent paths (Python 3.14.4, XGBoost 3.4.1). Copy
this new code across: `mlmodelpathsV2/scoring_core/` and the 36 child folders. Everything else (core/, the parent
folders and their `results/`, the data) is already there from the earlier runs.

Any environment used for the parent runs works, because they all have the same pinned packages
(`~/venv_path21`, `~/venv_path41`, `.venv-rolling`). For a new one:
`python3.14 -m venv ~/venv_scoring && ~/venv_scoring/bin/pip install -r mlmodelpathsV2/scoring_core/requirements.txt`.

```bash
cd /path/to/Operator
MODEL_PY=~/venv_path21/bin/python             # or any of the environments above
"$MODEL_PY" -B mlmodelpathsV2/scoring_core/run.py list
```

`list` shows every family, its children and their status (not started / incomplete / complete).

## Step 1: preflight (about 2–3 minutes, no training)

```bash
"$MODEL_PY" -B -u mlmodelpathsV2/scoring_core/run.py 1.1 --preflight-only
```

It must end with `SCORING CHECKS PASSED`. It runs:

- **The parent's own preflight.** Checks the software versions, free RAM (22 GB for 2 workers), data files,
  feature layout, label join and fold plan.
- **The scoring checks:**
  - Block 4 is still on 30 minutes.
  - The parent's code matches the family settings: time weights, cap, refit and smoother.
  - The 15/10/5-minute periods are correct.
  - **At 30 minutes, the new code gives exactly the parent's numbers** (tested on real validation days).
  - A small XGBoost test proves that training together and stopping each child separately gives the same
    trees as separate runs.
  - The children's `results/` folders are empty.

## Step 2: run

**All 36 paths, one family after another (recommended):**

```bash
nohup "$MODEL_PY" -B -u mlmodelpathsV2/scoring_core/run.py all > mlmodelpathsV2/scoring_core/run_console.txt 2>&1 &
tail -f mlmodelpathsV2/scoring_core/run_console.txt
```

Families run in this order: 1.1, 2.1, 3.1, 4.1, then 1.12 … 4.12, then 1.13 … 4.13. Each family runs its
preflight first. Families that are already complete are skipped, so after an interruption you can run `all`
again. First move or delete the results of the family that was interrupted; `list` shows which one.

**One family (its 3 children):**

```bash
nohup "$MODEL_PY" -B -u mlmodelpathsV2/scoring_core/run.py 2.12 > mlmodelpathsV2/scoring_core/run_2.12.txt 2>&1 &
```

A child id also works and runs its whole family: `run.py 2.124` trains 2.122, 2.123 and 2.124.

**Progress of a fold:** the run prints the exact command. The live console is in the 15-minute child, e.g.
`tail -f mlmodelpathsV2/path2/path_2.122/results/fold_15/console.txt`. At the end of the fold it is copied to
the other two children.

**Stop everything** (all workers, and all families when running `all`):

```bash
kill -- -$(cat mlmodelpathsV2/scoring_core/run.pid)
```

A family always runs all 15 folds from scratch. If a family failed or was stopped, delete its three children's
`results/` folders before running it again (the run refuses to start otherwise).

## Reproduction check against the parent (runs on every fold)

The parent's own 30-minute score is logged in the same run. It never affects when training stops. After
training it is replayed through the same early-stopping rule, and must give the **same best round and the same
score** as the parent's saved `results/fold_XX/fold_record.json`. This proves the family run trains exactly the
parent's model.

- If it differs, that fold stops with `parent reproduction check FAILED` and the run stops. Report it and
  don't work around it.
- If the parent's results are not on the machine, the check is skipped and the console says so.
- Use `--skip-parent-check` only if the parent results are known to be out of date (for example, the data was
  rebuilt since the parent ran).

Each fold's console line shows the result, e.g. `parent check: SAME`.

## Outputs (per child, in `results/`)

- `fold_01/` … `fold_15/`, each with:
  - `model.json` and `importance.json`;
  - `predictions.parquet` (raw minute probabilities);
  - `states.parquet` (Block 4 states);
  - `periods.parquet` (30-minute periods, same format as the parent);
  - `periods_<N>min.parquet` (this child's periods);
  - `validation_states.parquet` and `block4_thresholds.json`;
  - `feature_manifest.json`, `fold_record.json` and `console.txt`;
  - 3.x only: also `step1_model.json`, `step1_predictions.parquet`, `step1_periods.parquet` and
    `step1_periods_<N>min.parquet`.
- `predictions_all_folds.parquet`, `periods_all_folds.parquet` (30-minute) and
  `periods_<N>min_all_folds.parquet`.
- `summary.md` / `summary.json`: pooled and per-fold test results at N minutes, and at 30 minutes.
- `run_plan.json`, `run_summary.json`.

In `fold_record.json`, `metrics` holds the N-minute test scores (this child's unit) and `metrics_30min` holds
the 30-minute ones. `family_training` shows each sibling's stopping round and the parent check result.
`states.parquet` has the same format as the parent's, so the existing backtest tools can read it.

## Files in this folder

| File | What it does |
|---|---|
| `run.py` | Command line: `list`, one family, `all`; preflight, parallel folds, pooled outputs, summaries |
| `engine.py` | One fold of one family: the parent's fold procedure with the scoring change (marked `SCORING CHANGE`) |
| `periods.py` | N-minute periods: early-stopping scorer, period tables, metrics (the parent's code with N as a parameter) |
| `early_stop.py` | One unchanged `xgboost.callback.EarlyStopping` per child in a single training run |
| `checks.py` | The scoring checks run by preflight |
| `families.py` | The 12 parents, their settings and the 36 child ids and folders |
| `requirements.txt` | Pinned package versions (same as the parents) |

Nothing in `core/`, `mlmodelpathsV2/rolling_core/` or the parent folders is modified. The parents' own files are
imported and used as they are.

## Note on the .12 / .13 families

The earlier result (30 October) was that the 60 and 30-minute rolling windows barely change anything, because
the EWMA already gives almost no weight to minutes older than 30 minutes (0.75^30 ≈ 0.0002). The x.12x and
x.13x children will therefore most likely come out almost identical to the x.1x children. That is why the x.1
families run first; you can stop after them if the .12/.13 results are not needed.
