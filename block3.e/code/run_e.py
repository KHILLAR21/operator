"""v3.e2c.122 - v3.e2c.12 with the log loss over 15-minute periods (early stopping and reports, 30-minute report kept; smoother: 60-minute rolling (Path 1.12)); training unchanged  # V3 CHANGE (period)

v3.e2c.12 - block3.e2c with Path 1.12's 60-minute rolling smoother (early-stopping score and reports); training unchanged  # V3 CHANGE (smoother)

Block 3.e2c - block3.e2b with time weights: every learned minute weighs Path 1 class weight x time weight  # E2C CHANGE
0.5 ** (age / 250), age = trading days before the newest learned day (common_e.time_weights).  # E2C CHANGE

Block 3.e2b: one XGBoost model walking forward: daily validation learning, rounds NOT fixed: every learned  # E2B CHANGE
day's rounds are picked by Path 1's early stopping on the validation days not learned yet; new trees learn ALL  # E2B CHANGE
days learned so far with equal weight (Path 1 class weights only).  # E2B CHANGE

Per fold (plan_e.py), with the model carried over from the previous fold:

    learn    fold 1: the first 4 calendar months, trained from scratch with Path 1's early stopping (up to
                     800 rounds, stop after 50 without improvement, period log loss) where the exam is the fold's
                     30 validation days as one block; the model is trimmed to the best round.
             fold k: the previous fold's 30 test days, rounds by early stopping (up to 800, patience 50) with the  # E2B CHANGE
                     fold's 30 validation days as the exam; 0 rounds kept if no new round beats the model.  # E2B CHANGE
    validate for each of the 30 validation days: predict the day with the model learned up to the day before,
             then learn the day, trained on every day learned so far:  # E2B CHANGE
               days 1-20:  early stopping, exam = the validation days after it (day 20: days 21-30);  # E2B CHANGE
               days 21-30: day 20's count of rounds, each.  # E2B CHANGE
    test     30 days, predicted with one fixed model (the one after validation day 30). No learning.

Everything else is Path 1's (Operator/output/block3_no_vega_atm15_2026-10-15/run_atm15.py): XGBoost params and
seed, multi:softprob, class weights (core train.class_weights, recomputed on all learned minutes at every
learning step), early-stopping metric (period log loss, unweighted), features (33 market + ATM +-15 chain), data
container (QuantileDMatrix streamed day by day, --extmem for the large folds), test scoring (30-minute periods,
EWMA smoothing) and minute metrics. No Block 4: no thresholds, no states.

    python -u block3.e/code/run_e.py [--until N] [--batch-days 10] [--extmem] [--collect]
        --until N   stop after fold N (the run resumes after the last finished fold on the next call)
        --extmem    learning / exam matrices as xgboost.ExtMemQuantileDMatrix, pages cached on disk
        --collect   only pool results_e2b/fold_*/ into the pooled files  # E2B CHANGE
"""

from __future__ import annotations

import argparse
import json
import resource
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_e as G  # noqa: E402  (paths, original code wiring, loaders, settings)
import plan_e as PL  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402

from core.block3_model import config as C  # noqa: E402
from core.block3_model import dataset as D  # noqa: E402
from core.block3_model import evaluate as E  # noqa: E402
from core.block3_model import features as F  # noqa: E402
from core.block3_model import predict as P  # noqa: E402
from mlmodelpaths.rolling_core import train as T  # noqa: E402  # V3 CHANGE (smoother): period_frame with the rolling smoother
from mlmodelpaths.rolling_core import periods as P4  # noqa: E402  # V3 CHANGE (smoother): rolling smoother (period smoothing + period log loss only)
from mlmodelpaths.scoring_core import periods as SP  # noqa: E402  # V3 CHANGE (period): N-minute periods (Path 1.112's code)

A, CH = G.A, G.CH
OUT = G.RESULTS


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def base_score_of(booster: xgb.Booster) -> list[float]:
    raw = json.loads(booster.save_config())["learner"]["learner_model_param"]["base_score"]
    return [float(v) for v in raw.strip("[]").split(",")]


# ------------------------------------------------------------- data: Path 1's containers, unchanged ---
class Days:
    """Per-date row blocks of a joined frame (sorted by Date, stamp) + the cached chain of each date."""

    def __init__(self, frame: pd.DataFrame, base_feats: list[str], lay: CH.Layout, cols: np.ndarray):
        self.frame, self.lay, self.cols = frame, lay, cols
        self.base = frame[base_feats].to_numpy(dtype=np.float32)
        self.dates = list(dict.fromkeys(frame["Date"]))
        starts = np.flatnonzero(np.r_[True, frame["Date"].to_numpy()[1:] != frame["Date"].to_numpy()[:-1]])
        self.bounds = dict(zip(self.dates, zip(starts, np.r_[starts[1:], len(frame)])))

    def matrix(self, date: str) -> np.ndarray:
        a, b = self.bounds[date]
        chain = CH.dense_day(A.load_day(date), b - a, self.cols, self.lay.n_cols)
        return np.hstack([self.base[a:b], chain])

    def rows(self, dates: list[str]) -> pd.DataFrame:
        """Every minute of `dates`, in matrix row order."""
        return pd.concat([self.frame.iloc[self.bounds[d][0]:self.bounds[d][1]] for d in dates], ignore_index=True)


class DayIter(xgb.DataIter):
    def __init__(self, days: Days, dates: list[str], y: dict | None, w: dict | None, batch_days: int,
                 feats: list[str], cache_prefix: str | None = None):
        self.days, self.y, self.w, self.feats = days, y, w, feats
        self.batches = [dates[i:i + batch_days] for i in range(0, len(dates), batch_days)]
        self.i = 0
        super().__init__(release_data=True, cache_prefix=cache_prefix)

    def next(self, input_data) -> bool:
        if self.i >= len(self.batches):
            return False
        ds = self.batches[self.i]
        X = np.vstack([self.days.matrix(d) for d in ds])
        kw = {}
        if self.y is not None:
            kw["label"] = np.concatenate([self.y[d] for d in ds])
            kw["weight"] = np.concatenate([self.w[d] for d in ds])
        input_data(data=X, feature_names=self.feats, **kw)
        self.i += 1
        return True

    def reset(self) -> None:
        self.i = 0


def chain_columns(dates: list[str], lay: CH.Layout) -> tuple[np.ndarray, dict[str, int]]:
    """Chain columns with >= 2 distinct values over `dates` (Path 1's screen)."""
    cnt = np.zeros(lay.n_cols); mn = np.full(lay.n_cols, np.inf); mx = np.full(lay.n_cols, -np.inf)
    for d in dates:
        st = A.load_day(d)["stats"]
        cnt += st[0]; mn = np.minimum(mn, st[1]); mx = np.maximum(mx, st[2])
    allnan = cnt == 0
    const = ~allnan & (mx <= mn)
    keep = np.flatnonzero(~allnan & ~const)
    return keep, {"all_missing_in_training_window": int(allnan.sum()), "constant_in_training_window": int(const.sum())}


# ------------------------------------------------------------- the model that walks forward ---
class Learner:
    """One booster + the ordered list of learned days. Every learning step trains on ALL learned days."""

    def __init__(self, days: Days, y_by: dict[str, np.ndarray], feats: list[str], batch_days: int,
                 extmem: bool, cache_dir: Path):
        self.days, self.y_by, self.feats = days, y_by, feats
        self.batch_days, self.extmem, self.cache_dir = batch_days, extmem, cache_dir
        self.booster: xgb.Booster | None = None
        self.learned: list[str] = []
        self.steps: list[dict] = []
        self.base_score: list[float] | None = None
        self.class_w: dict[int, float] = {}
        self.time_w: dict[str, float] = {}  # E2C CHANGE
        self.params = dict(C.XGB_PARAMS)
        self.params.pop("eval_metric", None)
        self.params["disable_default_eval_metric"] = 1

    @property
    def n_rounds(self) -> int:
        return 0 if self.booster is None else self.booster.num_boosted_rounds()

    def weights(self, dates: list[str]) -> dict[str, np.ndarray]:
        """Minute weights of the learned days: Path 1 class weights from ALL learned minutes x time weight."""  # E2C CHANGE
        y = np.concatenate([self.y_by[d] for d in dates])
        self.class_w = T.class_weights(y)
        self.time_w = G.time_weights(dates)  # E2C CHANGE: recomputed every step, the newest learned day has age 0
        return {d: T._weights(self.y_by[d], self.class_w) * self.time_w[d] for d in dates}  # E2C CHANGE

    def _add(self, new_dates: list[str]) -> None:
        new_dates = list(new_dates)
        if not new_dates or new_dates != sorted(new_dates) or (self.learned and new_dates[0] <= self.learned[-1]):
            raise RuntimeError("days must be learned once, in date order")
        self.learned += new_dates

    def _matrix(self, dates: list[str], y: bool, ref=None, tag: str = "tr"):
        w = self.weights(dates) if y else None
        it_args = (self.days, dates, self.y_by if y else None, w, self.batch_days, self.feats)
        if self.extmem:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            return xgb.ExtMemQuantileDMatrix(DayIter(*it_args, cache_prefix=str(self.cache_dir / tag)), ref=ref)
        return xgb.QuantileDMatrix(DayIter(*it_args), ref=ref)

    def _check_base_score(self) -> None:
        bs = base_score_of(self.booster)
        if self.base_score is None:
            self.base_score = bs
        elif not np.allclose(bs, self.base_score, rtol=0, atol=0):
            raise RuntimeError(f"starting score changed while learning: {bs} != {self.base_score}")

    def _record(self, kind: str, new_dates: list[str], before: int, t0: float, **extra) -> dict:
        s = {"kind": kind, "new_first": new_dates[0], "new_last": new_dates[-1], "n_new_days": len(new_dates),
             "learned_first": self.learned[0], "learned_last": self.learned[-1], "n_learned_days": len(self.learned),
             "rounds_before": before, "rounds_added": self.n_rounds - before, "rounds_after": self.n_rounds,
             "class_weights": {C.CLASSES[i]: round(v, 6) for i, v in self.class_w.items()},
             "time_weight_newest_oldest": ([round(self.time_w[self.learned[-1]], 6),  # E2C CHANGE
                                            round(self.time_w[self.learned[0]], 6)]  # E2C CHANGE
                                           if self.learned[-1] in self.time_w else None),  # E2C CHANGE
             "seconds": round(time.time() - t0, 1), **extra}
        self.steps.append(s)
        return s

    def learn_fixed(self, new_dates: list[str], n_rounds: int, kind: str) -> dict:
        """Learn `new_dates`: add exactly n_rounds rounds, trained on ALL learned days."""
        t0, before = time.time(), self.n_rounds
        self._add(new_dates)
        if n_rounds > 0:  # E2B CHANGE: day 20's count can be 0 - then nothing is trained
            dtr = self._matrix(self.learned, y=True)
            self.booster = xgb.train(self.params, dtr, num_boost_round=n_rounds, xgb_model=self.booster)
            del dtr
            shutil.rmtree(self.cache_dir, ignore_errors=True)
        self._check_base_score()
        return self._record(kind, list(new_dates), before, t0, rule=f"fixed {n_rounds} rounds")

    def learn_es(self, new_dates: list[str], exam_dates: list[str], kind: str) -> dict:
        """Learn `new_dates` with Path 1's early stopping: rounds trained on ALL learned days, after each round the
        period log loss of `exam_dates` (never learned at this point); keep the rounds up to the best one, or none
        when no new round beats the current model on the exam."""  # E2B CHANGE
        t0, before = time.time(), self.n_rounds
        if set(exam_dates) & set(self.learned) or set(exam_dates) & set(new_dates):
            raise RuntimeError("the exam days must not be learned")
        self._add(new_dates)
        dtr = self._matrix(self.learned, y=True)
        dex = self._matrix(list(exam_dates), y=False, ref=dtr, tag="exam")
        ex = self.days.rows(list(exam_dates))
        scorer = SP.FamilyScorer(P4, ex["Date"].to_numpy(), ex["pos"].to_numpy(),  # V3 CHANGE (period): N-minute periods,
                                 D.encode_or_missing(ex[C.TARGET]), {G.ES_NAME: G.SCORE_MINUTES})  # V3 CHANGE (period): unweighted (Path 1)
        start_value = None  # E2B CHANGE: the exam score of the model before this step (0 new rounds)
        if self.booster is not None:  # E2B CHANGE
            p0 = self.booster.predict(dex, iteration_range=(0, before))  # E2B CHANGE
            start_value = float(scorer.log_losses(p0.reshape(-1, len(C.CLASSES)))[0][1])  # E2B CHANGE  # V3 CHANGE (period)
        history: dict = {}
        booster = xgb.train(self.params, dtr, num_boost_round=C.NUM_ROUNDS, evals=[(dex, "val")],
                            custom_metric=scorer.metric(dex), maximize=False,  # V3 CHANGE (period)
                            early_stopping_rounds=C.EARLY_STOPPING_ROUNDS, evals_result=history,
                            verbose_eval=100, xgb_model=self.booster)
        del dtr, dex
        shutil.rmtree(self.cache_dir, ignore_errors=True)
        curve = history["val"][G.ES_NAME]  # V3 CHANGE (period)
        best = int(booster.best_iteration)                    # absolute round index (0-based)
        if start_value is None or curve[best - before] < start_value:  # E2B CHANGE
            self.booster = booster[:best + 1]                 # drop the patience rounds after the best one
        # else: no new round beats the model -> keep it as it was (0 new rounds)  # E2B CHANGE
        self._check_base_score()
        return self._record(kind, list(new_dates), before, t0, rule="early stopping", start_value=start_value,  # E2B CHANGE
                            exam_first=exam_dates[0], exam_last=exam_dates[-1], n_exam_days=len(exam_dates),
                            max_rounds=C.NUM_ROUNDS, patience=C.EARLY_STOPPING_ROUNDS,
                            rounds_evaluated=len(curve), best_value=float(curve[best - before]),
                            n_exam_periods=scorer.n_periods(G.ES_NAME))  # V3 CHANGE (period)

    def predict(self, date: str) -> np.ndarray:
        """The 4 probabilities of every minute of `date` with every round of the current model."""
        if date in self.learned:
            raise RuntimeError(f"{date} was already learned: its prediction would not be honest")
        X = self.days.matrix(date)
        return self.booster.inplace_predict(X, iteration_range=(0, self.n_rounds), missing=np.nan
                                            ).reshape(-1, len(C.CLASSES))


# ------------------------------------------------------------- one fold ---
def walk_fold(fold: PL.EFold, L: Learner) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], int]:
    """The fold's learning / prediction sequence. Returns validation and test probabilities per day and the
    number of rounds of the model that predicted the test."""
    if fold.idx == 1:
        L.learn_es(list(fold.learn_dates), list(fold.val_dates), kind="initial")
    else:
        L.learn_es(list(fold.learn_dates), list(fold.val_dates), kind="previous_test")  # E2B CHANGE
    val_p, day_count = {}, None  # E2B CHANGE
    for i, d in enumerate(fold.val_dates, 1):  # E2B CHANGE
        val_p[d] = L.predict(d)                               # model learned up to the day before
        if i <= G.ES_LAST_DAY:  # E2B CHANGE: exam = the validation days after day i
            s = L.learn_es([d], list(fold.val_dates[i:]), kind="validation_day")  # E2B CHANGE
            if i == G.ES_LAST_DAY:  # E2B CHANGE
                day_count = s["rounds_added"]  # E2B CHANGE
        else:  # E2B CHANGE
            L.learn_fixed([d], day_count, kind="validation_day")  # E2B CHANGE: day 20's count
    test_rounds = L.n_rounds
    test_p = {d: L.predict(d) for d in fold.test_dates}       # one fixed model, no learning
    if L.n_rounds != test_rounds:
        raise RuntimeError("the model changed during the test")
    return val_p, test_p, test_rounds


def score(frame: pd.DataFrame, proba: np.ndarray) -> tuple[pd.DataFrame, dict, dict, pd.DataFrame, dict]:  # V3 CHANGE (period)
    """Path 1's test scoring: 30-minute periods (EWMA, reset per session) + minute metrics."""
    periods = SP.period_frame(P4, frame, proba, G.SCORE_MINUTES, C.TARGET)  # V3 CHANGE (period): N-minute periods
    m = SP.period_metrics(P4, periods, G.SCORE_MINUTES)  # V3 CHANGE (period)
    periods30 = T.period_frame(frame, proba)  # V3 CHANGE (period): the 30-minute report, kept for comparison
    m30 = P4.period_metrics(periods30)  # V3 CHANGE (period)
    y = D.encode_or_missing(frame[C.TARGET])
    lab = y >= 0
    m_minute = E.metrics(y[lab], proba[lab].argmax(axis=1), proba[lab])
    return periods, m, m_minute, periods30, m30  # V3 CHANGE (period)


def run_fold(fold: PL.EFold, L: Learner, manifest: dict) -> dict:
    t0 = time.time()
    fold_dir = OUT / f"fold_{fold.idx:02d}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    (fold_dir / "feature_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    first_step = len(L.steps)
    val_p, test_p, test_rounds = walk_fold(fold, L)

    va = L.days.rows(list(fold.val_dates))
    te = L.days.rows(list(fold.test_dates))
    p_va = np.vstack([val_p[d] for d in fold.val_dates])
    p_te = np.vstack([test_p[d] for d in fold.test_dates])
    T.minute_output(va, p_va, fold.idx).to_parquet(fold_dir / "validation_predictions.parquet", index=False)
    T.minute_output(te, p_te, fold.idx).to_parquet(fold_dir / "predictions.parquet", index=False)
    va_periods, val_m, val_minute, va_periods30, val_m30 = score(va, p_va)  # V3 CHANGE (period)
    te_periods, m, m_minute, te_periods30, m30 = score(te, p_te)  # V3 CHANGE (period)
    va_periods.insert(2, "fold", fold.idx)
    te_periods.insert(2, "fold", fold.idx)
    va_periods30.insert(2, "fold", fold.idx)  # V3 CHANGE (period)
    te_periods30.insert(2, "fold", fold.idx)  # V3 CHANGE (period)
    va_periods.to_parquet(fold_dir / f"validation_periods_{G.SCORE_MINUTES}min.parquet", index=False)  # V3 CHANGE (period)
    te_periods.to_parquet(fold_dir / f"periods_{G.SCORE_MINUTES}min.parquet", index=False)  # V3 CHANGE (period)
    va_periods30.to_parquet(fold_dir / "validation_periods.parquet", index=False)  # V3 CHANGE (period): 30-minute
    te_periods30.to_parquet(fold_dir / "periods.parquet", index=False)  # V3 CHANGE (period): 30-minute

    L.booster.save_model(str(fold_dir / "model.json"))         # the model that predicted the test
    imp = L.booster.get_score(importance_type=C.IMPORTANCE_TYPE)
    (fold_dir / "importance.json").write_text(json.dumps(imp, indent=2), encoding="utf-8")

    steps = L.steps[first_step:]
    record = {
        "fold": fold.idx, "path": G.PATH_NAME,
        "smoothing": G.SMOOTHING,  # V3 CHANGE (smoother)
        "model": "Path 1 XGBoost (multi:softprob, Path 1 params + class weights) carried through all folds; "
                 "validation learned day by day, rounds by early stopping on the unlearned validation days "  # E2B CHANGE
                 f"(days 1-{G.ES_LAST_DAY}), then day {G.ES_LAST_DAY}'s count; learned days weighted by class weight x time "  # E2C CHANGE
                 f"weight (half-life {G.HALF_LIFE_DAYS} trading days)",  # E2C CHANGE
        "label_file": str(G.B2_FILE), "manifest_version": manifest["version"], "n_features": len(manifest["included"]),
        "n_base_features": manifest["n_base"], "n_chain_features": manifest["n_chain"],
        "chain_screen": manifest["chain_screen"],
        "plan": fold.as_dict(),
        "learn": {"start": fold.learn_dates[0], "end": fold.learn_dates[-1], "n_days": len(fold.learn_dates)},
        "validation": {"start": fold.val_dates[0], "end": fold.val_dates[-1], "n_days": len(fold.val_dates),
                       "n_minute_rows": int(len(va)), "n_periods_scored": val_m["n_periods"],
                       "predicted": "each day with the model learned up to the day before, then learned"},
        "test": {"start": fold.test_start, "end": fold.test_end, "n_days": len(fold.test_dates),
                 "n_minute_rows": int(len(te)), "n_periods_scored": m["n_periods"],
                 "model_rounds": test_rounds},
        "learned_days_at_test": {"first": L.learned[0], "last": L.learned[-1], "n_days": len(L.learned)},
        "rounds_rule": {"early_stopping_days": f"1-{G.ES_LAST_DAY}",  # E2B CHANGE
                        f"day_{G.ES_LAST_DAY}_count": [s for s in L.steps[first_step:]  # E2B CHANGE
                                                       if s["kind"] == "validation_day"][G.ES_LAST_DAY - 1]["rounds_added"]},  # E2B CHANGE
        "steps": steps,
        "base_score": L.base_score,
        "xgb_params": {**L.params, "custom_metric": G.ES_NAME},  # V3 CHANGE (period)
        "num_boost_round": C.NUM_ROUNDS, "early_stopping_rounds": C.EARLY_STOPPING_ROUNDS,
        "early_stopping_metric": {"name": G.ES_NAME, "period_minutes": G.SCORE_MINUTES, "class_weighted": False},  # V3 CHANGE (period)
        "seed": C.SEED,
        "validation_period_metrics": val_m, "validation_minute_metrics": val_minute,
        "scoring_period_minutes": G.SCORE_MINUTES, "metrics_30min": m30,  # V3 CHANGE (period)
        "validation_period_metrics_30min": val_m30,  # V3 CHANGE (period)
        "metrics": m, "minute_metrics": m_minute,
        "resources": {"seconds_fold": round(time.time() - t0, 1), "peak_rss_gb_process": round(rss_gb(), 2)},
    }
    (fold_dir / "fold_record.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    print(f"  {E.fold_line(fold.idx, f'{fold.test_start}..{fold.test_end}', m)}  rounds={test_rounds}  "
          f"val_logloss={val_m['log_loss']:.3f}  {time.time() - t0:.0f}s  rss={rss_gb():.2f}GB", flush=True)
    return record


# ------------------------------------------------------------- the run ---
def load_inputs() -> tuple[list[str], pd.DataFrame, list[str], CH.Layout]:
    G.patch_core()
    lay = A.layout()
    base_feats = G.baseline_features()
    dates = G.matched_dates()
    mk = G.market_frame()
    mk = mk[mk["Date"].isin(dates)]
    labels = G.load_block2_labels()
    labels = labels[labels["Date"].isin(dates)]
    frame = D.join(mk, D.label_dates(labels, dates))
    return dates, frame, base_feats, lay


def build(dates: list[str], frame: pd.DataFrame, base_feats: list[str], lay: CH.Layout,
          folds: list[PL.EFold], batch_days: int, extmem: bool) -> tuple[Learner, dict]:
    used = sorted({d for f in folds for d in (*f.learn_dates, *f.val_dates, *f.test_dates)})
    frame = frame[frame["Date"].isin(used)].reset_index(drop=True)
    if frame.groupby("Date").size().ne(375).any() or len(frame) != len(D.eligible(frame)):
        raise RuntimeError("a day without 375 labelled minutes")
    # features: Path 1's screen on the first learned window, then FIXED for the whole run (one model)
    cols, screen = chain_columns(list(folds[0].learn_dates), lay)
    feats = base_feats + [lay.names[c] for c in cols]
    F.assert_clean(feats)
    if len(set(feats)) != len(feats):
        raise RuntimeError("duplicate feature names")
    first = frame[frame["Date"].isin(folds[0].learn_dates)]
    D.sanity_checks(D.eligible(first), D.eligible(frame[~frame["Date"].isin(folds[0].learn_dates)]), base_feats)
    manifest = {"version": "b3-e-atm15-v1", "included": feats, "n_included": len(feats), "n_base": len(base_feats),
                "n_chain": int(len(cols)), "chain_screen": screen, "chain_layout": lay.as_dict(),
                "screen_window": [folds[0].learn_dates[0], folds[0].learn_dates[-1]]}
    days = Days(frame, base_feats, lay, cols)
    y_by = {d: D.encode(g[C.TARGET]) for d, g in frame.groupby("Date", sort=False)}
    return Learner(days, y_by, feats, batch_days, extmem, OUT / "_extmem_cache"), manifest


def resume(L: Learner, folds: list[PL.EFold]) -> int:
    """Load the last finished fold's model. Returns the number of finished folds."""
    done = 0
    for f in folds:
        rec_f = OUT / f"fold_{f.idx:02d}" / "fold_record.json"
        if not rec_f.exists():
            break
        rec = json.loads(rec_f.read_text())
        if rec["plan"] != f.as_dict():
            raise RuntimeError(f"fold {f.idx}: the saved fold was made with a different plan")
        done = f.idx
    if done:
        L.booster = xgb.Booster(model_file=str(OUT / f"fold_{done:02d}" / "model.json"))
        L.learned = [d for g in folds[:done] for d in (*g.learn_dates, *g.val_dates)]   # test days: next fold
        rec = json.loads((OUT / f"fold_{done:02d}" / "fold_record.json").read_text())
        L.base_score = rec["base_score"]
        L._check_base_score()
        if L.n_rounds != rec["test"]["model_rounds"]:
            raise RuntimeError(f"fold {done}: saved model has {L.n_rounds} rounds, record says {rec['test']['model_rounds']}")
    return done


def collect() -> None:
    P.collect_predictions(OUT).to_parquet(OUT / "predictions_all_folds.parquet", index=False)
    P.collect_periods(OUT).to_parquet(OUT / "periods_all_folds.parquet", index=False)
    pd.concat([pd.read_parquet(p) for p in sorted(OUT.glob(f"fold_*/periods_{G.SCORE_MINUTES}min.parquet"))],  # V3 CHANGE (period)
              ignore_index=True).to_parquet(OUT / f"periods_{G.SCORE_MINUTES}min_all_folds.parquet", index=False)  # V3 CHANGE (period)
    print("wrote pooled predictions / periods")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", type=int, default=None)
    ap.add_argument("--batch-days", type=int, default=G.BATCH_DAYS)
    ap.add_argument("--extmem", action="store_true")
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.collect:
        collect()
        return
    dates, frame, base_feats, lay = load_inputs()
    folds = PL.make_plan(dates)
    for line in PL.validate_plan(folds, dates):
        print("  plan check PASS:", line)
    L, manifest = build(dates, frame, base_feats, lay, folds, a.batch_days, a.extmem)
    done = resume(L, folds)
    if done:
        print(f"resuming after fold {done} ({L.n_rounds} rounds, {len(L.learned)} days learned)")
    last = len(folds) if a.until is None else min(a.until, len(folds))
    for f in folds[done:last]:
        print(f"\n=== {f.describe()}", flush=True)
        run_fold(f, L, manifest)
    if last == len(folds):
        collect()


if __name__ == "__main__":
    main()
