"""Preflight checks for the scoring-period children - run after the parent's own preflight, before any training.

    8.  settings          Block 3 / Block 4 period setting still 30 (thresholds and states stay on 30 minutes),
                          unweighted early-stopping score, 800 rounds / early stop 50, child periods 15 / 10 / 5
    9.  parent code       the family's flags (time weights, 48-day cap, refit, smoother, matrix threads) match the
                          parent's own source code; the parent's procedure markers are present
    10. N-minute periods  15 / 10 / 5-minute clock periods of a full day: count, first, last, end minutes
    11. N = 30 = parent   on real validation days with random probabilities, the N-minute code at N = 30 gives
                          exactly the parent's periods, early-stopping score, period table and state periods
    12. early stopping    small XGBoost fixture: one joint run with one xgboost EarlyStopping per metric gives the
                          same best / stopping rounds and the same trees as separate runs; a refit trained longer
                          and sliced gives the same trees as a shorter refit
    13. output folders    every child's results/ is empty or absent; V2: the parent's V2 results (15 fold records
                          and saved models) present - required, the reproduction check is hard
"""

from __future__ import annotations

import hashlib
import math
import os

import numpy as np
import pandas as pd
import xgboost as xgb

from core.block3_model.folds import val_split
from mlmodelpathsV2.scoring_core import families as FAM
from mlmodelpathsV2.scoring_core import periods as SP
from mlmodelpathsV2.scoring_core.early_stop import FamilyEarlyStopping, replay
from mlmodelpathsV2.v2_core import starting_score as SS

FAILED: list[str] = []
N_PASS = 0


def check(ok: bool, msg: str, hard: bool = True) -> None:
    global N_PASS
    if ok:
        N_PASS += 1
        print(f"  PASS  {msg}", flush=True)
    elif hard:
        FAILED.append(msg)
        print(f"  FAIL  {msg}", flush=True)
    else:
        print(f"  WARN  {msg}", flush=True)


def _values(s: pd.Series) -> list:
    """Python values with every kind of missing (None, NaN, pd.NA) as None."""
    return [None if (x is None or (np.ndim(x) == 0 and pd.isna(x))) else x for x in s.tolist()]


def same_frame(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Same columns, same order, same values (floats bit-for-bit, NaN = NaN); dtype labels are not compared."""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_float_dtype(x) or pd.api.types.is_float_dtype(y):
            if not np.array_equal(x.to_numpy(float), y.to_numpy(float), equal_nan=True):
                return False
        elif _values(x) != _values(y):
            return False
    return True


def sha256(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _settings(fam, children, PR) -> None:
    C, P4 = PR.C, PR.P4
    print("\n8. settings", flush=True)
    check(C.PERIOD_MINUTES == 30 and P4.C.PERIOD_MINUTES == 30,
          "Block 3 / Block 4 period setting is still 30 minutes: Block 4's threshold fit (reference incumbent) and "
          "state machine stay on 30-minute periods")
    check(C.ES_CLASS_WEIGHTED is False, "early-stopping score is unweighted (every period counts once), as the parents")
    check(C.NUM_ROUNDS == 800 and C.EARLY_STOPPING_ROUNDS == 50, "800 rounds, early stop after 50 rounds, as the parents")
    check([c.minutes for c in children] == [15, 10, 5] and [c.id[-1] for c in children] == ["2", "3", "4"],
          f"children {', '.join(f'{c.id} = {c.minutes} min' for c in children)}")
    names = [c.metric for c in children] + [FAM.PARENT_METRIC]
    check(len(set(names)) == len(names) and not any("-" in n for n in names),
          f"early-stopping metric names: {', '.join(names)}")


def _parent_code(fam, G, PR) -> dict:
    print("\n9. parent code matches the family settings", flush=True)
    run_src = (fam.folder / f"{fam.runner}.py").read_text(encoding="utf-8")
    flags = (
        ("time weights (x 0.5 ** (age / 250))", fam.time_weights, "tw = G.time_weights(list(tr_dates))" in run_src),
        ("validation capped at 48 days", fam.val_cap, "G.val_split_capped(fold.train_dates)" in run_src),
        ("refit on fit + validation", fam.refit, "xgb.train(SS.pin(params, ss_rf), drf, num_boost_round=n_trees)" in run_src),
        ("rolling smoother", fam.rolling_minutes is not None,
         "from mlmodelpathsV2.rolling_core import periods as P4" in run_src),
        ("QuantileDMatrix nthread passed", fam.dmatrix_nthread, 'nthread=C.XGB_PARAMS["nthread"])' in run_src),
    )
    for name, want, have in flags:
        check(want == have, f"{name}: family {'yes' if want else 'no'}, parent {fam.parent} code "
                            f"{'yes' if have else 'no'}")
    check(getattr(G, "HISTORY_MINUTES", None) == fam.rolling_minutes,
          f"smoother: {fam.smoother} (parent common: HISTORY_MINUTES = {getattr(G, 'HISTORY_MINUTES', None)})")
    if fam.val_cap:
        check(G.VAL_CAP_DAYS == 48, f"validation cap {G.VAL_CAP_DAYS} days")
    if fam.time_weights:
        check(G.HALF_LIFE_DAYS == 250, f"time-weight half-life {G.HALF_LIFE_DAYS} trading days")
    markers = ("rec = train_fold(fold, labels, mk, base_feats, lay, G.BATCH_DAYS)",
               "custom_metric=T.period_metric(scorer, dva), maximize=False",
               "early_stopping_rounds=C.EARLY_STOPPING_ROUNDS",
               "iteration_range=(0, booster.best_iteration + 1)",
               "th4, th4_source = F4.fit_thresholds(va_all, val_proba, before=fold.test_start)",
               "states = R4.apply_layer(out, th4)",
               'C.XGB_PARAMS["nthread"] = threads',
               "SS.check_model(booster, ")                         # V2: the parent passes its starting score
    if fam.parent == "3.1":
        # V2: parent 3.1 does not train step 1 - it reuses the original Path 1 model (whose training used Path 1's
        # early stopping on the period score); this family trains that same procedure from the original's own
        # starting score, and engine.py checks every saved tree against it
        markers = tuple(m for m in markers if m not in ("custom_metric=T.period_metric(scorer, dva), maximize=False",
                                                        "early_stopping_rounds=C.EARLY_STOPPING_ROUNDS"))
        markers += ("booster, p1_rec = O1.load_model(fold.idx, feats",)
    elif fam.refit:
        markers += ("booster = xgb.train(SS.pin(params, ss_step1), dtr,",)   # V2: 3.12 / 3.13 rebuild step 1
    missing = [m for m in markers if m not in run_src]
    check(not missing, "parent procedure as expected (default in-memory matrices, early stopping on the period "
                       "score, best-iteration prediction, Block 4 fit and states)"
                       + (f"; missing: {missing}" if missing else ""))
    for name in ("Days", "DayIter", "chain_columns", "rss_gb"):
        check(callable(getattr(PR, name, None)), f"parent helper {name} available")
    files = [fam.folder / f"{fam.runner}.py", fam.folder / f"{fam.common}.py", fam.folder / "preflight.py"]
    return {str(p.relative_to(FAM.ROOT)): sha256(p) for p in files}


def _grids(PR) -> None:
    P4 = PR.P4
    print("\n10. N-minute clock periods of a full day (09:15-15:29, 375 minutes)", flush=True)
    pos = np.arange(len(P4.STAMPS))
    dates = np.array(["2026-01-01"] * len(pos), dtype=object)
    print("      minutes | periods/day | first period  | last period   | last length", flush=True)
    ok_all = True
    for n in (30, 15, 10, 5):
        g = SP.PeriodGrid(dates, pos, n, P4.STAMPS).periods
        k = math.ceil(375 / n)
        last_len = 375 - (k - 1) * n
        ok = (len(g) == k and g["end_minute_present"].all() and g["period"].tolist() == list(range(k))
              and g["period_start"].iloc[0] == "09:15" and g["period_end"].iloc[-1] == "15:29"
              and int(g["n_minutes"].iloc[-1]) == last_len and (g["n_minutes"].iloc[:-1] == n).all())
        ok_all &= ok
        print(f"      {n:7d} | {len(g):11d} | {g['period_start'].iloc[0]}-{g['period_end'].iloc[0]}   | "
              f"{g['period_start'].iloc[-1]}-{g['period_end'].iloc[-1]}   | {int(g['n_minutes'].iloc[-1])} min", flush=True)
    check(ok_all, "15 / 10 / 5-minute periods: 25 / 38 / 75 per day, each ends at its last clock minute "
                  "(10 minutes: last period 15:25-15:29, 5 minutes long)")


def _equals_parent(fam, G, PR, folds) -> None:
    C, D, T, P4, F4, R4 = PR.C, PR.D, PR.T, PR.P4, PR.F4, PR.R4
    f = folds[-1]
    _, va_dates = G.val_split_capped(f.train_dates) if fam.val_cap else val_split(f.train_dates)
    print(f"\n11. N = 30 reproduces parent {fam.parent} exactly (fold {f.idx} validation days "
          f"{va_dates[0]}..{va_dates[-1]}, random probabilities)", flush=True)
    G.patch_core()
    dates = G.matched_dates()
    mk = G.market_frame()
    mk = mk[mk["Date"].isin(dates)]
    labels = G.load_block2_labels()
    labels = labels[labels["Date"].isin(dates)]
    va = D.join(mk, D.label_dates(labels, list(va_dates)))
    del mk
    rng = np.random.default_rng(42)
    proba = rng.dirichlet(np.ones(len(C.CLASSES)), size=len(va))
    y = D.encode_or_missing(va[C.TARGET])
    d, p = va["Date"].to_numpy(), va["pos"].to_numpy()

    lay = P4.Layout(d, p)
    g30 = SP.PeriodGrid(d, p, 30, P4.STAMPS)
    check(same_frame(lay.periods, g30.periods) and np.array_equal(lay.period_end_row, g30.period_end_row),
          f"30-minute periods: identical to the parent's Layout ({len(g30.periods)} periods)")

    ps = P4.PeriodScorer(d, p, y)
    fs = SP.FamilyScorer(P4, d, p, y, {"p30": 30, "p15": 15, "p10": 10, "p5": 5})
    got = dict(fs.log_losses(proba))
    want = ps.log_loss(proba, weighted=False)
    check(abs(got["p30"] - want) <= 1e-12 and fs.n_periods("p30") == ps.n_periods,
          f"early-stopping score at 30 minutes: {got['p30']!r} = parent PeriodScorer {want!r} "
          f"({ps.n_periods} periods)")
    days = len(set(d))
    print(f"      scored periods: 15 min {fs.n_periods('p15')}, 10 min {fs.n_periods('p10')}, "
          f"5 min {fs.n_periods('p5')} over {days} days", flush=True)

    pf_parent = T.period_frame(va, proba)
    pf_here = SP.period_frame(P4, va, proba, 30, C.TARGET).drop(columns="period_minutes")
    check(same_frame(pf_parent, pf_here), f"validation period table at 30 minutes: identical to the parent's "
                                          f"period_frame ({len(pf_here)} rows)")
    ok_n = True
    for name, n in (("p15", 15), ("p10", 10), ("p5", 5)):
        m = SP.period_metrics(P4, SP.period_frame(P4, va, proba, n, C.TARGET), n)
        ok_n &= (abs(m["period_log_loss"] - got[name]) <= 1e-12 and m["n_periods"] == fs.n_periods(name)
                 and bool(np.isclose(m["log_loss"], got[name], rtol=0, atol=1e-4)))
    check(ok_n, "15 / 10 / 5 minutes: the period table gives exactly the early-stopping score and period count "
                "(the engine's re-prediction check relies on this)")

    sub_dates = list(va_dates[-10:])
    keep = va["Date"].isin(sub_dates).to_numpy()
    sub, sp = va[keep], proba[keep]
    out = T.minute_output(sub, sp, 99)
    th, _ = F4.fit_thresholds(sub, sp, before=f.test_start)
    states = R4.apply_layer(out, th)
    a = R4.aggregate_periods(states)
    b = SP.aggregate_states(P4, states, 30).drop(columns="period_minutes")
    check(same_frame(a, b), f"test period table from Block 4 states at 30 minutes: identical to the parent's "
                            f"aggregate_periods ({len(b)} rows, {len(sub_dates)} days)")
    ok_s = True
    for n in (15, 10, 5):
        t = SP.aggregate_states(P4, states, n)
        ok_s &= len(t) == len(sub_dates) * math.ceil(375 / n) and bool((t["period_minutes"] == n).all())
    check(ok_s, "15 / 10 / 5-minute test period tables build from the same Block 4 states")


def _xgb_fixture(threads: int) -> None:
    print("\n12. early stopping and tree slicing (small XGBoost fixture, a few seconds)", flush=True)
    from mlmodelpathsV2.scoring_core.engine import child_model, first_rounds
    rng = np.random.default_rng(7)
    n, k = 4000, 4
    X = rng.normal(size=(n, 8)).astype(np.float32)
    y = (X[:, :4] @ rng.normal(size=(4, k)) + rng.normal(scale=2.0, size=(n, k))).argmax(axis=1)
    Xtr, ytr, Xva, yva = X[:2400], y[:2400], X[2400:], y[2400:]
    subsets = {"m_even": np.arange(0, len(yva), 2), "m_odd": np.arange(1, len(yva), 2), "m_all": np.arange(len(yva))}
    params = {"objective": "multi:softprob", "num_class": k, "tree_method": "hist", "max_depth": 4,
              "learning_rate": 0.3, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 1.0,
              "seed": 42, "nthread": threads, "disable_default_eval_metric": 1}
    rounds, es_rounds = 400, 10
    params = SS.pin(params, SS.compute({"d": ytr}, {"d": np.ones(len(ytr))}, ["d"], num_class=k))   # V2
    dtr = xgb.QuantileDMatrix(Xtr, label=ytr, nthread=threads)
    dva = xgb.QuantileDMatrix(Xva, ref=dtr, nthread=threads)

    def ll(predt, idx):
        p = np.clip(np.asarray(predt, dtype=float).reshape(-1, k)[idx, yva[idx]], 1e-15, 1.0)
        return float(-np.log(p).mean())

    def single(name):
        return lambda predt, dmat: (name, ll(predt, subsets[name]))

    def multi(predt, dmat):
        return [(nm, ll(predt, idx)) for nm, idx in subsets.items()]

    sep = {}
    for nm in subsets:
        h: dict = {}
        b = xgb.train(params, dtr, rounds, evals=[(dva, "val")], custom_metric=single(nm), maximize=False,
                      early_stopping_rounds=es_rounds, evals_result=h, verbose_eval=False)
        sep[nm] = (b, h["val"][nm])
    es = FamilyEarlyStopping(list(subsets), rounds=es_rounds, data_name="val")
    h: dict = {}
    joint = xgb.train(params, dtr, rounds, evals=[(dva, "val")], custom_metric=multi, maximize=False,
                      callbacks=[es], evals_result=h, verbose_eval=False)
    ok, lines = True, []
    for nm, (b, curve) in sep.items():
        r = es.result(nm)
        same_stop = r.best_iteration == b.best_iteration and r.stop_round == b.num_boosted_rounds() - 1
        same_curve = h["val"][nm][: r.stop_round + 1] == curve
        same_trees = (np.array_equal(child_model(joint, r).inplace_predict(Xva), b.inplace_predict(Xva))
                      and np.array_equal(joint.inplace_predict(Xva, iteration_range=(0, r.best_iteration + 1)),
                                         b.inplace_predict(Xva, iteration_range=(0, b.best_iteration + 1))))
        rp = replay(curve, es_rounds, rounds)
        same_replay = rp is not None and (rp.best_iteration, rp.stop_round) == (r.best_iteration, r.stop_round)
        ok &= same_stop and same_curve and same_trees and same_replay
        lines.append(f"{nm}: best {r.best_iteration}/{b.best_iteration}, stop {r.stop_round}/"
                     f"{b.num_boosted_rounds() - 1}")
    check(ok, "joint run = separate runs (best round, stopping round, logged scores, trees, replay): "
              + "; ".join(lines))
    check(any(es.result(nm).early_stopped for nm in subsets) and joint.num_boosted_rounds() < rounds,
          "the fixture really stopped early (the check above is not vacuous)")

    es_long = FamilyEarlyStopping(["m_all"], rounds=10_000, data_name="val")
    short = 60
    b_long = xgb.train(params, dtr, short, evals=[(dva, "val")], custom_metric=single("m_all"), maximize=False,
                       early_stopping_rounds=10_000, verbose_eval=False)
    j_long = xgb.train(params, dtr, short, evals=[(dva, "val")], custom_metric=single("m_all"), maximize=False,
                       callbacks=[es_long], verbose_eval=False)
    r = es_long.result("m_all")
    check(r.best_iteration == b_long.best_iteration and r.stop_round == short - 1 and not r.early_stopped
          and j_long.num_boosted_rounds() == short,
          "a metric that never stops: best round as xgboost, model runs to the last round")

    r_small = xgb.train(params, dtr, 40)
    r_big = xgb.train(params, dtr, 70)
    check(np.array_equal(r_small.inplace_predict(Xva), r_big.inplace_predict(Xva, iteration_range=(0, 40)))
          and np.array_equal(r_small.inplace_predict(Xva), first_rounds(r_big, 40).inplace_predict(Xva)),
          "refit: 70 trees cut to 40 = a 40-tree refit (same trees, same predictions)")


def _outputs(fam, children) -> None:
    print("\n13. output folders", flush=True)
    for ch in children:
        r = ch.results
        check(not (r.exists() and any(r.iterdir())), f"{ch.rel(r)} is empty or absent (the run always starts "
                                                      f"from scratch)")
        check(ch.folder.is_dir() and os.access(ch.folder, os.W_OK), f"{ch.rel()} exists and is writable")
    pr = fam.folder / "results"
    n = len(list(pr.glob("fold_*/fold_record.json")))
    model = "step1_model.json" if fam.refit else "model.json"
    m = len(list(pr.glob(f"fold_*/{model}"))) + (len(list(pr.glob("fold_*/model.json"))) if fam.refit else 15)
    check(n == 15 and m == 30, f"V2: parent {fam.parent} V2 results present: {n} of 15 fold records, saved models "
                               f"complete (required: the per-fold reproduction check is hard - run the parent first)")


def run_checks(fam, children, G, PR, folds, threads: int) -> dict:
    print(f"\nSCORING-PERIOD CHECKS: family {fam.parent} -> "
          f"{', '.join(f'{c.id} ({c.minutes} min)' for c in children)}", flush=True)
    _settings(fam, children, PR)
    hashes = _parent_code(fam, G, PR)
    _grids(PR)
    if not FAILED:
        _equals_parent(fam, G, PR, folds)
        _xgb_fixture(threads)
    _outputs(fam, children)
    if FAILED:
        print(f"\nSCORING CHECKS FAILED: {len(FAILED)} check(s) failed:", flush=True)
        for m in FAILED:
            print(f"  - {m}", flush=True)
        raise SystemExit(1)
    print(f"\nSCORING CHECKS PASSED ({N_PASS} checks)", flush=True)
    return {"parent_sources_sha256": hashes}
