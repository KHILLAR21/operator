"""One fold of one family: the parent's fold procedure, trained once, written out for each of its 3 children.

The steps are the parent's train_fold (mlmodelpathsV2/<group>/path_<parent>/run_path_<parent>.py), in the same
order, using the parent's own modules and helper functions (imported from the parent's unchanged files):

    data join, eligibility, chain-column screen, feature manifest        unchanged
    validation split (20%, or the 48-day cap of 2.x / 4.x)               unchanged (parent's own)
    class weights (x time weights for 1.x / 4.x)                         unchanged (parent's own)
    QuantileDMatrix, XGBoost params, 800 rounds, seed 42                 unchanged
    smoother (full-session EWMA, or rolling 60 / 30 minutes)             unchanged (parent's own)
    Block 4 threshold fit + state machine (30-minute reference)          unchanged
    3.x refit on fit + validation with step 1's tree count               unchanged

V2 INIT FIX (mlmodelpathsV2, 4 November 2026) - lines marked "V2":
    - the starting score is passed to XGBoost: for 1.x / 2.x / 4.x calculated from this training's rows and final
      weights (= the parent's own, the same data); for 3.x step 1 the original Path 1 model's own saved starting
      score (step 1 rebuilds the original's trees, trains on past them if a child needs more, and every saved
      original round must match bit for bit); the 3.x refit gets its own calculated starting score
    - parent reproduction check: hard. The parent's V2 results must exist; the starting score and every tree this
      run shares with the parent's saved model (step 1, and the refit for 3.x) must be identical, bit for bit; the
      replayed 30-minute early stopping must give the parent's best round and score
    - fixed 2 x 6 threads, nthread on every matrix, environment checks in each worker

Lines marked "SCORING CHANGE" are the only differences:

    1. the early-stopping score is the period log loss over N-minute periods (15 / 10 / 5) instead of 30;
       one training run serves the three children: each child has its own xgboost EarlyStopping, the run
       stops when all three have stopped, and each child keeps the trees up to its own stopping round
       (trees never depend on the evaluation metric, so they are the trees a separate run would build);
    2. test (and validation) period metrics are reported over N-minute periods (periods_<N>min.parquet);
       the parent's 30-minute periods.parquet and metrics are still written (metrics_30min);
    3. the 3.x refit is trained once with the largest tree count of the three children; each child keeps the
       first <its count> trees (again exactly a separate refit's trees);
    4. reproduction check: the parent's own 30-minute score is logged too (it never affects stopping) and
       replayed through the same early-stopping rule; it must give the parent's recorded best round and score.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb

from core.block3_model.folds import make_folds, val_split, validate_folds
from mlmodelpathsV2.scoring_core import families as FAM
from mlmodelpathsV2.scoring_core import periods as SP
from mlmodelpathsV2.scoring_core.early_stop import FamilyEarlyStopping, Stop, replay
from mlmodelpathsV2.v2_core import compare as V2C
from mlmodelpathsV2.v2_core import environment as ENV
from mlmodelpathsV2.v2_core import original_step1 as O1
from mlmodelpathsV2.v2_core import starting_score as SS


# ------------------------------------------------------------------ parent code ---
def load_parent(fam: FAM.Family):
    """The parent's common module (G) and run module (PR), imported from the parent's own, unchanged files.

    Importing the common module of a .12 / .13 parent configures rolling_core's window for this process, exactly
    as the parent does (one window per process)."""
    folder = str(fam.folder)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    G = importlib.import_module(fam.common)
    if fam.runner in sys.modules:
        return G, sys.modules[fam.runner]
    spec = importlib.util.spec_from_file_location(fam.runner, fam.folder / f"{fam.runner}.py")
    PR = importlib.util.module_from_spec(spec)
    sys.modules[fam.runner] = PR
    spec.loader.exec_module(PR)
    return G, PR


def predict_multi(booster: xgb.Booster, days, dates: list[str], batch_days: int, n_trees: list[int]):
    """The parent's predict_days for several tree counts: each batch's feature matrix is built once and predicted
    with the first n trees for every n - the parent's own call, inplace_predict(X, iteration_range=(0, n))."""
    outs: list[list[np.ndarray]] = [[] for _ in n_trees]
    for i in range(0, len(dates), batch_days):
        X = np.vstack([days.matrix(d) for d in dates[i:i + batch_days]])
        for k, n in enumerate(n_trees):
            outs[k].append(booster.inplace_predict(X, iteration_range=(0, n), missing=np.nan))
    return [np.vstack(o) for o in outs]


def first_rounds(booster: xgb.Booster, n: int) -> xgb.Booster:
    """The first n boosting rounds of a booster as a new booster (same trees), keeping the feature names."""
    m = booster[:n]
    if m.num_boosted_rounds() != n:
        raise RuntimeError(f"model slice has {m.num_boosted_rounds()} rounds, expected {n}")
    m.feature_names = booster.feature_names
    m.feature_types = booster.feature_types
    return m


def child_model(booster: xgb.Booster, stop: Stop) -> xgb.Booster:
    """The model a separate run of this child would have returned: its trees up to its stopping round, with the
    best_iteration / best_score attributes xgboost's early stopping sets."""
    m = first_rounds(booster, stop.stop_round + 1)
    m.set_attr(best_iteration=str(stop.best_iteration), best_score=str(stop.best_score))
    return m


def parent_check(fam: FAM.Family, fold_idx: int, curve: list[float], rounds: int, num_rounds: int,
                 step1, ss_step1: SS.StartingScore) -> dict:
    """SCORING CHANGE 4 + V2: this run must be the parent's training. Hard - any difference stops the run.

    1. the parent's V2 results for this fold exist (run the 12 parents first)
    2. the step-1 starting score equals the parent's
    3. every boosting round this run shares with the parent's saved step-1 model is identical, bit for bit
       (parent model.json; 3.x: step1_model.json)
    4. the parent's own 30-minute early-stopping score, logged in this run and replayed through xgboost's rule,
       gives the parent's recorded best round and best score (when this run trained that far)"""
    fd = fam.folder / "results" / f"fold_{fold_idx:02d}"
    rec_path = fd / "fold_record.json"
    out = {"parent": fam.parent, "parent_record": str(rec_path.relative_to(FAM.ROOT)),
           "rounds_trained_here": len(curve)}
    if not rec_path.exists():
        raise RuntimeError(f"parent {fam.parent} V2 results for fold {fold_idx} are missing ({rec_path}): run the "
                           f"parent first (mlmodelpathsV2/README.md order). Stop.")
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    key = "step1" if fam.refit else "model"
    if not np.array_equal(SS.from_record(rec["v2_starting_score"][key]), ss_step1.vector):
        raise RuntimeError(f"parent reproduction check FAILED for fold {fold_idx}: starting score "
                           f"{ss_step1.vector.tolist()} vs parent {rec['v2_starting_score'][key]['vector']}. Stop and report.")
    out["trees"] = V2C.check_same_trees(step1, fd / ("step1_model.json" if fam.refit else "model.json"),
                                        f"family {fam.parent} fold {fold_idx} step 1 vs parent")
    p_best = int(rec["best_iteration"])
    p_val = float(rec["early_stopping_metric"]["best_value"])
    p_rounds = int(rec["early_stopping_metric"]["rounds_evaluated"])
    out.update({"parent_best_iteration": p_best, "parent_best_value": p_val, "parent_rounds": p_rounds})
    s = replay(curve, rounds, num_rounds)
    if s is not None:
        out.update({"best_iteration_here": s.best_iteration, "best_value_here": s.best_score,
                    "rounds_here": s.stop_round + 1})
        same = s.best_iteration == p_best and s.stop_round + 1 == p_rounds and abs(s.best_score - p_val) <= 1e-9
        out["status"] = "SAME" if same else "DIFFERENT"
    elif p_best < len(curve):
        # this run ended before the parent would have stopped: the best round so far (first minimum = xgboost's
        # strict-improvement rule) must already be the parent's best round, with the parent's score
        first_min = int(np.argmin(curve))
        out.update({"value_at_parent_best_here": curve[p_best], "best_iteration_so_far_here": first_min})
        same = first_min == p_best and abs(curve[p_best] - p_val) <= 1e-9
        out["status"] = ("SAME (best round and score match; this run ended before the parent's stopping round)"
                         if same else "DIFFERENT")
    else:
        out["status"] = ("SAME TREES (this run ended before the parent's best round, so the 30-minute early-stopping "
                         "replay does not apply; every shared round is identical)")
    if out["status"] == "DIFFERENT":
        raise RuntimeError(f"parent reproduction check FAILED for fold {fold_idx}: this run does not reproduce "
                           f"parent {fam.parent}'s training ({out}). Stop and report - see scoring_core/README.md")
    return out


def parent_change(fam: FAM.Family, G, fold, tr_dates: list[str]) -> dict:
    """The parent's own per-fold record entry (what the parent changes vs Path 1), as the parent writes it."""
    d: dict = {}
    if fam.val_cap:
        d.update({"validation_rule": f"min(round(20% of the {len(fold.train_dates)}-day training window), "
                                     f"{G.VAL_CAP_DAYS}) trading days",
                  "validation_cap_days": G.VAL_CAP_DAYS, "fit_days": len(tr_dates)})
    if fam.time_weights:
        d["time_weights"] = G.time_weight_summary(list(tr_dates))
    d["fit_end"] = tr_dates[-1]
    return d


# ------------------------------------------------------------------ one fold, all children ---
def train_family_fold(fam: FAM.Family, children: list[FAM.Child], G, PR, fold, labels, mk, base_feats, lay,
                      batch_days: int, run_info: dict) -> dict:
    C, D, E, F, T, P4, F4, R4 = PR.C, PR.D, PR.E, PR.F, PR.T, PR.P4, PR.F4, PR.R4
    t0 = time.time()
    dirs = {ch.id: ch.results / f"fold_{fold.idx:02d}" for ch in children}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    # steps 1-3 (parent, unchanged): join, eligibility, manifest, sanity checks
    train_all = D.join(mk, D.label_dates(labels, list(fold.train_dates)))
    test_all = D.join(mk, D.label_dates(labels, list(fold.test_dates)))
    train, test = D.eligible(train_all), D.eligible(test_all)
    for name, fr in (("train", train_all), ("test", test_all)):
        if fr.groupby("Date").size().ne(375).any() or len(fr) != len(D.eligible(fr)):
            raise RuntimeError(f"fold {fold.idx} {name}: a day without 375 labelled minutes")
    checks = D.sanity_checks(train, test, base_feats)
    cols, screen = PR.chain_columns(list(fold.train_dates), lay)
    feats = base_feats + [lay.names[c] for c in cols]
    F.assert_clean(feats)
    if len(set(feats)) != len(feats):
        raise RuntimeError("duplicate feature names")
    checks.append(f"chain block: {len(cols)} of {lay.n_cols} columns have >= 2 distinct values in the training "
                  f"window ({screen})")
    manifest = {"version": "b3-atm15-v1", "included": feats, "n_included": len(feats),
                "n_base": len(base_feats), "n_chain": int(len(cols)), "chain_screen": screen,
                "chain_layout": lay.as_dict()}
    for d in dirs.values():
        (d / "feature_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    days_tr = PR.Days(train_all, base_feats, lay, cols)
    days_te = PR.Days(test_all, base_feats, lay, cols)

    # steps 4-5 (parent, unchanged): validation tail, class weights from the training subset only
    if fam.val_cap:
        tr_dates, va_dates = G.val_split_capped(fold.train_dates)      # 2.x / 4.x: min(20%, 48 days)
    else:
        tr_dates, va_dates = val_split(fold.train_dates)               # 1.x / 3.x: 20%
    tr = train_all[train_all["Date"].isin(tr_dates)]
    va_all = train_all[train_all["Date"].isin(va_dates)]
    y_tr = D.encode(tr[C.TARGET])
    w = T.class_weights(y_tr)
    y_by = {d: D.encode(g[C.TARGET]) for d, g in tr.groupby("Date", sort=False)}
    w_by = {d: T._weights(v, w) for d, v in y_by.items()}
    if fam.time_weights:                                                # 1.x / 4.x: x time weight (half-life 250)
        tw = G.time_weights(list(tr_dates))
        w_by = {d: v * tw[d] for d, v in w_by.items()}
    # SCORING CHANGE 1: one scorer for the children's N-minute periods (+ the parent's 30 minutes, check only)
    es_metrics = {ch.metric: ch.minutes for ch in children}
    scorer = SP.FamilyScorer(P4, va_all["Date"].to_numpy(), va_all["pos"].to_numpy(),
                             D.encode_or_missing(va_all[C.TARGET]),
                             {**es_metrics, FAM.PARENT_METRIC: FAM.PARENT_MINUTES})

    # step 6 (parent's matrices and params): train on training minutes, early stopping on validation periods
    t1 = time.time()
    nt = {"nthread": C.XGB_PARAMS["nthread"]}                                       # V2: every matrix, fixed
    dtr = xgb.QuantileDMatrix(PR.DayIter(days_tr, list(tr_dates), y_by, w_by, batch_days, feats), **nt)
    dva = xgb.QuantileDMatrix(PR.DayIter(days_tr, list(va_dates), None, None, batch_days, feats), ref=dtr, **nt)
    if dtr.num_row() != len(tr) or dva.num_row() != len(va_all) or dtr.num_col() != len(feats):
        raise RuntimeError("DMatrix shape does not match the frames")
    t_dm = time.time() - t1
    params = dict(C.XGB_PARAMS)
    params.pop("eval_metric", None)
    params["disable_default_eval_metric"] = 1
    history: dict = {}
    # SCORING CHANGE 1: xgboost's EarlyStopping per child (parent: early_stopping_rounds=50 on its one metric);
    # callback order as the parent's (evaluation printout first, then early stopping)
    es = FamilyEarlyStopping(list(es_metrics), rounds=C.EARLY_STOPPING_ROUNDS, data_name="val")
    # V2: the starting score passed to XGBoost - 3.x step 1: the original Path 1 model's own (its trees are rebuilt);
    # otherwise calculated from this training's rows and final weights (= the parent's)
    if fam.refit:
        O1.check_fold_plan(fold, list(tr_dates), list(va_dates), feats)
        ss_step1 = O1.starting_score(fold.idx)
    else:
        ss_step1 = SS.compute(y_by, w_by, list(tr_dates))
    t2 = time.time()
    booster = xgb.train(SS.pin(params, ss_step1), dtr, num_boost_round=C.NUM_ROUNDS, evals=[(dva, "val")],
                        custom_metric=scorer.metric(dva), maximize=False,
                        callbacks=[xgb.callback.EvaluationMonitor(period=100), es],
                        evals_result=history, verbose_eval=False)
    t_train = time.time() - t2
    del dtr, dva
    rounds_trained = booster.num_boosted_rounds()
    stops = {ch.id: es.result(ch.metric) for ch in children}
    SS.check_model(booster, ss_step1, f"family {fam.parent} fold {fold.idx} step 1")
    v2_checks = {}
    if fam.refit:                                    # V2: every saved round of the original Path 1 model, bit for bit
        v2_checks["step1_vs_original_path1"] = O1.check_same_trees(booster, fold.idx, f"family {fam.parent} step 1")
    pcheck = parent_check(fam, fold.idx, history["val"][FAM.PARENT_METRIC], C.EARLY_STOPPING_ROUNDS,
                          C.NUM_ROUNDS, booster, ss_step1)
    print(f"  trained {rounds_trained} rounds in {t_train:.0f}s; stops: "
          + ", ".join(f"{ch.id} best_it={stops[ch.id].best_iteration} stop={stops[ch.id].stop_round}"
                      for ch in children)
          + f"; parent check: {pcheck['status']}", flush=True)

    n_trees = [stops[ch.id].best_iteration + 1 for ch in children]
    val_probas = predict_multi(booster, days_tr, list(va_dates), batch_days, n_trees)
    s1_probas = predict_multi(booster, days_te, days_te.dates, batch_days, n_trees)

    # validation: thresholds per child (parent's procedure on that child's model)
    per: dict[str, dict] = {}
    for ch, val_proba, s1_proba in zip(children, val_probas, s1_probas):
        fd, st, N = dirs[ch.id], stops[ch.id], ch.minutes
        curve = history["val"][ch.metric][: st.stop_round + 1]
        val_m30 = P4.period_metrics(T.period_frame(va_all, val_proba))                 # parent's 30-minute report
        # SCORING CHANGE 2: the child's N-minute validation report = its early-stopping score
        val_m = SP.period_metrics(P4, SP.period_frame(P4, va_all, val_proba, N, C.TARGET), N)
        if not np.isclose(val_m["log_loss"], curve[st.best_iteration], atol=1e-4):
            raise RuntimeError(f"{ch.id}: validation re-prediction {val_m['log_loss']} != ES curve "
                               f"{curve[st.best_iteration]}")
        th4, th4_source = F4.fit_thresholds(va_all, val_proba, before=fold.test_start)   # unchanged (30 min)
        F4.save(th4, th4_source, fd)
        R4.apply_layer(T.minute_output(va_all, val_proba, fold.idx), th4).to_parquet(
            fd / "validation_states.parquet", index=False)
        per[ch.id] = {"curve": curve, "val_m": val_m, "val_m30": val_m30, "th4": th4, "th4_source": th4_source}

        if fam.refit:   # parent 3.x: the step-1 model on the test, kept with its own periods
            s1_out = T.minute_output(test_all, s1_proba, fold.idx)
            s1_out.to_parquet(fd / "step1_predictions.parquet", index=False)
            s1_states = R4.apply_layer(s1_out, th4)
            s1_periods = R4.aggregate_periods(s1_states)
            s1_periods.to_parquet(fd / "step1_periods.parquet", index=False)
            s1_periods_n = SP.aggregate_states(P4, s1_states, N)                         # SCORING CHANGE 2
            s1_periods_n.to_parquet(fd / f"step1_periods_{N}min.parquet", index=False)
            child_model(booster, st).save_model(str(fd / "step1_model.json"))
            per[ch.id]["step1"] = {"best_iteration": st.best_iteration, "learns_until": tr_dates[-1],
                                   "test_metrics": SP.period_metrics(P4, s1_periods_n, N),
                                   "test_metrics_30min": P4.period_metrics(s1_periods)}

    # 3.x refit (parent's procedure); SCORING CHANGE 3: one refit with the largest tree count, sliced per child
    refit = None
    t_refit = 0.0
    if fam.refit:
        t3 = time.time()
        n_max = max(n_trees)
        rf_dates = list(fold.train_dates)
        y_rf = D.encode(train_all[C.TARGET])
        w_rf = T.class_weights(y_rf)
        y_by_rf = {d: D.encode(g[C.TARGET]) for d, g in train_all.groupby("Date", sort=False)}
        w_by_rf = {d: T._weights(v, w_rf) for d, v in y_by_rf.items()}
        drf = xgb.QuantileDMatrix(PR.DayIter(days_tr, rf_dates, y_by_rf, w_by_rf, batch_days, feats), **nt)
        if drf.num_row() != len(train_all) or drf.num_col() != len(feats):
            raise RuntimeError("refit DMatrix shape does not match the training window")
        ss_rf = SS.compute(y_by_rf, w_by_rf, rf_dates)          # V2: the refit's own starting score
        refit = xgb.train(SS.pin(params, ss_rf), drf, num_boost_round=n_max)
        del drf
        if refit.num_boosted_rounds() != n_max:
            raise RuntimeError("refit tree count differs from the largest step-1 best")
        SS.check_model(refit, ss_rf, f"family {fam.parent} fold {fold.idx} refit")
        p_dir = fam.folder / "results" / f"fold_{fold.idx:02d}"            # V2: = the parent's refit, bit for bit
        p_rec = json.loads((p_dir / "fold_record.json").read_text(encoding="utf-8"))
        if not np.array_equal(SS.from_record(p_rec["v2_starting_score"]["refit"]), ss_rf.vector):
            raise RuntimeError(f"family {fam.parent} fold {fold.idx}: refit starting score differs from the parent's")
        v2_checks["refit_vs_parent"] = V2C.check_same_trees(refit, p_dir / "model.json",
                                                            f"family {fam.parent} fold {fold.idx} refit vs parent")
        t_refit = time.time() - t3
        test_probas = predict_multi(refit, days_te, days_te.dates, batch_days, n_trees)
        refit_common = {"days": len(rf_dates), "rows": int(len(train_all)), "learns_until": rf_dates[-1],
                        "seconds_shared_refit": round(t_refit, 1), "trees_trained_shared": n_max,
                        "class_weights": {C.CLASSES[i]: round(v, 4) for i, v in w_rf.items()},
                        "class_counts": {C.CLASSES[i]: int((y_rf == i).sum()) for i in range(len(C.CLASSES))}}
    else:
        test_probas = s1_probas

    # step 7 (parent): every test minute, then the period procedure - per child
    y_te_all = D.encode_or_missing(test_all[C.TARGET])
    lab = y_te_all >= 0
    stop_rounds = {c.id: stops[c.id].stop_round for c in children}
    summary = {"fold": fold.idx, "rounds_trained": rounds_trained, "parent_check": pcheck,
               "seconds_dmatrix": round(t_dm, 1), "seconds_train": round(t_train, 1),
               "seconds_refit": round(t_refit, 1), "children": {}}
    for ch, n, proba in zip(children, n_trees, test_probas):
        fd, st, N, p = dirs[ch.id], stops[ch.id], ch.minutes, per[ch.id]
        pred = proba.argmax(axis=1)
        out = T.minute_output(test_all, proba, fold.idx)
        out.to_parquet(fd / "predictions.parquet", index=False)
        states = R4.apply_layer(out, p["th4"])
        states.to_parquet(fd / "states.parquet", index=False)
        test_periods = R4.aggregate_periods(states)                                    # parent's 30-minute table
        test_periods.to_parquet(fd / "periods.parquet", index=False)
        check_sm = T.period_frame(test_all, proba)
        if not np.allclose(check_sm[list(P4.C.SMOOTH_COLS)].to_numpy(float),
                           test_periods[list(P4.C.SMOOTH_COLS)].to_numpy(float), equal_nan=True):
            raise RuntimeError("Block 4 machine stream and period smoothing disagree")
        m30 = P4.period_metrics(test_periods)
        # SCORING CHANGE 2: N-minute test periods and metrics (the child's primary report)
        test_periods_n = SP.aggregate_states(P4, states, N)
        test_periods_n.to_parquet(fd / f"periods_{N}min.parquet", index=False)
        check_n = SP.period_frame(P4, test_all, proba, N, C.TARGET)
        if not np.allclose(check_n[list(P4.C.SMOOTH_COLS)].to_numpy(float),
                           test_periods_n[list(P4.C.SMOOTH_COLS)].to_numpy(float), equal_nan=True):
            raise RuntimeError(f"{ch.id}: Block 4 machine stream and {N}-minute period smoothing disagree")
        m = SP.period_metrics(P4, test_periods_n, N)
        m_minute = E.metrics(y_te_all[lab], pred[lab], proba[lab])

        if fam.refit:                                    # parent 3.x: the refit model predicts the test
            model = first_rounds(refit, n)               # = a separate refit with n trees
            model.best_iteration = n - 1                 # as the parent sets it
        else:
            model = child_model(booster, st)
        imp = model.get_score(importance_type=C.IMPORTANCE_TYPE)
        model.save_model(str(fd / "model.json"))
        (fd / "importance.json").write_text(json.dumps(imp, indent=2), encoding="utf-8")

        change = parent_change(fam, G, fold, tr_dates)
        if fam.refit:
            change = {"refit": {"trees": n, **refit_common},
                      "block4_thresholds_from": "step 1 (validation tail, as Path 1)", "step1": p["step1"]}
        record = {
            "path": ch.id, "parent": fam.parent, "scoring_period_minutes": N,
            "fold": fold.idx, "manifest_version": manifest["version"], "n_features": len(feats),
            "n_base_features": len(base_feats), "n_chain_features": int(len(cols)), "chain_screen": screen,
            "train": {"start": fold.train_start, "end": fold.train_end, "n_days": len(fold.train_dates),
                      "n_rows": int(len(tr))},
            "validation": {"start": va_dates[0], "end": va_dates[-1], "n_days": len(va_dates),
                           "n_minute_rows": int(len(va_all)), "n_periods_scored": scorer.n_periods(ch.metric),
                           "n_periods_scored_30min": scorer.n_periods(FAM.PARENT_METRIC)},
            "embargo": {"start": fold.embargo_dates[0], "end": fold.embargo_dates[-1],
                        "n_days": len(fold.embargo_dates)},
            "test": {"start": fold.test_start, "end": fold.test_end, "n_days": len(fold.test_dates),
                     "n_minute_rows": int(len(test_all)), "n_labelled_minutes": int(lab.sum()),
                     "n_periods_scored": m["n_periods"], "n_periods_scored_30min": m30["n_periods"]},
            "block4_thresholds": {"values": p["th4"], "source": p["th4_source"],
                                  "reference_incumbent_period_minutes": 30},
            "class_weights": {C.CLASSES[i]: round(v, 4) for i, v in w.items()},
            "train_class_counts": {C.CLASSES[i]: int((y_tr == i).sum()) for i in range(len(C.CLASSES))},
            "xgb_params": {**C.XGB_PARAMS, "custom_metric": ch.metric},
            "num_boost_round": C.NUM_ROUNDS, "early_stopping_rounds": C.EARLY_STOPPING_ROUNDS,
            "early_stopping_metric": {"name": ch.metric, "period_minutes": N,
                                      "class_weighted": C.ES_CLASS_WEIGHTED,
                                      "best_value": float(p["curve"][st.best_iteration]),
                                      "rounds_evaluated": len(p["curve"]),
                                      "early_stopped": st.early_stopped},
            "best_iteration": int(st.best_iteration), "seed": C.SEED,
            "v2_starting_score": ({"step1": ss_step1.record(), "refit": ss_rf.record()} if fam.refit
                                  else {"model": ss_step1.record()}),
            "v2_checks": v2_checks,
            "sanity_checks_passed": checks,
            "data_container": f"xgboost.QuantileDMatrix streamed from atm15_cache/ in {batch_days}-day batches",
            "resources": {"seconds_dmatrix": round(t_dm, 1), "seconds_train_shared": round(t_train, 1),
                          "seconds_refit_shared": round(t_refit, 1),
                          "seconds_fold_so_far": round(time.time() - t0, 1),
                          "peak_rss_gb_process": round(PR.rss_gb(), 2)},
            "validation_period_metrics": p["val_m"], "validation_period_metrics_30min": p["val_m30"],
            "metrics": m, "metrics_30min": m30, "minute_metrics": m_minute,
            "parent_change": change,
            "family_training": {"trained_with": [c.id for c in children],
                                "rounds_trained": rounds_trained, "stop_round_by_path": stop_rounds,
                                "parent_reproduction_check": pcheck},
            **run_info,
        }
        if fam.rolling_minutes is not None:
            record["smoothing"] = G.SMOOTHING
        (fd / "fold_record.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
        line = E.fold_line(fold.idx, f"{fold.test_start}..{fold.test_end}", m)
        print(f"  {ch.id} ({N:2d}-min) {line}  best_it={st.best_iteration}  [30-min logloss {m30['log_loss']:.3f}]",
              flush=True)
        summary["children"][ch.id] = {
            "line": line, "best_iteration": st.best_iteration, "stop_round": st.stop_round,
            "early_stopped": st.early_stopped, "test_log_loss": m["log_loss"], "test_log_loss_30min": m30["log_loss"],
            "test_accuracy": m["accuracy"], "test_macro_f1": m["macro_f1"],
            "validation_days": len(va_dates), "fit_end": tr_dates[-1],
            **({"refit_trees": n} if fam.refit else {})}
    summary["rss_gb"] = round(PR.rss_gb(), 2)
    print(f"  fold {fold.idx} done in {time.time() - t0:.0f}s  dm={t_dm:.0f}s train={t_train:.0f}s"
          f"{f' refit={t_refit:.0f}s' if fam.refit else ''}  rss={summary['rss_gb']:.2f}GB", flush=True)
    return summary


# ------------------------------------------------------------------ worker process ---
def run_fold(parent_id: str, idx: int, threads: int, workers: int) -> dict:
    """One fold of one family in its own (spawned) worker process: the parent's run_fold data preparation, step
    for step, then train_family_fold. Console -> <first child>/results/fold_XX/console.txt, copied to the others."""
    t0 = time.time()
    fam = FAM.FAMILIES[parent_id]
    children = fam.children()
    first = children[0].results / f"fold_{idx:02d}"
    first.mkdir(parents=True, exist_ok=True)
    console = first / "console.txt"
    log = open(console, "w", encoding="utf-8")
    os.dup2(log.fileno(), 1)                          # this fold's Python and XGBoost output -> console.txt
    os.dup2(log.fileno(), 2)
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)

    G, PR = load_parent(fam)
    C = PR.C
    C.XGB_PARAMS["nthread"] = threads                 # V2: fixed (v2_core/settings.py)
    ENV.worker_checks(threads)                        # V2: thread limit and versions really in place
    run_info = {"xgb_nthread": threads, "parallel_folds": workers, "host_cpus": os.cpu_count(),
                "v2_environment": ENV.fingerprint(workers, threads)}

    # the parent's run_fold, step for step
    G.patch_core()
    lay = PR.A.layout()
    base_feats = G.baseline_features()
    dates = G.matched_dates()
    mk = G.market_frame()
    mk = mk[mk["Date"].isin(dates)]
    labels = G.load_block2_labels()
    labels = labels[labels["Date"].isin(dates)]
    folds = make_folds(dates)
    validate_folds(folds)
    fold = next(f for f in folds if f.idx == idx)
    print(f"=== family {fam.parent} -> {', '.join(f'{c.id} ({c.minutes} min)' for c in children)}", flush=True)
    print(f"=== {fold.describe()}", flush=True)
    summary = train_family_fold(fam, children, G, PR, fold, labels, mk, base_feats, lay, G.BATCH_DAYS,
                                run_info)
    summary["minutes"] = round((time.time() - t0) / 60, 1)
    sys.stdout.flush()
    sys.stderr.flush()
    for ch in children[1:]:
        shutil.copyfile(console, ch.results / f"fold_{idx:02d}" / "console.txt")
    return summary
