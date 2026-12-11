"""Block 4 - fit the probability thresholds of the state machine for ONE walk-forward fold.

Inputs are the fold's VALIDATION minutes only: every minute of the validation sessions (the
chronological tail of the training window) and the fold booster's raw probabilities for them.
Those sessions end before the fold's embargo and test window, so every threshold a test minute
is run with was fixed before the test window began. Nothing from the test window, from another
fold, or from the pooled out-of-sample predictions is read.

Fit rule (config.FITTED_THRESHOLDS):
    p_bar_t     = machine.smooth per session                     (causal EWMA, reset each Date)

    ENTER_PROB and ENTER_MARGIN are fitted on the quantities the machine's challenger test reads
    (machine.run_session: p_bar[k] >= ENTER_PROB and p_bar[k] - p_bar[inc] >= ENTER_MARGIN):
        r_t  = reference incumbent, built without any threshold:
               argmax_{s in STABLE} p_bar at the last PRESENT row of the session's previous
               30-minute period; in the session's first period, at row WARMUP_MIN (the machine's
               init row)
        S    = {(t, k) : row index i_t >= WARMUP_MIN + 1, k in STABLE, k != r_t,
                         p_bar_t[k] > p_bar_t[r_t]}
        ENTER_PROB       = median_S p_bar_t[k]
        ENTER_MARGIN     = median_S (p_bar_t[k] - p_bar_t[r_t])

    The other two are fitted on the same tested rows T = {i_t >= WARMUP_MIN + 1}, with r_t standing
    in for the machine's incumbent / anchor (which depends on the thresholds themselves):
        INCUMBENT_EXIT   = quantile_T(p_bar_t[r_t], 0.25)          (machine: p_bar[inc] < INCUMBENT_EXIT)
        REVERT_PROB      = median of p_bar_t[r_t] over t in T with argmax_{s in STABLE} p_bar_t == r_t
                           (machine: p_bar[anchor] >= REVERT_PROB AND anchor is the stable leader)

    STABLE = the four final regimes STICKY, SLOW_TREND, AMPLIFICATION, UNCERTAIN (config.STABLE), so r_t,
    the challengers k and the stable leader all range over UNCERTAIN too. (TRANS_ENTER_PROB, the mean
    p_bar of the fourth class, was removed on 2026-10-07 with the machine test that read it.)

After the fit the machine is run ONCE over the validation sessions with the fitted thresholds, and
the same challenger quantities are measured on its actual incumbent path. That comparison is
recorded in the provenance as a diagnostic only; it never feeds back into the fit.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mlmodelpathsV2.rolling_core import config as C
from mlmodelpathsV2.rolling_core.machine import run_session
from mlmodelpathsV2.rolling_core.periods import Layout, pos_of, smooth_sessions
from . import metadata

STABLE_IDX = np.array([C.CLASSES.index(s) for s in C.STABLE])
FIRST_TEST_ROW = C.WARMUP_MIN + 1       # machine.run_session: warmup rows, the init row, then tests
CLASS_NAMES = np.array(C.CLASSES, dtype=object)


def fit_thresholds(frame: pd.DataFrame, proba: np.ndarray, before: str,
                   lam: float = C.SMOOTH_LAMBDA) -> tuple[dict[str, float], dict]:
    """Thresholds from validation minutes, and their provenance.

    frame  - the validation minutes (Date, stamp), row-aligned with `proba`
    before - the first date the thresholds will be applied to (the fold's test start);
             every validation date must be strictly earlier, otherwise this raises.
    """
    if len(frame) == 0 or len(frame) != len(proba):
        raise ValueError("fit_thresholds needs validation minutes row-aligned with their probabilities")
    dates = frame["Date"].astype(str).to_numpy()
    if dates.max() >= before:
        raise RuntimeError(f"threshold fit reads {dates.max()}, not strictly before {before}")
    p = np.asarray(proba, dtype=float)
    lay = Layout(dates, pos_of(frame["stamp"]))
    sm = smooth_sessions(p, lay, lam)
    S = challenger_sample(sm, lay)
    if S.empty:
        raise RuntimeError("no challenger observation in the validation minutes: ENTER_PROB and "
                           "ENTER_MARGIN cannot be fitted (there is no fallback)")
    n_cls = S["challenger"].value_counts()
    short = [f"{k} {int(n_cls.get(k, 0))} < {min_challenger_minutes(k)}" for k in C.STABLE
             if n_cls.get(k, 0) < min_challenger_minutes(k)]
    if short:
        raise RuntimeError(f"too few challenger minutes in the validation sample ({', '.join(short)}; "
                           f"each class needs its confirmation minutes): ENTER_PROB and ENTER_MARGIN "
                           f"cannot be fitted (there is no fallback)")
    # the machine's other two tests, on the same tested rows and the same reference incumbent r_t
    s = sm[lay.order]
    ref = reference_incumbent(sm, lay)[lay.order]
    rows = np.flatnonzero((lay.step >= FIRST_TEST_ROW) & (ref >= 0))
    p_ref = s[rows, ref[rows]]                                                 # p_bar[r_t]
    ref_leads = STABLE_IDX[np.argmax(s[rows][:, STABLE_IDX], axis=1)] == ref[rows]
    if not ref_leads.any():
        raise RuntimeError("no validation minute where the reference incumbent is the stable leader: "
                           "REVERT_PROB cannot be fitted (there is no fallback)")
    th = {
        "ENTER_PROB": float(np.median(S["prob"])),
        "ENTER_MARGIN": float(np.median(S["margin"])),
        "INCUMBENT_EXIT": float(np.quantile(p_ref, 0.25)),
        "REVERT_PROB": float(np.median(p_ref[ref_leads])),
    }
    source = {"smoothing": metadata(),
              "fitted_on": "validation minutes of this fold (rolling-window EWMA of the raw Block 3 "
                           "probabilities, as the machine reads them)",
              "first_date": str(dates.min()), "last_date": str(dates.max()),
              "n_sessions": int(len(np.unique(dates))), "n_minutes": int(len(dates)),
              "applied_from": before, "smooth_lambda": lam, "prob_vector": list(C.CLASSES),
              "stable_states": list(C.STABLE),
              "challenger_fit": challenger_report(S, th),
              "machine_path_diagnostic": machine_path_diagnostic(p, sm, lay, th, lam)}
    return th, source


# ------------------------------------------------------ challenger sample ---
def min_challenger_minutes(k: str) -> int:
    """Fewest challenger minutes S must hold for stable class k: the minutes k needs to confirm.

    AMPLIFICATION - Block 4's CONFIRM_MINUTES (its consecutive-minute confirmation streak);
    STICKY / SLOW_TREND - Block 2's STRONG_CONFIRM_MINUTES, their earliest confirmation (their
    MAX_CONFIRM_MINUTES is the latest - a forced decision ceiling, not a minimum);
    UNCERTAIN - Block 4's CONFIRM_MINUTES: Block 2 has no candidacy for UNCERTAIN (it is the absence
    of a confirmed regime), so the only confirmation it has is the machine's own streak.
    """
    if k not in C.STABLE:
        raise KeyError(f"{k} is not a stable challenger class")
    return C.CONFIRM_MINUTES if k in (C.AMPLIFICATION, C.UNCERTAIN) else C.STRONG_CONFIRM_MINUTES


def reference_incumbent(sm: np.ndarray, layout: Layout) -> np.ndarray:
    """r_t for every row (input row order): the CLASSES column of the reference incumbent, -1 = none.

    Layout groups a session's PRESENT rows by 30-minute period, so the previous group of the same
    session is its previous present period and `period_last_sorted` is that period's last present
    row. A session's first group takes the stable leader at the row with Layout.step == WARMUP_MIN
    (the machine's init row) when that row lies inside the group; otherwise the group has no tested
    row and gets -1. r_t reads only rows before every tested row of its period, and no threshold.
    """
    leader = STABLE_IDX[np.argmax(sm[layout.order][:, STABLE_IDX], axis=1)]      # sorted rows
    first, last = layout.period_first_sorted, layout.period_last_sorted
    ref = np.full(layout.n, -1, dtype=np.int64)                                  # sorted rows
    for g, (a, b) in enumerate(zip(first, last)):
        if g > 0 and layout.sess[first[g - 1]] == layout.sess[a]:
            ref[a:b + 1] = leader[last[g - 1]]
        else:                                           # session's first period: row a has step 0
            init = a + C.WARMUP_MIN
            if init <= b:
                ref[a:b + 1] = leader[init]
    out = np.empty_like(ref)
    out[layout.order] = ref
    return out


def challenger_sample(sm: np.ndarray, layout: Layout) -> pd.DataFrame:
    """S: one row per (tested minute, stable challenger k != r_t) with p_bar[k] > p_bar[r_t].

    Columns: srow (Layout sorted row), row (input row), sess, step, challenger, reference,
    prob = p_bar[k], margin = p_bar[k] - p_bar[r_t]. Every stable state, UNCERTAIN included, can be
    the reference or a challenger, as in the machine.
    """
    s = sm[layout.order]
    ref = reference_incumbent(sm, layout)[layout.order]
    rows = np.flatnonzero((layout.step >= FIRST_TEST_ROW) & (ref >= 0))
    p_ref = s[rows, ref[rows]]
    parts = []
    for k in STABLE_IDX:
        keep = (ref[rows] != k) & (s[rows, k] > p_ref)
        r = rows[keep]
        parts.append(pd.DataFrame({"srow": r, "row": layout.order[r], "sess": layout.sess[r],
                                   "step": layout.step[r], "challenger": C.CLASSES[k],
                                   "reference": CLASS_NAMES[ref[r]], "prob": s[r, k],
                                   "margin": s[r, k] - p_ref[keep]}))
    return pd.concat(parts, ignore_index=True)


def n_episodes(S: pd.DataFrame) -> int:
    """Crossing episodes: maximal runs of consecutive rows of one session with the same challenger in S."""
    n = 0
    for _, g in S.groupby("challenger", sort=False):
        g = g.sort_values("srow")
        srow, sess = g["srow"].to_numpy(), g["sess"].to_numpy()
        n += int(np.r_[True, (np.diff(srow) != 1) | (np.diff(sess) != 0)].sum())
    return n


def challenger_report(S: pd.DataFrame, th: dict[str, float]) -> dict:
    """Size of S and, per stable challenger class, its medians and pass rate under the global pair."""
    passed = (S["prob"] >= th["ENTER_PROB"]) & (S["margin"] >= th["ENTER_MARGIN"])
    per = {}
    for k in C.STABLE:
        m = (S["challenger"] == k).to_numpy()
        n = int(m.sum())
        per[k] = {"n_observations": n, "n_episodes": n_episodes(S[m]),
                  "median_prob": float(S["prob"][m].median()) if n else None,
                  "median_margin": float(S["margin"][m].median()) if n else None,
                  "pass_rate": float(passed[m].mean()) if n else None}
    return {"rule": "S = (minute, stable k != r_t) with p_bar[k] > p_bar[r_t], from row WARMUP_MIN+1; "
                    "r_t = stable argmax of p_bar at the last present row of the previous period "
                    "(first period: row WARMUP_MIN)",
            "n_observations": int(len(S)), "n_episodes": n_episodes(S),
            "ENTER_PROB": th["ENTER_PROB"], "ENTER_MARGIN": th["ENTER_MARGIN"],
            "joint_pass_rate": float(passed.mean()), "per_class": per}


def machine_path_diagnostic(p: np.ndarray, sm: np.ndarray, layout: Layout, th: dict[str, float],
                            lam: float = C.SMOOTH_LAMBDA) -> dict:
    """The challenger quantities on the machine's ACTUAL incumbent path, one run with `th`.

    Diagnostic only - nothing here is used to fit a threshold. At tested row i the machine's
    incumbent is the state left by row i-1 when stable, else that row's anchor.
    """
    ps, ss = p[layout.order], sm[layout.order]
    starts = np.flatnonzero(layout.step == 0)
    stops = np.r_[starts[1:], layout.n]
    col = {c: C.CLASSES.index(c) for c in C.CLASSES}
    probs, margins = [], []
    for a, b in zip(starts, stops):
        out = run_session(ps[a:b], th, lam, pos=layout.positions[a:b])
        smo = np.column_stack([out[c] for c in C.SMOOTH_COLS])
        if not np.allclose(smo, ss[a:b], equal_nan=True):
            raise RuntimeError("Block 4 machine stream and threshold-fit smoothing disagree")
        for i in range(FIRST_TEST_ROW, b - a):
            prev = out["state"][i - 1]
            inc = prev if prev in C.STABLE else out["anchor"][i - 1]
            p_inc = smo[i, col[inc]]
            for k in C.STABLE:
                if k != inc and smo[i, col[k]] > p_inc:
                    probs.append(smo[i, col[k]])
                    margins.append(smo[i, col[k]] - p_inc)
    n = len(probs)
    return {"note": "diagnostic only - never fed back into the fit",
            "proxy_ENTER_PROB": th["ENTER_PROB"], "proxy_ENTER_MARGIN": th["ENTER_MARGIN"],
            "n_observations": n,
            "machine_median_prob": float(np.median(probs)) if n else None,
            "machine_median_margin": float(np.median(margins)) if n else None}


def save(th: dict[str, float], source: dict, fold_dir: Path) -> Path:
    path = Path(fold_dir) / C.THRESHOLD_FILE
    path.write_text(json.dumps({"thresholds": th, "source": source}, indent=2), encoding="utf-8")
    return path


def load(fold_dir: Path) -> dict[str, float]:
    """A fold's fitted thresholds. Missing file -> error (there is no default to fall back on).

    A file fitted on another probability vector (the old [..., TRANSITION] model), on another set of
    stable states (UNCERTAIN not stable) or with another threshold set (TRANS_ENTER_PROB) is refused.
    """
    path = Path(fold_dir) / C.THRESHOLD_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path}: no fitted Block 4 thresholds - retrain this fold (core.block3_model)")
    saved = json.loads(path.read_text(encoding="utf-8"))
    src = saved.get("source", {})
    if src.get("smoothing") != metadata():
        raise RuntimeError(f"{path}: thresholds belong to a different smoothing configuration; refit this fold")
    for key, want in (("prob_vector", list(C.CLASSES)), ("stable_states", list(C.STABLE))):
        if src.get(key) != want:
            raise RuntimeError(f"{path}: fitted with {key} {src.get(key)}, not {want} - retrain this fold "
                               f"(core.block3_model)")
    th = saved["thresholds"]
    if set(th) != set(C.FITTED_THRESHOLDS):
        raise RuntimeError(f"{path}: threshold set {sorted(th)} is not {sorted(C.FITTED_THRESHOLDS)} - "
                           f"retrain this fold (core.block3_model)")
    check(th)
    return th


def load_all(b3_dir: Path, folds) -> dict[int, dict[str, float]]:
    """{fold: thresholds} for every fold id in `folds`, from <b3_dir>/fold_XX/."""
    return {int(f): load(Path(b3_dir) / f"fold_{int(f):02d}") for f in sorted(set(folds))}


def check(th: dict[str, float]) -> None:
    missing = [k for k in C.FITTED_THRESHOLDS if k not in th]
    if missing:
        raise KeyError(f"Block 4 thresholds missing {missing}")
