"""Block 4 - the state machine. A strictly causal forward pass over one session.

Formulas
--------
Smoothing (per session, reset each day): recompute the 75/25 EWMA from raw
vectors in [t-HISTORY_MINUTES, t], seeding with the oldest retained vector.
See smoothing.py for the exact finite formula. All state rules below are the
original core/block4_state/machine.py rules.

Notation: `inc` = the incumbent stable state (the current state when stable, the
anchor while a transition is open), `k` ranges over the stable states. p_bar is Block 3's
vector [STICKY, SLOW_TREND, AMPLIFICATION, UNCERTAIN] (config.CLASSES). The stable states are
those same four final regimes (config.STABLE) - UNCERTAIN is a stable state like the others.
TRANSITION is the machine's own internal state while it changes between two stable states -
there is no TRANSITION probability, Block 2 label or final regime.

Challenger condition for stable k != inc:

    chal_t(k) = [ p_bar_t[k] >= ENTER_PROB ] AND
                [ p_bar_t[k] - p_bar_t[inc] >= ENTER_MARGIN ]
    streak_t(k) = streak_{t-1}(k) + 1 if chal_t(k) else 0

Revert condition while a transition is open:

    rev_t = [ p_bar_t[anchor] >= REVERT_PROB ] AND [ anchor == argmax_stable p_bar_t ]
    rev_streak_t = rev_streak_{t-1} + 1 if rev_t else 0

State rules (evaluated in this order each minute):

    minute < WARMUP_MIN                      -> state = None                (warmup)
    first minute after warmup                -> state = anchor = argmax_stable p_bar (init)

    state is stable and age < MIN_DWELL       -> hold
    state is stable and
        ( p_bar[inc] < INCUMBENT_EXIT
          OR any streak(k) >= ENTER_OPEN_STREAK )
                                              -> state = TRANSITION, anchor = previous state
    state is stable otherwise                 -> hold

    state is TRANSITION and some k != anchor with streak(k) >= CONFIRM_MINUTES
                                              -> state = k                  (resolve_new_state)
    state is TRANSITION and rev_streak >= REVERT_MINUTES
                                              -> state = anchor             (revert_to_anchor)
    state is TRANSITION and open >= MAX_TRANSITION_MIN
                                              -> state = argmax_stable p_bar (timeout_resolve)
    state is TRANSITION otherwise             -> stay in TRANSITION

Consequences, by construction:
  * a stable state is never left before MIN_DWELL minutes;
  * one stable state never becomes another without passing through TRANSITION
    (e.g. STICKY -> TRANSITION -> UNCERTAIN, UNCERTAIN -> TRANSITION -> AMPLIFICATION);
  * a single-minute probability spike cannot move the state, because leaving a
    stable state only opens a transition and confirming a new state needs
    CONFIRM_MINUTES consecutive minutes of evidence;
  * a transition always closes within MAX_TRANSITION_MIN minutes, into the new
    state or back into the anchor;
  * every decision at minute t reads only p_bar_{<=t} of the same session.
"""

from __future__ import annotations

import numpy as np

from mlmodelpathsV2.rolling_core import config as C

STABLE_IDX = tuple(C.CLASSES.index(s) for s in C.STABLE)


from .smoothing import smooth


def run_session(probs: np.ndarray, th: dict[str, float], lam: float = C.SMOOTH_LAMBDA,
                pos: np.ndarray | None = None) -> dict[str, list]:
    """One trading session. `probs` rows are [STICKY, SLOW_TREND, AMPLIFICATION, UNCERTAIN].

    `th` = the fold's fitted probability thresholds (config.FITTED_THRESHOLDS, core/block4_state/fit.py).
    """
    missing = [k for k in C.FITTED_THRESHOLDS if k not in th]
    if missing:
        raise KeyError(f"Block 4 thresholds missing {missing}")
    extra = sorted(set(th) - set(C.FITTED_THRESHOLDS))
    if extra:
        raise KeyError(f"Block 4 thresholds carry unknown keys {extra} (TRANS_ENTER_PROB was removed "
                       f"2026-10-07) - refit them")
    s = smooth(probs, lam, pos)
    n = len(s)

    state: str | None = None
    anchor: str | None = None
    age = 0
    open_min = 0
    streak = {k: 0 for k in C.STABLE}
    rev_streak = 0

    col = {k: [] for k in ("state", "event", "anchor", "state_age", "transition_open",
                           "leader_stable", "p_leader", "p_incumbent", "leader_streak",
                           "confidence_smoothed", "resolved_from")}
    for i in range(n):
        row = s[i]
        resolved_from = None            # set only on the minute a transition closes
        stable_vals = {k: float(row[C.CLASSES.index(k)]) for k in C.STABLE}
        leader = max(stable_vals, key=stable_vals.get)

        # ---- warmup: no state is declared until the EWMA has settled ----------
        if i < C.WARMUP_MIN:
            col["state"].append(None); col["event"].append(C.EV_WARMUP)
            col["anchor"].append(None); col["state_age"].append(0)
            col["transition_open"].append(0); col["leader_stable"].append(leader)
            col["p_leader"].append(stable_vals[leader]); col["p_incumbent"].append(np.nan)
            col["leader_streak"].append(0); col["confidence_smoothed"].append(float(row.max()))
            col["resolved_from"].append(None)
            continue

        # ---- first declared state -------------------------------------------
        if state is None:
            state = anchor = leader
            age = 0
            event = C.EV_INIT
        else:
            inc = state if state in C.STABLE else anchor
            p_inc = stable_vals[inc]

            for k in C.STABLE:                              # challenger streaks
                if k == inc:
                    streak[k] = 0
                    continue
                ok = (stable_vals[k] >= th["ENTER_PROB"]
                      and stable_vals[k] - p_inc >= th["ENTER_MARGIN"])
                streak[k] = streak[k] + 1 if ok else 0

            if state in C.STABLE:
                age += 1
                if age < C.MIN_DWELL:
                    event = C.EV_HOLD_DWELL
                elif (p_inc < th["INCUMBENT_EXIT"]
                      or any(streak[k] >= C.ENTER_OPEN_STREAK for k in C.STABLE if k != inc)):
                    anchor = state
                    state = C.TRANSITION
                    open_min = 0
                    rev_streak = 0
                    event = C.EV_ENTER
                else:
                    event = C.EV_HOLD
            else:
                open_min += 1
                rev_ok = (stable_vals[anchor] >= th["REVERT_PROB"] and leader == anchor)
                rev_streak = rev_streak + 1 if rev_ok else 0
                confirmed = [k for k in C.STABLE
                             if k != anchor and streak[k] >= C.CONFIRM_MINUTES]
                if confirmed:
                    resolved_from = anchor
                    state = max(confirmed, key=lambda k: stable_vals[k])
                    anchor = state
                    age = 0
                    open_min = 0
                    streak = {k: 0 for k in C.STABLE}
                    event = C.EV_RESOLVE_NEW
                elif rev_streak >= C.REVERT_MINUTES:
                    resolved_from = anchor
                    state = anchor
                    age = 0
                    open_min = 0
                    rev_streak = 0
                    event = C.EV_REVERT
                elif open_min >= C.MAX_TRANSITION_MIN:
                    resolved_from = anchor
                    state = leader
                    anchor = leader
                    age = 0
                    open_min = 0
                    streak = {k: 0 for k in C.STABLE}
                    event = C.EV_TIMEOUT
                else:
                    event = C.EV_TRANS_HOLD

        inc_now = state if state in C.STABLE else anchor
        col["state"].append(state)
        col["event"].append(event)
        col["anchor"].append(anchor)
        col["state_age"].append(age if state in C.STABLE else 0)
        col["transition_open"].append(open_min if state == C.TRANSITION else 0)
        col["leader_stable"].append(leader)
        col["p_leader"].append(stable_vals[leader])
        col["p_incumbent"].append(stable_vals[inc_now])
        col["leader_streak"].append(streak.get(leader, 0))
        col["confidence_smoothed"].append(float(row.max()))
        col["resolved_from"].append(resolved_from)

    for j, cls in enumerate(C.CLASSES):
        col[f"smooth_{cls.lower()}"] = list(s[:, j])
    return col
