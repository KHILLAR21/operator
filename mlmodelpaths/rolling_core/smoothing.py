"""Finite EWMA, independently recomputed from retained RAW probability vectors.

At time t the history is [t-W, t), followed by the current vector with weight .25.
For m historical observations p[a]..p[t-1], the exact finite expression is:
    s[t] = beta**m * p[a] + alpha * sum(beta**j * p[t-j], j=0..m-1)
where alpha=.25 and beta=.75. With no history, s[t]=p[t].

No previously smoothed result is reused: observations before t-W cannot influence
the output, even indirectly. Explicit finite sums avoid subtraction/cancellation
of an accumulated full-session EWMA. Positions are elapsed trading-session
minutes, so missing observations do not stretch the window to W rows.
"""

from __future__ import annotations

import numpy as np

from . import config as C


def _settings(lam: float) -> tuple[int, float]:
    if C.HISTORY_MINUTES not in (30, 60):
        raise RuntimeError("Configure a 30- or 60-minute historical window first")
    if lam != 0.25:
        raise ValueError("These versions require current weight 0.25 and historical weight 0.75")
    return C.HISTORY_MINUTES, 1.0 - lam


def _probabilities(probs: np.ndarray) -> np.ndarray:
    p = np.asarray(probs, dtype=float)
    if p.ndim != 2 or p.shape[1] != len(C.CLASSES):
        raise ValueError(f"Expected (n_minutes, {len(C.CLASSES)}) probability vectors")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Probability vectors must be finite and between 0 and 1")
    if not np.allclose(p.sum(axis=1), 1.0, atol=1e-6, rtol=0):
        raise ValueError("Each probability vector must sum to 1")
    return p


def _positions(pos: np.ndarray, n: int) -> np.ndarray:
    raw = np.asarray(pos)
    if raw.ndim != 1 or len(raw) != n or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("Positions must be one integer minute index per probability row")
    p = raw.astype(np.int64, copy=False)
    if (p < 0).any() or (p >= 375).any() or (np.diff(p) <= 0).any():
        raise ValueError("Session positions must be unique, increasing minutes on the 09:15–15:29 grid")
    return p


def _finite_sum(dense: np.ndarray, first: np.ndarray, lam: float, window: int) -> np.ndarray:
    """Vectorize independent finite sums across sessions and minutes."""
    n_sessions, n_steps, _ = dense.shape
    step = np.arange(n_steps)[None, :]
    history_count = step - first
    beta = 1.0 - lam
    out = dense[np.arange(n_sessions)[:, None], first] * (beta ** history_count)[..., None]
    for lag in range(min(window, n_steps - 1)):
        # Oldest retained vector already supplies beta**history_count above.
        valid = history_count[:, lag + 1:] > lag
        out[:, lag + 1:] += (lam * beta ** lag) * dense[:, 1:n_steps - lag] * valid[..., None]
    return out / out.sum(axis=2, keepdims=True)


def smooth(probs: np.ndarray, lam: float = C.SMOOTH_LAMBDA,
           pos: np.ndarray | None = None) -> np.ndarray:
    """One session. Without positions, rows are consecutive completed minutes."""
    window, _ = _settings(lam)
    p = _probabilities(probs)
    positions = _positions(np.arange(len(p)) if pos is None else pos, len(p))
    if not len(p):
        return p.copy()
    first = np.searchsorted(positions, positions - window, side="left")[None, :]
    return _finite_sum(p[None, :, :], first, lam, window)[0]


def smooth_sessions(probs: np.ndarray, layout, lam: float = C.SMOOTH_LAMBDA) -> np.ndarray:
    """Same calculation, chronological within each Date, returned in input order."""
    window, _ = _settings(lam)
    p = _probabilities(probs)
    if len(p) != layout.n:
        raise ValueError("Probability rows and session layout differ in length")
    if not len(p):
        return p.copy()
    cache = getattr(layout, "_rolling_first", None)
    if cache is None or cache[0] != window:
        first = np.zeros((layout.n_sess, layout.max_len), dtype=np.int64)
        starts = np.flatnonzero(layout.step == 0)
        stops = np.r_[starts[1:], layout.n]
        for session, (a, b) in enumerate(zip(starts, stops)):
            positions = _positions(layout.positions[a:b], b - a)
            first[session, :b - a] = np.searchsorted(positions, positions - window, side="left")
        layout._rolling_first = (window, first)
    else:
        first = cache[1]
    # Padding is a valid uniform vector; padded rows are never returned or used
    # by any preceding real row, because all sums are strictly causal.
    dense = np.full((layout.n_sess, layout.max_len, p.shape[1]), 1.0 / p.shape[1])
    dense[layout.sess, layout.step] = p[layout.order]
    out = _finite_sum(dense, first, lam, window)
    result = np.empty_like(p)
    result[layout.order] = out[layout.sess, layout.step]
    return result
