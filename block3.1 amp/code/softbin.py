"""Block 3.b1 - softmax model trained on the SUMMED BINARY log loss (XGBoost custom objective).   # B1 CHANGE (new file)

One model, 4 raw scores z per minute (one per regime, Block 2 class order), probabilities p = softmax(z), so the
4 probabilities always sum to 1. The loss of one minute with one-hot truth y and weight w:

    L = -w * sum_k [ y_k ln p_k + (1 - y_k) ln(1 - p_k) ]          (each regime's binary log loss, summed)

Gradient (exact), with a_k = (p_k - y_k) / (1 - p_k):

    g_j = w * [ a_j - p_j * sum_k a_k ]  =  w * [ (p_j - y_j) - p_j * sum_{k != j} a_k ]

Hessian: XGBoost uses one value per score (a diagonal). The exact diagonal of L can be negative, so we use the
Gauss-Newton / Fisher diagonal of the same loss, which is always > 0:

    h_j = w * sum_k p_k (delta_kj - p_j)^2 / (1 - p_k)  =  w * [ p_j (1 - p_j) + p_j^2 * sum_{k != j} p_k / (1 - p_k) ]

(For the ordinary softmax log loss the same construction gives p_j (1 - p_j); XGBoost's built-in uses 2 p (1 - p).)

Starting score: XGBoost 3.4.1's own multiclass formula, log(share_k + 1e-6) minus the mean of the 4 logs, from the
(weighted) class shares of the training subset; softmax of it gives back those shares. It is passed to XGBoost as
base_score and checked in the saved model.
"""

from __future__ import annotations

import numpy as np

K = 4                    # regimes (core/block3_model/config.CLASSES order)
EPS = 1e-15              # probability clip, as Path 1's period log loss (core/block4_state/periods.py)
H_MIN = 1e-16            # hessian floor, as XGBoost's own multiclass objective
START_EPS = 1e-6         # XGBoost 3.4.1 multiclass starting-score constant


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def one_hot(y: np.ndarray, k: int = K) -> np.ndarray:
    y = np.asarray(y, dtype=int)
    if ((y < 0) | (y >= k)).any():
        raise ValueError("labels must be class codes 0..K-1")
    return np.eye(k)[y]


def sum_binary_logloss(Y: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Per-row summed binary log loss; Y one-hot, P probabilities (rows sum to 1)."""
    P = np.clip(np.asarray(P, dtype=float), EPS, 1.0 - EPS)
    return -(Y * np.log(P) + (1.0 - Y) * np.log(1.0 - P)).sum(axis=1)


def grad_hess(z: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Gradient and (Fisher-diagonal) hessian of the summed binary log loss w.r.t. the raw scores z, shape (n, K)."""
    P = np.clip(softmax(z), EPS, 1.0 - EPS)
    Y = one_hot(y, P.shape[1])
    A = (P - Y) / (1.0 - P)
    G = (P - Y) - P * (A.sum(axis=1, keepdims=True) - A)
    R = P / (1.0 - P)
    H = P * (1.0 - P) + P ** 2 * (R.sum(axis=1, keepdims=True) - R)
    if w is not None and len(w):
        w = np.asarray(w, dtype=float).reshape(-1, 1)
        G, H = G * w, H * w
    return G, np.maximum(H, H_MIN)


def objective(predt: np.ndarray, dtrain) -> tuple[np.ndarray, np.ndarray]:
    """XGBoost custom objective (obj=). XGBoost hands over the raw scores, shape (n, K)."""
    y = dtrain.get_label().astype(int)
    z = np.asarray(predt, dtype=float).reshape(len(y), K)
    return grad_hess(z, y, dtrain.get_weight())


def start_vector(y: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """XGBoost's multiclass starting score from the (weighted) class shares, float32."""
    y = np.asarray(y, dtype=int)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    share = np.array([w[y == k].sum() for k in range(K)]) / w.sum()
    log = np.log(share + START_EPS)
    return (log - log.mean()).astype(np.float32)


def as_param(vec: np.ndarray) -> str:
    return "[" + ",".join(repr(float(v)) for v in np.asarray(vec, dtype=np.float32)) + "]"
