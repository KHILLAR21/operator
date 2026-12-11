"""Small independent calculation check, also executed by each variant preflight."""

import numpy as np

from . import configure
from .smoothing import smooth


def reference(probs, window, pos=None):
    """Explicit replay from each window's first retained raw vector."""
    p = np.asarray(probs, dtype=float)
    positions = np.arange(len(p)) if pos is None else np.asarray(pos)
    out = np.empty_like(p)
    for t in range(len(p)):
        kept = [j for j in range(t + 1) if positions[t] - positions[j] <= window]
        value = p[kept[0]].copy()
        for j in kept[1:]:
            value = .75 * value + .25 * p[j]
        out[t] = value / value.sum()
    return out


def smoke_check(window):
    configure(window)
    p = np.random.default_rng(29).dirichlet(np.ones(4), size=window + 5)
    np.testing.assert_allclose(smooth(p), reference(p, window), rtol=0, atol=5e-15)
    changed = p.copy()
    changed[0] = [1, 0, 0, 0]
    np.testing.assert_array_equal(smooth(p)[window + 1:], smooth(changed)[window + 1:])
    example = np.array([[.45, .2, .2, .15], [.75, .1, .1, .05]])
    np.testing.assert_allclose(smooth(example)[1, 0], .525, rtol=0, atol=1e-15)
    return True
