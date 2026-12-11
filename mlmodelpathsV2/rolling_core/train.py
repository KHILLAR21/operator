"""Original Block 3 utilities with period_frame routed to rolling smoothing."""

from core.block3_model.train import (  # noqa: F401
    _weights, class_weights, minute_output, period_metric,
)
from . import periods as P4


def period_frame(frame, proba):
    """Use the same rolling smoother as early stopping and the state stream."""
    # Imported locally to preserve the original frame construction and labels.
    from core.block3_model import config as C
    layout = P4.Layout(frame["Date"].to_numpy(), frame["pos"].to_numpy())
    smoothed = P4.smooth_sessions(proba, layout)
    minutes = frame[["Date", "stamp"]].reset_index(drop=True).copy()
    minutes["actual_label"] = frame[C.TARGET].astype(object).to_numpy()
    for i, col in enumerate(P4.C.SMOOTH_COLS):
        minutes[col] = smoothed[:, i]
    return P4.aggregate_period_predictions(minutes, state_col=None)
