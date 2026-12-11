"""Isolated rolling-window pipeline used only by the .12 and .13 runners.

The state rules, period aggregation and threshold fit are derived from
core/block4_state. Original core modules are never patched.
"""

from . import config


def configure(history_minutes: int) -> dict:
    """Choose one fixed window per runner process (including spawned workers)."""
    if type(history_minutes) is not int or history_minutes not in (30, 60):
        raise ValueError("history_minutes must be 30 or 60")
    if config.HISTORY_MINUTES not in (None, history_minutes):
        raise RuntimeError("Run different window versions in separate Python processes")
    config.HISTORY_MINUTES = history_minutes
    return metadata()


def metadata() -> dict:
    if config.HISTORY_MINUTES is None:
        raise RuntimeError("Configure the rolling window before using this pipeline")
    return {
        "method": "window_recomputed_ewma_v1",
        "history_minutes": config.HISTORY_MINUTES,
        "historical_weight": 0.75,
        "current_weight": 0.25,
        "history_interval": "[current minute - history_minutes, current minute)",
        "seed": "oldest retained raw probability vector",
        "startup": "all available completed minutes of the current session",
        "first_minute": "current raw probability vector",
        "reset": "each Date",
    }
