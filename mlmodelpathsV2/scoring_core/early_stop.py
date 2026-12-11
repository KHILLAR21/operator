"""Early stopping for several children in ONE training run, with XGBoost's own early-stopping rule.

The parents call xgb.train(..., early_stopping_rounds=50, maximize=False), which adds one
xgboost.callback.EarlyStopping watching the (only) validation metric. Here each child gets its own, unchanged
xgboost.callback.EarlyStopping instance watching its own metric, so every child's best and stopping round are
decided by exactly the parent's rule (strictly lower score = improvement; stop after 50 rounds without one),
on exactly the values XGBoost logged.

EarlyStopping normally writes best_iteration / best_score onto the booster. With several children that would
overwrite each other, so each instance writes onto a small recorder instead. Training stops once every child
has stopped (or at num_boost_round). Trees never depend on the evaluation metric, so the first k trees of this
run are the trees a separate run would have built; each child keeps the trees up to its own stopping round.
"""

from __future__ import annotations

from dataclasses import dataclass

import xgboost as xgb


class _Recorder:
    """Stands in for the booster inside one child's EarlyStopping: keeps the attributes it would set."""

    def __init__(self, rounds_before: int):
        self._rounds = rounds_before
        self.attrs: dict[str, str] = {}

    def set_attr(self, **kwargs) -> None:
        self.attrs.update({k: str(v) for k, v in kwargs.items()})

    def num_boosted_rounds(self) -> int:
        return self._rounds


@dataclass(frozen=True)
class Stop:
    best_iteration: int      # 0-based round with the best score (model = trees 0..best_iteration)
    best_score: float        # the logged score at that round
    stop_round: int          # last round a separate run would have trained (best + 50, or the last round)
    early_stopped: bool      # False = would have run to num_boost_round


class FamilyEarlyStopping(xgb.callback.TrainingCallback):
    """One unchanged xgboost EarlyStopping per child metric; stops training when all of them have stopped."""

    def __init__(self, metric_names: list[str], rounds: int, data_name: str = "val"):
        super().__init__()
        if len(set(metric_names)) != len(metric_names) or not metric_names:
            raise ValueError("metric names must be unique and non-empty")
        self.rounds = rounds
        self.members = {n: xgb.callback.EarlyStopping(rounds=rounds, metric_name=n, data_name=data_name,
                                                      maximize=False, save_best=False)
                        for n in metric_names}
        self.recorders: dict[str, _Recorder] = {}
        self.stopped_at: dict[str, int | None] = {n: None for n in metric_names}
        self.last_round: int | None = None

    def before_training(self, model):
        for n, es in self.members.items():
            self.recorders[n] = _Recorder(model.num_boosted_rounds())
            es.before_training(self.recorders[n])
        return model

    def after_iteration(self, model, epoch: int, evals_log) -> bool:
        for n, es in self.members.items():
            if self.stopped_at[n] is None and es.after_iteration(self.recorders[n], epoch, evals_log):
                self.stopped_at[n] = epoch
        self.last_round = epoch
        return all(v is not None for v in self.stopped_at.values())

    def after_training(self, model):
        self.last_round = model.num_boosted_rounds() - 1
        return model

    def result(self, name: str) -> Stop:
        attrs = self.recorders[name].attrs
        if "best_iteration" not in attrs:
            raise RuntimeError(f"{name}: early stopping never saw a score")
        stopped = self.stopped_at[name]
        return Stop(best_iteration=int(attrs["best_iteration"]), best_score=float(attrs["best_score"]),
                    stop_round=self.last_round if stopped is None else stopped, early_stopped=stopped is not None)


def replay(curve: list[float], rounds: int, num_boost_round: int) -> Stop | None:
    """xgboost's EarlyStopping applied after the fact to a logged score curve.

    Returns the stop a separate run would have made, or None when the curve ends before that run would have
    stopped (this run was not long enough to tell)."""
    es = xgb.callback.EarlyStopping(rounds=rounds, metric_name="m", data_name="val", maximize=False)
    rec = _Recorder(0)
    es.before_training(rec)
    log: dict = {"val": {"m": []}}
    for epoch, value in enumerate(curve):
        log["val"]["m"].append(value)
        if es.after_iteration(rec, epoch, log):
            return Stop(int(rec.attrs["best_iteration"]), float(rec.attrs["best_score"]), epoch, True)
    if len(curve) == num_boost_round and curve:
        return Stop(int(rec.attrs["best_iteration"]), float(rec.attrs["best_score"]), len(curve) - 1, False)
    return None
