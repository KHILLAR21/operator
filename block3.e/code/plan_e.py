"""Block 3.e - the fold plan on the trading calendar. Pure date logic: no data, no model.

    fold 1:    LEARN first 4 calendar months | VAL 30 days | TEST 30 days
    fold 2:    LEARN fold 1's 30 test days    | VAL 30 days | TEST 30 days
    ...
    fold k+1:  LEARN fold k's 30 test days    | VAL 30 days | TEST 30 days

No embargo: validation starts the trading day after the learned days end, the test starts the trading day after
validation ends, and fold k+1's validation starts the trading day after fold k's test ends. The model is carried
from fold to fold, so "LEARN" is what a fold adds to the days already learned. A fold needs a full 30 + 30 days;
a shorter tail of the calendar is not used.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import common_e as G


@dataclass(frozen=True)
class EFold:
    idx: int
    learn_dates: tuple[str, ...]          # learned at the start of the fold (fold 1: first 4 months)
    val_dates: tuple[str, ...]            # predicted then learned, one day at a time
    test_dates: tuple[str, ...]           # predicted only

    @property
    def test_start(self) -> str: return self.test_dates[0]
    @property
    def test_end(self) -> str: return self.test_dates[-1]

    def describe(self) -> str:
        return (f"fold {self.idx}: learn {self.learn_dates[0]}..{self.learn_dates[-1]} ({len(self.learn_dates)}d) | "
                f"val {self.val_dates[0]}..{self.val_dates[-1]} ({len(self.val_dates)}d) | "
                f"test {self.test_start}..{self.test_end} ({len(self.test_dates)}d)")

    def as_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self).items()}


def make_plan(dates: list[str], init_months: int = G.INIT_MONTHS, val_days: int = G.VAL_DAYS,
              test_days: int = G.TEST_DAYS) -> list[EFold]:
    dates = sorted(dates)
    months = sorted({d[:7] for d in dates})[:init_months]
    i = sum(1 for d in dates if d[:7] in months)            # dates are sorted: the first 4 months come first
    learn = dates[:i]
    folds = []
    while i + val_days + test_days <= len(dates):
        val = dates[i:i + val_days]
        test = dates[i + val_days:i + val_days + test_days]
        folds.append(EFold(len(folds) + 1, tuple(learn), tuple(val), tuple(test)))
        learn = test                                        # the next fold first learns this fold's test days
        i += val_days + test_days
    return folds


def validate_plan(folds: list[EFold], dates: list[str]) -> list[str]:
    """Structural checks. Raises on failure, returns what passed."""
    dates = sorted(dates)
    pos = {d: k for k, d in enumerate(dates)}
    if not folds:
        raise RuntimeError("no fold fits the calendar")
    for f in folds:
        if len(f.val_dates) != G.VAL_DAYS or len(f.test_dates) != G.TEST_DAYS:
            raise RuntimeError(f"fold {f.idx}: validation / test is not {G.VAL_DAYS} / {G.TEST_DAYS} days")
        seq = list(f.learn_dates) + list(f.val_dates) + list(f.test_dates)
        idx = [pos[d] for d in seq]
        if idx != list(range(idx[0], idx[0] + len(idx))):
            raise RuntimeError(f"fold {f.idx}: learn / validation / test are not consecutive trading days")
    if folds[0].learn_dates[0] != dates[0] or {d[:7] for d in folds[0].learn_dates} != set(sorted({d[:7] for d in dates})[:G.INIT_MONTHS]):
        raise RuntimeError("fold 1 does not learn exactly the first calendar months")
    for a, b in zip(folds, folds[1:]):
        if b.learn_dates != a.test_dates:
            raise RuntimeError(f"fold {b.idx} does not start by learning fold {a.idx}'s test days")
    return [f"{len(folds)} folds; fold 1 learns {len(folds[0].learn_dates)} days ({folds[0].learn_dates[0]}.."
            f"{folds[0].learn_dates[-1]}); every fold: {G.VAL_DAYS} validation + {G.TEST_DAYS} test days, "
            f"consecutive trading days, no embargo; fold k+1 first learns fold k's test days; "
            f"{len(dates) - (pos[folds[-1].test_end] + 1)} trailing days unused"]
