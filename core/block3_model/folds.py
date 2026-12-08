"""Block 3 - chronological walk-forward folds with a trading-day embargo.

    TRAIN (>= 4 months, expanding)
        |  EMBARGO: 20 TRADING days
    TEST (next 4 months)
        |
    ... next fold: training history grows, test window moves forward 4 months

Folds are built from trading DATES (the Block 2 calendar), never from row counts,
and a whole trading day always lands on one side of a boundary. Every test window
starts strictly after its training window ends, with the embargo in between.

The embargo is there because Block 1 and Block 2 both normalize against a trailing
~20-trading-day reference; it is NOT because labels cross days - they cannot, the
future window is capped inside the session.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

from core.block3_model import config as C


@dataclass(frozen=True)
class Fold:
    idx: int
    train_dates: tuple[str, ...]
    embargo_dates: tuple[str, ...]
    test_dates: tuple[str, ...]

    @property
    def train_start(self) -> str: return self.train_dates[0]
    @property
    def train_end(self) -> str: return self.train_dates[-1]
    @property
    def test_start(self) -> str: return self.test_dates[0]
    @property
    def test_end(self) -> str: return self.test_dates[-1]

    def describe(self) -> str:
        return (f"fold {self.idx}: train {self.train_start}..{self.train_end} "
                f"({len(self.train_dates)}d) | embargo {len(self.embargo_dates)}d "
                f"{self.embargo_dates[0]}..{self.embargo_dates[-1]} | "
                f"test {self.test_start}..{self.test_end} ({len(self.test_dates)}d)")

    def as_dict(self) -> dict:
        d = asdict(self)
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}


def _month(date: str) -> str:
    return date[:7]


def make_folds(dates: list[str],
               train_months_min: int = C.TRAIN_MONTHS_MIN,
               test_months: int = C.TEST_MONTHS,
               embargo: int = C.EMBARGO_DAYS,
               expanding: bool = C.EXPANDING_TRAIN) -> list[Fold]:
    """Walk-forward folds over sorted trading dates."""
    dates = sorted(dates)
    months = sorted({_month(d) for d in dates})
    pos = {d: i for i, d in enumerate(dates)}

    folds, k = [], 0
    start_month_idx = train_months_min           # first test block begins after the min train span
    while start_month_idx < len(months):
        block = months[start_month_idx:start_month_idx + test_months]
        test_dates = [d for d in dates if _month(d) in block]
        if not test_dates:
            break
        t0 = pos[test_dates[0]]
        train_end_i = t0 - embargo - 1           # embargo trading days sit between the two
        if train_end_i < 0:
            break
        train_dates = dates[:train_end_i + 1]
        if not expanding:
            keep_months = sorted({_month(d) for d in train_dates})[-train_months_min:]
            train_dates = [d for d in train_dates if _month(d) in keep_months]
        if len({_month(d) for d in train_dates}) < train_months_min:
            start_month_idx += 1          # slide one month, the embargo eats into the span
            continue
        embargo_dates = dates[train_end_i + 1:t0]
        if len(test_dates) < C.MIN_TEST_DAYS or not embargo_dates:
            break                          # trailing stub window: not reported as a fold
        k += 1
        folds.append(Fold(k, tuple(train_dates), tuple(embargo_dates), tuple(test_dates)))
        start_month_idx += test_months
    return folds


def validate_folds(folds: list[Fold], embargo: int = C.EMBARGO_DAYS) -> list[str]:
    """Structural checks: ordering, no overlap, embargo size. Raises on failure."""
    done = []
    for f in folds:
        if not (f.train_end < f.embargo_dates[0] <= f.embargo_dates[-1] < f.test_start):
            raise RuntimeError(f"fold {f.idx}: train/embargo/test are not in order")
        if set(f.train_dates) & set(f.test_dates) or set(f.train_dates) & set(f.embargo_dates):
            raise RuntimeError(f"fold {f.idx}: date sets overlap")
        if set(f.embargo_dates) & set(f.test_dates):
            raise RuntimeError(f"fold {f.idx}: embargo overlaps test")
        if len(f.embargo_dates) != embargo:
            raise RuntimeError(f"fold {f.idx}: embargo is {len(f.embargo_dates)} days, expected {embargo}")
    done.append(f"{len(folds)} folds: train < embargo < test, no overlap, {embargo}-day embargo each")

    for a, b in zip(folds, folds[1:]):
        if b.test_start <= a.test_end:
            raise RuntimeError(f"folds {a.idx}/{b.idx}: test windows overlap")
        if len(b.train_dates) < len(a.train_dates):
            raise RuntimeError(f"folds {a.idx}/{b.idx}: training history shrank")
    done.append("test windows are disjoint and move forward; training history grows")
    return done


def val_split(train_dates: tuple[str, ...], fraction: float = C.VAL_FRACTION
              ) -> tuple[list[str], list[str]]:
    """Chronological validation tail of the training window (never a random split)."""
    n_val = max(1, int(round(len(train_dates) * fraction)))
    return list(train_dates[:-n_val]), list(train_dates[-n_val:])
