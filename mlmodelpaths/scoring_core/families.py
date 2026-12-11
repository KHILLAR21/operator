"""The 12 parent paths and their 36 scoring-period children.

Child id = the parent id with one more digit (x.1 parents count as x.11):

    last digit 2 -> 15-minute scoring periods      e.g. 2.12 -> 2.122,  2.1 -> 2.112
    last digit 3 -> 10-minute scoring periods      e.g. 2.12 -> 2.123,  2.1 -> 2.113
    last digit 4 ->  5-minute scoring periods      e.g. 2.12 -> 2.124,  2.1 -> 2.114

(last digit 1 would be 30 minutes = the parent itself; not built.)

The flags below say what each parent does differently from Path 1. They are not trusted blindly:
preflight (checks.py) compares every flag with the parent's own source code before a run starts.

Added 2026-11-05: family 5.1 (Path 1.1 time weights + Path 3.1 refit; the refit is time-weighted too) with
children 5.112 / 5.113 / 5.114. It is listed in EXTRA, not ORDER, so `run.py all` still runs exactly the
original 12 families; run it with `run.py 5.1` after its parent (see mlmodelpaths/path5/README.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MLP = Path(__file__).resolve().parents[1]          # .../Operator/mlmodelpaths
ROOT = MLP.parent                                   # .../Operator

CHILD_MINUTES = {"2": 15, "3": 10, "4": 5}          # last digit of the child id -> scoring period (minutes)
PARENT_MINUTES = 30                                 # the parents' scoring period (unchanged for Block 4)
PARENT_METRIC = "period30min_mlogloss_parent"       # the parent's 30-minute score, watched for the reproduction check
GROUP_DIR = {"1": "Path1", "2": "path2", "3": "path3", "4": "path4", "5": "path5"}   # folder names (keep the capital P)

# run order for `run.py all`: the .1 families first, then .12, then .13
ORDER = ("1.1", "2.1", "3.1", "4.1", "1.12", "2.12", "3.12", "4.12", "1.13", "2.13", "3.13", "4.13")
# families added later: run one by one (`run.py 5.1`), never by `run.py all`
EXTRA = ("5.1",)


@dataclass(frozen=True)
class Child:
    id: str                  # "2.122"
    minutes: int             # 15
    parent: str              # "2.12"
    folder: Path             # mlmodelpaths/path2/path_2.122

    @property
    def results(self) -> Path:
        return self.folder / "results"

    @property
    def metric(self) -> str:                         # XGBoost metric name (no "-" allowed)
        return f"period{self.minutes}min_mlogloss"

    def rel(self, p: Path | None = None) -> str:
        return str((p or self.folder).relative_to(ROOT))


@dataclass(frozen=True)
class Family:
    parent: str              # "2.12"
    time_weights: bool       # training weight x 0.5 ** (age / 250)          (1.x, 4.x, 5.x - 5.x: refit too)
    val_cap: bool            # validation = min(20%, 48 trading days)        (2.x, 4.x)
    refit: bool              # refit on fit + validation with step 1's trees (3.x, 5.x)
    rolling_minutes: int | None   # None = original full-session EWMA (.1); 60 (.12) or 30 (.13) = rolling_core

    @property
    def group(self) -> str:
        return self.parent.split(".")[0]

    @property
    def tag(self) -> str:                            # "2_12" (parents' fold-record key is "path_2_12")
        return self.parent.replace(".", "_")

    @property
    def folder(self) -> Path:
        return MLP / GROUP_DIR[self.group] / f"path_{self.parent}"

    @property
    def common(self) -> str:                         # parent's common module name, e.g. "common212"
        return "common" + self.parent.replace(".", "")

    @property
    def runner(self) -> str:                         # parent's run module name, e.g. "run_path_2_12"
        return f"run_path_{self.tag}"

    @property
    def dmatrix_nthread(self) -> bool:               # .12/.13 parents pass nthread to QuantileDMatrix explicitly
        return self.rolling_minutes is not None

    @property
    def smoother(self) -> str:
        if self.rolling_minutes is None:
            return "full-session EWMA (core Block 4, lambda 0.25)"
        return f"rolling {self.rolling_minutes}-minute window EWMA (rolling_core, lambda 0.25)"

    @property
    def base_id(self) -> str:                        # "2.1" -> "2.11", "2.12" -> "2.12"
        return self.parent + "1" if self.parent.endswith(".1") else self.parent

    def children(self) -> list[Child]:
        return [Child(id=self.base_id + d, minutes=m, parent=self.parent,
                      folder=MLP / GROUP_DIR[self.group] / f"path_{self.base_id}{d}")
                for d, m in sorted(CHILD_MINUTES.items())]


def _family(parent: str) -> Family:
    group, sub = parent.split(".")
    return Family(parent=parent,
                  time_weights=group in ("1", "4", "5"),
                  val_cap=group in ("2", "4"),
                  refit=group in ("3", "5"),
                  rolling_minutes={"1": None, "12": 60, "13": 30}[sub])


FAMILIES = {p: _family(p) for p in ORDER + EXTRA}
CHILDREN = {c.id: c for f in FAMILIES.values() for c in f.children()}


def get(name: str) -> Family:
    """A family by parent id ("2.12") or by any of its children's ids ("2.124")."""
    if name in FAMILIES:
        return FAMILIES[name]
    if name in CHILDREN:
        return FAMILIES[CHILDREN[name].parent]
    raise SystemExit(f"unknown path {name!r}: use a parent id ({', '.join(ORDER + EXTRA)}) or a child id "
                     f"(e.g. {', '.join(c.id for c in FAMILIES['2.12'].children())})")
