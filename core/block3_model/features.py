"""Block 3 - the feature manifest: which columns become X, and why the rest do not.

Every decision is rule-based and inspectable. Nothing is dropped ad hoc: each
excluded column carries a reason, and the manifest is written to disk with a
version id so a run can be reproduced.

The hard rule this file enforces: no future-derived and no target-derived column
may ever reach X. `assert_clean` raises instead of warning.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from core.block3_model import config as C

REASONS = {
    "future": "future-derived (Block 2 target construction)",
    "target": "target-derived (label or label metadata)",
    "absolute": "raw absolute-level feature (audit B-2: era drift)",
    "all_scope": "_all scope dropped in favour of _atm5 (audit B-5)",
    "diagnostic": "Ref4/Ref16 group residual - diagnostic only, resid20 is the model input (v2)",
    "technical": "technical / non-feature field",
    "non_numeric": "non-numeric column",
}


def _is_future(col: str) -> bool:
    return (col.startswith(C.FUTURE_PREFIXES)
            or col.endswith(C.FUTURE_SUFFIXES)
            or col in C.FUTURE_EXACT)


def _is_target(col: str) -> bool:
    return col in C.TARGET_EXACT or col.startswith(C.TARGET_PREFIXES)


def _is_absolute(col: str) -> bool:
    if col in C.ABSOLUTE_KEEP:
        return False
    return col in C.ABSOLUTE_EXACT or col.startswith(C.ABSOLUTE_AGG_PREFIXES)


def _is_all_scope(col: str) -> bool:
    return col in C.ALL_SCOPE_EXACT or (col.startswith(C.ALL_SCOPE_PREFIXES)
                                        and col.endswith("_all"))


def classify_column(col: str, numeric: bool) -> str | None:
    """The reason this column is excluded, or None if it belongs in X.

    Order matters: future and target beat everything, so a column that is both
    future-derived and numeric is always reported as future-derived.
    """
    if _is_future(col):
        return "future"
    if _is_target(col):
        return "target"
    if col in C.TECHNICAL:
        return "technical"
    if not numeric:
        return "non_numeric"
    if _is_absolute(col):
        return "absolute"
    if _is_all_scope(col):
        return "all_scope"
    if col in C.DIAGNOSTIC_EXACT:
        return "diagnostic"
    return None


def build_manifest(df: pd.DataFrame, pre_join_dropped: dict[str, str] | None = None) -> dict:
    """Split every column of the joined frame into features and reasoned exclusions.

    `pre_join_dropped` records columns that never even reached the frame - the
    Block 2 metric columns, which `dataset.join` whitelists away before the
    manifest runs. Reported so the audit shows the full picture.
    """
    included, excluded = [], {}
    for col in df.columns:
        numeric = pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col])
        why = classify_column(col, numeric)
        if why is None:
            included.append(col)
        else:
            excluded[col] = why
    dropped_at_join = dict(pre_join_dropped or {})
    return {
        "version": C.MANIFEST_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_available": len(df.columns) + len(dropped_at_join),
        "n_in_frame": len(df.columns),
        "n_dropped_at_join": len(dropped_at_join),
        "dropped_at_join": dropped_at_join,
        "n_included": len(included),
        "n_excluded": len(excluded),
        "included": included,
        "excluded": excluded,
        "reasons": REASONS,
        "retained_with_reason": C.RETAINED_WITH_REASON,
    }


def assert_clean(features: list[str]) -> None:
    """Fail loudly if anything future- or target-derived slipped into X."""
    bad = {c: ("future" if _is_future(c) else "target")
           for c in features if _is_future(c) or _is_target(c)}
    if bad:
        raise RuntimeError(f"LEAKAGE: future/target-derived columns in X: {bad}")


def audit_report(manifest: dict) -> str:
    """The printable column audit required by the spec."""
    groups: dict[str, list[str]] = {}
    for col, why in manifest["excluded"].items():
        groups.setdefault(why, []).append(col)
    n_join = manifest.get("n_dropped_at_join", 0)
    lines = [
        f"FEATURE AUDIT  ({manifest['version']})",
        f"  TOTAL COLUMNS AVAILABLE : {manifest['n_available']}"
        f"  ({manifest.get('n_in_frame', manifest['n_available'])} reached the frame,"
        f" {n_join} dropped at the join)",
        f"  TOTAL COLUMNS USED AS X : {manifest['n_included']}",
        f"  TOTAL COLUMNS EXCLUDED  : {manifest['n_excluded'] + n_join}",
        "",
    ]
    if n_join:
        cols = sorted(manifest["dropped_at_join"])
        lines.append(f"  [future] Block 2 metric columns never joined into X - {len(cols)} columns")
        lines.append("    " + ", ".join(cols))
    for why in ("future", "target", "absolute", "all_scope", "diagnostic", "technical", "non_numeric"):
        cols = sorted(groups.get(why, []))
        if cols:
            lines.append(f"  [{why}] {REASONS[why]} - {len(cols)} columns")
            lines.append("    " + ", ".join(cols))
    lines += ["", "  INCLUDED FEATURES (" + str(manifest["n_included"]) + "):",
              "    " + ", ".join(manifest["included"])]
    return "\n".join(lines)


def save_manifest(manifest: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
