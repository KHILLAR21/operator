"""Path 1.1 vs Path 1 (the original ATM +-15 run, output/block3_no_vega_atm15_2026-10-15).

Reads only FINISHED folds, so it can be run at any time during the run as a progress check, and it runs
automatically at the end. Writes results/comparison.md and results/comparison.json.

    python -u mlmodelpathsV2/Path1/path_1.1/compare_with_path1.py

Same metric code as Path 1's own comparison (core: period metrics = end-of-period smoothed probabilities vs the
Block 2 label at the period's end minute). Sections:
  A. fold plan check   train / validation / test identical to Path 1, time weights per fold
  B. per fold          test log loss, accuracy, macro F1, recall per class, best iteration
  C. pooled            all finished folds, and calendar 2026 (2026-01-01 .. 2026-10-09)
  D. paired day bootstrap of the period log-loss / accuracy difference (1.1 minus Path 1), same as Path 1's
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common11 as G  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from core.block3_model import config as C  # noqa: E402
from core.block3_model import evaluate as E  # noqa: E402
from core.block4_state import periods as P4  # noqa: E402

REF, NEW = G.ATM15_DIR, G.OUT
PCOLS = list(P4.C.SMOOTH_COLS)
SHORT = {"STICKY": "STK", "SLOW_TREND": "SLOW", "AMPLIFICATION": "AMP", "UNCERTAIN": "UNC"}


def records(d: Path) -> dict[int, dict]:
    return {json.loads(p.read_text())["fold"]: json.loads(p.read_text())
            for p in sorted(d.glob("fold_*/fold_record.json"))}


def periods(d: Path, folds: list[int]) -> pd.DataFrame:
    df = pd.concat([pd.read_parquet(d / f"fold_{i:02d}" / "periods.parquet") for i in folds], ignore_index=True)
    return df.sort_values(["Date", "period"], kind="mergesort").reset_index(drop=True)


def period_losses(per: pd.DataFrame) -> pd.DataFrame:
    """Copied from Path 1's compare.py: one row per scored period."""
    s = P4.scored_periods(per, "actual_label")
    y = s["actual_label"].map({c: i for i, c in enumerate(C.CLASSES)}).to_numpy(int)
    p = s[PCOLS].to_numpy(float)
    p = np.clip(p / p.sum(axis=1, keepdims=True), 1e-15, 1)
    return pd.DataFrame({"Date": s["Date"].to_numpy(), "period": s["period"].to_numpy(), "fold": s["fold"].to_numpy(),
                         "ll": -np.log(p[np.arange(len(y)), y]), "hit": (p.argmax(axis=1) == y).astype(float)})


def bootstrap(diff: pd.DataFrame, n: int = 2000, seed: int = 0) -> dict:
    """Paired, resampling whole trading days (as Path 1's compare.py)."""
    g = diff.groupby("Date").agg(s_ll=("d_ll", "sum"), s_acc=("d_hit", "sum"), n=("d_ll", "size"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n, len(g)))
    out = {}
    for k, col in (("log_loss", "s_ll"), ("accuracy", "s_acc")):
        v = g[col].to_numpy()[idx].sum(axis=1) / g["n"].to_numpy()[idx].sum(axis=1)
        out[k] = {"diff_1_1_minus_path1": float(g[col].sum() / g["n"].sum()),
                  "ci95": [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))],
                  "share_of_resamples_1_1_better": float((v > 0).mean() if k == "accuracy" else (v < 0).mean())}
    out["n_days"] = int(len(g))
    return out


def summary(m: dict) -> dict:
    n = m["n_test"]
    return {"n_periods": n, "log_loss": m["log_loss"], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
            **{f"recall_{SHORT[c]}": v["recall"] for c, v in m["per_class"].items()},
            **{f"precision_{SHORT[c]}": v["precision"] for c, v in m["per_class"].items()},
            **{f"called_{SHORT[c]}": v["predicted"] / n for c, v in m["per_class"].items()},
            **{f"actual_{SHORT[c]}": v["support"] / n for c, v in m["per_class"].items()}}


def f3(x) -> str:
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def pct(x) -> str:
    return f"{100 * x:.1f}%"


def main() -> None:
    new, ref = records(NEW), records(REF)
    done = sorted(new)
    if not done:
        print("no finished fold yet")
        return
    md = [f"# Path 1.1 vs Path 1: {len(done)} of 15 folds finished", "",
          f"Path 1.1 = Path 1 with time-weighted training (half-life {G.HALF_LIFE_DAYS} trading days, average "
          "weight 1 per fold). Positive numbers in the '1.1 − P1' columns mean higher in Path 1.1 "
          "(lower log loss is better).", ""]
    res: dict = {"folds_finished": done}

    # A. fold plan
    md += ["## A. Fold plan check", "",
           "| Fold | Fit end (both) | Val days (both) | Test (both) | Time weight newest / oldest | "
           "Effective days | Weight share 2025 / 2026 | Check |",
           "|---|---|---|---|---|---|---|---|"]
    plan_ok = True
    for i in done:
        r, p = new[i], ref[i]
        ok = all((r[k]["start"], r[k]["end"], r[k]["n_days"]) == (p[k]["start"], p[k]["end"], p[k]["n_days"])
                 for k in ("train", "validation", "embargo", "test"))
        t = r["path_1_1"]["time_weights"]
        ok &= abs(t["mean"] - 1.0) < 1e-6 and t["half_life_days"] == G.HALF_LIFE_DAYS
        plan_ok &= ok
        sh = t["weight_share_pct_by_year"]
        md.append(f"| {i} | {r['path_1_1']['fit_end']} | {r['validation']['n_days']} "
                  f"| {r['test']['start']} → {r['test']['end']} | {t['newest_weight']} / {t['oldest_weight']} "
                  f"| {t['effective_days']} of {t['fit_days']} | {sh.get('2025', 0)}% / {sh.get('2026', 0)}% "
                  f"| {'OK' if ok else 'MISMATCH'} |")
    md.append("")
    res["fold_plan_ok"] = plan_ok

    # B. per fold
    md += ["## B. Test results per fold", "",
           "| Fold | Test | LL P1 | LL 1.1 | Acc P1 | Acc 1.1 | mF1 P1 | mF1 1.1 | STK rec P1 | STK rec 1.1 "
           "| SLOW rec P1 | SLOW rec 1.1 | AMP rec P1 | AMP rec 1.1 | UNC rec P1 | UNC rec 1.1 | best_it P1 | best_it 1.1 |",
           "|" + "---|" * 18]
    per_fold = []
    for i in done:
        a, b = summary(ref[i]["metrics"]), summary(new[i]["metrics"])
        per_fold.append({"fold": i, "path1": a, "path1_1": b, "best_it_path1": ref[i]["best_iteration"],
                         "best_it_path1_1": new[i]["best_iteration"]})
        md.append(f"| {i} | {new[i]['test']['start'][:7]} → {new[i]['test']['end'][:7]} "
                  f"| {f3(a['log_loss'])} | {f3(b['log_loss'])} | {f3(a['accuracy'])} | {f3(b['accuracy'])} "
                  f"| {f3(a['macro_f1'])} | {f3(b['macro_f1'])} "
                  + "".join(f"| {f3(a['recall_' + k])} | {f3(b['recall_' + k])} " for k in ("STK", "SLOW", "AMP", "UNC"))
                  + f"| {ref[i]['best_iteration']} | {new[i]['best_iteration']} |")
    md += ["", f"Folds with lower (better) log loss in 1.1: "
               f"{sum(new[i]['metrics']['log_loss'] < ref[i]['metrics']['log_loss'] for i in done)} of {len(done)}", ""]
    res["per_fold"] = per_fold

    # C + D. pooled and bootstrap
    pn, pr = periods(NEW, done), periods(REF, done)
    ln, lr = period_losses(pn), period_losses(pr)
    j = lr.merge(ln, on=["Date", "period"], suffixes=("_p1", "_11"), validate="one_to_one")
    if len(j) != len(lr) or len(j) != len(ln):
        raise RuntimeError("scored periods differ between Path 1 and Path 1.1")
    md += ["## C. Pooled test results", ""]
    res["pooled"], res["bootstrap"] = {}, {}
    for name, sel in (("all finished folds", None), ("calendar 2026 (2026-01-01 → 2026-10-09)", "2026-01-01")):
        a_per = pr if sel is None else pr[pr["Date"] >= sel]
        b_per = pn if sel is None else pn[pn["Date"] >= sel]
        jj = j if sel is None else j[j["Date"] >= sel]
        if len(jj) == 0:
            md += [f"### {name}", "", "no finished fold covers this period yet", ""]
            continue
        a, b = summary(E.aggregate_periods(a_per)), summary(E.aggregate_periods(b_per))
        bs = bootstrap(pd.DataFrame({"Date": jj["Date"], "d_ll": jj["ll_11"] - jj["ll_p1"],
                                     "d_hit": jj["hit_11"] - jj["hit_p1"]}))
        res["pooled"][name], res["bootstrap"][name] = {"path1": a, "path1_1": b}, bs
        md += [f"### {name}: {a['n_periods']} periods", "",
               "| Metric | Path 1 | Path 1.1 | 1.1 − P1 |", "|---|---|---|---|"]
        for k, label in (("log_loss", "Log loss (lower = better)"), ("accuracy", "Accuracy"),
                         ("macro_f1", "Macro F1")):
            md.append(f"| {label} | {f3(a[k])} | {f3(b[k])} | {b[k] - a[k]:+.3f} |")
        for k in ("STK", "SLOW", "AMP", "UNC"):
            md.append(f"| {k} recall | {f3(a['recall_' + k])} | {f3(b['recall_' + k])} "
                      f"| {b['recall_' + k] - a['recall_' + k]:+.3f} |")
        for k in ("STK", "SLOW", "AMP", "UNC"):
            md.append(f"| {k} called / actual | {pct(a['called_' + k])} / {pct(a['actual_' + k])} "
                      f"| {pct(b['called_' + k])} / {pct(b['actual_' + k])} | |")
        ll, acc = bs["log_loss"], bs["accuracy"]
        md += ["", f"Paired day bootstrap ({bs['n_days']} days, 2000 resamples): "
                   f"log loss 1.1 − P1 = {ll['diff_1_1_minus_path1']:+.4f} "
                   f"(95% CI {ll['ci95'][0]:+.4f} … {ll['ci95'][1]:+.4f}; 1.1 better in "
                   f"{100 * ll['share_of_resamples_1_1_better']:.0f}% of resamples); "
                   f"accuracy 1.1 − P1 = {acc['diff_1_1_minus_path1']:+.4f} "
                   f"(95% CI {acc['ci95'][0]:+.4f} … {acc['ci95'][1]:+.4f}).", ""]

    (NEW / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (NEW / "comparison.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print("\n".join(md))
    print(f"\nwritten: {NEW / 'comparison.md'}")
    if not plan_ok:
        raise SystemExit("FOLD PLAN MISMATCH - see section A")


if __name__ == "__main__":
    main()
