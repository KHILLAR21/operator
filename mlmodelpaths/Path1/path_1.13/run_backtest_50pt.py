"""Path 1.13: inherited 50-point rebalance strategy on this variant’s saved states.

Derived from mlmodelpaths/path4/path_4.1/run_backtest_50pt.py.
Strategy rules and the original Path 1 control check are unchanged.
See README.md for the command and inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STRAT = ROOT / "core" / "50pointrebalance"
_spec = importlib.util.spec_from_file_location("compare_mlpaths", STRAT / "compare_mlpaths.py")
CM = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = CM
_spec.loader.exec_module(CM)              # loads the strategy module 50pointreb.py as CM.REF
REF = CM.REF

NAME = "path_1.13"
DEFAULT_STATES = HERE / "results"
DEFAULT_OUT = HERE / "backtest_50pt"
EARLIER = ROOT / "output" / "50pointrebalance_mlpaths_20261029" / "comparison.csv"
BASELINE = ROOT / "tradeengine2" / "results" / "baseline_50point_20261027" / "daily_summary.csv"
COLORS = {NAME: "#bb6900", "path_1_control": "#8c939f"}


def load_states(states_dir: Path, start: str | None, end: str | None) -> tuple[pd.DataFrame, list[str]]:
    files = [states_dir / f"fold_{i:02d}" / "states.parquet" for i in range(1, 16)]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"the run is not finished: {len(missing)} fold state files missing, first {missing[0]}")
    reg = pd.concat([pd.read_parquet(f, columns=["Date", "stamp", "state"]) for f in files], ignore_index=True)
    reg["Date"], reg["stamp"] = reg["Date"].astype(str), reg["stamp"].astype(str)
    reg["state"] = reg["state"].fillna("NONE")
    if start:
        reg = reg[reg.Date >= start]
    if end:
        reg = reg[reg.Date <= end]
    return reg, [str(f) for f in files]


def prepare(cases: dict) -> None:
    """compare_mlpaths.load_cases checks: no duplicates, known states, identical coverage, full 375-minute days."""
    keys0 = None
    for name, case in cases.items():
        reg = case.pop("reg").sort_values(["Date", "stamp"]).reset_index(drop=True)
        if reg.empty or reg.duplicated(["Date", "stamp"]).any():
            raise RuntimeError(f"{name}: empty or duplicate state rows")
        bad = set(reg.state.unique()) - REF.KNOWN_STATES - {"NONE"}
        if bad:
            raise RuntimeError(f"{name}: invalid states {bad}")
        keys = reg[["Date", "stamp"]]
        if keys0 is not None and not keys.equals(keys0):
            raise RuntimeError("Path 1.13 and Path 1 do not have identical OOS date/minute coverage")
        keys0 = keys
        groups = list(reg.groupby("Date", sort=True))
        for date, g in groups:
            if g.stamp.tolist() != REF.STAMPS:
                raise RuntimeError(f"{name} {date}: state session is not the complete 375-minute grid")
        case.update(states={d: g.state.to_numpy() for d, g in groups}, dates=[d for d, _ in groups],
                    events=[], positions=[], daily=[], amplification=[], pid=1)


def write_report(out: Path, summaries: dict, baseline_check: dict, name: str) -> None:
    annual = pd.concat([pd.read_csv(out / n / "annual_performance.csv").assign(model=n) for n in summaries],
                       ignore_index=True)
    annual.to_csv(out / "annual_comparison.csv", index=False)
    amp = pd.concat([pd.read_csv(out / n / "amplification_annual.csv").assign(model=n) for n in summaries],
                    ignore_index=True)
    amp.to_csv(out / "amplification_annual_comparison.csv", index=False)
    rows = [{"model": n, "gross_pnl_rupees": s["total_gross_pnl_rupees"],
             "max_capital_used_rupees": s["max_capital_used_rupees"],
             "total_return_pct": s["total_return_on_max_capital_pct"],
             "simple_annualized_return_pct": s["simple_annualized_return_on_max_capital_pct"],
             "max_drawdown_rupees": abs(s["max_drawdown_rupees_daily_closed"]),
             "max_drawdown_pct": s["max_drawdown_on_max_capital_pct"], **s["amplification_moves"]["all"]}
            for n, s in summaries.items()]
    comp = pd.DataFrame(rows)
    comp.to_csv(out / "comparison.csv", index=False)
    s0 = summaries[name]
    lines = [f"# 50-point rebalance: {name} vs Path 1", "",
             f"OOS period: {s0['date_range'][0]} to {s0['date_range'][1]}, {s0['processed_dates']} sessions per model.",
             "", "Same strategy, settings and capital as output/50pointrebalance_mlpaths_20261029 (12 lots per leg, "
             "lot 65, peak margin ₹28.80 lakh). Gross P&L: no fees, taxes, spreads or slippage. Drawdown from daily "
             "closed P&L.", "",
             "| Model | Gross P&L (₹ lakh) | Total return | Simple annualized | Max DD (₹ lakh) | Max DD / capital | Median AMP move (pts) | Source |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]

    def row(r, src):
        return (f"| {r.model} | {r.gross_pnl_rupees / 1e5:.3f} | {r.total_return_pct:.2f}% | "
                f"{r.simple_annualized_return_pct:.2f}% | {r.max_drawdown_rupees / 1e5:.3f} | "
                f"{r.max_drawdown_pct:.2f}% | {r.median_absolute_move_points:.2f} | {src} |")
    for r in comp.itertuples():
        lines.append(row(r, "this run"))
    if EARLIER.exists():
        old = pd.read_csv(EARLIER)
        for r in old[old.model != "path_1_control"].itertuples():
            lines.append(row(r, "earlier run (2026-10-29)"))
    lines += ["", "Earlier-run rows are read from output/50pointrebalance_mlpaths_20261029/comparison.csv; same "
              "strategy code and OOS days, not re-run here.", ""]
    for n in summaries:
        lines += [f"## {n} by year", "",
                  "| Year | Coverage | Sessions | Gross P&L (₹ lakh) | Return / peak capital | Year max DD (₹ lakh) | Year max DD / capital | Median AMP move (pts, episodes) |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for r in annual[annual.model == n].itertuples():
            a = amp[(amp.model == n) & (amp.year == r.year)]
            am = (f"{a.iloc[0].median_absolute_move_points:.2f} ({int(a.iloc[0].complete_priced_episodes)})"
                  if len(a) else "—")
            lines.append(f"| {r.year} | {r.start} → {r.end} | {r.sessions} | {r.gross_pnl_rupees / 1e5:.3f} | "
                         f"{r.return_on_max_capital_pct:.2f}% | {r.max_drawdown_daily_close_rupees / 1e5:.3f} | "
                         f"{r.max_drawdown_on_max_capital_pct:.2f}% | {am} |")
        lines.append("")
    lines += ["## Verification", "",
              "Both books cover identical minutes; every sold contract is matched to a buyback, P&L reconciles to "
              "positions and days, peak margin reconstructed independently (compare_mlpaths.audit_ledger).", "",
              f"Path 1 control reproduction of the original baseline: {json.dumps(baseline_check)}", "",
              "![Equity and drawdown](equity_drawdown.png)", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for n, s in summaries.items():
        d = pd.read_csv(out / n / "daily_summary.csv")
        x, cap = pd.to_datetime(d.Date), s["max_capital_used_rupees"]
        axes[0].plot(x, d.cum_gross_pnl_rupees / cap * 100, label=n, color=COLORS.get(n, "#007f73"), linewidth=1.2)
        axes[1].plot(x, d.drawdown_rupees / cap * 100, color=COLORS.get(n, "#007f73"), linewidth=1)
    axes[0].set_title(f"50-point strategy · {name} vs Path 1 · saved OOS states", loc="left")
    axes[0].set_ylabel("Cumulative gross return (%)")
    axes[1].set_ylabel("Daily-close drawdown (%)")
    axes[0].legend()
    for ax in axes:
        ax.grid(alpha=.2)
        ax.axhline(0, color="black", linewidth=.5)
    fig.tight_layout()
    fig.savefig(out / "equity_drawdown.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--option-dir", type=Path, default=REF.OPTION_DATA_DIR,
                    help="folder with the NIFTY_YYYYMM.pkl option files (default %(default)s)")
    ap.add_argument("--states-dir", type=Path, default=DEFAULT_STATES,
                    help="folder with fold_01..15/states.parquet (default: this path's results/)")
    ap.add_argument("--name", default=NAME, help="label of the model book (default %(default)s)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--start")
    ap.add_argument("--end")
    a = ap.parse_args()
    t0 = time.time()

    reg, files = load_states(a.states_dir, a.start, a.end)
    reg1, files1 = REF.load_regimes(a.start, a.end)
    cases = {a.name: {"reg": reg, "files": files}, "path_1_control": {"reg": reg1, "files": files1}}
    prepare(cases)
    dates = cases[a.name]["dates"]
    lots = int(REF.TOTAL_CAPITAL_RUPEES // (2 * REF.MARGIN_PER_LEG_RUPEES))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "run_inputs.json").write_text(json.dumps({
        "states_dir": str(a.states_dir), "option_dir": str(a.option_dir),
        "strategy_sha256": hashlib.sha256((STRAT / "50pointreb.py").read_bytes()).hexdigest(),
        "models": list(cases), "lots_per_leg": lots, "start": dates[0], "end": dates[-1], "sessions": len(dates),
    }, indent=2))
    print(f"50-point backtest {list(cases)}: {dates[0]}..{dates[-1]}, {len(dates)} sessions, {lots} lots/leg",
          flush=True)

    files_used, other_dates = [], []
    for month in sorted({d[:7] for d in dates}):
        path = a.option_dir / f"NIFTY_{month.replace('-', '')}.pkl"
        if not path.exists():
            raise FileNotFoundError(f"{path} (set --option-dir)")
        files_used.append(str(path))
        month_dates = [d for d in dates if d[:7] == month]
        opt = REF.load_option_month(path)
        other_dates += sorted(set(opt.Date.unique()) - set(dates))
        by_day = dict(tuple(opt[opt.Date.isin(month_dates)].groupby("Date")))
        for date in month_dates:
            if date not in by_day:
                raise RuntimeError(f"Missing option data for {date}")
            market = REF.DayMarket(by_day[date])
            for case in cases.values():
                states = case["states"][date]
                case["amplification"].extend(REF.amplification_episodes(date, states, market.spot, market.has_index))
                eng = REF.DayEngine(date, states, market, lots, REF.LOT_SIZE, case["events"], case["positions"],
                                    case["pid"])
                case["daily"].append(eng.run())
                case["pid"] = eng.pid
        del opt, by_day, market
        print(f"{month}: {len(month_dates)} sessions; positions "
              + ", ".join(f"{n}={c['pid'] - 1}" for n, c in cases.items()), flush=True)

    summaries = {}
    for n, case in cases.items():
        s = REF.save_results(case["events"], case["positions"], case["daily"], case["amplification"],
                             out=a.out / n, lots=lots, margin_per_leg=REF.MARGIN_PER_LEG_RUPEES,
                             metadata={"regime_source": f"{n} saved final Block 4 OOS states",
                                       "regime_files": case["files"], "files_used": files_used,
                                       "missing_months": [], "reg_dates": dates, "no_option_dates": [],
                                       "option_dates_without_regime": other_dates})
        audit = CM.audit_ledger(pd.DataFrame(case["events"]), s["total_gross_pnl_rupees"], REF.MARGIN_PER_LEG_RUPEES)
        if audit["observed_peak_margin_rupees"] != s["max_capital_used_rupees"]:
            raise RuntimeError(f"{n}: independent peak margin differs")
        s["independent_ledger_audit"] = audit
        summaries[n] = s

    baseline_check = {"checked": False, "reason": f"{BASELINE} not found"}
    if BASELINE.exists():
        old = pd.read_csv(BASELINE)
        new = pd.read_csv(a.out / "path_1_control" / "daily_summary.csv")
        old = old[old.Date.isin(new.Date)]
        if old.Date.tolist() != new.Date.tolist() or not np.allclose(old.gross_pnl_rupees, new.gross_pnl_rupees,
                                                                    rtol=0, atol=1e-6):
            raise RuntimeError("Path 1 control did not reproduce the original baseline daily P&L - stop and report")
        baseline_check = {"checked": True, "all_daily_pnl_reproduced": True, "sessions": len(new),
                          "gross_pnl_rupees": float(new.gross_pnl_rupees.sum())}
    (a.out / "comparison.json").write_text(json.dumps({"models": summaries, "baseline_check": baseline_check},
                                                      indent=2, default=str))
    write_report(a.out, summaries, baseline_check, a.name)
    for n, s in summaries.items():
        print(f"  {n:15s} gross {s['total_gross_pnl_rupees'] / 1e5:8.2f}L  ann "
              f"{s['simple_annualized_return_on_max_capital_pct']:.2f}%  maxDD "
              f"{s['max_drawdown_on_max_capital_pct']:.2f}%", flush=True)
    print(f"COMPLETE in {(time.time() - t0) / 60:.1f} min: {a.out / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
