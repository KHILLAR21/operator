"""Run the scoring-period children: one family (= one parent's 3 children) at a time, or all 12 families.

    python -B -u mlmodelpaths/scoring_core/run.py list                      # families, children, status
    python -B -u mlmodelpaths/scoring_core/run.py 2.12 --preflight-only     # checks only, no training
    python -B -u mlmodelpaths/scoring_core/run.py 2.12                      # trains 2.122, 2.123, 2.124 together
    python -B -u mlmodelpaths/scoring_core/run.py all                       # all 12 families, one after another

A child id selects its family (2.124 -> family 2.12: 2.122, 2.123 and 2.124 are always trained together).
Every family run: the parent's own preflight + the scoring checks, then all 15 folds from scratch (folds 1-2
first as an early check, then the rest biggest first, 2 folds at a time x 6 XGBoost threads), then pooled
outputs and a summary per child. See README.md.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.dont_write_bytecode = True                       # never write __pycache__ into the original folders
ROOT = Path(__file__).resolve().parents[2]           # .../Operator
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlmodelpaths.scoring_core import families as FAM  # noqa: E402  (light: no numpy / xgboost)

HERE = Path(__file__).resolve().parent
PID_FILE = HERE / "run.pid"


def stamp(t0: float) -> str:
    s = int(time.time() - t0)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


# ------------------------------------------------------------------ status ---
def child_status(ch: FAM.Child) -> str:
    r = ch.results
    if not r.exists() or not any(r.iterdir()):
        return "not started"
    s = r / "run_summary.json"
    try:
        if s.exists() and json.loads(s.read_text(encoding="utf-8")).get("status") == "complete":
            return "complete"
    except (OSError, ValueError):
        pass
    return "incomplete"


def family_status(fam: FAM.Family) -> str:
    sts = {child_status(c) for c in fam.children()}
    return sts.pop() if len(sts) == 1 else "incomplete"


def cmd_list() -> None:
    print(f"{'family':7s} | {'parent change':34s} | {'smoother':10s} | children (scoring period)              | status")
    for p in FAM.ORDER + FAM.EXTRA:
        fam = FAM.FAMILIES[p]
        change = " + ".join(x for x, on in (("time weights", fam.time_weights), ("48-day val cap", fam.val_cap),
                                            ("refit", fam.refit)) if on)
        smoother = "full EWMA" if fam.rolling_minutes is None else f"rolling {fam.rolling_minutes}"
        kids = ", ".join(f"{c.id} ({c.minutes}m)" for c in fam.children())
        print(f"{p:7s} | {change:34s} | {smoother:10s} | {kids:38s} | {family_status(fam)}")
    print("\nfolders: mlmodelpaths/<Path1|path2|path3|path4|path5>/path_<child id>/  (README.md + results/)")
    print(f"`all` runs: {', '.join(FAM.ORDER)}; run {', '.join(FAM.EXTRA)} one by one (after its parent)")


# ------------------------------------------------------------------ pooled outputs ---
def write_pooled(fam: FAM.Family, children: list[FAM.Child], PR, done: dict, plan: dict, t0: float) -> None:
    import pandas as pd
    from mlmodelpaths.scoring_core import periods as SP
    P, P4, E = PR.P, PR.P4, PR.E
    for ch in children:
        out, N = ch.results, ch.minutes
        P.collect_predictions(out).to_parquet(out / "predictions_all_folds.parquet", index=False)
        per30 = P.collect_periods(out)
        per30.to_parquet(out / "periods_all_folds.parquet", index=False)
        files = sorted(out.glob(f"fold_*/periods_{N}min.parquet"))
        if len(files) != 15:
            raise SystemExit(f"{ch.id}: expected 15 {N}-minute period files, found {len(files)}")
        per_n = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        per_n = per_n.sort_values(["Date", "period"], kind="mergesort").reset_index(drop=True)
        per_n.to_parquet(out / f"periods_{N}min_all_folds.parquet", index=False)
        m_n = SP.period_metrics(P4, per_n, N)
        m_30 = P4.period_metrics(per30)
        recs = [json.loads((out / f"fold_{i:02d}" / "fold_record.json").read_text(encoding="utf-8"))
                for i in range(1, 16)]
        summary = {"path": ch.id, "parent": fam.parent, "scoring_period_minutes": N,
                   "pooled_test_metrics": m_n, "pooled_test_metrics_30min": m_30,
                   "folds": [{"fold": r["fold"], "test": f"{r['test']['start']}..{r['test']['end']}",
                              "best_iteration": r["best_iteration"],
                              "rounds_evaluated": r["early_stopping_metric"]["rounds_evaluated"],
                              "validation_best_score": r["early_stopping_metric"]["best_value"],
                              "test_log_loss": r["metrics"]["log_loss"], "test_accuracy": r["metrics"]["accuracy"],
                              "test_macro_f1": r["metrics"]["macro_f1"],
                              "test_log_loss_30min": r["metrics_30min"]["log_loss"],
                              "parent_check": r["family_training"]["parent_reproduction_check"]["status"]}
                             for r in recs]}
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        sib = ", ".join(c.id for c in children if c.id != ch.id)
        md = [f"# Path {ch.id}: {N}-minute scoring periods (parent {fam.parent})", "",
              f"Same model procedure as {fam.parent}; early stopping and test scores use {N}-minute clock periods "
              f"instead of 30. Trained together with {sib} (one training per fold; each path keeps the trees up to its "
              f"own early-stopping round). Block 4 thresholds and states: 30-minute reference, as the parent.", "",
              "## Pooled test results (all 15 folds)", "",
              "| unit | periods | log loss | accuracy | macro F1 | STICKY F1 | SLOW F1 | AMP F1 | UNC F1 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for label, m in ((f"{N}-minute periods (this path's unit)", m_n), ("30-minute periods", m_30)):
            pc = m["per_class"]
            md.append(f"| {label} | {m['n_periods']} | {m['log_loss']:.4f} | {m['accuracy']:.4f} | "
                      f"{m['macro_f1']:.4f} | {pc['STICKY']['f1']:.3f} | {pc['SLOW_TREND']['f1']:.3f} | "
                      f"{pc['AMPLIFICATION']['f1']:.3f} | {pc['UNCERTAIN']['f1']:.3f} |")
        md += ["", "## Per fold", "",
               f"| fold | test window | best_it | rounds | {N}-min log loss | accuracy | macro F1 | "
               f"30-min log loss | parent check |", "|---:|---|---:|---:|---:|---:|---:|---:|---|"]
        for f in summary["folds"]:
            md.append(f"| {f['fold']} | {f['test']} | {f['best_iteration']} | {f['rounds_evaluated']} | "
                      f"{f['test_log_loss']:.4f} | {f['test_accuracy']:.4f} | {f['test_macro_f1']:.4f} | "
                      f"{f['test_log_loss_30min']:.4f} | {f['parent_check']} |")
        md += ["", "Files: `fold_XX/` (model, predictions, Block 4 states, `periods.parquet` = 30-minute, "
               f"`periods_{N}min.parquet`, thresholds, fold record, console), `predictions_all_folds.parquet`, "
               f"`periods_all_folds.parquet` (30-minute), `periods_{N}min_all_folds.parquet`, `summary.json`.", ""]
        (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
        run_summary = {**plan, "path": ch.id, "scoring_period_minutes": N, "status": "complete",
                       "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "wall_hours": round((time.time() - t0) / 3600, 2),
                       "pooled_test_log_loss": m_n["log_loss"], "pooled_test_log_loss_30min": m_30["log_loss"],
                       "folds": {str(k): {**{x: v for x, v in done[k].items() if x != "children"},
                                          **done[k]["children"][ch.id]} for k in sorted(done)}}
        (out / "run_summary.json").write_text(json.dumps(run_summary, indent=2, default=str), encoding="utf-8")
        print(f"  {ch.id}: pooled {N}-min log loss {m_n['log_loss']:.4f}, acc {m_n['accuracy']:.4f}, "
              f"macro F1 {m_n['macro_f1']:.4f}  |  30-min log loss {m_30['log_loss']:.4f}  -> {ch.rel(out)}/summary.md",
              flush=True)


# ------------------------------------------------------------------ one family ---
def run_family(name: str, workers: int, threads: int, preflight_only: bool, check_parent: bool,
               from_all: bool) -> None:
    fam = FAM.get(name)
    if fam.parent in FAM.EXTRA and not check_parent:
        raise SystemExit(f"family {fam.parent} requires the parent reproduction check; omit --skip-parent-check")
    children = fam.children()
    if name != fam.parent:
        print(f"{name} belongs to family {fam.parent}: {', '.join(c.id for c in children)} are trained together.",
              flush=True)
    for ch in children:
        if ch.results.exists() and any(ch.results.iterdir()):
            raise SystemExit(f"{ch.rel(ch.results)} is not empty. A family always runs from scratch: move or "
                             f"delete the results of {', '.join(c.id for c in children)} first, e.g.\n    rm -rf "
                             + " ".join(c.rel(c.results) for c in children))
    if not from_all:
        try:
            os.setpgrp()                              # own process group: `kill -- -<pid>` stops every worker
        except OSError:
            pass
        PID_FILE.write_text(str(os.getpid()))
    os.environ["OMP_NUM_THREADS"] = str(threads)      # inherited by the spawned fold workers
    for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"

    import xgboost as xgb
    from mlmodelpaths.scoring_core import checks as CK
    from mlmodelpaths.scoring_core import engine as EN

    print(f"\n{'=' * 100}\nFAMILY {fam.parent}: {', '.join(f'{c.id} ({c.minutes}-minute scoring)' for c in children)}"
          f"\nparent code: {fam.folder.relative_to(ROOT)} (unchanged)  |  smoother: {fam.smoother}\n{'=' * 100}",
          flush=True)
    G, PR = EN.load_parent(fam)
    spec = importlib.util.spec_from_file_location(f"preflight_{fam.tag}", fam.folder / "preflight.py")
    PF = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(PF)
    G.OUT = children[0].results                       # the parent preflight's "output folder is empty" check looks here
    folds = PF.run_checks(workers, threads)           # parent's own preflight; raises SystemExit if any check fails
    info = CK.run_checks(fam, children, G, PR, folds, threads)
    if preflight_only:
        print(f"\nPREFLIGHT ONLY: family {fam.parent} is ready; no training started.", flush=True)
        return

    order = [f for f in folds if f.idx in (1, 2)] + sorted(
        (f for f in folds if f.idx not in (1, 2)), key=lambda f: len(f.train_dates), reverse=True)
    t0 = time.time()
    plan = {"family": fam.parent, "children": {c.id: c.minutes for c in children},
            "started": time.strftime("%Y-%m-%d %H:%M:%S"), "workers": workers, "threads_per_fold": threads,
            "order": [f.idx for f in order], "host": platform.node(), "cpus": os.cpu_count(),
            "python": platform.python_version(), "xgboost": xgb.__version__,
            "blas_threads_per_worker": 1, "numexpr_threads_per_worker": 1,
            "parent_folder": str(fam.folder.relative_to(ROOT)), "smoother": fam.smoother,
            "parent_change": {"time_weights": fam.time_weights, "validation_cap_48": fam.val_cap,
                              "refit": fam.refit},
            "scoring_change": "early stopping and test scores over N-minute clock periods (parent: 30); "
                              "Block 4 threshold fit and states unchanged (30-minute reference)",
            "training": "one training per fold for the 3 children; each child keeps the trees up to its own "
                        "early-stopping round (xgboost EarlyStopping, 50 rounds)",
            "parent_reproduction_check": check_parent, **info}
    for ch in children:
        ch.results.mkdir(parents=True, exist_ok=True)
        (ch.results / "run_plan.json").write_text(
            json.dumps({**plan, "path": ch.id, "scoring_period_minutes": ch.minutes}, indent=2), encoding="utf-8")
    first = children[0]
    print(f"\nRUN START {plan['started']}: family {fam.parent}, 15 folds, {workers} at a time x {threads} threads, "
          f"order {plan['order']}", flush=True)
    print(f"progress of a fold: tail -f {first.rel(first.results)}/fold_XX/console.txt\n", flush=True)

    done: dict[int, dict] = {}
    ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), max_tasks_per_child=1)
    futs = {ex.submit(EN.run_fold, fam.parent, f.idx, threads, workers, check_parent): f.idx for f in order}
    current = None
    try:
        for fut in as_completed(futs):
            current = futs[fut]
            r = fut.result()
            done[current] = r
            print(f"[{stamp(t0)}] fold {current:2d} DONE ({len(done)}/15)  {r['minutes']:.0f} min  "
                  f"rounds trained={r['rounds_trained']}  rss={r['rss_gb']:.1f}GB  "
                  f"parent check: {r['parent_check']['status']}", flush=True)
            for cid, c in r["children"].items():
                print(f"      {cid}: best_it={c['best_iteration']:3d} stop={c['stop_round']:3d}  {c['line'].strip()}"
                      f"  [30-min logloss {c['test_log_loss_30min']:.3f}]", flush=True)
    except BaseException as e:                        # a fold failed, a worker died, or Ctrl-C
        where = (f"fold {current} ({first.rel(first.results)}/fold_{current:02d}/console.txt)" if current
                 else "the run")
        print(f"\n[{stamp(t0)}] RUN FAILED in {where}: {e!r}\nStopping every worker. Fix the cause, delete the "
              f"results of {', '.join(c.id for c in children)} and start this family again.", flush=True)
        procs = list((getattr(ex, "_processes", None) or {}).values())    # taken before shutdown clears it
        ex.shutdown(wait=False, cancel_futures=True)
        for p in procs:
            p.terminate()
        raise SystemExit(1)
    ex.shutdown(wait=True)
    if sorted(done) != list(range(1, 16)):
        raise SystemExit(f"expected folds 1..15, finished {sorted(done)}")
    print(f"\n[{stamp(t0)}] all 15 folds done; writing pooled outputs", flush=True)
    write_pooled(fam, children, PR, done, plan, t0)
    print(f"\n[{stamp(t0)}] FAMILY {fam.parent} COMPLETE: results in "
          + ", ".join(c.rel(c.results) for c in children), flush=True)


# ------------------------------------------------------------------ all families ---
def run_all(workers: int, threads: int, check_parent: bool) -> None:
    try:
        os.setpgrp()
    except OSError:
        pass
    PID_FILE.write_text(str(os.getpid()))
    status = {p: family_status(FAM.FAMILIES[p]) for p in FAM.ORDER}
    bad = [p for p, s in status.items() if s == "incomplete"]
    if bad:
        raise SystemExit(f"family results incomplete for {', '.join(bad)} (an interrupted or failed run). Move or "
                         f"delete those children's results/ folders, then run `all` again (complete families are "
                         f"skipped). `run.py list` shows the status.")
    todo = [p for p in FAM.ORDER if status[p] != "complete"]
    print(f"ALL FAMILIES: {len(todo)} to run ({', '.join(todo) or 'none'}), "
          f"{len(FAM.ORDER) - len(todo)} already complete", flush=True)
    t0 = time.time()
    for i, p in enumerate(todo, 1):
        t1 = time.time()
        print(f"\n[{stamp(t0)}] family {i}/{len(todo)}: {p}", flush=True)
        cmd = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), p, "--workers", str(workers),
               "--threads", str(threads), "--from-all"] + ([] if check_parent else ["--skip-parent-check"])
        rc = subprocess.call(cmd)
        if rc != 0:
            raise SystemExit(f"\n[{stamp(t0)}] family {p} FAILED (exit code {rc}); stopped here. Families finished "
                             f"before it are complete and kept. Fix the cause, move or delete {p}'s children results, "
                             f"then run `all` again.")
        print(f"[{stamp(t0)}] family {p} complete in {(time.time() - t1) / 3600:.2f} h", flush=True)
    print(f"\n[{stamp(t0)}] ALL FAMILIES COMPLETE", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", help="list | all | a parent id (e.g. 2.12) | a child id (e.g. 2.124)")
    ap.add_argument("--workers", type=int, default=2, help="folds trained at the same time (default 2)")
    ap.add_argument("--threads", type=int, default=6, help="XGBoost threads per fold (default 6)")
    ap.add_argument("--preflight-only", action="store_true", help="run every check, train nothing")
    ap.add_argument("--skip-parent-check", action="store_true",
                    help="do not compare with the parent's saved results (only if those results are stale)")
    ap.add_argument("--from-all", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.target == "list":
        cmd_list()
        return
    if a.workers < 1 or a.threads < 1:
        ap.error("--workers and --threads must be positive")
    if a.workers * a.threads > (os.cpu_count() or 1):
        ap.error("workers x threads exceeds the available CPUs; reduce --workers or --threads")
    if a.target == "all":
        if a.preflight_only:
            ap.error("--preflight-only works with one family (e.g. 2.12), not with all")
        run_all(a.workers, a.threads, not a.skip_parent_check)
    else:
        run_family(a.target, a.workers, a.threads, a.preflight_only, not a.skip_parent_check, a.from_all)


if __name__ == "__main__":
    main()
