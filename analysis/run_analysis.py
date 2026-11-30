"""Analysis driver. Never builds a model or enters an experiment loop.

    uv run --no-sync python analysis/run_analysis.py --profile full

Each task reads saved artifacts from ``--results`` (format-aware; hashes recorded), writes per-experiment
outputs to ``<results>/<experiment>/<profile>/analysis/`` and compact tables to ``<results>/report/``.
Compare the latter with ``reference_results/``. A task fails loudly when a required artifact is missing.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "experiments"))

from pipeline.common import ANALYSIS_VERSION, Ctx, dump_json  # noqa: E402

TASKS = ["inventory", "e2", "e2x", "e7", "e3", "calibration", "dependence", "e4", "fev", "e9", "e5", "e6", "e8", "gift", "tables", "figures", "report"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=str(ROOT / "results"))
    p.add_argument("--report", default=None, help="compact tables (default: <results>/report)")
    p.add_argument("--config", default=str(ROOT / "configs" / "experiments.yaml"))
    p.add_argument("--profile", default="full")
    p.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    p.add_argument("--keep-going", action="store_true")
    a = p.parse_args()
    from common import load_config

    cfg = load_config(a.config)
    res = Path(a.results).resolve()
    ctx = Ctx(res, res, Path(a.report) if a.report else res / "report", a.profile)
    ctx.out.mkdir(parents=True, exist_ok=True)
    ctx.report.mkdir(parents=True, exist_ok=True)
    log_path = ctx.report / "analysis_log.json"
    prev = json.loads(log_path.read_text()) if log_path.exists() else {}
    log = {"analysis_version": ANALYSIS_VERSION, "started": time.strftime("%F %T"), "tasks": prev.get("tasks", {})}
    failed = []
    for t in a.tasks:
        tic = time.time()
        n_in = len(ctx.inputs_used)
        try:
            mod = importlib.import_module(f"pipeline.{t}")
            res = mod.run(ctx, cfg)
            log["tasks"][t] = {"status": "ok", "seconds": round(time.time() - tic, 1), "result": res,
                               "inputs": [{**i, "artifact": i["artifact"].replace(str(ROOT) + "/", "")}
                                         for i in ctx.inputs_used[n_in:]]}
            print(f"[ok] {t} ({time.time() - tic:.0f}s)", flush=True)
        except Exception as exc:  # noqa: BLE001
            log["tasks"][t] = {"status": f"failed: {type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
            print(f"[FAILED] {t}: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            failed.append(t)
            dump_json(log, log_path)
            if not a.keep_going:
                break
        dump_json(log, log_path)
    if failed:
        raise SystemExit(f"failed tasks: {failed}")


if __name__ == "__main__":
    main()
