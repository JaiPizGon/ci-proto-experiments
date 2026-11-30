"""Analysis-only revision driver (plan 6.1). Never builds a model or enters an experiment loop.

    uv run --no-sync python analysis/reanalyze.py --input-results results \
        --output-results results_revision_20261129 --profile full --tasks inventory e2 e7 e3 calibration ...

Each task reads saved artifacts from ``--input-results`` (format-aware; hashes recorded), writes
corrected per-experiment outputs under ``--output-results`` and compact tables under
``revision_report/``. A task fails loudly when a required artifact is missing.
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

from revision.common import ANALYSIS_VERSION, Ctx, dump_json  # noqa: E402

TASKS = ["inventory", "e2", "e2x", "e7", "e3", "calibration", "dependence", "e4", "fev", "e9", "e5", "e6", "e8", "gift", "tables", "figures", "report"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-results", default=str(ROOT / "results"))
    p.add_argument("--output-results", default=str(ROOT / "results_revision_20261129"))
    p.add_argument("--report", default=str(ROOT / "revision_report"))
    p.add_argument("--config", default=str(ROOT / "configs" / "revision_v1.yaml"))
    p.add_argument("--profile", default="full")
    p.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    p.add_argument("--keep-going", action="store_true")
    a = p.parse_args()
    from common import load_config

    cfg = load_config(a.config)
    ctx = Ctx(Path(a.input_results), Path(a.output_results), Path(a.report), a.profile)
    ctx.out.mkdir(parents=True, exist_ok=True)
    ctx.report.mkdir(parents=True, exist_ok=True)
    log_path = ctx.report / "reanalysis_log.json"
    prev = json.loads(log_path.read_text()) if log_path.exists() else {}
    log = {"analysis_version": ANALYSIS_VERSION, "started": time.strftime("%F %T"), "tasks": prev.get("tasks", {})}
    failed = []
    for t in a.tasks:
        tic = time.time()
        n_in = len(ctx.inputs_used)
        try:
            mod = importlib.import_module(f"revision.{t}")
            res = mod.run(ctx, cfg)
            log["tasks"][t] = {"status": "ok", "seconds": round(time.time() - tic, 1), "result": res,
                               "inputs": ctx.inputs_used[n_in:]}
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
