"""Run ledger and run manifest of the analysis."""

from __future__ import annotations

import glob
import json

import pandas as pd

from .common import ROOT, Ctx, PV, write


def rel(p) -> str:
    return str(p).replace(str(ROOT) + "/", "")


def run(ctx: Ctx, cfg: dict) -> dict:
    log = json.loads((ctx.report / "analysis_log.json").read_text())
    manifests = sorted(glob.glob(str(ctx.inp / "E*" / ctx.profile / "manifest*.json")))
    ledger = []
    for man in manifests:
        with open(man) as fh:
            m = json.load(fh)
        for ck in m.get("checkpoints", []):
            ledger.append({"manifest": rel(man), **ck, "checkpoint": rel(ck.get("checkpoint", ""))})
        for cell in m.get("cells", []):
            ledger.append({"manifest": rel(man), "cell": json.dumps(cell)})
    ident = ctx.inp / "E10_gift_eval" / ctx.profile / "tirex2_matched" / "identity.json"
    if ident.exists():
        fp = json.loads(ident.read_text())["fingerprint"]
        ledger.append({"manifest": rel(ident), "action": "computed", "fingerprint": fp,
                       "rows": len(list((ident.parent / f"rows_{fp}").glob("*.json"))),
                       "checkpoint": "E10 matched TiRex-2 configurations"})
    write(pd.DataFrame(ledger), ctx.rep("run_ledger.csv"))
    manifest = {"git": PV.git_identity(), "locks": PV.lock_hashes(), "environment": PV.environment(),
                "analysis_version": log.get("analysis_version"), "results_root": rel(ctx.inp),
                "inputs_by_task": {t: v.get("inputs", []) for t, v in log["tasks"].items()},
                "run_manifests": [rel(m) for m in manifests]}
    (ctx.report / "run_manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    return {"ledger_rows": len(ledger)}
