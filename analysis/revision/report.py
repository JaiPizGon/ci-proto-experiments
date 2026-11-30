"""Compact revision report: before/after table, rerun ledger, run manifest (plan 7)."""

from __future__ import annotations

import glob
import json

import pandas as pd

from .common import ROOT, Ctx, PV, write


def run(ctx: Ctx, cfg: dict) -> dict:
    log = json.loads((ctx.report / "reanalysis_log.json").read_text())
    ba = list(log["tasks"].get("e2", {}).get("result", {}).get("before_after", []))
    # E5: original auto policy vs fixed-checkpoint interpretation
    fc = ctx.out / "E5_context_scaling" / ctx.profile / "analysis" / "focused_contrasts.csv"
    if fc.exists():
        c = pd.read_csv(fc)
        for r in c[c["metric"] == "MASE"].itertuples():
            ba.append({"experiment": "E5F", "quantity": f"{r.contrast}, h={r.H} (MASE % change)", "old": None,
                       "new": r.rel_pct, "explanation": "new controlled condition (no old counterpart)"})
    # E3 hourly: probabilistic analysis previously fell back to full context
    old_ba = []
    for f in sorted(glob.glob(str(ctx.inp / "tables" / ctx.profile / "prob_calibration_E3_*_h*.csv"))):
        o = pd.read_csv(f)
        old_ba.append(o.assign(file=f.split("/")[-1]))
    if old_ba:
        o = pd.concat(old_ba)
        new = pd.read_csv(ctx.rep("calibration_summary.csv"))
        for r in o[o["model"] == "ci-proto"].itertuples():
            src = r.source  # e.g. E3_DE_h24
            parts = src.split("_")
            blk, h = parts[1], int(parts[-1][1:])
            n = new[(new["source"] == f"E3_{blk}_test") & (new["requested_H"] == h) & (new["panel"] == "lead1")
                    & (new["model"] == "ci-proto")]
            if len(n):
                ba.append({"experiment": "E3/calibration", "quantity": f"ci-proto COV80 {blk} h={h}",
                           "old": r.cov80, "new": float(n["coverage80"].iloc[0]),
                           "explanation": "selected context (was full context for hourly) ; test phase only; "
                                          "valid intervals only"})
    write(pd.DataFrame(ba), ctx.rep("before_after.csv"))
    # rerun ledger from the new runs' manifests and checkpoint sidecars
    ledger = []
    for man in sorted(glob.glob(str(ctx.out / "E*" / ctx.profile / "manifest.json"))):
        m = json.loads(open(man).read())
        for ck in m.get("checkpoints", []):
            ledger.append({"manifest": man.replace(str(ROOT) + "/", ""), **ck})
        for cell in m.get("cells", []):
            ledger.append({"manifest": man.replace(str(ROOT) + "/", ""), "cell": json.dumps(cell)})
    mt = sorted(glob.glob(str(ctx.out / "E10_gift_eval" / ctx.profile / "tirex2_matched" / "identity.json")))
    for f in mt:
        ident = json.loads(open(f).read())
        n = len(glob.glob(str(ctx.out / "E10_gift_eval" / ctx.profile / "tirex2_matched" / f"rows_{ident['fingerprint']}" / "*.json")))
        ledger.append({"manifest": f.replace(str(ROOT) + "/", ""), "action": "computed", "fingerprint": ident["fingerprint"],
                       "rows": n, "checkpoint": "E10 matched TiRex-2 configurations"})
    ledger.append({"manifest": "analysis/reanalyze.py", "action": "reused (analysis only)",
                   "checkpoint": "E1-E4, E7-E9 historical forecasts/metrics: no new inference"})
    write(pd.DataFrame(ledger), ctx.rep("rerun_ledger.csv"))
    manifest = {"revision": "2026-11-29", "git": PV.git_identity(), "locks": PV.lock_hashes(),
                "environment": PV.environment(), "analysis_version": log.get("analysis_version"),
                "historical_root": str(ctx.inp), "corrected_root": str(ctx.out),
                "inputs_by_task": {t: v.get("inputs", []) for t, v in log["tasks"].items()},
                "new_run_manifests": [m.replace(str(ROOT) + "/", "") for m in
                                      sorted(glob.glob(str(ctx.out / "E*" / ctx.profile / "manifest.json")))]}
    (ctx.report / "run_manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    return {"before_after_rows": len(ba), "ledger_rows": len(ledger)}
