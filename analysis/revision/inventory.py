"""Historical-release inventory and planned-vs-completed cell coverage (plan 2.1, 2.4, 7)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .common import Ctx, PV, write


def _status(df: pd.DataFrame) -> pd.Series:
    s = df["status"].astype(str) if "status" in df else pd.Series("ok", index=df.index)
    return np.where(s == "ok", "ok", np.where(s.str.contains("unsupported"), "unsupported", "failed"))


def run(ctx: Ctx, cfg: dict) -> dict:
    root = ctx.inp
    files = []
    for f in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = f.relative_to(root)
        if rel.parts[0].startswith("_ckpt_backup"):
            kind = "checkpoint backup"
        elif "_ckpt" in rel.parts:
            kind = "checkpoint"
        elif rel.parts[0] == "logs":
            kind = "log"
        else:
            kind = "artifact"
        files.append({"path": str(rel), "kind": kind, "bytes": f.stat().st_size,
                      "sha256": PV.sha256_file(f) if kind != "log" else "",
                      "has_fingerprint_sidecar": (f.parent / (f.name.split(".")[0] + ".meta.json")).exists()})
    inv = pd.DataFrame(files)
    write(inv, ctx.rep("historical_inventory.csv.gz").with_suffix(""), gz=True)
    # historical run identity recovered from manifests (unknown fields stay unknown)
    idents = []
    for man in sorted(root.glob("E*/" + ctx.profile + "/manifest.json")):
        m = json.loads(man.read_text())
        idents.append({"experiment": man.parts[-3], "model_revisions_recorded": m.get("model_revisions"),
                       "environment": m.get("environment"), "args": m.get("args"),
                       "git": m.get("git", "unknown (not recorded at the time)")})
    # coverage of planned cells from the saved metrics tables
    cov = []
    specs = [("E2_leakage_control", "metrics", ["model", "family", "horizon_cfg"]),
             ("E3_electricity_prices", "metrics_daily", ["model", "horizon_cfg"]),
             ("E4_covariates_calendar", "metrics", ["model", "dataset", "condition", "horizon_cfg"]),
             ("E7_ablations_robustness", "metrics", ["model", "study", "dataset", "variant"])]
    for exp, name, keys in specs:
        p = root / exp / ctx.profile / name
        try:
            df = ctx.load(p, columns=None)
        except FileNotFoundError:
            cov.append({"experiment": exp, "note": "artifact missing"})
            continue
        df = df.assign(_st=_status(df))
        keys = [k for k in keys if k in df.columns] or ["model"]
        g = df.groupby(keys + ["_st"]).size().unstack("_st", fill_value=0).reset_index()
        g.insert(0, "experiment", exp)
        cov.append(g)
    cs = pd.read_csv(root / "E5_context_scaling" / ctx.profile / "context_scaling.csv")
    cs["_st"] = np.where(cs["MASE"].notna(), "ok", np.where(cs["note"].astype(str).str.contains("not run"),
                                                            "not_run", "failed"))
    cov.append(cs.groupby(["model", "horizon", "_st"]).size().unstack("_st", fill_value=0).reset_index()
               .assign(experiment="E5_context_scaling"))
    newcells = pd.DataFrame(PV.CELLS)
    coverage = pd.concat([c if isinstance(c, pd.DataFrame) else pd.DataFrame([c]) for c in cov], ignore_index=True)
    write(coverage, ctx.rep("coverage.csv"))
    return {"historical_files": len(inv), "historical_bytes": int(inv["bytes"].sum()),
            "checkpoints_without_fingerprint": int(((inv["kind"] == "checkpoint") & ~inv["has_fingerprint_sidecar"]).sum()),
            "manifests": idents, "new_cells_logged_here": len(newcells)}
