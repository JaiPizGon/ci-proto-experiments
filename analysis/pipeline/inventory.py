"""Planned-vs-completed cell coverage."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import Ctx, write


def _status(df: pd.DataFrame) -> pd.Series:
    s = df["status"].astype(str) if "status" in df else pd.Series("ok", index=df.index)
    return np.where(s == "ok", "ok", np.where(s.str.contains("unsupported"), "unsupported", "failed"))


def run(ctx: Ctx, cfg: dict) -> dict:
    root = ctx.inp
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
    coverage = pd.concat([c if isinstance(c, pd.DataFrame) else pd.DataFrame([c]) for c in cov], ignore_index=True)
    write(coverage, ctx.rep("coverage.csv"))
    return {"coverage_rows": len(coverage)}
