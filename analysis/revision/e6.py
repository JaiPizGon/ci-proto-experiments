"""E6 scarcity: inclusive all-model table, separate training-budget vs history questions, matched
shared-current-input comparison (plan 4.2, A9)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import Ctx, write

SUPERVISED = {"LSTM", "PatchTST", "NBEATS", "GBM-quantile", "LEAR"}


def run(ctx: Ctx, cfg: dict) -> dict:
    lm = ctx.load(ctx.src("E6_data_scarcity", ctx.profile, "lead_metrics"))
    n_train = 17544   # 2014-03-01 .. 2016-02-29 hourly (E6 train period)
    lm["kind"] = np.where(lm["model"].isin(SUPERVISED), "supervised (trained on subset)", "zero-shot TSFM / baseline")
    lab = lm["ratio"].astype(str)
    lm["question"] = np.where(lm["model"].isin(SUPERVISED), "Q1 training budget",
                              np.where(lab.str.startswith("matched"), "Q2 inference history (auto checkpoint)",
                                       np.where(lab == "ctx120", "120-h window, calendar ON", "full history")))
    hist = lab.str.replace("matched", "", regex=False)
    lm["history_steps"] = np.where(lab.str.startswith("matched"), (pd.to_numeric(hist, errors="coerce") * n_train)
                                   .round(), np.nan)
    lm["checkpoint_auto"] = np.where(lm["history_steps"] > 16384, "long", np.where(lab.str.startswith("matched"),
                                                                                    "standard", ""))
    inclusive = lm.groupby(["model", "kind", "question", "ratio", "lead"])[["RMSE", "MAE", "R2", "peak_RMSE", "CRPS"]] \
        .mean().reset_index()
    out = ctx.dst("E6_data_scarcity", ctx.profile, "analysis", "x").parent
    write(inclusive, out / "inclusive_all_models.csv")
    res = {"models": sorted(lm["model"].unique()), "history_by_ratio": {f"{r}": int(r * n_train)
                                                                      for r in (0.2, 0.4, 0.6, 0.8, 1.0)}}
    mpath = ctx.out / "E6_data_scarcity" / ctx.profile / "matched_lead_metrics.parquet"
    if mpath.exists():
        mm = pd.read_parquet(mpath)
        mt = mm.groupby(["model", "policy", "calendar", "ratio", "lead"])[["RMSE", "MAE", "R2", "peak_RMSE", "CRPS"]] \
            .mean().reset_index()
        write(mt, out / "matched_controls.csv")
        # shared-current-input comparison: ci-proto 120 h / calendar off vs supervised per training fraction
        ref = mt[mt["ratio"] == "ctx120_nocal"].set_index("lead")["RMSE"]
        sup = lm[lm["model"].isin(SUPERVISED)].groupby(["model", "ratio", "lead"])["RMSE"].mean().reset_index()
        sup["ci_proto_120h_nocal_RMSE"] = sup["lead"].map(ref)
        sup["supervised_minus_ci"] = sup["RMSE"] - sup["ci_proto_120h_nocal_RMSE"]
        write(sup, out / "shared_current_input_comparison.csv")
        res["matched"] = "available"
    else:
        res["matched"] = "not run yet"
    return res
