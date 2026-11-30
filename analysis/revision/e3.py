"""E3 electricity prices: explicit selected-context join, phases kept apart, compact loss records (plan 3.3, A3).

Writes, under <out>/E3_electricity_prices/<profile>/analysis/:
* ``context_audit.csv`` (also revision_report/e3_context_audit.csv): selection per (block, model, H), the
  context actually present in the forecast file, and absent cells;
* ``origin_losses.parquet``: one row per (block, phase, policy, model, H, series, cutoff) with the
  per-origin MAE / MSE / CRPS over the H steps and the number of finite steps;
* ``lead_records.parquet``: lead-1 and terminal-lead rows (y and the nine quantiles) for calibration;
* ``point_metrics.csv``: pooled accuracy on common support per block/phase/policy/H, with counts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import Ctx, Q, crps9, write

FIXED_CONTEXT = {"LEAR": "full", "LEAR-recal": "full", "NBEATS": "full", "GBM-quantile": "full"}
COLS = ["model", "model_key", "series", "cutoff", "step", "y", "status", "horizon_cfg", "phase", "context_cfg",
        "origin_time", "target_time"] + Q


def _selected(ctx: Ctx, block: str) -> pd.DataFrame:
    f = ctx.src("E3_electricity_prices", ctx.profile, f"selected_context_{block}.csv")
    sel = pd.read_csv(f)
    ctx.inputs_used.append({"artifact": str(f)})
    if block == "daily":   # keyed by display model name
        sel = sel.rename(columns={"model": "model_name"})
    else:                  # keyed by model_key
        sel = sel.rename(columns={"model_key": "key"})
    sel["context_cfg"] = sel["context_cfg"].astype(str)
    return sel


def _losses(g: pd.DataFrame) -> pd.DataFrame:
    y = g["y"].to_numpy(float)
    q = g[Q].to_numpy(float)
    e = y - g["q0.5"].to_numpy(float)
    g = g.assign(ae=np.abs(e), se=e**2, crps=crps9(y, q), fin=np.isfinite(y) & np.isfinite(q).all(axis=1))
    keys = ["block", "phase", "policy", "model", "horizon_cfg", "series", "cutoff"]
    return g.groupby(keys, sort=False).agg(MAE=("ae", "mean"), MSE=("se", "mean"), CRPS=("crps", "mean"),
                                            n_steps=("step", "size"), n_finite=("fin", "sum"),
                                            ok=("status", lambda s: bool((s == "ok").all()))).reset_index()


def run(ctx: Ctx, cfg: dict) -> dict:
    base = ctx.src("E3_electricity_prices", ctx.profile)
    audit, losses, leads, info = [], [], [], {}
    for block in ("daily", "DE", "GB", "ES"):
        fc = ctx.load(base / f"forecasts_{block}", columns=COLS)
        fc["context_cfg"] = fc["context_cfg"].astype(str)
        fc = fc[fc["phase"].isin(["test", "robustness"])]
        sel = _selected(ctx, block)
        present = fc.groupby(["model", "model_key", "horizon_cfg"])["context_cfg"].unique()
        chosen = {}
        for (model, key, h), ctxs in present.items():
            if block == "daily":
                r = sel[(sel["model_name"] == model) & (sel["horizon_cfg"] == h)]
            else:
                r = sel[(sel["key"] == key) & (sel["horizon_cfg"] == h)]
            if len(r) > 1:
                raise AssertionError(f"ambiguous selection {block} {model} {h}")
            if len(r):
                want, how = r["context_cfg"].iloc[0], "validation-selected (saved file)"
            elif model in FIXED_CONTEXT:
                want, how = FIXED_CONTEXT[model], "fixed policy (no validation)"
            elif len(ctxs) == 1:
                want, how = ctxs[0], "fixed policy (single stored context)"
            else:
                want, how = None, "UNRESOLVED"
            ok = want in set(ctxs)
            audit.append({"block": block, "model": model, "model_key": key, "horizon": h, "policy_source": how,
                          "selected_context": want, "contexts_in_file": ",".join(map(str, ctxs)),
                          "selected_present": ok})
            if ok:
                chosen[(model, h)] = want
        fc["want"] = [chosen.get((m, h)) for m, h in zip(fc["model"], fc["horizon_cfg"], strict=True)]
        sel_rows = fc[fc["context_cfg"] == fc["want"]].assign(policy="selected")
        full_rows = fc[(fc["context_cfg"] == "full")].assign(policy="full")
        both = pd.concat([sel_rows, full_rows], ignore_index=True).assign(block=block)
        losses.append(_losses(both))
        lv = both[both["policy"] == "selected"]
        term = lv.groupby(["model", "horizon_cfg"])["step"].transform("max")
        lsub = lv[(lv["step"] == 1) | (lv["step"] == term)]
        leads.append(lsub.assign(lead_kind=np.where(lsub["step"] == 1, "lead1", "terminal"))[
            ["block", "phase", "model", "horizon_cfg", "series", "cutoff", "step", "lead_kind", "y", "status"] + Q])
        info[block] = {"rows": int(len(fc)), "models": int(fc["model"].nunique())}
    audit = pd.DataFrame(audit)
    out = ctx.dst("E3_electricity_prices", ctx.profile, "analysis", "x").parent
    write(audit, out / "context_audit.csv")
    write(audit, ctx.rep("e3_context_audit.csv"))
    L = pd.concat(losses, ignore_index=True)
    L.to_parquet(out / "origin_losses.parquet")
    pd.concat(leads, ignore_index=True).to_parquet(out / "lead_records.parquet")
    # ---- pooled point metrics on common support (all models of the block/phase/policy/H)
    rows = []
    for (block, phase, policy, h), g in L.groupby(["block", "phase", "policy", "horizon_cfg"]):
        good = g[g["ok"] & (g["n_finite"] == g["n_steps"])]
        n_models = g["model"].nunique()
        cnt = good.groupby(["series", "cutoff"])["model"].nunique()
        common = cnt[cnt == n_models].index
        gg = good.set_index(["series", "cutoff"]).loc[lambda d: d.index.isin(common)]
        for model, gm in gg.groupby("model"):
            rows.append({"block": block, "phase": phase, "policy": policy, "horizon": h, "model": model,
                         "MAE": gm["MAE"].mean(), "RMSE": np.sqrt(gm["MSE"].mean()), "CRPS": gm["CRPS"].mean(),
                         "n_origins_common": int(len(common.get_level_values("cutoff").unique())),
                         "n_series_origins_common": int(len(common)),
                         "eligible_origins": int(g[g["model"] == model]["cutoff"].nunique()),
                         "successful_origins": int(good[good["model"] == model]["cutoff"].nunique())})
    pm = pd.DataFrame(rows)
    write(pm, out / "point_metrics.csv")
    counts = (L[L["policy"] == "selected"].groupby(["block", "phase", "horizon_cfg"])["cutoff"].nunique()
              .rename("eligible_origins").reset_index())
    write(counts, out / "origin_counts.csv")
    return {"blocks": info, "unresolved_or_absent": audit.loc[~audit["selected_present"]].to_dict("records"),
            "origin_counts": counts.to_dict("records")}
