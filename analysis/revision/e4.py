"""E4 covariates: paired panel effects vs C0 and adjacent conditions, origin-block inference (plan 3.5, 5.1, A6)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import Ctx, S, block_bootstrap_mean, block_signflip_p, overlap_lag, write

ORDER = ["C0", "C1", "C2", "C3", "C4", "C5_l0.5", "C5_l1.0", "C5_l5.0"]
DEFINITIONS = {
    "beijing_air_quality": "C4/C5 future-known weather = TEMP, PRES, DEWP, RAIN, WSPM (five variables, realised "
                           "values); no calendar flags (C2 absent)",
    "bike_sharing_uci": "C2 holiday/workingday flags; C4/C5 future temp; humidity/windspeed past only",
}


def contrasts(conds: list[str]) -> list[tuple[str, str, str]]:
    present = [c for c in ORDER if c in conds]
    out = [(c, "C0", "cumulative vs C0") for c in present if c != "C0"]
    chain = [c for c in present if not c.startswith("C5")]
    out += [(b, a, "adjacent") for a, b in zip(chain, chain[1:], strict=False) if a != "C0"]
    out += [(c, "C4", "noise vs clean oracle") for c in present if c.startswith("C5") and "C4" in present]
    return out


def run(ctx: Ctx, cfg: dict) -> dict:
    m = ctx.load(ctx.src("E4_covariates_calendar", ctx.profile, "metrics"))
    key = ["series", "cutoff"]
    rows = []
    for (ds, model, h), g in m.groupby(["dataset", "model", "horizon_cfg"]):
        conds = sorted(g["condition"].unique(), key=ORDER.index)
        spacing = int(np.median(np.diff(np.sort(g["cutoff"].unique()))))
        ov = overlap_lag(int(h), spacing)
        n_orig = g["cutoff"].nunique()
        block = max(ov + 1, int(round(n_orig ** (1 / 3))))
        for cond, ref, kind in contrasts(conds):
            a = g[g["condition"] == cond].set_index(key)
            b = g[g["condition"] == ref].set_index(key)
            j = a[["SQL", "MASE", "status"]].join(b[["SQL", "MASE", "status"]], lsuffix="_c", rsuffix="_r", how="inner")
            j = j[(j["status_c"] == "ok") & (j["status_r"] == "ok")]
            for metric in ("SQL", "MASE"):
                d = (j[f"{metric}_c"] - j[f"{metric}_r"]).groupby(level="cutoff").mean().sort_index()
                mean, lo, hi, n = block_bootstrap_mean(d.to_numpy(), block)
                ref_mean = float(j[f"{metric}_r"].mean())
                rows.append({"dataset": ds, "model": model, "H": int(h), "condition": cond, "reference": ref,
                             "contrast": kind, "metric": metric, "n_pairs": len(j), "n_origins": n,
                             "n_series": int(j.index.get_level_values("series").nunique()), "origin_spacing": spacing,
                             "block_origins": block, "mean_ref": ref_mean, "effect": mean, "lo95": lo, "hi95": hi,
                             "rel_change_pct": 100 * mean / ref_mean if ref_mean else np.nan,
                             "p_block_signflip": block_signflip_p(d.to_numpy(), block),
                             "noise_scale": "whole-series sigma (retrospective oracle stress test)"
                             if cond.startswith("C5") else ""})
    t = pd.DataFrame(rows)
    t["holm_family"] = t["dataset"] + "|" + t["model"] + "|" + t["metric"] + "|" + t["contrast"]
    t["p_holm"] = np.nan
    for _, idx in t.groupby("holm_family").groups.items():
        t.loc[idx, "p_holm"] = S.holm(t.loc[idx, "p_block_signflip"].to_numpy())
    write(t, ctx.dst("E4_covariates_calendar", ctx.profile, "analysis", "paired_effects_revised.csv"))
    # summaries: MASE table and SQL figure are different aggregates; both written explicitly
    summ = m[m["status"] == "ok"].groupby(["dataset", "model", "horizon_cfg", "condition"])[["MASE", "SQL"]].mean()
    write(summ.reset_index(), ctx.dst("E4_covariates_calendar", ctx.profile, "analysis", "summary_MASE_SQL.csv"))
    pre = preorigin(ctx)
    return {**pre, "contrasts": int(len(t) / 2), "definitions": DEFINITIONS,
            "significant_holm": int((t["p_holm"] < 0.05).sum())}


def preorigin(ctx: Ctx) -> dict:
    """Optional: C5 with pre-origin noise scale vs C4 and C0, paired on the same re-run support."""
    f = ctx.out / "E4_covariates_calendar" / ctx.profile / "preorigin_metrics.parquet"
    if not f.exists():
        return {"preorigin": "not run yet"}
    m = pd.read_parquet(f)
    key = ["series", "cutoff"]
    rows = []
    for (ds, model, h), g in m.groupby(["dataset", "model", "horizon_cfg"]):
        n_orig = g["cutoff"].nunique()
        block = max(1, int(round(n_orig ** (1 / 3))))
        for cond in sorted(c for c in g["condition"].unique() if c.startswith("C5pre")):
            for ref in ("C4", "C0"):
                a = g[g["condition"] == cond].set_index(key)
                b = g[g["condition"] == ref].set_index(key)
                j = a[["MASE", "status"]].join(b[["MASE", "status"]], lsuffix="_c", rsuffix="_r", how="inner")
                j = j[(j["status_c"] == "ok") & (j["status_r"] == "ok")]
                d = (j["MASE_c"] - j["MASE_r"]).groupby(level="cutoff").mean().sort_index()
                mean, lo, hi, n = block_bootstrap_mean(d.to_numpy(), block)
                r0 = float(j["MASE_r"].mean())
                rows.append({"dataset": ds, "model": model, "H": int(h), "condition": cond, "reference": ref,
                             "rel_change_pct": 100 * mean / r0, "lo_pct": 100 * lo / r0, "hi_pct": 100 * hi / r0,
                             "n_origins": n, "p_block_signflip": block_signflip_p(d.to_numpy(), block)})
    t = pd.DataFrame(rows)
    t["p_holm"] = t.groupby(["dataset", "model", "reference"])["p_block_signflip"].transform(S.holm)
    write(t, ctx.dst("E4_covariates_calendar", ctx.profile, "analysis", "preorigin_effects.csv"))
    # compare with the whole-series-sigma C5 of the original run (C5 vs C4, same lambda)
    return {"preorigin_rows": len(t)}
