"""Calibration with explicit evaluated lead, valid-interval support and reproducible aggregation (plan 3.4, A4).

Sources: E3 (selected-context lead records written by the e3 task), E2 prospective windows, E9.
Primary panel: evaluated lead 1. Terminal lead is a separate panel. Nothing is pooled across leads.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from .common import LV, Q, Ctx, S, crps9, write

NOMINAL80 = 0.8


def _valid(g: pd.DataFrame) -> pd.Series:
    y = g["y"].to_numpy(float)
    lo, hi = g["q0.1"].to_numpy(float), g["q0.9"].to_numpy(float)
    return pd.Series(np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi) & (lo <= hi) & (g["status"] == "ok").to_numpy(),
                     index=g.index)


def christoffersen_gaps(hits: np.ndarray, cutoffs: np.ndarray, spacing: int) -> tuple[float, float, int]:
    """Christoffersen independence + conditional coverage, counting transitions only between
    consecutive origins (cutoff gap == spacing); a gap breaks the Markov chain."""
    n00 = n01 = n10 = n11 = 0
    for k in range(1, len(hits)):
        if cutoffs[k] - cutoffs[k - 1] != spacing:
            continue
        a, b = hits[k - 1], hits[k]
        n00 += (not a) and (not b)
        n01 += (not a) and b
        n10 += a and (not b)
        n11 += a and b
    n = n00 + n01 + n10 + n11
    if n < 10:
        return np.nan, np.nan, n

    def xlogy(x, y):
        return 0.0 if x == 0 else x * np.log(y)

    p01 = n01 / max(1, n00 + n01)
    p11 = n11 / max(1, n10 + n11)
    p1 = (n01 + n11) / n
    ll1 = xlogy(n00, 1 - p01) + xlogy(n01, p01) + xlogy(n10, 1 - p11) + xlogy(n11, p11)
    ll0 = xlogy(n00 + n10, 1 - p1) + xlogy(n01 + n11, p1)
    lr_ind = max(0.0, -2 * (ll0 - ll1))
    _, lr_uc, _ = S.kupiec_pof(hits, 1 - NOMINAL80)
    return float(sps.chi2.sf(lr_ind, 1)), float(sps.chi2.sf(lr_ind + lr_uc, 2)), n


def cell_stats(g: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    g = g.sort_values(["series", "cutoff"])
    valid = _valid(g)
    v = g[valid]
    y = v["y"].to_numpy(float)
    lo, hi = v["q0.1"].to_numpy(float), v["q0.9"].to_numpy(float)
    out = (y < lo) | (y > hi)
    width = hi - lo
    isc = width + (2 / 0.2) * ((lo - y) * (y < lo) + (y - hi) * (y > hi))
    crps = crps9(y, v[Q].to_numpy(float))
    rec = {"n_rows": int(len(g)), "n_valid": int(valid.sum()), "n_invalid_interval_or_target": int((~valid).sum()),
           "coverage80": float(1 - out.mean()) if len(v) else np.nan,
           "width80": float(np.mean(width)) if len(v) else np.nan,
           "interval_score80": float(np.mean(isc)) if len(v) else np.nan,
           "CRPS_9q": float(np.nanmean(crps)) if len(v) else np.nan,
           "n_crps_all9_finite": int(np.isfinite(crps).sum())}
    for k, lv in enumerate(LV):
        rec[f"cov_q{lv:.1f}"] = float(np.mean(y <= v[Q[k]].to_numpy(float))) if len(v) else np.nan
    spacing = int(np.median(np.diff(np.sort(v["cutoff"].unique())))) if v["cutoff"].nunique() > 1 else 1
    per = []
    for series, s in v.groupby("series"):
        hs = ((s["y"] < s["q0.1"]) | (s["y"] > s["q0.9"])).to_numpy(bool)
        _, _, pk = S.kupiec_pof(hs, 1 - NOMINAL80) if len(hs) >= 10 else (np.nan, np.nan, np.nan)
        p_ind, p_cc, n_tr = christoffersen_gaps(hs, s["cutoff"].to_numpy(), spacing)
        bins = (s["y"].to_numpy(float)[:, None] > s[Q].to_numpy(float)).sum(axis=1)
        ties = int((s["y"].to_numpy(float)[:, None] == s[Q].to_numpy(float)).any(axis=1).sum())
        pit = S.pit_uniformity(s["y"].to_numpy(float), s[Q].to_numpy(float), LV)
        per.append({"series": series, "n": int(len(s)), "rate_outside80": float(hs.mean()), "p_kupiec80": pk,
                    "p_christoffersen_ind": p_ind, "p_christoffersen_cc": p_cc, "n_transitions": n_tr,
                    "p_quantile_bin_chi2": pit["p"], "ties_with_quantile": ties,
                    "n_bins_used": int(np.unique(bins).size)})
    per = pd.DataFrame(per)
    for name in ("p_kupiec80", "p_christoffersen_cc", "p_quantile_bin_chi2"):
        p = per[name].to_numpy(float) if len(per) else np.array([])
        tested = np.isfinite(p)
        adj = S.holm(p) if tested.any() else p
        per[name + "_holm"] = adj
        rec[f"{name}_n_tested"] = int(tested.sum())
        rec[f"{name}_n_untestable"] = int((~tested).sum())
        rec[f"{name}_n_rejected_raw"] = int((p[tested] < 0.05).sum())
        rec[f"{name}_n_rejected_holm"] = int((adj[tested] < 0.05).sum())
    rec["n_series"] = int(len(per))
    rec["origin_spacing"] = spacing
    return rec, per


def load_sources(ctx: Ctx) -> dict[str, pd.DataFrame]:
    out = {}
    e3 = ctx.out / "E3_electricity_prices" / ctx.profile / "analysis" / "lead_records.parquet"
    if not e3.exists():
        raise FileNotFoundError(f"{e3}: run the e3 task first")
    lr = pd.read_parquet(e3)
    for (block, phase), g in lr.groupby(["block", "phase"]):
        out[f"E3_{block}_{phase}"] = g
    p = ctx.load(ctx.src("E2_leakage_control", ctx.profile, "prospective_forecasts"))
    for w, g in p.groupby("window"):
        term = g.groupby(["model", "horizon_cfg"])["step"].transform("max")
        g = g[(g["step"] == 1) | (g["step"] == term)]
        out[f"E2_{w}"] = g.assign(lead_kind=np.where(g["step"] == 1, "lead1", "terminal"))
    f9 = ctx.load(ctx.src("E9_volatility", ctx.profile, "forecasts"))
    for yr, g in f9.groupby("year"):
        out[f"E9_{yr}"] = g.assign(horizon_cfg=1, lead_kind="lead1")
    return out


def run(ctx: Ctx, cfg: dict) -> dict:
    rows, pers = [], []
    for src, g in load_sources(ctx).items():
        for (h, kind, model), gm in g.groupby(["horizon_cfg", "lead_kind", "model"]):
            if kind == "terminal" and int(h) == 1:
                continue   # terminal lead == lead 1
            rec, per = cell_stats(gm)
            lead = 1 if kind == "lead1" else int(gm["step"].max())
            rows.append({"source": src, "requested_H": int(h), "evaluated_lead": lead, "panel": kind,
                         "model": model, **rec})
            pers.append(per.assign(source=src, requested_H=int(h), evaluated_lead=lead, model=model))
    cal = pd.DataFrame(rows)
    out = ctx.dst("calibration", ctx.profile, "x").parent
    write(cal, out / "calibration_by_source.csv")
    write(pd.concat(pers, ignore_index=True), out / "calibration_per_series.csv", gz=True)
    write(cal, ctx.rep("calibration_summary.csv"))
    # ---- reproducible aggregate: lead-1 panel, equal weight per source x requested-H cell
    l1 = cal[cal["panel"] == "lead1"]
    agg = []
    for model, gm in l1.groupby("model"):
        agg.append({"model": model, "panel": "lead1", "n_cells": len(gm), "sources": ";".join(sorted(set(gm["source"]))),
                    "coverage80_equal_cell": gm["coverage80"].mean(),
                    "abs_cov_error_equal_cell": (gm["coverage80"] - NOMINAL80).abs().mean(),
                    "kupiec_rejected_holm": int(gm["p_kupiec80_n_rejected_holm"].sum()),
                    "kupiec_tested": int(gm["p_kupiec80_n_tested"].sum()),
                    "kupiec_untestable": int(gm["p_kupiec80_n_untestable"].sum()),
                    "weights": "equal per (source, requested H) cell", "numerator": "Holm rejections summed",
                    "denominator": "series tested summed"})
    write(pd.DataFrame(agg), out / "calibration_aggregate_lead1.csv")
    # ---- matched cohort vs univariate ci-proto on daily electricity (same sources, leads, origins)
    lr = pd.read_parquet(ctx.out / "E3_electricity_prices" / ctx.profile / "analysis" / "lead_records.parquet")
    d = lr[(lr["block"] == "daily") & lr["model"].isin(["ci-proto", "ci-proto[cohort]"])]
    d = d[_valid(d)]
    key = ["phase", "horizon_cfg", "lead_kind", "series", "cutoff"]
    both = d.groupby(key)["model"].nunique()
    common = both[both == 2].index
    dm = d.set_index(key).loc[lambda x: x.index.isin(common)].reset_index()
    match = []
    for (h, kind, model), g in dm.groupby(["horizon_cfg", "lead_kind", "model"]):
        if kind == "terminal" and int(h) == 1:
            continue
        rec, _ = cell_stats(g)
        match.append({"requested_H": int(h), "panel": kind, "model": model, "n_common": rec["n_valid"],
                      "coverage80": rec["coverage80"], "width80": rec["width80"],
                      "interval_score80": rec["interval_score80"], "CRPS_9q": rec["CRPS_9q"],
                      "kupiec_rejected_holm": rec["p_kupiec80_n_rejected_holm"], "kupiec_tested": rec["p_kupiec80_n_tested"]})
    write(pd.DataFrame(match), out / "cohort_vs_univariate_matched.csv")
    return {"cells": int(len(cal)), "sources": sorted(cal["source"].unique().tolist()),
            "lead1_cells_with_30plus_origins": int((l1["n_valid"] / l1["n_series"].clip(lower=1) >= 30).sum()),
            "invalid_rows_total": int(cal["n_invalid_interval_or_target"].sum())}
