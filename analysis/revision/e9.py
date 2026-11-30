"""E9: real-data identity, target/HAR description, scoring supports and common-support comparisons (plan 3.7, A8)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .common import ROOT, Ctx, PV, block_bootstrap_mean, write

EPS = 1e-12
FLOOR = 1e-8


def run(ctx: Ctx, cfg: dict) -> dict:
    real = ROOT / "data" / "equities.csv"
    if not real.exists():
        raise FileNotFoundError("E9 real-data file data/equities.csv missing: cannot verify data identity")
    eq = pd.read_csv(real, parse_dates=["date"])
    f = ctx.load(ctx.src("E9_volatility", ctx.profile, "forecasts"))
    man = json.loads(ctx.src("E9_volatility", ctx.profile, "manifest.json").read_text())
    # data identity: the forecast table's series/dates must be the real tickers on the S&P calendar
    tickers = sorted(f["series"].unique())
    synthetic = any(t.startswith("A") and t[1:].isdigit() for t in tickers)
    sp = eq[eq["ticker"] == "SP500"]["date"]
    on_cal = f["target_time"].isin(set(sp)).mean() if len(sp) else np.nan
    # reconstruct |r| from the raw prices and compare with the stored targets
    eq = eq.sort_values(["ticker", "date"])
    eq["absret"] = eq.groupby("ticker")["close"].pct_change().abs()
    chk = f[f["model"] == f["model"].iloc[0]].merge(eq.rename(columns={"ticker": "series", "date": "target_time"})
                                                    [["series", "target_time", "absret", "close"]],
                                                    on=["series", "target_time"], how="left")
    match = np.isclose(chk["y"], chk["absret"], rtol=1e-6, atol=1e-12, equal_nan=True).mean()
    nonpos_prices = int((eq["close"] <= 0).sum())
    # scoring supports
    y = f["y"].to_numpy(float)
    p_raw = f["q0.5"].to_numpy(float)
    p = np.maximum(p_raw, FLOOR)
    f = f.assign(floor_hit=p_raw < FLOOR, rmse_ok=np.isfinite(y) & np.isfinite(p_raw),
                 qlike_ok=np.isfinite(y) & np.isfinite(p_raw) & (y > EPS) & (p > EPS),
                 sq=(y - p) ** 2, qlike=np.where(y > EPS, y / p - np.log(np.where(y > EPS, y / p, 1)) - 1, np.nan))
    sup = f.groupby(["model", "year"]).agg(n=("y", "size"), rmse_support=("rmse_ok", "sum"),
                                           qlike_support=("qlike_ok", "sum"), floor_hits=("floor_hit", "sum"),
                                           zero_targets=("y", lambda s: int((s <= EPS).sum()))).reset_index()
    out = ctx.dst("E9_volatility", ctx.profile, "analysis", "x").parent
    write(sup, out / "scoring_support.csv")
    # common-support panel comparison vs HAR-RV per year (cross-asset mean per origin, block bootstrap)
    rows = []
    for year, g in f.groupby("year"):
        ok = g[g["qlike_ok"]]
        n_models = ok["model"].nunique()
        cnt = ok.groupby(["series", "cutoff"])["model"].nunique()
        common = cnt[cnt == n_models].index
        W = ok.set_index(["series", "cutoff"]).loc[lambda d: d.index.isin(common)]
        for loss in ("sq", "qlike"):
            P = W.pivot_table(index=["series", "cutoff"], columns="model", values=loss).groupby(level="cutoff").mean()
            for m in P.columns:
                if m == "HAR-RV":
                    continue
                d = (P[m] - P["HAR-RV"]).sort_index().to_numpy()
                mean, lo, hi, n = block_bootstrap_mean(d, 5)
                rows.append({"year": year, "loss": loss, "model": m, "mean_minus_HAR": mean, "lo95": lo, "hi95": hi,
                             "rel_pct": 100 * mean / P["HAR-RV"].mean(), "n_origins_common": n,
                             "n_series_origins_common": len(common)})
    write(pd.DataFrame(rows), out / "vs_har_common_support.csv")
    return {"data_sha256": PV.sha256_file(real), "tickers": tickers, "synthetic_fallback_detected": bool(synthetic),
            "share_targets_on_sp500_calendar": float(on_cal), "share_targets_match_recomputed_absret": float(match),
            "nonpositive_prices": nonpos_prices, "historical_manifest_args": man.get("args"),
            "target": "absolute fractional daily close-to-close return |P_t/P_{t-1} - 1|, own calendar, then aligned",
            "har": "HAR-type OLS of |r| on lag-1, 5- and 22-observation means, refitted as implemented",
            "floor_hits_total": int(sup["floor_hits"].sum()),
            "qlike_excluded_total": int((sup["rmse_support"] - sup["qlike_support"]).sum())}
