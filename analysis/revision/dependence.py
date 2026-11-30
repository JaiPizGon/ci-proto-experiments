"""DM / MCS with lags in origin units, common support and block-length sensitivity (plan 3.5, A5)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import Q, Ctx, S, crps9, overlap_lag, write

REF = "ci-proto"
SPACING = {"daily": 1, "DE": 24, "GB": 24, "ES": 24, "E2": 1, "E9": 1}   # origin spacing in target steps


def _origin_losses_generic(f: pd.DataFrame, block: str, phase_col: str) -> pd.DataFrame:
    y = f["y"].to_numpy(float)
    q = f[Q].to_numpy(float)
    e = y - f["q0.5"].to_numpy(float)
    f = f.assign(MAE=np.abs(e), CRPS=crps9(y, q), block=block, phase=f[phase_col].astype(str), policy="selected",
                 okrow=(f["status"] == "ok") & np.isfinite(y) & np.isfinite(q).all(axis=1))
    g = f.groupby(["block", "phase", "policy", "model", "horizon_cfg", "series", "cutoff"])
    return g.agg(MAE=("MAE", "mean"), CRPS=("CRPS", "mean"), ok=("okrow", "all")).reset_index()


def losses(ctx: Ctx) -> pd.DataFrame:
    L = pd.read_parquet(ctx.out / "E3_electricity_prices" / ctx.profile / "analysis" / "origin_losses.parquet")
    L = L[L["policy"] == "selected"].assign(ok=lambda d: d["ok"] & (d["n_finite"] == d["n_steps"]))
    p = ctx.load(ctx.src("E2_leakage_control", ctx.profile, "prospective_forecasts"))
    f9 = ctx.load(ctx.src("E9_volatility", ctx.profile, "forecasts")).assign(horizon_cfg=1)
    return pd.concat([L[["block", "phase", "policy", "model", "horizon_cfg", "series", "cutoff", "MAE", "CRPS", "ok"]],
                      _origin_losses_generic(p, "E2", "window"), _origin_losses_generic(f9, "E9", "year")],
                     ignore_index=True)


def run(ctx: Ctx, cfg: dict) -> dict:
    L = losses(ctx)
    dm_rows, mcs_rows = [], []
    for (block, phase, h), g in L.groupby(["block", "phase", "horizon_cfg"]):
        h = int(h)
        spacing = SPACING[block]
        ov = overlap_lag(h, spacing)
        g = g[g["ok"]]
        models = sorted(g["model"].unique())
        cnt = g.groupby(["series", "cutoff"])["model"].nunique()
        common = cnt[cnt == len(models)].index
        for loss in ("MAE", "CRPS"):
            W = g.pivot_table(index=["series", "cutoff"], columns="model", values=loss).loc[lambda d: d.index.isin(common)]
            n_orig = W.index.get_level_values("cutoff").nunique()
            lags = sorted({0, ov, 2 * ov + 1, max(1, int(round(n_orig ** (1 / 3))))})
            # ---- DM per series (ref vs comparator), Holm across series within (comparator, lag)
            if REF in W:
                for comp in [m for m in models if m != REF]:
                    for lag in lags:
                        ps, stats = [], []
                        for _, s in W.groupby(level="series"):
                            s = s.sort_index(level="cutoff")
                            r = S.diebold_mariano(s[REF].to_numpy(), s[comp].to_numpy(), max(1, ov + 1),
                                                  loss=lambda x: x, lag=lag, hln=ov > 0)
                            ps.append(r.p_less)
                            stats.append(r.statistic)
                        ps = np.asarray(ps, float)
                        pw = np.asarray([1 - p if np.isfinite(p) else np.nan for p in ps])
                        dm_rows.append({"block": block, "phase": phase, "H": h, "loss": loss, "comparator": comp,
                                        "lag_origins": lag, "is_primary_lag": lag == ov, "overlap_lag": ov,
                                        "n_series": len(ps), "n_origins": n_orig,
                                        "share_ref_better_holm": float(np.nanmean(S.holm(ps) < 0.05)),
                                        "share_ref_worse_holm": float(np.nanmean(S.holm(pw) < 0.05)),
                                        "n_untestable": int((~np.isfinite(ps)).sum())})
            # ---- MCS on the panel-mean loss per origin, common support, block-length sensitivity
            P = W.groupby(level="cutoff").mean().sort_index()
            if len(P) < 30:
                mcs_rows.append({"block": block, "phase": phase, "H": h, "loss": loss, "block_len": np.nan,
                                 "note": f"only {len(P)} origins (< 30): MCS not run"})
                continue
            base = max(1, int(round(len(P) ** (1 / 3))))
            primary = max(ov + 1, base)
            for bl in sorted({ov + 1, base, 2 * base, primary}):
                res = S.model_confidence_set(P.to_numpy(), list(P.columns), alpha=0.10, reps=1000, block=bl)
                for m in P.columns:
                    mcs_rows.append({"block": block, "phase": phase, "H": h, "loss": loss, "block_len": bl,
                                     "is_primary_block": bl == primary, "model": m, "in_MCS90": m in res.included,
                                     "mcs_p": res.pvalues.get(m), "n_origins": len(P), "n_models": P.shape[1]})
    dm = pd.DataFrame(dm_rows)
    mcs = pd.DataFrame(mcs_rows)
    out = ctx.dst("dependence", ctx.profile, "x").parent
    write(dm, out / "dm_lag_sensitivity.csv")
    write(mcs, out / "mcs_block_sensitivity.csv")
    # compact summary: does the conclusion change with the dependence choice?
    summ = []
    if not dm.empty:
        for k, g in dm.groupby(["block", "phase", "H", "loss", "comparator"]):
            summ.append({"kind": "DM", "block": k[0], "phase": k[1], "H": k[2], "loss": k[3], "what": k[4],
                         "primary": g.loc[g["is_primary_lag"], "share_ref_better_holm"].mean(),
                         "min_over_choices": g["share_ref_better_holm"].min(),
                         "max_over_choices": g["share_ref_better_holm"].max(), "choices": ",".join(map(str, g["lag_origins"]))})
    m2 = mcs.dropna(subset=["model"]) if "model" in mcs else pd.DataFrame()
    for k, g in m2.groupby(["block", "phase", "H", "loss", "model"]):
        summ.append({"kind": "MCS", "block": k[0], "phase": k[1], "H": k[2], "loss": k[3], "what": k[4],
                     "primary": float(g.loc[g["is_primary_block"], "in_MCS90"].mean()),
                     "min_over_choices": float(g["in_MCS90"].min()), "max_over_choices": float(g["in_MCS90"].max()),
                     "choices": ",".join(map(str, g["block_len"].astype(int)))})
    sm = pd.DataFrame(summ)
    write(sm, ctx.rep("dependence_sensitivity.csv"))
    unstable = sm[(sm["kind"] == "MCS") & (sm["min_over_choices"] != sm["max_over_choices"])] if len(sm) else sm
    return {"dm_rows": len(dm), "mcs_rows": len(mcs), "mcs_unstable_memberships": int(len(unstable)),
            "mcs_not_run": mcs.loc[mcs.get("note", pd.Series(dtype=str)).notna(), ["block", "phase", "H", "loss"]]
            .to_dict("records") if "note" in mcs else []}
