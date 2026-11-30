"""E10 GIFT-Eval: configuration universe and support audit; generic-checkpoint comparison kept separate
from the matched TiRex-2-gifteval-zs official-recipe reproduction (plan 4.3, A9)."""

from __future__ import annotations

import glob
import json

import numpy as np
import pandas as pd

from .common import ROOT, Ctx, PV, write

M, C = "eval_metrics/MASE[0.5]", "eval_metrics/mean_weighted_sum_quantile_loss"


def ratios(a: pd.Series, b: pd.Series) -> dict:
    a, b = a.align(b, join="inner")
    ok = np.isfinite(a) & np.isfinite(b) & (b > 0)
    r = (a[ok] / b[ok])
    if not len(r):
        return {"n_matched": 0}
    return {"n_matched": int(len(r)), "median_ratio": float(r.median()),
            "geo_mean_ratio": float(np.exp(np.log(r.clip(1e-6)).mean())),
            "share_within_1pct": float((np.abs(r - 1) < 0.01).mean()),
            "share_within_5pct": float((np.abs(r - 1) < 0.05).mean())}


def run(ctx: Ctx, cfg: dict) -> dict:
    off_dir = ROOT / "data" / "gift_results"
    snapshot = {f.split("/")[-1]: PV.sha256_file(f) for f in sorted(glob.glob(str(off_dir / "*.csv")))}
    sn = pd.read_csv(off_dir / "Seasonal_Naive.csv").set_index("dataset")
    universe = sorted(sn.index)
    ours = pd.read_csv(ctx.src("E10_gift_eval", ctx.profile, "our_results.csv"))
    ctx.inputs_used.append({"artifact": str(ctx.src("E10_gift_eval", ctx.profile, "our_results.csv"))})
    cov = []
    for m, g in ours.groupby("model"):
        done = set(g.loc[np.isfinite(g[M]), "dataset"])
        cov.append({"model": m, "universe": len(universe), "completed": len(done & set(universe)),
                    "missing": ";".join(sorted(set(universe) - done)), "included_in_legacy_leaderboard":
                    len(done & set(universe)) == len(universe)})
    cov = pd.DataFrame(cov)
    rows = []
    off_tirex = pd.read_csv(off_dir / "TiRex-2-Zeroshot.csv").set_index("dataset")
    gen = ours[ours["model"] == "TiRex-2"].set_index("dataset")
    for metric, col in (("MASE", M), ("CRPS", C)):
        rows.append({"comparison": "generic NX-AI/TiRex-2, local exporter (multivariate kept, 32,768 cap, median "
                                   "rollout) vs official TiRex-2-Zeroshot", "metric": metric,
                     **ratios(gen[col], off_tirex[col])})
    sn_local = ours[ours["model"] == "SeasonalNaive"].set_index("dataset")
    for metric, col in (("MASE", M), ("CRPS", C)):
        rows.append({"comparison": "local Seasonal Naive vs official Seasonal_Naive", "metric": metric,
                     **ratios(sn_local[col], sn[col])})
    mroot = ctx.out / "E10_gift_eval" / ctx.profile / "tirex2_matched"
    matched_dir = []
    if (mroot / "identity.json").exists():   # the run whose identity is current (fingerprinted rows)
        fpm = json.loads((mroot / "identity.json").read_text())["fingerprint"]
        matched_dir = [str(mroot / f"rows_{fpm}")]
    res = {"universe": len(universe), "official_snapshot_sha256": snapshot}
    if matched_dir:
        mrows = [json.loads(open(f).read()) for f in sorted(glob.glob(matched_dir[-1] + "/*.json"))]
        mt = pd.DataFrame(mrows)
        ok = mt[mt["status"] == "ok"].set_index("dataset")
        failed = mt[mt["status"] != "ok"]
        for metric, col in (("MASE", M), ("CRPS", C)):
            rows.append({"comparison": "matched: NX-AI/TiRex-2-gifteval-zs @c94872d, official recipe tirex-2@e45ec10,"
                                       " univariate eval vs official TiRex-2-Zeroshot", "metric": metric,
                         **ratios(ok[col], off_tirex[col])})
        write(mt.drop(columns=["traceback"], errors="ignore"), ctx.dst("E10_gift_eval", ctx.profile, "analysis",
                                                                       "tirex2_matched_rows.csv"))
        ident = json.loads((ctx.out / "E10_gift_eval" / ctx.profile / "tirex2_matched" / "identity.json").read_text())
        res.update({"matched_identity": {k: ident[k] for k in ("model", "resolved_commit", "eval_mode", "fingerprint")},
                    "matched_completed": int(len(ok)), "matched_failed": failed["dataset"].tolist(),
                    "matched_missing": sorted(set(universe) - set(mt["dataset"]))})
        # per-config discrepancies > 1 %
        a, b = ok[M].align(off_tirex[M], join="inner")
        disc = (a / b - 1).abs().sort_values(ascending=False)
        write(disc[disc > 0.01].rename("abs_rel_diff_MASE").reset_index(),
              ctx.dst("E10_gift_eval", ctx.profile, "analysis", "tirex2_matched_discrepancies.csv"))
    fid = pd.DataFrame(rows)
    write(fid, ctx.dst("E10_gift_eval", ctx.profile, "analysis", "reproduction_fidelity_revised.csv"))
    write(cov, ctx.dst("E10_gift_eval", ctx.profile, "analysis", "support_audit.csv"))
    prev = ctx.rep("benchmark_fidelity.csv")
    old = pd.read_csv(prev) if prev.exists() else pd.DataFrame()
    if len(old):  # keep only the fev rows (written by fev.py); drop GIFT rows from earlier runs
        old = old[old["model"].notna()].assign(benchmark="fev-bench")
    allfid = pd.concat([old, fid.assign(benchmark="GIFT-Eval")], ignore_index=True)
    write(allfid, prev)
    cache = ROOT / "data" / "gift_eval_cache"
    res.update({"coverage": cov.drop(columns=["missing"]).to_dict("records"), "fidelity": fid.to_dict("records"),
                "input_cache_files": len(list(cache.glob("*.pkl"))),
                "input_cache_note": "legacy exporter cache (unversioned); the matched run does not use it"})
    return res
