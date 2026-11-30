"""E2A with 15 seed bundles (original seeds 0-4 + new seeds 5-14), reduced model set (optional strengthening)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import Ctx, S, block_signflip_p, write
from .e2 import BASE, REF, bundle_stat, cell_table, identity_audit, log_ratios, seed_bundles

MODELS = ["ci-proto", "TimesFM-3", "Chronos-2", "TiRex-2", "SeasonalNaive"]


def run(ctx: Ctx, cfg: dict) -> dict:
    extra = ctx.out / "E2_leakage_control_extra_seeds" / ctx.profile / "metrics"
    if not (extra.with_suffix(".parquet").exists() or extra.with_suffix(".csv.gz").exists()):
        return {"status": "extra seeds not run yet"}
    cols = ["model", "family", "series", "seed", "horizon_cfg", "cutoff", "SQL", "MASE", "status"]
    old = ctx.load(ctx.src("E2_leakage_control", ctx.profile, "metrics"), columns=cols)
    new = ctx.load(extra, columns=cols)
    met = pd.concat([old[old["model"].isin(MODELS)], new], ignore_index=True)
    if met.duplicated(["model", "family", "series", "seed", "horizon_cfg", "cutoff"]).any():
        raise AssertionError("duplicate E2 rows across releases")
    syn = cfg["experiments"]["E2_leakage_control"]["synthetic_suite"]
    seeds = sorted(met["seed"].unique())
    audit = identity_audit({**syn, "seeds": seeds})
    rows, eff = [], []
    rng = np.random.default_rng(0)
    for metric in ("SQL", "MASE"):
        loss, bad = cell_table(met, metric)
        lr, info = log_ratios(loss, bad, "fallback")
        models = [m for m in lr.columns if m != BASE]
        bundles, fixed = seed_bundles(lr, audit)
        point = bundle_stat(bundles, fixed, seeds, models)
        draws = pd.DataFrame([bundle_stat(bundles, fixed, list(rng.choice(seeds, len(seeds))), models)
                              for _ in range(3000)])
        per_seed = pd.DataFrame({s: bundle_stat(bundles, fixed, [s], models) for s in seeds}).T
        for m in models:
            rows.append({"metric": metric, "model": m, "skill": 1 - np.exp(point[m]),
                         "lo95": 1 - np.exp(draws[m].quantile(0.975)), "hi95": 1 - np.exp(draws[m].quantile(0.025)),
                         "n_seed_bundles": len(seeds), "failed_cells": info["failed_cells"][m]})
        for comp in [m for m in models if m != REF] + [BASE]:
            pc = 0.0 if comp == BASE else point[comp]
            d_seed = (per_seed[REF] - (0.0 if comp == BASE else per_seed[comp])).to_numpy()
            d_draw = draws[REF] - (0.0 if comp == BASE else draws[comp])
            eff.append({"metric": metric, "reference": REF, "comparator": comp,
                        "rel_loss_ratio": float(np.exp(point[REF] - pc)),
                        "rel_lo95": float(np.exp(d_draw.quantile(0.025))), "rel_hi95": float(np.exp(d_draw.quantile(0.975))),
                        "seeds_ref_better": int((d_seed < 0).sum()), "n_seeds": len(seeds),
                        "p_signflip_seeds": block_signflip_p(d_seed, 1, reps=50000),
                        "seed_subset": "original 0-4" if False else "all"})
    e = pd.DataFrame(eff)
    for metric in ("SQL", "MASE"):
        k = e["metric"] == metric
        e.loc[k, "p_holm"] = S.holm(e.loc[k, "p_signflip_seeds"].to_numpy())
    e["holm_family"] = np.where(e["metric"] == "SQL", "SQL primary: 4 ci-proto contrasts", "MASE secondary")
    # replication check: the new seeds alone
    new_only = met[met["seed"] >= 5]
    loss, bad = cell_table(new_only, "SQL")
    lr, _ = log_ratios(loss, bad, "fallback")
    sk_new = 1 - np.exp(lr.mean())
    out = ctx.dst("E2_leakage_control", ctx.profile, "analysis", "x").parent
    write(pd.DataFrame(rows), out / "skill_15seeds.csv")
    write(e, ctx.rep("e2_effects_15seeds.csv"))
    return {"seeds": [int(s) for s in seeds], "new_seed_skill_SQL": sk_new.round(4).to_dict(),
            "effects_SQL": e[e["metric"] == "SQL"][["comparator", "rel_loss_ratio", "seeds_ref_better",
                                                     "p_signflip_seeds", "p_holm"]].to_dict("records")}
