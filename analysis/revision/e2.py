"""E2A synthetic suite: identity audit, finite-bank estimand, seed-bundle uncertainty (plan 3.1, A1)."""

from __future__ import annotations

import hashlib
import itertools

import numpy as np
import pandas as pd

from .common import ROOT, Ctx, S, block_signflip_p, write  # noqa: F401

CLIP = (0.01, 100.0)
BASE = "SeasonalNaive"
REF = "ci-proto"


def identity_audit(cfg_syn: dict) -> pd.DataFrame:
    """Regenerate every configured series and hash its values (no model is run)."""
    from ciexp import data as D

    rows = []
    for seed in cfg_syn["seeds"]:
        sets = [D.synthetic_suite(length=cfg_syn["length"], seed=seed)] + \
            D.synthetic_bank(cfg_syn.get("n_per_family", 10), cfg_syn["length"], seed)
        for ds in sets:
            for i, sid in enumerate(ds.ids):
                v = np.ascontiguousarray(ds.values[i], dtype=np.float64)
                rows.append({"family": ds.name, "series": sid, "seed": seed,
                             "stratum": sid if ds.name == "synthetic_suite" else ds.name,
                             "values_sha256": hashlib.sha256(v.tobytes()).hexdigest()[:20]})
    t = pd.DataFrame(rows)
    t["n_identical_inputs"] = t.groupby("values_sha256")["seed"].transform("size")
    t["shared_trajectory"] = t["n_identical_inputs"] > 1
    return t


def cell_table(met: pd.DataFrame, metric: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """[cell x model] origin-averaged losses and a [cell x model] failure mask."""
    key = ["family", "series", "seed", "horizon_cfg"]
    m = met.assign(bad=(met["status"] != "ok") | ~np.isfinite(met[metric]))
    loss = m.pivot_table(index=key, columns="model", values=metric, aggfunc="mean")
    bad = m.pivot_table(index=key, columns="model", values="bad", aggfunc="max").astype(bool)
    n = m.pivot_table(index=key, columns="model", values=metric, aggfunc="size")
    return loss, bad | (n != n.max().max())


def log_ratios(loss: pd.DataFrame, bad: pd.DataFrame, policy: str) -> tuple[pd.DataFrame, dict]:
    """Clipped log(model / SeasonalNaive) per cell under a failure policy."""
    base = loss[BASE]
    if bad[BASE].any():
        raise ValueError(f"{int(bad[BASE].sum())} Seasonal Naive cells failed: fallback undefined")
    L = loss.copy()
    if policy == "fallback":
        for m in L.columns:
            L.loc[bad[m], m] = base[bad[m]]
        keep = pd.Series(True, index=L.index)
    elif policy == "common":
        keep = ~bad.any(axis=1)
    else:
        raise ValueError(policy)
    raw = L[keep].div(base[keep], axis=0)
    clipped = {m: int(((raw[m] < CLIP[0]) | (raw[m] > CLIP[1])).sum()) for m in raw.columns}
    return np.log(raw.clip(*CLIP)), {"n_cells": int(keep.sum()), "clipped": clipped,
                                     "failed_cells": {m: int(bad[m].sum()) for m in bad.columns}}


def weights(idx: pd.MultiIndex, audit: pd.DataFrame, scheme: str) -> pd.Series:
    """Cell weights. primary: horizons equal within case, 148 cases equal within seed, seeds equal
    (equal weight per configured cell). family: each canonical process and bank family equal.
    trajectory: each unique input trajectory equal (shared trajectories counted once)."""
    df = idx.to_frame(index=False)
    df = df.merge(audit[["family", "series", "seed", "stratum", "values_sha256"]], on=["family", "series", "seed"],
                  how="left")
    if scheme == "primary":
        w = df.groupby("seed")["seed"].transform(lambda s: 1.0 / len(s))
    elif scheme == "family":
        w = df.groupby("stratum")["stratum"].transform(lambda s: 1.0 / len(s))
    elif scheme == "trajectory":
        w = df.groupby(["values_sha256", "horizon_cfg"])["seed"].transform(lambda s: 1.0 / len(s))
    else:
        raise ValueError(scheme)
    return pd.Series((w / w.sum()).to_numpy(), index=idx)


def skill(lr: pd.DataFrame, w: pd.Series) -> pd.Series:
    return 1 - np.exp(lr.mul(w, axis=0).sum() / w.sum())


def seed_bundles(lr: pd.DataFrame, audit: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Split cells into per-seed bundles and the fixed shared-trajectory component (Lorenz)."""
    df = lr.index.to_frame(index=False).merge(audit[["family", "series", "seed", "shared_trajectory"]],
                                              on=["family", "series", "seed"], how="left")
    shared = df["shared_trajectory"].to_numpy()
    fixed = lr[shared].groupby(level=["family", "series", "horizon_cfg"]).mean()   # one value per horizon
    n_shared_per_seed = int(shared.sum() / lr.index.get_level_values("seed").nunique())
    bundles = {s: lr[(~shared) & (lr.index.get_level_values("seed") == s)] for s in sorted(set(df["seed"]))}
    return bundles, fixed.assign(_weight=n_shared_per_seed / max(1, len(fixed)))


def bundle_stat(bundles: dict, fixed: pd.DataFrame, seeds: list[int], models: list[str]) -> pd.Series:
    """Primary-weight mean log ratio for a multiset of seeds (fixed component weighted as configured)."""
    parts, wts = [], []
    for s in seeds:
        b = bundles[s][models]
        parts.append(b.to_numpy())
        wts.append(np.ones(len(b)))
    w_fixed = fixed["_weight"].to_numpy() * len(seeds)
    X = np.vstack(parts + [fixed[models].to_numpy()])
    W = np.concatenate(wts + [w_fixed])
    return pd.Series((X * W[:, None]).sum(0) / W.sum(), index=models)


def run(ctx: Ctx, cfg: dict) -> dict:
    syn = cfg["experiments"]["E2_leakage_control"]["synthetic_suite"]
    met = ctx.load(ctx.src("E2_leakage_control", ctx.profile, "metrics"),
                   columns=["model", "family", "series", "seed", "horizon_cfg", "cutoff", "SQL", "MASE", "status"])
    audit = identity_audit(syn)
    write(audit, ctx.rep("e2_identity_audit.csv"))
    nominal = audit[["family", "series", "seed"]].drop_duplicates()
    n_ids, n_cells = len(nominal), len(nominal) * len(syn["horizons"])
    old_key = met[["family", "series", "horizon_cfg"]].drop_duplicates().shape[0]
    checks = {"nominal_ids": n_ids, "nominal_cells": n_cells, "old_publication_rows": old_key,
              "expected_rows": n_cells * syn["n_windows"] * met["model"].nunique(), "rows": len(met),
              "duplicate_keys": int(met.duplicated(["model", "family", "series", "seed", "horizon_cfg", "cutoff"]).sum()),
              "shared_trajectory_ids": audit.loc[audit["shared_trajectory"], ["family", "series"]].drop_duplicates()
              .apply("/".join, axis=1).tolist()}
    if n_ids != 740 or n_cells != 1480 or checks["duplicate_keys"]:
        raise AssertionError(f"E2 identity check failed: {checks}")
    out_rows, eff_rows, lb_rows = [], [], []
    for metric in ("SQL", "MASE"):
        loss, bad = cell_table(met, metric)
        missing = set(map(tuple, nominal.merge(pd.DataFrame({"h": syn["horizons"]}), how="cross")
                          .to_numpy().tolist())) - set(loss.index)
        if missing:
            raise AssertionError(f"{len(missing)} configured E2 cells absent from metrics")
        models = [m for m in loss.columns if m != BASE]
        for policy in ("fallback", "common"):
            lr, info = log_ratios(loss, bad, policy)
            for scheme in ("primary", "family", "trajectory"):
                w = weights(lr.index, audit, scheme)
                sk = skill(lr[models], w)
                for m in models:
                    lb_rows.append({"metric": metric, "failure_policy": policy, "weighting": scheme, "model": m,
                                    "skill": sk[m], "n_cells": info["n_cells"], "failed_cells": info["failed_cells"][m],
                                    "clipped_cells": info["clipped"][m]})
            if policy != "fallback":
                continue
            # ---- seed-bundle uncertainty (exploratory), LOSO / LOFO stability, paired contrasts
            bundles, fixed = seed_bundles(lr, audit)
            seeds = sorted(bundles)
            point = bundle_stat(bundles, fixed, seeds, models)
            draws = [bundle_stat(bundles, fixed, list(c), models) for c in itertools.product(seeds, repeat=len(seeds))]
            D_ = pd.DataFrame(draws)   # exact enumeration of the 5^5 seed-bundle bootstrap
            loso = pd.DataFrame([bundle_stat(bundles, fixed, [s for s in seeds if s != k], models) for k in seeds])
            fam = lr.index.get_level_values("family")
            lofo = pd.DataFrame([lr[fam != f][models].mul(weights(lr[fam != f].index, audit, "primary"), axis=0).sum()
                                 for f in sorted(set(fam))])
            for m in models:
                eff_rows.append({
                    "metric": metric, "model": m, "estimand": "skill vs SeasonalNaive (primary weights, fallback)",
                    "skill": 1 - np.exp(point[m]),
                    "lo95_seed_bundle": 1 - np.exp(D_[m].quantile(0.975)), "hi95_seed_bundle": 1 - np.exp(D_[m].quantile(0.025)),
                    "loso_min": 1 - np.exp(loso[m].max()), "loso_max": 1 - np.exp(loso[m].min()),
                    "lofo_min": 1 - np.exp(lofo[m].max()), "lofo_max": 1 - np.exp(lofo[m].min()),
                    "n_seed_bundles": len(seeds), "uncertainty_label": "exploratory, conditional on the configured bank"})
            if REF in models:
                per_seed = pd.DataFrame({s: bundle_stat(bundles, fixed, [s], models) for s in seeds}).T
                zero = pd.Series(0.0, index=D_.index)
                for comp in [m for m in models if m != REF] + [BASE]:   # 9 planned contrasts
                    pc = 0.0 if comp == BASE else point[comp]
                    d_point = point[REF] - pc                # mean log(ci-proto/comp) via SN ratios
                    d_draw = D_[REF] - (zero if comp == BASE else D_[comp])
                    d_seed = (per_seed[REF] - (0.0 if comp == BASE else per_seed[comp])).to_numpy()
                    out_rows.append({
                        "metric": metric, "reference": REF, "comparator": comp,
                        "rel_loss_ratio": float(np.exp(d_point)),
                        "rel_lo95": float(np.exp(d_draw.quantile(0.025))), "rel_hi95": float(np.exp(d_draw.quantile(0.975))),
                        "seeds_ref_better": int((d_seed < 0).sum()), "n_seeds": len(seeds),
                        "p_signflip_seeds": block_signflip_p(d_seed, 1, reps=20000) if len(seeds) > 1 else np.nan,
                        "min_attainable_p": 2 / 2 ** len(seeds),
                        "family": "SQL primary: 9 ci-proto contrasts (Holm)" if metric == "SQL" else "MASE secondary"})
            # descriptive ranks on common-success cells (no Nemenyi CD: rows are not independent blocks)
            ok = ~bad.any(axis=1)
            ranks = loss[ok].rank(axis=1).mean()
            for m in loss.columns:
                lb_rows.append({"metric": metric, "failure_policy": "common", "weighting": "descriptive_rank",
                                "model": m, "skill": np.nan, "avg_rank": ranks[m], "n_cells": int(ok.sum())})
    eff = pd.DataFrame(out_rows)
    if not eff.empty:
        sql = eff["metric"] == "SQL"
        eff.loc[sql, "p_holm"] = S.holm(eff.loc[sql, "p_signflip_seeds"].to_numpy())
    write(eff, ctx.rep("e2_effects.csv"))
    write(pd.DataFrame(eff_rows), ctx.dst("E2_leakage_control", ctx.profile, "analysis", "skill_uncertainty.csv"))
    lb = pd.DataFrame(lb_rows)
    write(lb, ctx.dst("E2_leakage_control", ctx.profile, "analysis", "leaderboard_revised.csv"))
    # per-family table (primary weights within family) for the heatmap
    loss, bad = cell_table(met, "SQL")
    lr, _ = log_ratios(loss, bad, "fallback")
    fam = (1 - np.exp(lr.groupby(level="family").mean())).drop(columns=[BASE])
    write(fam.reset_index(), ctx.dst("E2_leakage_control", ctx.profile, "analysis", "skill_by_family_SQL.csv"))
    # legacy construction (for before/after): the defective (family, series, horizon) key
    old = met.assign(task=met["family"] + "|" + met["series"] + "|" + met["horizon_cfg"].astype(str)) \
        .pivot_table(index="task", columns="model", values="SQL", aggfunc="mean")
    names = list(old.columns)
    E = S.fill_failures(old.to_numpy(), names.index(BASE))
    old_sk = pd.Series(S.skill_score(E, names.index(BASE)), index=names)
    prim = lb[(lb.metric == "SQL") & (lb.failure_policy == "fallback") & (lb.weighting == "primary")].set_index("model")
    ba = [{"experiment": "E2A", "quantity": f"SQL skill {m}", "old": float(old_sk[m]), "new": float(prim.loc[m, "skill"]),
           "explanation": "task key now includes seed (1,480 cells, not 1,416); primary finite-bank weights"}
          for m in prim.index]
    return {"checks": checks, "before_after": ba}
