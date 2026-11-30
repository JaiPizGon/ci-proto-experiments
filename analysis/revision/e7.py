"""E7 ablations / missingness: canonical pairing, panel paired effects, achieved mask rates (plan 3.2, 5.2, A2)."""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .common import ROOT, Ctx, S, block_bootstrap_mean, block_signflip_p, write

BLOCK = 3          # origins per bootstrap block (72 h hourly, 3 weeks daily)
METRICS = ("SQL", "MASE")


def canonical(table: pd.DataFrame) -> pd.DataFrame:
    """Separate base model, study, variant and declared reference before any grouping."""
    t = table.copy()
    t["display_model"] = t["model"]
    t["base_model"] = np.where(t["study"].isin(["tta", "mode"]), "ci-proto", t["model"])
    t["base_model"] = t["base_model"].str.replace(r"\[.*\]$", "", regex=True)
    ref = pd.Series(index=t.index, dtype=object)
    ref[t["study"] == "tta"] = "default"
    ref[t["study"] == "mode"] = "ci-proto-joint"
    miss = t["study"] == "missing"
    ref[miss] = t.loc[miss, "variant"].str.replace(r"@.*$", "@0.0", regex=True)
    t["reference_variant"] = ref
    return t


def expected_contrasts(t: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Every planned (study, dataset, base_model, variant) contrast, whether or not rows exist."""
    e7 = cfg["experiments"]["E7_ablations_robustness"]
    datasets = sorted(t["dataset"].unique())
    rows = []
    tta_variants = sorted(v for v in t.loc[t["study"] == "tta", "variant"].unique() if v != "default")
    for d in datasets:
        rows += [{"study": "tta", "dataset": d, "base_model": "ci-proto", "variant": v, "reference_variant": "default"}
                 for v in tta_variants]
        rows += [{"study": "mode", "dataset": d, "base_model": "ci-proto", "variant": v,
                  "reference_variant": "ci-proto-joint"} for v in ("ci-proto-cohort", "ci-proto-indep")]
        for m in sorted(t.loc[t["study"] == "missing", "base_model"].unique()):
            for pat in e7["missing_data"]["patterns"]:
                for r in e7["missing_data"]["rates"]:
                    if r > 0:
                        rows.append({"study": "missing", "dataset": d, "base_model": m, "variant": f"{pat}@{r}",
                                     "reference_variant": f"{pat}@0.0"})
    return pd.DataFrame(rows)


def paired(t: pd.DataFrame, exp: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    key = ["series", "cutoff"]
    out, audit = [], []
    groups = {k: g for k, g in t.groupby(["study", "dataset", "base_model", "variant"])}
    for r in exp.itertuples(index=False):
        rec = r._asdict()
        g_var = groups.get((r.study, r.dataset, r.base_model, r.variant))
        g_ref = groups.get((r.study, r.dataset, r.base_model, r.reference_variant))
        why = None
        if g_ref is None:
            why = "reference rows absent"
        elif g_var is None:
            why = "variant rows absent"
        if why is None:
            dup_v, dup_r = int(g_var.duplicated(key).sum()), int(g_ref.duplicated(key).sum())
            j = g_var.set_index(key)[list(METRICS) + ["status"]].join(
                g_ref.set_index(key)[list(METRICS) + ["status"]], lsuffix="_v", rsuffix="_r", how="outer")
            ok = (j["status_v"] == "ok") & (j["status_r"] == "ok")
            audit.append({**rec, "rows_variant": len(g_var), "rows_reference": len(g_ref), "dup_variant": dup_v,
                          "dup_reference": dup_r, "matched_pairs": int(ok.sum()),
                          "unmatched": int(len(j) - ok.sum())})
            # both sides must be scored on the same targets (Ember was re-downloaded on 2026-11-26, mid-E7)
            tv, tr = (g[~g.duplicated(key)].set_index(key) for g in (g_var, g_ref))
            shift = (tv["abs_sum"] - tr["abs_sum"].reindex(tv.index)).abs()
            if dup_v or dup_r:
                why = "duplicate pairing keys"
            elif (shift > 1e-6).any():
                why = f"data vintage mismatch: targets differ in {int((shift > 1e-6).sum())} of {len(shift)} windows"
            elif ok.sum() < 3:
                why = f"only {int(ok.sum())} valid pairs"
        else:
            audit.append({**rec, "matched_pairs": 0, "untestable_reason": why})
        if why is not None:
            for m in METRICS:
                out.append({**rec, "metric": m, "testable": False, "untestable_reason": why})
            continue
        j = j[ok]
        for m in METRICS:
            d = (j[f"{m}_v"] - j[f"{m}_r"]).groupby(level="cutoff").mean().sort_index()  # panel effect per origin
            mean, lo, hi, n = block_bootstrap_mean(d.to_numpy(), BLOCK)
            ref_mean = float(j[f"{m}_r"].mean())
            out.append({**rec, "metric": m, "testable": True, "n_pairs": int(len(j)), "n_origins": n,
                        "n_series": int(j.index.get_level_values("series").nunique()),
                        "mean_ref": ref_mean, "mean_variant": float(j[f"{m}_v"].mean()),
                        "effect": mean, "effect_lo95": lo, "effect_hi95": hi,
                        "rel_change_pct": 100 * mean / ref_mean if ref_mean else np.nan,
                        "p_block_signflip": block_signflip_p(d.to_numpy(), BLOCK),
                        "p_wilcoxon_rows_legacy": S.wilcoxon_pair(j[f"{m}_v"].to_numpy(), j[f"{m}_r"].to_numpy()),
                        "block_origins": BLOCK})
    res = pd.DataFrame(out)
    if "untestable_reason" not in res:
        res["untestable_reason"] = ""
    res["untestable_reason"] = res["untestable_reason"].fillna("")
    res["family"] = np.where(res["study"] == "missing", "missing|" + res["base_model"] + "|" + res["metric"],
                             res["study"] + "|ci-proto|" + res["metric"])
    res["p_holm"] = np.nan
    for _, idx in res[res["testable"]].groupby("family").groups.items():
        res.loc[idx, "p_holm"] = S.holm(res.loc[idx, "p_block_signflip"].to_numpy())
    return res, pd.DataFrame(audit)


def achieved_rates(cfg: dict) -> pd.DataFrame:
    """Recompute the injected masks (inject_missing, seed=3, block=season) on the exact inputs and
    report the achieved additional-missing fraction among originally observed values, over the full
    passed history and inside the last 2,048 / 16,384 steps (inputs truncated by some models)."""
    import sys

    sys.path.insert(0, str(ROOT / "experiments"))
    from e07_ablations import evaluation_sets, horizon_for

    from ciexp import protocols as P

    e7 = cfg["experiments"]["E7_ablations_robustness"]
    args = SimpleNamespace(quick=False, data_dir=str(ROOT / "data"), profile="full", _exp="", _cfg=cfg)
    rows = []
    for ds in evaluation_sets(args):
        h = horizon_for(ds)
        T = ds.values.shape[1]
        origins = P.rolling_origins(T, h, n_windows=20, step=h)
        for pat in e7["missing_data"]["patterns"]:
            for rate in e7["missing_data"]["rates"]:
                for o in origins[:: max(1, len(origins) // 5)]:   # 5 of the 20 origins (masks are origin-specific)
                    hist = ds.values[:, : o.cutoff]
                    shape_rows = hist if hist.shape[0] > 1 else hist[:1]
                    masked = P.inject_missing(shape_rows, rate, pattern=pat, block=ds.season, seed=3)
                    obs = np.isfinite(shape_rows)
                    new = obs & ~np.isfinite(masked)
                    rec = {"dataset": ds.name, "pattern": pat, "nominal_rate": rate, "cutoff": o.cutoff,
                           "preexisting_missing": float(1 - obs.mean()),
                           "achieved_full": float(new.sum() / max(1, obs.sum()))}
                    for w in (2048, 16384):
                        ob, nw = obs[:, -w:], new[:, -w:]
                        rec[f"achieved_last{w}"] = float(nw.sum() / max(1, ob.sum()))
                    rows.append(rec)
    t = pd.DataFrame(rows)
    return t.groupby(["dataset", "pattern", "nominal_rate"]).agg(
        preexisting_missing=("preexisting_missing", "mean"), achieved_full=("achieved_full", "mean"),
        achieved_last2048=("achieved_last2048", "mean"), achieved_last16384=("achieved_last16384", "mean"),
        n_origins_checked=("cutoff", "size")).reset_index()


def run(ctx: Ctx, cfg: dict) -> dict:
    table = ctx.load(ctx.src("E7_ablations_robustness", ctx.profile, "metrics"))
    t = canonical(table)
    exp = expected_contrasts(t, cfg)
    res, audit = paired(t, exp)
    write(res, ctx.dst("E7_ablations_robustness", ctx.profile, "analysis", "paired_tests_revised.csv"))
    write(audit, ctx.rep("e7_pairing_audit.csv"))
    rates = achieved_rates(cfg)
    write(rates, ctx.dst("E7_ablations_robustness", ctx.profile, "analysis", "achieved_mask_rates.csv"))
    # legacy reproduction: the audited function on the same table (expected: tta/mode produce nothing)
    import sys

    sys.path.insert(0, str(ROOT / "experiments"))
    from e07_ablations import paired_tests as legacy

    old = legacy(table)
    n_exp = len(exp) * len(METRICS)
    ctl = controls(ctx)
    return {**ctl, "expected_comparisons": n_exp, "testable": int(res["testable"].sum()),
            "untestable": int((~res["testable"]).sum()),
            "untestable_reasons": res.loc[~res["testable"], "untestable_reason"].value_counts().to_dict(),
            "legacy_rows_by_study": old["study"].value_counts().to_dict() if len(old) else {},
            "holm_families": sorted(res["family"].unique().tolist())}


def controls(ctx: Ctx) -> dict:
    """Optional/new: tta switches re-referenced to the no-op patched bundle; categorical activation."""
    res = {}
    out = ctx.dst("E7_ablations_robustness", ctx.profile, "analysis", "x").parent
    f = ctx.out / "E7_ablations_robustness" / ctx.profile / "reference_controls.parquet"
    if f.exists():
        ctl = pd.read_parquet(f)
        hist = ctx.load(ctx.src("E7_ablations_robustness", ctx.profile, "metrics"))
        tta = pd.concat([hist[hist["study"] == "tta"], ctl], ignore_index=True)
        t = canonical(tta)
        variants = sorted(v for v in t["variant"].unique() if v not in ("null_patch",))
        exp = pd.DataFrame([{"study": "tta", "dataset": d, "base_model": "ci-proto", "variant": v,
                             "reference_variant": "null_patch"} for d in sorted(t["dataset"].unique()) for v in variants])
        r, _ = paired(t, exp)
        write(r, out / "tta_vs_null_patch.csv")
        res["null_patch_contrasts"] = int(r["testable"].sum())
        res["loading_path_effect_SQL_pct"] = r[(r["variant"] == "default") & (r["metric"] == "SQL")] \
            .set_index("dataset")["rel_change_pct"].round(3).to_dict()
        res["default_rerun_vs_null_SQL_pct"] = r[(r["variant"] == "default_rerun") & (r["metric"] == "SQL")] \
            .set_index("dataset")["rel_change_pct"].round(3).to_dict()
        # Ember, same data vintage on both sides. New vintage: the default rerun. Independent vs joint: the new
        # vintage has no joint run, so the old-vintage default (univariate, as independent) stands in.
        ember = t[t["dataset"] == "ember_daily"]
        exp = pd.DataFrame([{"study": "tta", "dataset": "ember_daily", "base_model": "ci-proto", "variant": v,
                             "reference_variant": "default_rerun"} for v in variants
                            if v not in ("default", "default_rerun")])
        new, _ = paired(ember, exp)
        mode = canonical(hist[(hist["study"].isin(["tta", "mode"])) & (hist["dataset"] == "ember_daily")]).assign(study="mode")
        old, _ = paired(mode, pd.DataFrame([{"study": "mode", "dataset": "ember_daily", "base_model": "ci-proto",
                                             "variant": "default", "reference_variant": "ci-proto-joint"}]))
        both = pd.concat([new[new["testable"]].assign(vintage="2026-11-26 download"),
                          old.assign(vintage="2026-11-15 download")], ignore_index=True)
        write(both, out / "ember_vintage_matched.csv")
        write(both, ctx.rep("e7_ember_vintage_matched.csv"))
        res["ember_vintage_matched"] = both[both["metric"] == "SQL"][["variant", "reference_variant", "rel_change_pct"]] \
            .round(3).to_dict("records")
    f = ctx.out / "E7_ablations_robustness" / ctx.profile / "categorical_activation.parquet"
    if f.exists():
        c = canonical(pd.read_parquet(f).assign(study="tta"))
        exp = pd.DataFrame([{"study": "tta", "dataset": c["dataset"].iloc[0], "base_model": "ci-proto", "variant": v,
                             "reference_variant": "cat_default"} for v in ("cat_noenc", "numeric")])
        r, _ = paired(c, exp)
        write(r, out / "categorical_activation_tests.csv")
        res["categorical"] = r[r["metric"] == "SQL"][["variant", "rel_change_pct", "effect_lo95", "effect_hi95",
                                                      "p_block_signflip", "p_holm"]].round(4).to_dict("records")
    return res
