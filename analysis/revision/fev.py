"""E1 fev-bench: completed-task fidelity vs fallback-inclusive performance on the frozen 100-task universe;
LTSF fixed-lookback vs oracle best-on-test lookback (plan 3.6, A7)."""

from __future__ import annotations

import glob

import numpy as np
import pandas as pd

from .common import ROOT, Ctx, PV, write

NAME_MAP = {"ci-proto": "ci-proto", "Chronos-2": "Chronos-2", "TiRex-2": "TiRex-2", "TiRex": "TiRex",
            "TimesFM-2.5": "TimesFM-2.5", "TimesFM-3": "timesfm-3", "Moirai-2": "Moirai-2.0", "ci-proto[cohort]": "ci-proto"}


def run(ctx: Ctx, cfg: dict) -> dict:
    import fev

    off_files = sorted(glob.glob(str(ROOT / "data" / "fev_results" / "*.csv")))
    snapshot = {f.split("/")[-1]: PV.sha256_file(f) for f in off_files}
    off = pd.concat([pd.read_csv(f) for f in off_files], ignore_index=True)
    universe = sorted(off.loc[off["model_name"] == "Seasonal Naive", "task_name"].unique())
    if len(universe) != 100:
        raise AssertionError(f"frozen fev universe has {len(universe)} tasks, expected 100")
    ours_dir = ctx.src("E1_general_benchmarks", ctx.profile, "fev")
    ours, fails = [], []
    for f in sorted(glob.glob(str(ours_dir / "*.csv"))):
        d = pd.read_csv(f)
        ctx.inputs_used.append({"artifact": f, "sha256": PV.sha256_file(f)})
        ours.append(d)
    ours = pd.concat(ours, ignore_index=True)
    for f in sorted(glob.glob(str(ours_dir / "_cuda_fatal_*.txt"))):
        key = f.split("_cuda_fatal_")[1][:-4]
        for t in open(f).read().split():
            fails.append({"model_key": key, "task_name": t, "reason": "CUDA driver fault (skip list)"})
    rows, task_rows = [], []
    for m, g in ours.groupby("model_name"):
        done = set(g.loc[np.isfinite(g["SQL"]), "task_name"])
        missing = sorted(set(universe) - done)
        for t in missing:
            task_rows.append({"model": m, "task_name": t, "status": "failed/not completed"})
        ref = off[off["model_name"] == NAME_MAP.get(m, "")].set_index("task_name")["SQL"]
        a, b = g.set_index("task_name")["SQL"].align(ref, join="inner")
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        rel = a / b
        rows.append({"model": m, "official_entry": NAME_MAP.get(m), "universe": len(universe),
                     "completed_local": len(done), "failed_or_missing": len(missing),
                     "matched_completed": int(len(a)),
                     "median_ratio_local_over_official": float(np.median(rel)) if len(a) else np.nan,
                     "geo_mean_ratio": float(np.exp(np.mean(np.log(rel.clip(1e-3))))) if len(a) else np.nan,
                     "share_within_2pct": float(np.mean(np.abs(rel - 1) < 0.02)) if len(a) else np.nan,
                     "spearman": float(a.corr(b, method="spearman")) if len(a) > 2 else np.nan})
    fid = pd.DataFrame(rows)
    write(fid, ctx.rep("benchmark_fidelity.csv"))
    write(pd.DataFrame(task_rows + fails), ctx.dst("E1_general_benchmarks", ctx.profile, "analysis", "fev_task_failures.csv"))
    # fallback-inclusive leaderboard on the frozen universe (official models + local reruns)
    loc = ours.assign(model_name=ours["model_name"] + " (ours)")
    loc = loc[np.isfinite(loc["SQL"])]
    sub = pd.concat([off[off["task_name"].isin(universe)], loc], ignore_index=True)
    lb_all = fev.analysis.leaderboard(sub, metric_column="SQL", missing_strategy="impute",
                                      baseline_model="Seasonal Naive", n_resamples=1000)
    out = ctx.dst("E1_general_benchmarks", ctx.profile, "analysis", "x").parent
    lb_all.to_csv(out / "fev_leaderboard_SQL_universe100_fallback.csv")
    # common-success sensitivity: tasks completed by every local model
    common = set(universe)
    for _, g in loc.groupby("model_name"):
        common &= set(g["task_name"])
    sub_c = pd.concat([off[off["task_name"].isin(common)], loc[loc["task_name"].isin(common)]], ignore_index=True)
    lb_c = fev.analysis.leaderboard(sub_c, metric_column="SQL", missing_strategy="impute",
                                    baseline_model="Seasonal Naive", n_resamples=1000)
    lb_c.to_csv(out / "fev_leaderboard_SQL_common_success.csv")
    # legacy construction: universe = union of locally completed tasks
    legacy = sorted(set(loc["task_name"]))
    # ---- LTSF: fixed lookbacks primary, best-on-test lookback labelled oracle
    lt = ctx.load(ctx.src("E1_general_benchmarks", ctx.profile, "ltsf_zero_shot"))
    write(lt, out / "ltsf_all_lookbacks.csv")
    return {"universe_tasks": len(universe), "official_snapshot_sha256": snapshot,
            "legacy_universe_tasks": len(legacy), "common_success_tasks": len(common),
            "tasks_absent_from_legacy_universe": sorted(set(universe) - set(legacy)),
            "fidelity": fid.to_dict("records")}
