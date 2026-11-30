"""Revised manuscript figures from the corrected outputs (plan 8). PDFs go to
<out>/figures/<profile>/ and paper/figures/; source tables to revision_report/figure_sources/."""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd

from .common import LV, Q, ROOT, Ctx, write


def _mpl():
    import sys

    sys.path.insert(0, str(ROOT / "analysis"))
    import paper as P

    return P, P.setup_mpl()


def _save(ctx: Ctx, fig, name: str, P) -> None:
    out = ctx.out / "figures" / ctx.profile
    P.save(fig, out, name)
    dst = ROOT / "paper" / "figures"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out / f"{name}.pdf", dst / f"{name}.pdf")


def e2_relative(ctx: Ctx, P, plt) -> None:
    e = pd.read_csv(ctx.rep("e2_effects.csv"))
    e = e[e["metric"] == "SQL"].sort_values("rel_loss_ratio", ascending=False)
    fig, ax = plt.subplots(figsize=(5.0, 0.36 * len(e) + 1.0))
    for k, r in enumerate(e.itertuples()):
        col = P.MODEL_COLOURS.get(r.comparator, P.INK2)
        ax.errorbar(r.rel_loss_ratio, k, xerr=[[r.rel_loss_ratio - r.rel_lo95], [r.rel_hi95 - r.rel_loss_ratio]],
                    fmt="o", color=col, capsize=2, ms=5)
        ax.text(r.rel_hi95 + 0.01, k, f"{r.seeds_ref_better}/5 seeds", va="center", fontsize=7, color=P.INK2)
    ax.axvline(1, color=P.INK2, lw=0.8)
    ax.set_yticks(range(len(e)), e["comparator"])
    ax.set_xlabel("SQL loss ratio, ci-proto / comparator (geometric, primary weights)\n"
                  "95% seed-bundle bootstrap (5 bundles; exploratory)")
    ax.set_xlim(min(0.25, e["rel_lo95"].min() - 0.02), 1.12)
    _save(ctx, fig, "e2_relative_loss", P)
    plt.close(fig)
    write(e, ctx.rep("figure_sources/fig_e2_relative_loss.csv"))


def e2_heatmap(ctx: Ctx, P, plt) -> None:
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    fam = pd.read_csv(ctx.out / "E2_leakage_control" / ctx.profile / "analysis" / "skill_by_family_SQL.csv") \
        .set_index("family")
    models = P.ordered([m for m in fam.columns])
    data = fam[models].T
    cmap = LinearSegmentedColormap.from_list("div", ["#c23a39", "#e34948", "#f0efec", "#3987e5", "#1c5cab"])
    fig, ax = plt.subplots(figsize=(0.5 * data.shape[1] + 2.2, 0.32 * data.shape[0] + 1.4))
    im = ax.imshow(np.clip(data.to_numpy(), -1, 1), cmap=cmap, norm=TwoSlopeNorm(0, -1, 1), aspect="auto")
    ax.set_xticks(range(data.shape[1]), [c.replace("syn_", "").replace("_", " ") for c in data.columns],
                  rotation=50, ha="right")
    ax.set_yticks(range(data.shape[0]), data.index)
    ax.grid(False)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6, color="white" if abs(v) > 0.6 else P.INK)
    fig.colorbar(im, ax=ax, shrink=0.8, label="SQL skill vs Seasonal Naive (seed-aware cells; colour clamped at ±1)")
    _save(ctx, fig, "e2_skill_heatmap", P)
    plt.close(fig)
    write(fam.reset_index(), ctx.rep("figure_sources/fig_e2_heatmap.csv"))


def e5_controls(ctx: Ctx, P, plt) -> None:
    ft = pd.read_csv(ctx.out / "E5_context_scaling" / ctx.profile / "analysis" / "focused_table.csv")
    ft = ft[ft["note"].isna()]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    look = {"standard": ("#2a78d6", "o", "-", "standard checkpoint (cap 16,384)"),
            "long": ("#c23a39", "s", "-", "long checkpoint"),
            "auto": (P.INK2, "x", ":", "released auto policy")}
    for ax, h in zip(axes, (60, 1440), strict=True):
        for pol, (c, mk, ls, lab) in look.items():
            g = ft[(ft["horizon_cfg"] == h) & (ft["policy"] == pol)].sort_values("context_cfg")
            ax.plot(g["context_cfg"], g["MASE"], marker=mk, ls=ls, color=c, label=lab, lw=1.6, ms=5)
        ax.axvline(16384.5, color=P.INK2, lw=0.6, ls="--")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("requested history (steps)")
        ax.set_title(f"$h={h}$")
    axes[0].set_ylabel("MASE (20 origins)")
    axes[1].legend(frameon=False, fontsize=7, loc="lower right")
    _save(ctx, fig, "e5_checkpoint_controls", P)
    plt.close(fig)
    write(ft, ctx.rep("figure_sources/fig_e5_checkpoint_controls.csv"))


def reliability(ctx: Ctx, P, plt) -> None:
    lr = pd.read_parquet(ctx.out / "E3_electricity_prices" / ctx.profile / "analysis" / "lead_records.parquet")
    d = lr[(lr["block"] == "daily") & (lr["lead_kind"] == "lead1") & (lr["status"] == "ok")]
    d = d[np.isfinite(d["y"]) & np.isfinite(d[Q]).all(axis=1)]
    models = ["ci-proto", "ci-proto[cohort]", "Chronos-2", "TimesFM-3", "TiRex-2"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
    rows = []
    for ax, h in zip(axes, (1, 7), strict=True):
        ax.plot([0, 1], [0, 1], color=P.INK2, lw=0.8)
        for m in models:
            g = d[(d["model"] == m) & (d["horizon_cfg"] == h)]
            if g.empty:
                continue
            cov = [(g["y"] <= g[q]).mean() for q in Q]
            st = P.style(m)
            ax.plot(LV, cov, marker="o", ms=3, color=st["color"], ls=st["ls"], lw=1.4, label=m)
            rows += [{"H": h, "model": m, "level": lv, "coverage": c, "n": len(g)} for lv, c in zip(LV, cov, strict=True)]
        ax.set_title(f"requested $h={h}$, evaluated lead 1")
        ax.set_xlabel("nominal quantile level")
    axes[0].set_ylabel("empirical $P(y \\leq q)$")
    axes[1].legend(frameon=False, fontsize=7)
    _save(ctx, fig, "e3_reliability", P)
    plt.close(fig)
    write(pd.DataFrame(rows), ctx.rep("figure_sources/fig_e3_reliability.csv"))


def e4_effects(ctx: Ctx, P, plt) -> None:
    t = pd.read_csv(ctx.out / "E4_covariates_calendar" / ctx.profile / "analysis" / "paired_effects_revised.csv")
    t = t[(t["metric"] == "MASE") & (t["contrast"] == "cumulative vs C0") & t["model"].isin(["ci-proto", "Chronos-2", "TiRex-2"])]
    conds = ["C1", "C2", "C3", "C4", "C5_l0.5", "C5_l1.0", "C5_l5.0"]
    panels = list(t.groupby(["dataset", "H"]).groups)
    fig, axes = plt.subplots(1, len(panels), figsize=(2.3 * len(panels), 2.8), sharey=True)
    for ax, (ds, h) in zip(np.atleast_1d(axes), panels, strict=True):
        g = t[(t["dataset"] == ds) & (t["H"] == h)]
        for k, m in enumerate(["ci-proto", "Chronos-2", "TiRex-2"]):
            gm = g[g["model"] == m].set_index("condition").reindex(conds)
            x = np.arange(len(conds)) + (k - 1) * 0.22
            ref = gm["mean_ref"]
            y = gm["rel_change_pct"]
            lo, hi = 100 * gm["lo95"] / ref, 100 * gm["hi95"] / ref
            ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o", ms=3, capsize=1.5, color=P.MODEL_COLOURS[m], label=m)
            sig = gm["p_holm"] < 0.05
            ax.scatter(x[sig.to_numpy()], y[sig].to_numpy(), s=28, facecolors="none", edgecolors=P.INK, lw=0.8)
        ax.axhline(0, color=P.INK2, lw=0.8)
        ax.set_xticks(range(len(conds)), [c.replace("_l", " λ=") for c in conds], rotation=60, ha="right", fontsize=7)
        ax.set_title(f"{'Bike' if ds.startswith('bike') else 'Beijing'}, $h={h}$", fontsize=8)
    np.atleast_1d(axes)[0].set_ylabel("mean paired MASE change vs C0 (%)")
    np.atleast_1d(axes)[-1].legend(frameon=False, fontsize=7)
    _save(ctx, fig, "e4_covariates", P)
    plt.close(fig)


def run(ctx: Ctx, cfg: dict) -> dict:
    P, plt = _mpl()
    done = []
    for fn in (e2_relative, e2_heatmap, e5_controls, reliability, e4_effects):
        fn(ctx, P, plt)
        done.append(fn.__name__)
    return {"figures": done}
