"""E5: deployed-policy description with effective history, and fixed-checkpoint controls (plan 4.1, A9)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import Ctx, S, block_bootstrap_mean, block_signflip_p, write

NATIVE = {"Chronos-2": 8192, "TimesFM-3": 16384, "TimesFM-2.5": 15360, "TiRex": 2048, "Moirai-2": 1680}


def effective(model: str, ctx: int, h: int, checkpoint) -> tuple[int, str]:
    if model.startswith("ci-proto"):
        if checkpoint == "standard":
            return min(ctx, 16384), "standard checkpoint (cap 16,384)"
        return ctx, "long checkpoint (no cap)"
    if model == "TiRex-2":
        return min(ctx, 2048 + min(h, 320)), "context_len 2,048 + min(h, 320); longer horizons roll out"
    if model in NATIVE:
        return min(ctx, NATIVE[model]), f"native/adapter cap {NATIVE[model]:,}"
    return ctx, "baseline (uses the seasonal lag only)" if model == "SeasonalNaive" else "uncapped"


def run(ctx: Ctx, cfg: dict) -> dict:
    base = ctx.src("E5_context_scaling", ctx.profile)
    cs = pd.read_csv(base / "context_scaling.csv")
    ctx.inputs_used.append({"artifact": str(base / "context_scaling.csv")})
    eff = [effective(m, int(c), int(h), k) for m, c, h, k in zip(cs["model"], cs["context"], cs["horizon"],
                                                                 cs["checkpoint"], strict=True)]
    cs["requested_context"] = cs["context"]
    cs["effective_neural_context"] = [e[0] for e in eff]
    cs["effective_rule"] = [e[1] for e in eff]
    cs["policy"] = np.where(cs["model"] == "ci-proto", "auto (released)", "")
    out = ctx.dst("E5_context_scaling", ctx.profile, "analysis", "x").parent
    write(cs, ctx.rep("effective_context_E5.csv"))
    write(cs, out / "context_scaling_effective.csv")
    # ---- regime breaks: separate break types (no pooling across types)
    rb = ctx.load(base / "regime_breaks")
    rbs = rb[rb["status"] == "ok"].groupby(["model", "series", "context_cfg", "days_after_break"])[["MASE", "SQL"]] \
        .mean().reset_index()
    write(rbs, out / "regime_breaks_by_type.csv")
    # ---- focused fixed-checkpoint controls (new conditions run in this revision)
    fpath = ctx.out / "E5_context_scaling" / ctx.profile / "focused_metrics.parquet"
    if not fpath.exists():
        return {"focused": "not run"}
    fm = pd.read_parquet(fpath)
    ok = fm[fm["status"] == "ok"]
    tab = ok.groupby(["horizon_cfg", "policy", "context_cfg"]).agg(
        MASE=("MASE", "mean"), SQL=("SQL", "mean"), COV80=("COV80", "mean"), WIDTH80=("WIDTH80", "mean"),
        n_origins=("cutoff", "nunique"), checkpoint=("checkpoint", "first"),
        effective_context=("effective_context", "max"), latency_s=("latency_s", "median"),
        peak_cuda_mb=("peak_cuda_mb", "max")).reset_index()
    uns = fm[fm["status"] == "unsupported"][["horizon_cfg", "policy", "context_cfg"]].assign(note="unsupported")
    write(pd.concat([tab, uns], ignore_index=True), out / "focused_table.csv")
    piv = ok.pivot_table(index=["horizon_cfg", "cutoff"], columns=["policy", "context_cfg"], values=["MASE", "SQL"])
    rows = []

    def contrast(label, a, b):
        for metric in ("MASE", "SQL"):
            for h in sorted(ok["horizon_cfg"].unique()):
                try:
                    d = (piv.loc[h, (metric, *a)] - piv.loc[h, (metric, *b)]).sort_index().to_numpy()
                except KeyError:
                    continue
                mean, lo, hi, n = block_bootstrap_mean(d, 2)
                ref = float(piv.loc[h, (metric, *b)].mean())
                rows.append({"contrast": label, "H": int(h), "metric": metric, "a": f"{a[0]}@{a[1]}",
                             "b": f"{b[0]}@{b[1]}", "n_origins": n, "mean_diff": mean, "lo95": lo, "hi95": hi,
                             "rel_pct": 100 * mean / ref, "p_block_signflip": block_signflip_p(d, 2),
                             "origins_a_better": int((d < 0).sum())})

    contrast("checkpoint switch (+1 step): auto 16385 vs auto 16384", ("auto", 16385), ("auto", 16384))
    for c in (4096, 8192, 16384):
        contrast(f"checkpoint at equal history {c}: long vs standard", ("long", c), ("standard", c))
    contrast("history within long checkpoint: 65536 vs 16384", ("long", 65536), ("long", 16384))
    contrast("history within long checkpoint: 16384 vs 4096", ("long", 16384), ("long", 4096))
    contrast("history within standard checkpoint: 16384 vs 4096", ("standard", 16384), ("standard", 4096))
    con = pd.DataFrame(rows)
    write(con, out / "focused_contrasts.csv")
    # reproduction check of the original auto-policy cells
    orig = cs[cs["model"] == "ci-proto"].rename(columns={"horizon": "horizon_cfg", "context": "context_cfg"}) \
        .set_index(["horizon_cfg", "context_cfg"])["MASE"]
    rep = tab[tab["policy"] == "auto"].set_index(["horizon_cfg", "context_cfg"])["MASE"]
    both = rep.to_frame("rerun").join(orig.rename("original"), how="inner")
    ext = extended(ctx)
    return {**ext, "focused_cells_ok": int(len(tab)), "unsupported_cells": int(len(uns)),
            "auto_rerun_vs_original_max_abs_diff": float((both["rerun"] - both["original"]).abs().max())
            if len(both) else None, "reproduced_cells": both.reset_index().to_dict("records")}


def extended(ctx: Ctx) -> dict:
    """Optional strengthening: 60 origins and a second household series (Sub_metering_3)."""
    f = ctx.out / "E5_context_scaling" / ctx.profile / "focused_metrics_ext.parquet"
    if not f.exists():
        return {"extended": "not run yet"}
    fm = pd.read_parquet(f)
    ok = fm[fm["status"] == "ok"]
    out = ctx.out / "E5_context_scaling" / ctx.profile / "analysis"
    tab = ok.groupby(["column", "horizon_cfg", "policy", "context_cfg"]).agg(
        MASE=("MASE", "mean"), SQL=("SQL", "mean"), n_origins=("cutoff", "nunique"),
        checkpoint=("checkpoint", "first")).reset_index()
    write(tab, out / "focused_ext_table.csv")
    rows = []
    pairs = [("checkpoint switch (+1 step)", ("auto", 16385), ("auto", 16384)),
             ("long vs standard at 16384", ("long", 16384), ("standard", 16384)),
             ("long vs standard at 8192", ("long", 8192), ("standard", 8192)),
             ("history within long: 65536 vs 16384", ("long", 65536), ("long", 16384))]
    for (col, h), g in ok.groupby(["column", "horizon_cfg"]):
        piv = g.pivot_table(index="cutoff", columns=["policy", "context_cfg"], values="MASE")
        for label, a, b in pairs:
            if a not in piv or b not in piv:
                continue
            d = (piv[a] - piv[b]).sort_index().to_numpy()
            mean, lo, hi, n = block_bootstrap_mean(d, 2)
            ref = float(piv[b].mean())
            rows.append({"series": col, "H": int(h), "contrast": label, "n_origins": n, "rel_pct": 100 * mean / ref,
                         "lo_pct": 100 * lo / ref, "hi_pct": 100 * hi / ref, "origins_a_better": int((d < 0).sum()),
                         "p_block_signflip": block_signflip_p(d, 2)})
    con = pd.DataFrame(rows)
    con["p_holm"] = S.holm(con["p_block_signflip"].to_numpy()) if len(con) else []
    write(con, out / "focused_ext_contrasts.csv")
    write(con, ctx.rep("figure_sources/e5_ext_contrasts.csv"))
    return {"extended_contrasts": con.round(3).to_dict("records")}
