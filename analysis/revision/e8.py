"""E8 efficiency: effective neural history, calendar setting and timing scope recovered from the
historical configuration (plan 4.4, A9). No rerun is needed when these are recoverable from code + rows."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import Ctx, write
from .e5 import effective


def run(ctx: Ctx, cfg: dict) -> dict:
    e = pd.read_csv(ctx.src("E8_efficiency", ctx.profile, "efficiency.csv"))
    ctx.inputs_used.append({"artifact": str(ctx.src("E8_efficiency", ctx.profile, "efficiency.csv"))})
    eff = []
    for r in e.itertuples(index=False):
        ckpt = ("long" if r.context > 16384 else "standard") if r.model.startswith("ci-proto") else None
        eff.append(effective(r.model, int(r.context), int(r.horizon), ckpt))
    e["requested_context"] = e["context"]
    e["effective_neural_context"] = [x[0] for x in eff]
    e["effective_rule"] = [x[1] for x in eff]
    e["checkpoint"] = np.where(e["model"].str.startswith("ci-proto"),
                               np.where(e["context"] > 16384, "long", "standard"), "")
    e["calendar_inputs"] = False          # measure() passes no timestamps: calendar-free workload
    e["input"] = "random walks, independent univariate series (predict_many)"
    e["timing_scope"] = ("first_call_s = cold first call of the shape (compilation / graph capture); "
                         "median/p95 over repeats after warmup; torch.cuda.synchronize at probe entry/exit")
    e["flops_note"] = np.where(e["gflops_per_series"].notna(),
                               "torch profiler subtotal of supported operators only (custom Mamba-3 / sLSTM "
                               "kernels not counted)", "not measured")
    e["matched_workload_vs_E5"] = "no: E5 part A uses calendar inputs; E8 is calendar-free"
    status = e["status"].astype(str)
    e["cell_status"] = np.where(status == "ok", "ok", np.where(status.str.contains("budget|slow|not run"),
                                                               "not_run", "failed"))
    out = ctx.dst("E8_efficiency", ctx.profile, "analysis", "x").parent
    write(e, out / "efficiency_effective.csv")
    write(e[["model", "variant", "device", "batch", "context", "horizon", "effective_neural_context", "checkpoint",
             "calendar_inputs", "cell_status", "median_latency_s", "peak_cuda_mb"]], ctx.rep("effective_context_E8.csv"))
    counts = e.groupby(["model", "variant", "cell_status"]).size().unstack(fill_value=0)
    return {"rows": len(e), "status_counts": counts.reset_index().to_dict("records"),
            "tirex2_max_effective": int(e.loc[e["model"] == "TiRex-2", "effective_neural_context"].max())}
