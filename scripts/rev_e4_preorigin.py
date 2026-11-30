"""E4 C5 with a pre-origin noise scale (revision 2026-11-29, optional strengthening; plan 5.1).

The original C5 scaled the Gaussian noise by each weather variable's standard deviation over the whole
series (including the test period). Here sigma is estimated at each origin from the weather observed
*before* that origin only. C0 and C4 are re-run in the same process (same origins, same models) so the
paired contrasts C5pre-C4 and C5pre-C0 use identical support. Models: the three covariate-capable
TSFMs. Still an oracle-perturbation stress test: realised future weather plus noise, not archived
forecasts.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import checkpointed, load_config, make_model, out_dir, parse, requested_identity, write_manifest  # noqa: E402
from e04_covariates import condition, load_beijing, load_bike  # noqa: E402

from ciexp import protocols as P  # noqa: E402
from ciexp import provenance as PV  # noqa: E402
from ciexp import runner as R  # noqa: E402

MODELS = ["ci-proto", "chronos-2", "tirex-2"]
LAMBDAS = (0.5, 1.0, 5.0)


def preorigin_hook(cd, lam: float, seed: int):
    n_flags = 0 if cd.flags is None else cd.flags.shape[0]
    w = cd.weather if cd.weather.ndim == 2 else cd.weather.transpose(1, 0, 2).reshape(cd.weather.shape[1], -1)
    T = cd.weather.shape[-1]

    def f(future: np.ndarray, horizon_start: int, cutoff: int) -> np.ndarray:
        if cd.weather.ndim == 2:
            sigma = lam * np.nanstd(cd.weather[:, :cutoff], axis=-1)
        else:  # per-station weather: pool stations, pre-origin only
            sigma = lam * np.nanstd(cd.weather[:, :, :cutoff].transpose(1, 0, 2).reshape(cd.weather.shape[1], -1), axis=-1)
        rng = np.random.default_rng(seed + cutoff)
        tail = future.shape[-1] - horizon_start
        for k, s in enumerate(sigma):
            future[..., n_flags + k, horizon_start:] += rng.normal(0.0, s, size=(*future.shape[:-2], tail))
        return future

    del w, T
    return f


def main() -> None:
    args = parse(__doc__)
    cfg = load_config(args.config)
    exp = cfg["experiments"]["E4_covariates_calendar"]
    out = out_dir(cfg, args, "E4_covariates_calendar")
    datasets = [load_bike(Path(args.data_dir)), load_beijing(Path(args.data_dir))]
    tables = []
    for key in MODELS:
        for cd in datasets:
            for horizon in exp["horizons"]:
                origins = P.rolling_origins(cd.ds.values.shape[1], horizon, n_windows=exp["n_windows"], step=168)
                fp = {"model": requested_identity(key, cfg), "dataset": cd.ds.name, "horizon": horizon,
                      "origins": [o.cutoff for o in origins], "lambdas": LAMBDAS, "noise": "pre-origin sigma"}

                def compute(key=key, cd=cd, horizon=horizon, origins=origins):
                    model = make_model(key, cfg, season=cd.ds.season, horizon=horizon, args=args)
                    parts = []
                    for cond in ["C0", "C4"] + [f"C5pre_l{lam}" for lam in LAMBDAS]:
                        hook = preorigin_hook(cd, float(cond.split("_l")[1]), seed=7) if cond.startswith("C5") else None
                        dsc, cal = condition(cd, "C4" if cond.startswith("C5") else cond)
                        fc = R.run_backtest(model, dsc, origins, joint=False, covariates=True, calendar=cal,
                                            future_transform=hook, tag=f"{cd.ds.name}|h{horizon}|{cond}",
                                            train_end=origins[0].cutoff)
                        parts.append(R.metrics_table(fc, dsc).assign(condition=cond, horizon_cfg=horizon,
                                                                     dataset=cd.ds.name))
                        print(f"  {key} {cd.ds.name} h={horizon} {cond}: done", flush=True)
                    return pd.concat(parts, ignore_index=True)

                tables.append(checkpointed(out / "_ckpt" / f"preorigin_{key}_{cd.ds.name}_h{horizon}", compute, fp, args))
                PV.record_cell("ok", "", experiment="E4P", model=key, dataset=cd.ds.name, horizon=horizon)
    R.save(pd.concat(tables, ignore_index=True), out / "preorigin_metrics")
    write_manifest(out, {**exp, "revision": "E4 C5 pre-origin noise scale"}, args)


if __name__ == "__main__":
    main()
