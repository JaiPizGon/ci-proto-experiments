"""E7 categorical-input activation (revision 2026-11-29, optional strengthening; plan 5.2).

The original tta switch ``target_encode_categoricals`` was toggled on inputs without categorical
covariates, so its neutral effect says nothing about the categorical path. Here UCI bike sharing is
given genuinely categorical covariates:
  past:   weather code (clear / misty / rain / heavy rain) [categorical], temp, humidity, windspeed
  future: holiday, workingday, season code [categorical]
Conditions (ci-proto, h = 24, the E7 origins: 20 windows, step 24), all through the patched-bundle path:
  cat_default  - categoricals declared, default switches (no-op patch)
  cat_noenc    - categoricals declared, target_encode_categoricals = False
  numeric      - same covariates, nothing declared categorical (codes used as numbers)
cat_default vs numeric shows whether the categorical path is active; cat_noenc vs cat_default is the
switch effect on inputs that exercise it.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import checkpointed, load_config, make_model, out_dir, parse, write_manifest  # noqa: E402
from e07_ablations import default_tta, run_set  # noqa: E402

from ciexp import data as D  # noqa: E402
from ciexp import provenance as PV  # noqa: E402
from ciexp import runner as R  # noqa: E402


def bike_categorical(path: Path) -> D.SeriesSet:
    raw = pd.read_csv(path)
    ds = D.bike_sharing_uci(raw)
    day = np.r_[0, np.diff(raw["weekday"].astype(int).to_numpy()) % 7].cumsum()
    stamps = pd.Timestamp("2011-01-01") + pd.to_timedelta(day, unit="D") + pd.to_timedelta(
        raw["hour"].astype(int).to_numpy(), unit="h")
    frame = raw.set_index(stamps).reindex(ds.index)
    weather = frame["weather"].map({"clear": 0, "misty": 1, "rain": 2, "heavy_rain": 3}).astype(float).to_numpy()
    season = frame["season"].map({"spring": 0, "summer": 1, "fall": 2, "winter": 3}).astype(float).to_numpy()
    past = np.stack([weather, ds.past_covariates[0], ds.past_covariates[2], ds.past_covariates[3]])
    future = np.concatenate([ds.future_covariates, season[None]])
    return replace(ds, past_covariates=past, future_covariates=future)


def main() -> None:
    args = parse(__doc__)
    cfg = load_config(args.config)
    out = out_dir(cfg, args, "E7_ablations_robustness")
    path = Path(args.data_dir) / "bike_sharing_openml42712.csv"
    PV.record_data(path, role="E7 categorical activation")
    ds = bike_categorical(path)
    g = cfg["global"]["ci_proto"]
    defaults = default_tta(g["source"], g.get("revision"))
    conds = {"cat_default": ({"postprocess": defaults["postprocess"]}, (0,), (2,)),
             "cat_noenc": ({"target_encode_categoricals": False}, (0,), (2,)),
             "numeric": ({"postprocess": defaults["postprocess"]}, (), ())}
    tables = []
    for label, (ov, cp, cf) in conds.items():
        fp = {"label": label, "overrides": ov, "cat_past": cp, "cat_future": cf, "revision": g.get("revision"),
              "data": PV.sha256_file(path)}

        def compute(label=label, ov=ov, cp=cp, cf=cf):
            model = make_model("ci-proto", cfg, season=24, args=args, tta_overrides=ov, categorical_past=cp,
                               categorical_future=cf, name=f"ci-proto[{label}]")
            return run_set(model, ds, 24, 20, f"categorical|{label}", covariates=True).assign(
                study="categorical", variant=label, dataset=ds.name)

        tables.append(checkpointed(out / "_ckpt" / f"categorical_{label}", compute, fp, args))
        PV.record_cell("ok", "", experiment="E7CAT", variant=label)
    R.save(pd.concat(tables, ignore_index=True), out / "categorical_activation")
    write_manifest(out, {"revision": "E7 categorical activation"}, args)


if __name__ == "__main__":
    main()
