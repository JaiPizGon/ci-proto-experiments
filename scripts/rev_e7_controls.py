"""E7 reference controls (revision 2026-11-29). New inference, ci-proto only, original E7 inputs/origins.

Two variants, run with the same ``run_set`` as E7's tta study:
* ``null_patch``: a patched local bundle whose tta.json sets ``postprocess`` to its *default* value,
  i.e. the ablation loading path with no switch changed.
* ``default_rerun``: the Hub-loaded default model, rerun, to measure run-to-run variation.

Every tta ablation was loaded through the patched-bundle path, while the reference ``default`` was
loaded from the Hub, so (variant - null_patch) isolates each switch's effect from the loading path.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from common import checkpointed, load_config, make_model, out_dir, parse, write_manifest  # noqa: E402
from e07_ablations import default_tta, evaluation_sets, run_set  # noqa: E402

from ciexp import provenance as PV  # noqa: E402
from ciexp import runner as R  # noqa: E402


def main() -> None:
    args = parse(__doc__)
    cfg = load_config(args.config)
    out = out_dir(cfg, args, "E7_ablations_robustness")
    sets = evaluation_sets(args)
    g = cfg["global"]["ci_proto"]
    defaults = default_tta(g["source"], g.get("revision"))
    variants = {"null_patch": {"postprocess": defaults["postprocess"]}, "default_rerun": None}
    tables = []
    for label, overrides in variants.items():
        fp = {"variant": label, "overrides": overrides, "revision": g.get("revision"),
              "datasets": [ds.name for ds in sets], "n_windows": 20}

        def compute(label=label, overrides=overrides):
            model = make_model("ci-proto", cfg, season=24, args=args, tta_overrides=overrides,
                               name=f"ci-proto[{label}]")
            return pd.concat([run_set(model, ds, 24, 20, f"tta|{label}|{ds.name}").assign(
                study="tta", variant=label, dataset=ds.name) for ds in sets], ignore_index=True)

        t = checkpointed(out / "_ckpt" / f"control_{label}", compute, fp, args)
        PV.record_cell("ok", "", experiment="E7C", variant=label)
        tables.append(t)
    R.save(pd.concat(tables, ignore_index=True), out / "reference_controls")
    write_manifest(out, {"revision": "E7 reference controls"}, args)


if __name__ == "__main__":
    main()
