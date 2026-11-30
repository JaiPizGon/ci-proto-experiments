"""E2A additional independent seeds.

Seeds 5-14 of the same configured bank (8 canonical processes + 14 families x 10, length 4,096,
horizons 24/168, 20 origins), for a reduced model set: ci-proto, TimesFM-3, Chronos-2, TiRex-2
and Seasonal Naive (the skill baseline). Written to E2_leakage_control_extra_seeds/; the analysis pools
the seed bundles explicitly. Seeds 5-14 are a post hoc extension of seeds 0-4 (docs/ANALYSIS_NOTES.md).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT))

from common import load_config, model_keys, out_dir, parse, write_manifest  # noqa: E402
from e02_leakage import part_a  # noqa: E402

SEEDS = list(range(5, 15))
MODELS = ["ci-proto", "timesfm-3", "chronos-2", "tirex-2", "seasonal-naive"]


def main() -> None:
    args = parse(__doc__)
    cfg = load_config(args.config)
    exp = dict(cfg["experiments"]["E2_leakage_control"])
    exp["synthetic_suite"] = {**exp["synthetic_suite"], "seeds": SEEDS}
    out = out_dir(cfg, args, "E2_leakage_control_extra_seeds")
    keys = model_keys({"models": args.models or MODELS}, args)
    part_a(cfg, args, exp, out, keys)
    write_manifest(out, {**exp, "part": "E2A seeds 5-14"}, args)


if __name__ == "__main__":
    main()
