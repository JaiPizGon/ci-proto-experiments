"""Matched TiRex-2 GIFT-Eval reproduction.

Runs the *official* TiRex-2 recipe files (``recipe/``, copied verbatim from
NX-AI/tirex-2@e45ec10 examples/gifteval, hashes in recipe/SHA256SUMS) with the
``NX-AI/TiRex-2-gifteval-zs`` checkpoint pinned to an immutable revision and
``--eval-mode univariate`` (the README's leaderboard-comparable protocol). Nothing in
the forecasting path is ours: no history cap, no median-feedback rollout, no
multivariate exporter. One JSON row per configuration (resumable, versioned by
recipe+model fingerprint); failures are recorded, never imputed.

    envs/tirex2gift/.venv/bin/python -I envs/tirex2gift/run_matched.py --store data/gift_eval \
        --out results/E10_gift_eval/full/tirex2_matched
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = "NX-AI/TiRex-2-gifteval-zs"
REVISION = "c94872d1c8caacbe7755cbfa01bc5c4c5c5ddb7f"  # Hub commit (2026-11-29)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--store", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--only", nargs="*", default=None, help="config names ds_key/freq/term to run (diagnostic subset)")
    p.add_argument("--memory-fraction", type=float, default=None,
                   help="cap PyTorch's share of GPU memory so an oversized batch raises OOM (and the library halves "
                        "the batch) instead of spilling into system memory under WSL; recorded in the identity")
    a = p.parse_args()
    store = Path(a.store).resolve()
    os.environ["GIFT_EVAL"] = str(store)
    sys.path.insert(0, str(HERE / "recipe"))
    import torch

    if a.memory_fraction and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(a.memory_fraction)
    from gift_eval_utils import TiRexGiftEvalWrapper, evaluate_dataset, gift_eval_dataset_iter
    from huggingface_hub import snapshot_download
    from tirex2 import load_model

    snap = Path(snapshot_download(MODEL, revision=REVISION, allow_patterns=["config.json", "model.safetensors"]))
    recipe = {f.name: sha(f) for f in sorted((HERE / "recipe").glob("*.py"))} | \
             {"dataset_properties.json": sha(HERE / "recipe" / "dataset_properties.json")}
    ident = {"model": MODEL, "requested_revision": REVISION, "resolved_commit": snap.name,
             "files": {f.name: sha(f) for f in snap.iterdir() if f.is_file()}, "recipe_sha256": recipe,
             "eval_mode": "univariate", "torch": torch.__version__, "memory_fraction": a.memory_fraction,
             "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    fp = hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:16]
    out = Path(a.out)
    rows_dir = out / f"rows_{fp}"
    rows_dir.mkdir(parents=True, exist_ok=True)
    (out / "identity.json").write_text(json.dumps({**ident, "fingerprint": fp}, indent=1))
    model = load_model(str(snap), device="cuda" if a.device.startswith("cuda") else a.device)
    model.model.to(a.device)
    wrapped = TiRexGiftEvalWrapper(model, eval_multivariate=False)
    tasks = list(gift_eval_dataset_iter())
    print(f"{len(tasks)} configurations; fingerprint {fp}", flush=True)
    for task in tasks:
        name = f"{task['ds_key']}/{task['ds_freq']}/{task['term']}"
        if a.only and name not in a.only:
            continue
        f = rows_dir / (name.replace("/", "__") + ".json")
        if f.exists():
            continue
        tic = time.perf_counter()
        try:
            res = evaluate_dataset(wrapped, eval_multivariate=False, **task)
            rec = {**{k: (float(v) if hasattr(v, "__float__") and not isinstance(v, str) else v) for k, v in res.items()},
                   "status": "ok"}
        except Exception as exc:  # noqa: BLE001  recorded as a failed configuration, never imputed
            rec = {"dataset": name, "status": f"error: {type(exc).__name__}: {str(exc)[:300]}",
                   "traceback": traceback.format_exc()[-2000:]}
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        rec["wall_s"] = time.perf_counter() - tic
        f.write_text(json.dumps(rec, default=str))
        print(f"  {name:45s} {rec['status'][:60]:12s} MASE={rec.get('eval_metrics/MASE[0.5]', float('nan')):.3f} "
              f"CRPS={rec.get('eval_metrics/mean_weighted_sum_quantile_loss', float('nan')):.4f} "
              f"({rec['wall_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
