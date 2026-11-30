"""Shared helpers for the revision reanalysis (plan sections 3, 6.1 and 7).

Everything here consumes saved artifacts; nothing builds a model or runs inference.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ciexp import provenance as PV  # noqa: E402
from ciexp import runner as R  # noqa: E402
from ciexp import stats as S  # noqa: E402

ANALYSIS_VERSION = "revision-2026-11-29.1"
LV = np.asarray(R.LEVELS, float)
Q = R.QCOLS


@dataclass
class Ctx:
    inp: Path                      # historical / input result root
    out: Path                      # corrected result root
    report: Path                   # compact revision_report/
    profile: str = "full"
    inputs_used: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def src(self, *parts: str) -> Path:
        return self.inp.joinpath(*parts)

    def dst(self, *parts: str) -> Path:
        p = self.out.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def rep(self, name: str) -> Path:
        p = self.report / name
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def load(self, path: Path, columns: list[str] | None = None) -> pd.DataFrame:
        """Format-aware loader (parquet preferred, csv.gz accepted, both checked for disagreement)."""
        cands = [c for c in (path.with_suffix(".parquet"), path.with_suffix(".csv.gz"), path.with_suffix(".csv"))
                 if c.exists()]
        if not cands:
            raise FileNotFoundError(f"required artifact missing: {path}")
        f = cands[0]
        self.inputs_used.append({"artifact": str(f), "sha256": PV.sha256_file(f), "bytes": f.stat().st_size})
        if f.suffix == ".parquet":
            return pd.read_parquet(f, columns=columns)
        return pd.read_csv(f, usecols=columns)


def write(df: pd.DataFrame, path: Path, gz: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if gz:
        path = path.with_suffix(".csv.gz")
        df.to_csv(path, index=False, compression="gzip")
    else:
        df.to_csv(path, index=False)
    return path


def crps9(y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Nine-quantile CRPS approximation (2 x mean pinball; factor 2 included). NaN unless all finite."""
    d = y[:, None] - q
    out = (2 * np.maximum(LV * d, (LV - 1) * d)).mean(axis=1)
    bad = ~np.isfinite(y) | ~np.isfinite(q).all(axis=1)
    out[bad] = np.nan
    return out


# ---------------------------------------------------------------- dependence-aware inference
def block_bootstrap_mean(x: np.ndarray, block: int, reps: int = 2000, seed: int = 0, level: float = 0.95):
    """Moving-block bootstrap CI of the mean of an ordered series ``x`` (NaN rows dropped)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return np.nan, np.nan, np.nan, n
    block = int(max(1, min(block, n)))
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(reps, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(reps, -1)[:, :n]
    boots = x[idx].mean(axis=1)
    a = (1 - level) / 2
    return float(x.mean()), float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a)), n


def block_signflip_p(x: np.ndarray, block: int, reps: int = 4000, seed: int = 0) -> float:
    """Two-sided randomisation p-value for mean(x) = 0 flipping signs of contiguous blocks
    (keeps within-block dependence; exact under symmetric, block-exchangeable null)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3 or np.allclose(x, 0):
        return np.nan
    block = int(max(1, min(block, n)))
    groups = np.arange(n) // block
    ng = groups.max() + 1
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(reps, ng))[:, groups]
    stat = abs(x.mean())
    null = np.abs((signs * x).mean(axis=1))
    return float((1 + np.sum(null >= stat - 1e-15)) / (reps + 1))


def overlap_lag(horizon_steps: int, origin_spacing_steps: int) -> int:
    """Number of previous origins whose target window mechanically overlaps this one's."""
    return max(0, int(np.ceil(horizon_steps / max(1, origin_spacing_steps))) - 1)


def dm(a: np.ndarray, b: np.ndarray, lag: int, hln_h: int | None = None):
    """DM on per-origin losses with an explicit lag in origin units (HLN only when hln_h > 1)."""
    r = S.diebold_mariano(a, b, max(1, (hln_h or 1)), loss=lambda x: x, lag=lag, hln=bool(hln_h and hln_h > 1))
    return r


def dump_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
