"""Run provenance: code, data, model and input identity, and cache fingerprints.

Three rules:

* identity is recorded from what was actually loaded or read, never inferred from a display name;
* a prediction cache is reused only when its fingerprint (data, model/checkpoint, input policy,
  origins, inference settings, prediction-code version) matches; analysis versions are separate;
* every planned cell ends with a declared status (ok / failed / unsupported / not_run).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Bump when code that changes *predictions* changes (models, runner, protocols, data loaders).
# Analysis-only edits must not bump it: they invalidate derived statistics, not forecasts.
PREDICTION_CODE_VERSION = "2026-11-29.1"

_HASH_CACHE: dict[tuple[str, int, float], str] = {}
LOADED_MODELS: list[dict] = []      # filled by adapters as models are actually loaded
DATA_READ: dict[str, dict] = {}     # filled by loaders as files are read
CELLS: list[dict] = []              # planned-cell status ledger of the current process


# ----------------------------------------------------------------------------- hashing
def sha256_file(path: str | Path, chunk: int = 1 << 22) -> str:
    p = Path(path).resolve()
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime)
    if key not in _HASH_CACHE:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            while block := fh.read(chunk):
                h.update(block)
        _HASH_CACHE[key] = h.hexdigest()
    return _HASH_CACHE[key]


def sha256_tree(path: str | Path) -> str:
    """Hash of every regular file under ``path`` (relative names + content hashes)."""
    p = Path(path)
    if p.is_file():
        return sha256_file(p)
    h = hashlib.sha256()
    for f in sorted(q for q in p.rglob("*") if q.is_file()):
        h.update(str(f.relative_to(p)).encode())
        h.update(sha256_file(f).encode())
    return h.hexdigest()


def stable_hash(obj: object, n: int = 16) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:n]


# ------------------------------------------------------------------------------- code
def git_identity() -> dict:
    def run(*cmd: str) -> str:
        try:
            return subprocess.run(["git", *cmd], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        except Exception:  # noqa: BLE001
            return ""

    commit = run("rev-parse", "HEAD").strip() or None
    diff = run("diff", "HEAD")
    untracked = run("ls-files", "--others", "--exclude-standard").split()
    return {"commit": commit, "dirty": bool(diff.strip() or untracked),
            "patch_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None,
            "untracked": untracked[:50]}


def lock_hashes() -> dict:
    out = {}
    for f in [ROOT / "uv.lock", ROOT / "envs" / "moirai" / "uv.lock", ROOT / "envs" / "gifteval" / "uv.lock"]:
        if f.exists():
            out[str(f.relative_to(ROOT))] = sha256_file(f)
    return out


def environment() -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform(), "host": platform.node()}
    try:
        import numpy as np

        info["numpy"] = np.__version__
    except ImportError:
        pass
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cudnn"] = torch.backends.cudnn.version()
    except ImportError:
        info["torch"] = None
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        info["driver"] = smi or None
    except Exception:  # noqa: BLE001
        info["driver"] = None
    from importlib import metadata

    for pkg in ("continuousintelligence", "chronos-forecasting", "timesfm", "tirex2", "tirex-ts", "tirex",
                "statsforecast", "neuralforecast", "pandas", "scipy", "huggingface-hub"):
        try:
            info[f"pkg:{pkg}"] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return info


# ------------------------------------------------------------------------------- data
def record_data(path: str | Path, **extra: object) -> dict:
    """Register a data file/directory actually read by this process (hash, size, span...)."""
    p = Path(path)
    if not p.exists():
        rec = {"path": str(p), "exists": False, **extra}
    else:
        rec = {"path": str(p), "exists": True, "sha256": sha256_tree(p),
               "bytes": p.stat().st_size if p.is_file() else sum(q.stat().st_size for q in p.rglob("*") if q.is_file()),
               **extra}
    DATA_READ[str(p)] = rec
    return rec


# ------------------------------------------------------------------------------ models
def hf_snapshot(repo_id: str, revision: str | None = None) -> dict:
    """Resolved Hub snapshot (commit + files + hashes) from the local cache, without network."""
    try:
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(repo_id, revision=revision, local_files_only=True))
    except Exception as exc:  # noqa: BLE001
        return {"repo_id": repo_id, "requested_revision": revision, "resolved": None, "error": str(exc)[:200]}
    files = {f.name: sha256_file(f) for f in sorted(path.iterdir()) if f.is_file() and f.stat().st_size < 4e9}
    return {"repo_id": repo_id, "requested_revision": revision, "resolved_commit": path.name,
            "snapshot": str(path), "files": files}


def record_model(name: str, kind: str, identity: Mapping[str, object]) -> dict:
    rec = {"name": name, "kind": kind, "loaded_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **identity}
    rec["identity_hash"] = stable_hash({k: v for k, v in rec.items() if k != "loaded_at"})
    LOADED_MODELS.append(rec)
    return rec


# ------------------------------------------------------------------------------ cells
def record_cell(status: str, reason: str = "", **key: object) -> None:
    if status not in {"ok", "failed", "unsupported", "not_run", "partial"}:
        raise ValueError(status)
    CELLS.append({**key, "status": status, "reason": reason})


# ---------------------------------------------------------------------- fingerprinting
def fingerprint(**parts: object) -> str:
    return stable_hash({"prediction_code": PREDICTION_CODE_VERSION, **parts}, n=24)


def write_meta(path: Path, fp: str, extra: Mapping[str, object] | None = None) -> None:
    meta = {"fingerprint": fp, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "git": git_identity(),
            "pid": os.getpid(), **(extra or {})}
    Path(str(path) + ".meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")


def read_meta(path: Path) -> dict | None:
    f = Path(str(path) + ".meta.json")
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
