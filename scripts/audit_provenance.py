"""Provenance records from saved metadata (no model is run). Experiment machine only: reads results*/ and data/.

Writes to revision_report/:
  code_provenance.csv        one row per (run, recorded commit, working-tree patch): which code wrote the checkpoints
  code_equivalence.csv       every scientific file: initial snapshot vs results snapshot (git blob identity)
  data_hashes.csv            SHA-256 of every input file (paths relative to data/)
  revision_inventory.csv.gz  SHA-256 of every file of the corrected release

    uv run --no-sync python scripts/audit_provenance.py
"""
import hashlib
import json
import subprocess
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP, REV = ROOT / "revision_report", ROOT / "results_revision_20261129"
INITIAL, RESULTS = "experiments-initial-20261127", "revision-results-20261130"


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while b := fh.read(1 << 22):
            h.update(b)
    return h.hexdigest()


TREES = {}
for line in git("log", "--format=%H %T", RESULTS).splitlines():
    commit, tree = line.split()
    TREES[tree] = commit


def current_hash(recorded):
    """Commit recorded before the author-metadata rewrite -> the commit with the identical tree today."""
    return TREES.get(git("rev-parse", f"{recorded}^{{tree}}"), "unresolved") if recorded else "not recorded"


rows = {}
for f in sorted(REV.glob("*/full/**/*.meta.json")):
    if "_quarantine" in f.parts or "_superseded" in f.parts:
        continue
    m = json.loads(f.read_text())
    g = m.get("git") or {}
    k = (f.relative_to(REV).parts[0], current_hash(g.get("commit")), g.get("dirty"), (g.get("patch_sha256") or "")[:16])
    rows.setdefault(k, []).append(m.get("created"))
out = [dict(zip(("run", "commit", "working_tree_dirty", "patch_sha256_16"), k), checkpoints=len(v), first=min(v), last=max(v))
       for k, v in rows.items()]
for f in sorted((ROOT / "results").glob("E*/full/manifest.json")):
    out.append({"run": "historical " + f.parts[-3], "commit": "not recorded", "working_tree_dirty": "unknown",
                "patch_sha256_16": "", "last": time.strftime("%FT%T", time.localtime(f.stat().st_mtime))})
pd.DataFrame(out).sort_values(["run", "last"]).to_csv(REP / "code_provenance.csv", index=False)

eq = []
for p in git("ls-tree", "-r", "--name-only", RESULTS, "--", "ciexp", "experiments", "configs", "envs", "scripts/get_data.py",
             "pyproject.toml", "uv.lock").splitlines():
    a, b = git("rev-parse", "-q", "--verify", f"{INITIAL}:{p}"), git("rev-parse", f"{RESULTS}:{p}")
    eq.append({"file": p, "status": "added" if not a else "identical" if a == b else "modified"})
pd.DataFrame(eq).to_csv(REP / "code_equivalence.csv", index=False)

data = []
for p in sorted(x for x in (ROOT / "data").rglob("*") if x.is_file()):
    rel = p.relative_to(ROOT / "data")
    if rel.parts[0] == "gift_eval_cache" or ".cache" in rel.parts:  # regenerable exporter cache
        continue
    data.append({"file": str(rel), "bytes": p.stat().st_size, "modified": time.strftime("%F %T", time.localtime(p.stat().st_mtime)),
                 "sha256": sha(p)})
pd.DataFrame(data).to_csv(REP / "data_hashes.csv", index=False)

inv = [{"file": str(p.relative_to(REV)), "bytes": p.stat().st_size, "sha256": sha(p)}
       for p in sorted(REV.rglob("*")) if p.is_file() and "logs" not in p.parts]
pd.DataFrame(inv).to_csv(REP / "revision_inventory.csv.gz", index=False)
print(pd.DataFrame(out).to_string(), "\n", pd.DataFrame(eq).status.value_counts().to_dict(), len(data), "data files", len(inv), "release files")
