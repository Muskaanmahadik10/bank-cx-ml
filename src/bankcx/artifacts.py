"""Model versioning and a lightweight run log (instead of an MLflow server).

* Every saved model gets a sidecar `<model>.meta.json`: package version, git commit, data hashes,
  settings, training time and headline metrics. The API reports it at /health.
* Every training / experiment run appends one line to `results/runs.jsonl`.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from bankcx import __version__
from bankcx.data import SOURCES
from bankcx.paths import METRICS, ROOT


def git_sha() -> str:
    if os.environ.get("BANKCX_GIT_SHA"):
        return os.environ["BANKCX_GIT_SHA"]
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def environment() -> dict:
    return {"python": platform.python_version(), "platform": platform.platform(terse=True), "machine": platform.machine()}


def meta_path(model_path: Path) -> Path:
    return Path(model_path).with_suffix(".meta.json")


def write_meta(model_path: Path, name: str, settings: dict, metrics: dict) -> dict:
    meta = {
        "model": name,
        "package_version": __version__,
        "git_commit": git_sha(),
        "trained_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_sha256": {k: v[1] for k, v in SOURCES.items()},
        "settings": settings,
        "metrics": metrics,
        "environment": environment(),
    }
    meta_path(model_path).write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return meta


def read_meta(model_path: Path) -> dict | None:
    p = meta_path(model_path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def log_run(kind: str, params: dict, metrics: dict, path: Path | None = None) -> None:
    path = path or METRICS / "runs.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"time_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "kind": kind, "git_commit": git_sha(),
           "params": params, "metrics": metrics, "environment": environment()}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")
