"""Project paths. Everything is relative to the repository root unless BANKCX_HOME is set."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("BANKCX_HOME", Path(__file__).resolve().parents[2]))
DATA_RAW = ROOT / "data" / "raw"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
METRICS = REPORTS / "metrics"
FIGURES = REPORTS / "figures"
CONFIGS = ROOT / "configs"


def ensure_dirs() -> None:
    for p in (DATA_RAW, MODELS, METRICS, FIGURES):
        p.mkdir(parents=True, exist_ok=True)
