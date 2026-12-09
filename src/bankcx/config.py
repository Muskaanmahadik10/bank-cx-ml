"""Read the editable TOML settings in `configs/`."""

from __future__ import annotations

import tomllib
from pathlib import Path

from bankcx.paths import CONFIGS


def load(name: str, path: Path | None = None) -> dict:
    p = path or CONFIGS / f"{name}.toml"
    with open(p, "rb") as f:
        return tomllib.load(f)
