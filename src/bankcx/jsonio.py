"""Strict JSON for every results and metadata file.

Python's json module writes and reads bare NaN / Infinity, which is not JSON: other tools (JavaScript's
JSON.parse, jq) reject the file. Here an undefined value (for example accuracy on an empty subset) is written
as null, and reading a file that still contains NaN or Infinity raises instead of passing a NaN downstream,
where every comparison with it is silently False.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def clean(obj: Any) -> Any:
    """Recursively turn NaN / ±inf into None and numpy scalars and arrays into plain Python."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, float | np.floating):
        x = float(obj)
        return x if math.isfinite(x) else None
    return obj


def dumps(obj: Any, indent: int | None = 2) -> str:
    return json.dumps(clean(obj), indent=indent, allow_nan=False, default=str)


def write_json(path: Path, obj: Any, indent: int | None = 2) -> None:
    Path(path).write_text(dumps(obj, indent), encoding="utf-8")


def _reject(name: str) -> float:
    raise ValueError(f"non-standard JSON constant {name}: undefined values must be stored as null")


def loads(text: str) -> Any:
    return json.loads(text, parse_constant=_reject)


def read_json(path: Path) -> Any:
    return loads(Path(path).read_text(encoding="utf-8"))
