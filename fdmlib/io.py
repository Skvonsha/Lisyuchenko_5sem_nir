"""Serialization helpers for experiment results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def save_json(path: str | Path, payload: dict[str, Any]) -> Path:
    """Write a JSON file with UTF-8 encoding and sorted keys."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def save_fields(path: str | Path, fields: dict[str, np.ndarray]) -> Path:
    """Write named arrays into a compressed NumPy archive."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **fields)
    return target


def load_metrics(path: str | Path) -> dict[str, Any]:
    """Read a metrics file produced by the experiment pipeline."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
