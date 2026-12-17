"""Project settings and reproducibility helpers."""

from __future__ import annotations

import os
import random
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    """Read config.yaml once and reuse it."""
    with open(PROJECT_ROOT / "config.yaml", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def project_path(name: str) -> Path:
    """Return the folder called `name` in config.yaml, creating it if needed."""
    path = PROJECT_ROOT / load_config()["paths"][name]
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed: int | None = None) -> int:
    """Fix all random number generators so runs can be repeated.

    Returns the seed that was used (config.yaml's seed if none is given).
    """
    import torch  # imported here so that classical-only code starts quickly

    seed = load_config()["seed"] if seed is None else seed
    os.environ["PYTHONHASHSEED"] = str(seed)  # affects child processes only
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds the GPU
    return seed
