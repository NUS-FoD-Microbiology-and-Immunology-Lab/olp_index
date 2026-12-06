"""Defaults for the CLI: config/defaults.toml, overridden by config/local.toml (git-ignored), an optional --config
file, then the env vars in ENV."""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repository root (editable install)
CONFIG_DIR = ROOT / "config"
ENV = {"data_dir": "OLP_DATA_DIR", "results_dir": "OLP_RESULTS_DIR"}


def _merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in extra.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(extra: Path | None = None) -> dict:
    cfg = tomllib.loads((CONFIG_DIR / "defaults.toml").read_text())
    for path in (CONFIG_DIR / "local.toml", extra):
        if path is not None and path.exists():
            cfg = _merge(cfg, tomllib.loads(path.read_text()))
    for key, var in ENV.items():
        if os.environ.get(var):
            cfg["paths"][key] = os.environ[var]
    return cfg


def data_file(cfg: dict, key: str) -> Path | None:
    """[paths] entry under data_dir, e.g. data_file(cfg, "counts"); None if data_dir is not set."""
    root = cfg["paths"]["data_dir"]
    return Path(root) / cfg["paths"][key] if root else None


def results_dir(cfg: dict) -> Path:
    return Path(cfg["paths"].get("results_dir") or "results")


def split_column(cfg: dict) -> str:
    """Metadata column of the train / test split: ratio "75:25" -> split_75_25 (1 = train, 2 = test, 0 = excluded)."""
    a, b = cfg["split"]["ratio"].split(":")
    return f"split_{a}_{b}"
