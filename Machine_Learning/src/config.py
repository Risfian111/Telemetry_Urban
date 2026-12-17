"""Config loader. Semua path di settings.yaml relatif terhadap ROOT (folder Machine_Learning)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"


def load_yaml(name: str) -> dict[str, Any]:
    with open(CONFIG_DIR / name, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_settings() -> dict[str, Any]:
    return load_yaml("settings.yaml")


def path(cfg: dict[str, Any], key: str) -> Path:
    """Resolve paths.<key> menjadi absolute path (path absolut dipakai apa adanya)."""
    return ROOT / cfg["paths"][key]


def apply_output_root(cfg: dict[str, Any], root: Path) -> dict[str, Any]:
    """Arahkan semua KELUARAN (processed, artifacts, reports) ke folder lain; raw tidak diubah."""
    root = Path(root).resolve()
    cfg["paths"]["processed_dir"] = str(root / "data" / "processed")
    cfg["paths"]["artifacts_dir"] = str(root / "models" / "artifacts")
    cfg["paths"]["reports_dir"] = str(root / "reports")
    return cfg
