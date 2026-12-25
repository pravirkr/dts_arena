"""Loads a local loki checkout for the comparison scripts. dts_arena itself does
not depend on loki."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import ModuleType

DTS_ROOT = Path(__file__).resolve().parents[1]


def default_root() -> Path:
    """$LOKI_ROOT, or a loki checkout next to this repository."""
    return Path(os.environ.get("LOKI_ROOT", DTS_ROOT.parent / "loki"))


def load(root: Path) -> ModuleType:
    """The compiled module of the checkout at ``root``."""
    sys.path.insert(0, str(root / "src"))
    try:
        from loki import libloki
    except ImportError as exc:
        raise SystemExit(f"Cannot import a built loki from {root}: {exc}") from exc
    if not hasattr(libloki.thresholds, "DescentOptions"):
        raise SystemExit(
            f"The loki module in {root} is older than its DescentOptions API: rebuild it"
        )
    return libloki
