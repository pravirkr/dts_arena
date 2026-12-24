"""3-layer branching pattern loader and synthetic adversarial generators."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

_CATALOG_PATH = Path(__file__).resolve().parents[2] / "data" / "branching_catalog.json"


def load_catalog(path: Path | str | None = None) -> dict[str, dict[str, Any]]:
    """Load the frozen real-loki branching catalog keyed by pattern id."""
    p = Path(path) if path is not None else _CATALOG_PATH
    with p.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return {entry["id"]: entry for entry in raw["patterns"]}


def get_pattern(pattern_id: str, path: Path | str | None = None) -> np.ndarray:
    """Return a float32 1D branching pattern array from the catalog."""
    cat = load_catalog(path)
    if pattern_id not in cat:
        raise KeyError(f"Unknown pattern '{pattern_id}'. Available: {sorted(cat)}")
    return np.asarray(cat[pattern_id]["branching"], dtype=np.float32)


def list_patterns(
    category: str | None = None, path: Path | str | None = None
) -> list[str]:
    """List pattern ids in the catalog, optionally filtered by category."""
    cat = load_catalog(path)
    if category is None:
        return list(cat.keys())
    return [k for k, v in cat.items() if v.get("category") == category]


def get_chained_sequence(
    chain_id: str = "ep_3p_chain", path: Path | str | None = None
) -> list[dict[str, Any]]:
    """Return ordered list of region entries belonging to a multi-region EP chain."""
    cat = load_catalog(path)
    regions = [
        v for v in cat.values() if v.get("meta", {}).get("chain_id") == chain_id
    ]
    regions.sort(key=lambda e: int(e["meta"].get("region_idx", 0)))
    return regions


# ---------------------------------------------------------------------------
# Layer 2 — Synthetic adversarial branching generators
# ---------------------------------------------------------------------------


def uniform_geometric(nstages: int, factor: float = 1.25) -> np.ndarray:
    """Constant branching multiplier B_s = factor at every stage."""
    return np.full(nstages, factor, dtype=np.float32)


def all_ones(nstages: int = 127) -> np.ndarray:
    """No-branching control tree (dts-report.tex §09)."""
    return np.ones(nstages, dtype=np.float32)


def early_burst(
    nstages: int = 127, burst_factor: float = 9.0, stride: int = 8
) -> np.ndarray:
    """Early-burst tree matching dts-report.tex §09: B_i = burst_factor at
    i = 1, 1 + stride, ... < floor(nstages / 2) and 1 elsewhere."""
    b = np.ones(nstages, dtype=np.float32)
    half = nstages // 2
    for i in range(1, half, stride):
        b[i] = burst_factor
    return b


def reversed_burst(
    nstages: int = 127, burst_factor: float = 9.0, stride: int = 8
) -> np.ndarray:
    """Time-reversed early_burst tree (same total product, late load)."""
    return early_burst(nstages, burst_factor, stride)[::-1].copy()


def late_burst(
    nstages: int = 127, burst_factor: float = 12.0, n_bursts: int = 4
) -> np.ndarray:
    """Concentrated bursts in the final quarter of stages."""
    b = np.ones(nstages, dtype=np.float32)
    start = int(0.75 * nstages)
    idxs = np.linspace(start, nstages - 1, n_bursts, dtype=int)
    b[idxs] = burst_factor
    return b


def heavy_tail(
    nstages: int = 127, total_log10_templates: float = 8.0, power: float = 1.5
) -> np.ndarray:
    """Smoothly decaying power-law branching load with fixed total product."""
    s = np.arange(1, nstages + 1, dtype=np.float64)
    w = s ** (-power)
    w /= w.sum()
    log_b = w * (total_log10_templates * np.log(10.0))
    return np.exp(log_b).astype(np.float32)


def cw_89_stage(total_log10_templates: float = 9.0) -> np.ndarray:
    """89-stage semi-coherent CW-like branching profile (front-loaded geometric
    splits mimicking Einstein@Home / pruningCW 89-segment searches)."""
    nstages = 89
    b = np.ones(nstages, dtype=np.float64)
    # Typical semi-coherent CW refinement: strong early frequency/spindown
    # splits transitioning to ~1.15-1.30 per segment in the middle and tapering.
    s = np.arange(nstages, dtype=np.float64)
    weights = np.exp(-s / 28.0) + 0.12
    weights /= weights.sum()
    b = np.exp(weights * (total_log10_templates * np.log(10.0)))
    return b.astype(np.float32)


def dts_report_10_tree_suite() -> dict[str, dict[str, Any]]:
    """Exact 10-tree synthetic suite from dts-report.tex §09."""
    b127 = early_burst(127, 9.0, 8)
    return {
        "4_early": {"branching": early_burst(4, 9.0, 8), "snr_final": 9.0},
        "8_early": {"branching": early_burst(8, 9.0, 8), "snr_final": 9.0},
        "16_early": {"branching": early_burst(16, 9.0, 8), "snr_final": 9.0},
        "32_early": {"branching": early_burst(32, 9.0, 8), "snr_final": 9.0},
        "64_early": {"branching": early_burst(64, 9.0, 8), "snr_final": 9.0},
        "127_reversed": {
            "branching": reversed_burst(127, 9.0, 8),
            "snr_final": 9.0,
        },
        "127_all_ones": {"branching": all_ones(127), "snr_final": 9.0},
        "32_prefix": {
            "branching": b127[:32].copy(),
            "snr_final": float(9.0 * np.sqrt(33.0 / 128.0)),
        },
        "127_early": {"branching": b127, "snr_final": 9.0},
        "127_early_snr6": {"branching": b127, "snr_final": 6.0},
    }
