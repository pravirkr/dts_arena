"""EP search wall-clock model from GPU and CPU scoring benchmarks.

Predicts end-to-end EP search wall-clock ratios from the leaves a schedule
scores per stage, so that a statistic cannot win on node counts and lose the
time again in its scoring kernel.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EpWallclockPrediction:
    total_leaves: float
    gpu_score_ns_per_leaf: float
    gpu_score_ms_per_mleaf: float
    gpu_total_rel_vs_ref: float
    cpu_total_rel_vs_ref: float


def _nbins_weight(nbins: int) -> float:
    """0 at N <= 64, 1 at N >= 256, linear between."""
    return float(np.clip((nbins - 64.0) / (256.0 - 64.0), 0.0, 1.0))


def _is_wlse(score_mode: str) -> bool:
    if "wlse" in score_mode:
        return True
    if score_mode == "boxcar_glrt":
        return False
    raise ValueError(f"No EP scoring benchmark for score mode '{score_mode}'")


# Fraction of the exact expf overhead left with the hardware exponential: its
# estimated 0.045 ns against the 0.426 ns of the exact one at N = 64, K = 10.
_SFU_FRACTION = 0.045 / (0.039 + 0.0387 * 10)


def wlse_overhead_ns(nbins: int, nwidths: int, wlse_sfu_exp: bool = False) -> float:
    """Extra ns per leaf of WLSE over GLRT, linear in the number of widths:
    0.039 + 0.0387 K at N = 64 and 0.097 + 0.0283 K at N = 256."""
    t = _nbins_weight(nbins)
    exact = (1.0 - t) * (0.039 + 0.0387 * nwidths) + t * (0.097 + 0.0283 * nwidths)
    return exact * _SFU_FRACTION if wlse_sfu_exp else exact


def _cpu_score_cost(nbins: int, score_mode: str) -> float:
    """CPU scoring cost relative to GLRT: std::exp adds about 10% at N = 64
    and 3% at N = 256."""
    if not _is_wlse(score_mode):
        return 1.0
    t = _nbins_weight(nbins)
    return (1.0 - t) * 1.10 + t * 1.03


def gpu_ns_per_leaf(
    nbins: int,
    nwidths: int,
    score_mode: str = "boxcar_glrt",
    wlse_sfu_exp: bool = False,
) -> float:
    """GPU scoring time in ns per leaf, measured on an RTX 6000 Ada.

    GLRT: 1.703 + 0.2192 K at N = 64 and 7.291 + 0.4311 K at N = 256, linear in
    N between and beyond 256. WLSE adds :func:`wlse_overhead_ns`; its SFU
    variant is an estimate. Other score modes were not measured and raise
    ValueError.
    """
    ns_64 = 1.703 + 0.2192 * nwidths
    ns_256 = 7.291 + 0.4311 * nwidths
    if nbins <= 64:
        base = ns_64 * (nbins / 64.0) ** 0.5
    elif nbins >= 256:
        slope = (ns_256 - ns_64) / (256.0 - 64.0)
        base = ns_256 + slope * (nbins - 256.0)
    else:
        t = (nbins - 64.0) / (256.0 - 64.0)
        base = (1.0 - t) * ns_64 + t * ns_256

    if _is_wlse(score_mode):
        base += wlse_overhead_ns(nbins, nwidths, wlse_sfu_exp)
    return float(base)


def predict_ep_wallclock_ratio(
    cand_stage_scored: Sequence[float],
    ref_stage_scored: Sequence[float],
    nbins: int,
    nwidths: int,
    cand_score_mode: str = "boxcar_glrt",
    ref_score_mode: str = "boxcar_glrt",
    cand_wlse_sfu_exp: bool = False,
    gpu_score_share: float | None = None,
    cpu_boxcar_share: float | None = None,
    ref_nwidths: int | None = None,
    ref_wlse_sfu_exp: bool = False,
) -> EpWallclockPrediction:
    """Predict GPU and CPU EP wall-clock ratio (cand / ref).

    Combines measured leaf ratio (sum_s B_s n_{s-1}) with per-leaf scorer ALU
    cost and the measured scoring fraction of the EP runtime:
      - GPU score-kernel share of saturated EP window: ~0.73 at N=64, ~0.56 at N=256
      - CPU SIMD boxcar share of EP window: 0.82 (N=64) to 0.97 (N=256)
    """
    cand_leaves = float(np.sum(cand_stage_scored))
    ref_leaves = max(float(np.sum(ref_stage_scored)), 1e-9)
    leaf_ratio = cand_leaves / ref_leaves

    ns_cand = gpu_ns_per_leaf(nbins, nwidths, cand_score_mode, cand_wlse_sfu_exp)
    ns_ref = gpu_ns_per_leaf(
        nbins,
        nwidths if ref_nwidths is None else ref_nwidths,
        ref_score_mode,
        ref_wlse_sfu_exp,
    )
    gpu_alu_mult = ns_cand / max(ns_ref, 1e-9)

    if gpu_score_share is None:
        t = _nbins_weight(nbins)
        gpu_score_share = (1.0 - t) * 0.728 + t * 0.560
    if cpu_boxcar_share is None:
        t = _nbins_weight(nbins)
        cpu_boxcar_share = (1.0 - t) * 0.82 + t * 0.97

    # Non-scoring per-leaf work scales with leaf_ratio; scoring scales with
    # leaf_ratio * alu_mult.
    gpu_rel = leaf_ratio * ((1.0 - gpu_score_share) + gpu_score_share * gpu_alu_mult)

    cpu_alu_mult = _cpu_score_cost(nbins, cand_score_mode) / _cpu_score_cost(
        nbins, ref_score_mode
    )
    cpu_rel = leaf_ratio * ((1.0 - cpu_boxcar_share) + cpu_boxcar_share * cpu_alu_mult)

    return EpWallclockPrediction(
        total_leaves=cand_leaves,
        gpu_score_ns_per_leaf=ns_cand,
        gpu_score_ms_per_mleaf=ns_cand,  # ns/leaf == ms / 1e6 leaves
        gpu_total_rel_vs_ref=float(gpu_rel),
        cpu_total_rel_vs_ref=float(cpu_rel),
    )
