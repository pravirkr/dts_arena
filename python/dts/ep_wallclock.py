"""EP search wall-clock transfer model calibrated from loki Probe 4 GPU & CPU benchmarks.

Predicts end-to-end EP search wall-clock ratios from DTS per-stage scored leaf
counts so new pruning statistics cannot claim fake node-count wins that regress
in EP wall-clock time (see loki GPU_BENCHMARK_REPORT.md & Probe 4).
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


def gpu_ns_per_leaf(
    nbins: int,
    nwidths: int,
    score_mode: str = "boxcar_glrt",
    wlse_sfu_exp: bool = False,
) -> float:
    """loki Probe 4 GPU ep_shift_add_score time in ns/leaf.

    Empirical linear curves (RTX 6000 Ada, sm_89):
      - N = 64:  1.703 + 0.2192 * K  ns/leaf (GLRT)
      - N = 256: 7.291 + 0.4311 * K  ns/leaf (GLRT)
      - exact-expf WLSE overhead: +0.434 ns/leaf (N<=64), +0.457 ns/leaf (N>=256)
      - SFU __expf WLSE overhead: ~+0.045 ns/leaf (1 SFU ex2.approx instruction)
    For intermediate/other nbins, interpolates linearly in nbins.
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

    if "wlse" in score_mode:
        if wlse_sfu_exp:
            base += 0.045
        else:
            t = np.clip((nbins - 64.0) / (256.0 - 64.0), 0.0, 1.0)
            base += float((1.0 - t) * 0.434 + t * 0.457)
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
) -> EpWallclockPrediction:
    """Predict GPU and CPU EP wall-clock ratio (cand / ref).

    Combines measured leaf ratio (sum_s B_s n_{s-1}) with per-leaf scorer ALU
    cost and loki's empirical scoring fraction of EP runtime:
      - GPU score-kernel share of saturated EP window: ~0.73 at N=64, ~0.56 at N=256
      - CPU SIMD boxcar share of EP window: 0.82 (N=64) to 0.97 (N=256)
    """
    cand_leaves = float(np.sum(cand_stage_scored))
    ref_leaves = max(float(np.sum(ref_stage_scored)), 1e-9)
    leaf_ratio = cand_leaves / ref_leaves

    ns_cand = gpu_ns_per_leaf(nbins, nwidths, cand_score_mode, cand_wlse_sfu_exp)
    ns_ref = gpu_ns_per_leaf(nbins, nwidths, ref_score_mode, False)
    gpu_alu_mult = ns_cand / max(ns_ref, 1e-9)

    if gpu_score_share is None:
        t = float(np.clip((nbins - 64.0) / (256.0 - 64.0), 0.0, 1.0))
        gpu_score_share = (1.0 - t) * 0.728 + t * 0.560
    if cpu_boxcar_share is None:
        t = float(np.clip((nbins - 64.0) / (256.0 - 64.0), 0.0, 1.0))
        cpu_boxcar_share = (1.0 - t) * 0.82 + t * 0.97

    # Non-scoring per-leaf work scales with leaf_ratio; scoring scales with
    # leaf_ratio * alu_mult.
    gpu_rel = leaf_ratio * ((1.0 - gpu_score_share) + gpu_score_share * gpu_alu_mult)

    # On CPU, exact std::exp in WLSE adds ~10% per width evaluation when N=64,
    # ~3% at N=256.
    cpu_alu_mult = 1.0
    if "wlse" in cand_score_mode and "wlse" not in ref_score_mode:
        t = float(np.clip((nbins - 64.0) / (256.0 - 64.0), 0.0, 1.0))
        cpu_alu_mult = (1.0 - t) * 1.10 + t * 1.03
    cpu_rel = leaf_ratio * ((1.0 - cpu_boxcar_share) + cpu_boxcar_share * cpu_alu_mult)

    return EpWallclockPrediction(
        total_leaves=cand_leaves,
        gpu_score_ns_per_leaf=ns_cand,
        gpu_score_ms_per_mleaf=ns_cand,  # ns/leaf == ms / 1e6 leaves
        gpu_total_rel_vs_ref=float(gpu_rel),
        cpu_total_rel_vs_ref=float(cpu_rel),
    )
