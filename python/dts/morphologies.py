"""7-morphology evaluation, OOD/red-noise presets, T78 weights, and skewed-V check."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from . import (
    BankEngine,
    MorphologySpec,
    calibrate_red_noise_q,
    compute_wlse_priors,
    generate_box_widths,
    standard_7_morphologies,
)

_WEIGHTS_PATH = Path(__file__).resolve().parents[2] / "data" / "wlse_weights.json"


def load_wlse_weights(
    nbins: int,
    snr_final: float,
    column: str = "C",
    widths: list[int] | None = None,
) -> list[float]:
    """Load frozen WLSE weights (O, A, B, C/T78, X) from data/wlse_weights.json.

    When the target width bank differs from the frozen table (OOD ducy_max/wtsp),
    interpolates the log-ratio log(col / O) in log-odds duty space log(w/(N-w))
    and multiplies by the analytic OUP4 prior on the target bank (matching loki
    GPU_BENCHMARK_REPORT.md §1).
    """
    with _WEIGHTS_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)["regimes"]

    # Pick closest regime key
    nb_key = 64 if abs(nbins - 64) <= abs(nbins - 256) else 256
    snr_key = "10.0" if abs(snr_final - 10.0) <= abs(snr_final - 7.5) else "7.5"
    reg = data[f"{nb_key}_{snr_key}"]
    ref_w = np.asarray(reg["widths"], dtype=np.float64)
    ref_o = np.asarray(reg["O"], dtype=np.float64)
    ref_c = np.asarray(reg[column], dtype=np.float64)

    if widths is None:
        widths = list(generate_box_widths(nbins, 0.3, 1.5))

    if nbins == nb_key and list(widths) == [int(x) for x in ref_w]:
        p = ref_c / ref_c.sum()
        return [float(x) for x in p]

    # Log-odds duty interpolation of C/O tilt onto the target bank's OUP4 prior
    ref_lo = np.log(ref_w / (nb_key - ref_w))
    log_tilt = np.log(np.maximum(ref_c, 1e-12) / np.maximum(ref_o, 1e-12))

    tgt_w = np.asarray(widths, dtype=np.float64)
    tgt_lo = np.log(tgt_w / (nbins - tgt_w))
    interp_tilt = np.interp(tgt_lo, ref_lo, log_tilt)

    base_oup4 = np.asarray(
        compute_wlse_priors(nbins, [int(x) for x in widths], "boxcar_wlse_oup4"),
        dtype=np.float64,
    )
    out = base_oup4 * np.exp(interp_tilt)
    out /= out.sum()
    return [float(x) for x in out]


def compute_call7_and_binder(
    cand_engine: BankEngine,
    cand_thresholds: np.ndarray,
    ref_pds: np.ndarray,
    morphologies: list[MorphologySpec],
    n_h0: int = 1 << 18,
    n_h1: int = 1 << 17,
    seed: int = 0xCA117001,
) -> dict[str, Any]:
    """Compute simultaneous 7-morphology matched cost Call7, binder shape, and maxL.

    Finds the smallest common shift (in ref10 signal-SD units) so cand_thresholds
    achieves Pd_m >= ref_pds[m] on ALL 7 morphologies simultaneously (EP_joint_pruning.md).
    """
    # Estimate per-stage signal SD on ref10
    h1_ref = cand_engine.simulate_h1_scores_for_profile(
        morphologies[0].profile, morphologies[0].target_snr, min(n_h1, 16384), seed
    ) if hasattr(cand_engine, "simulate_h1_scores_for_profile") else cand_engine.simulate_h1_scores(min(n_h1, 16384), seed)
    sd_s = np.maximum(h1_ref.std(axis=1), 0.05)

    # Evaluate each shape's unshifted margins via bisection on common z-shift h
    # (gamma' = gamma - h * sd_s; positive h relaxes thresholds)
    req_h = np.zeros(len(morphologies), dtype=np.float64)
    for m_idx, morph in enumerate(morphologies):
        target_p = float(ref_pds[m_idx])
        lo, hi = -2.0, 2.0
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            shifted = (cand_thresholds - mid * sd_s).astype(np.float32)
            rep = cand_engine.evaluate_morphologies(
                shifted, [morph], n_h0=1024, n_h1=min(n_h1, 32768), seed=seed + 100 + m_idx
            )
            if rep["shape_pds"][0] < target_p:
                lo = mid
            else:
                hi = mid
        req_h[m_idx] = hi

    binder_idx = int(np.argmax(req_h))
    h_star = float(req_h[binder_idx])
    matched_thr = (cand_thresholds - h_star * sd_s).astype(np.float32)

    final_rep = cand_engine.evaluate_morphologies(
        matched_thr, morphologies, n_h0=n_h0, n_h1=n_h1, seed=seed + 999
    )
    return {
        "call7": float(final_rep["real_c"]),
        "binder": morphologies[binder_idx].name,
        "shift_z": h_star,
        "peak_n": float(final_rep["peak_n"]),
        "max_l": float(final_rep["max_l"]),
        "worst_l_shape": str(final_rep["worst_l_shape"]),
        "shape_names": list(final_rep["shape_names"]),
        "shape_pds": [float(x) for x in final_rep["shape_pds"]],
        "stage_scored": final_rep["stage_scored"],
    }


def red_noise_presets(nbins: int, ducy_max: float = 0.3, wtsp: float = 1.5) -> dict[str, tuple[float, float]]:
    """Standard red-noise stress presets from EP_joint_pruning.md:
      - red_a1_sd125: alpha=1.0, largest-width null std = 1.25
      - red_a2_sd175: alpha=2.0, largest-width null std = 1.75
    Returns {name: (alpha, q)}.
    """
    max_w = int(generate_box_widths(nbins, ducy_max, wtsp)[-1])
    return {
        "white": (0.0, 0.0),
        "red_a1_sd125": (1.0, float(calibrate_red_noise_q(nbins, max_w, 1.0, 1.25))),
        "red_a2_sd175": (2.0, float(calibrate_red_noise_q(nbins, max_w, 2.0, 1.75))),
    }


def skewed_v_null_invariance_check(
    nbins: int = 64,
    nprofiles: int = 16384,
    skew_ratio: tuple[float, float] = (10.0, 190.0),
    ducy_max: float = 0.3,
    wtsp: float = 1.5,
    seed: int = 2026,
) -> dict[str, float]:
    """Lightweight standalone single-stage 10:190 heteroscedastic V null p99
    invariance diagnostic (HANDOFF_BRIEF.md:94; zero C++/CUDA EV bloat).

    Compares single-stage null p99 of centered heteroscedastic boxcar GLRT
    under uniform V=1 vs 10:190 step-skewed V (half bins V=10, half V=190).
    """
    rng = np.random.default_rng(seed)
    widths = list(generate_box_widths(nbins, ducy_max, wtsp))

    def _ev_max_glrt(v_vec: np.ndarray) -> np.ndarray:
        e = rng.normal(0.0, np.sqrt(v_vec), size=(nprofiles, nbins))
        v_tot = float(v_vec.sum())
        sqrt_vtot = np.sqrt(v_tot)
        mu = e.sum(axis=1, keepdims=True) / v_tot
        c = e - mu * v_vec[None, :]
        c2 = np.concatenate([c, c], axis=1)
        v2 = np.concatenate([v_vec, v_vec])
        pc = np.concatenate([np.zeros((nprofiles, 1)), np.cumsum(c2, axis=1)], axis=1)
        pv = np.concatenate([[0.0], np.cumsum(v2)])
        best = np.full(nprofiles, -np.inf)
        for w in widths:
            cw = pc[:, w : w + nbins] - pc[:, :nbins]
            vw = pv[w : w + nbins] - pv[:nbins]
            voff = v_tot - vw
            z = (cw * sqrt_vtot) / np.sqrt(vw * voff)[None, :]
            best = np.maximum(best, z.max(axis=1))
        return best

    v_unif = np.ones(nbins, dtype=np.float64)
    v_skew = np.empty(nbins, dtype=np.float64)
    v_skew[: nbins // 2] = skew_ratio[0]
    v_skew[nbins // 2 :] = skew_ratio[1]

    z_unif = _ev_max_glrt(v_unif)
    z_skew = _ev_max_glrt(v_skew)
    p99_unif = float(np.percentile(z_unif, 99.0))
    p99_skew = float(np.percentile(z_skew, 99.0))
    return {
        "p99_uniform": p99_unif,
        "p99_skewed": p99_skew,
        "delta_p99": abs(p99_skew - p99_unif),
    }


__all__ = [
    "compute_call7_and_binder",
    "load_wlse_weights",
    "red_noise_presets",
    "skewed_v_null_invariance_check",
    "standard_7_morphologies",
]
