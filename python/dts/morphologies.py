"""Pulse-shape comparisons, red-noise presets, WLSE weights and the skewed-V check."""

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
    """Load frozen WLSE weights (columns O, A, B, C, X) from data/wlse_weights.json.

    When the target width bank differs from the frozen table (OOD ducy_max/wtsp),
    interpolates the log-ratio log(col / O) in log-odds duty space log(w/(N-w))
    and multiplies by the analytic OUP4 prior on the target bank.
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


def _shape_h1_scores(
    engine: BankEngine, morph: MorphologySpec, m_idx: int, n_h1: int, seed: int
) -> np.ndarray:
    """Unpruned (nstages, n_h1) signal scores of one shape. The random numbers
    depend on the shape and the seed only, so two schedules are compared on the
    same trials."""
    return np.asarray(
        engine.simulate_h1_scores_for_profile(
            morph.profile, morph.target_snr, n_h1, seed + 100 + m_idx
        )
    )


def shape_pds(
    engine: BankEngine,
    thresholds: np.ndarray,
    morphologies: list[MorphologySpec],
    n_h1: int = 1 << 17,
    seed: int = 0xCA117001,
) -> np.ndarray:
    """Single-pass Pd of every shape, on the trials that
    :func:`compute_call7_and_binder` uses for the same ``n_h1`` and ``seed``."""
    thr = np.asarray(thresholds, dtype=np.float32)[:, None]
    return np.array(
        [
            np.all(_shape_h1_scores(engine, morph, i, n_h1, seed) > thr, axis=0).mean()
            for i, morph in enumerate(morphologies)
        ]
    )


def max_l_ratio(
    cand_c: float,
    cand_pds: np.ndarray,
    ref_c: float,
    ref_pds: np.ndarray,
) -> tuple[float, int]:
    """maxL/L0 = max_m (C / Pd_m) / (C0 / Pd0_m) and the shape index that
    attains it. A shape that the reference never detects is left out."""
    cand = np.asarray(cand_pds, dtype=np.float64)
    ref = np.asarray(ref_pds, dtype=np.float64)
    if not np.any(ref > 0.0):
        raise ValueError("max_l_ratio: the reference detects no shape")
    ratio = np.full(ref.shape, -np.inf)
    seen = ref > 0.0
    with np.errstate(divide="ignore"):
        ratio[seen] = (cand_c / ref_c) * ref[seen] / cand[seen]
    worst = int(np.argmax(ratio))
    return float(ratio[worst]), worst


def compute_call7_and_binder(
    cand_engine: BankEngine,
    cand_thresholds: np.ndarray,
    ref_pds: np.ndarray,
    morphologies: list[MorphologySpec],
    n_h0: int = 1 << 18,
    n_h1: int = 1 << 17,
    seed: int = 0xCA117001,
    ref_c: float | None = None,
    noise_seed: int | None = None,
) -> dict[str, Any]:
    """Cost of a schedule once it detects every shape at least as often as a
    reference does.

    One common shift, in units of the signal standard deviation of the first
    shape at every stage, is applied to ``cand_thresholds``: the smallest one
    with Pd_m >= ref_pds[m] on all shapes. ``call7`` is the noise cost at that
    shift and ``binder`` the shape that sets it.

    A trial survives a shift h exactly when h > max_s (gamma_s - x_s) / sd_s,
    so the shift of a shape is an order statistic of that maximum over its
    signal trials. It has no search range and needs no noise simulation.
    ``unshifted_pds`` and ``shape_pds`` are the Pd of every shape before and
    after the shift, on those trials.

    With ``ref_c``, the cost of the reference, the result also has
    ``call7_over_c0``. Costing the reference by ``evaluate`` with ``n_h0`` and
    ``noise_seed`` too puts both costs on the same noise trials.
    """
    ref = np.asarray(ref_pds, dtype=np.float64)
    if ref.shape != (len(morphologies),):
        raise ValueError("compute_call7_and_binder: one reference Pd per shape")
    if not np.all((ref >= 0.0) & (ref <= 1.0)):
        raise ValueError("compute_call7_and_binder: ref_pds must be in [0, 1]")
    gamma = np.asarray(cand_thresholds, dtype=np.float64)

    sd_s = np.empty(0)
    req_h = np.full(len(morphologies), -np.inf)
    needs = []
    for m_idx, morph in enumerate(morphologies):
        x = _shape_h1_scores(cand_engine, morph, m_idx, n_h1, seed)
        if m_idx == 0:
            sd_s = np.maximum(x.std(axis=1, dtype=np.float64), 0.05)
        need = np.max((gamma[:, None] - x) / sd_s[:, None], axis=0)
        needs.append(need)
        k = int(np.ceil(ref[m_idx] * n_h1 - 1e-6))
        if k > 0:
            req_h[m_idx] = np.partition(need, k - 1)[k - 1]

    binder_idx = int(np.argmax(req_h))
    if not np.isfinite(req_h[binder_idx]):
        raise ValueError("compute_call7_and_binder: every reference Pd is zero")
    # Strictly above the order statistic, by more than a float32 rounding.
    h_star = float(req_h[binder_idx]) + 1e-5
    matched_thr = (gamma - h_star * sd_s).astype(np.float32)

    rep = cand_engine.evaluate(
        matched_thr,
        n_h0=n_h0,
        n_h1=1024,
        seed=seed + 999 if noise_seed is None else noise_seed,
    )
    out = {
        "call7": float(rep["real_c"]),
        "binder": morphologies[binder_idx].name,
        "shift_z": h_star,
        "required_shift_z": req_h,
        "thresholds": matched_thr,
        "peak_n": float(rep["peak_n"]),
        "shape_names": [m.name for m in morphologies],
        "unshifted_pds": np.array([np.mean(need < 0.0) for need in needs]),
        "shape_pds": np.array([np.mean(need < h_star) for need in needs]),
        "stage_scored": rep["stage_scored"],
    }
    if ref_c is not None:
        out["call7_over_c0"] = out["call7"] / float(ref_c)
    return out


def red_noise_presets(
    nbins: int, ducy_max: float = 0.3, wtsp: float = 1.5
) -> dict[str, tuple[float, float]]:
    """Standard red-noise stress presets:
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
    invariance diagnostic.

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
    "max_l_ratio",
    "red_noise_presets",
    "shape_pds",
    "skewed_v_null_invariance_check",
    "standard_7_morphologies",
]
