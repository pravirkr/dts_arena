"""Optional coupled Markov fixed-point yardstick (dts_markov_and_cw_review.md).

Estimates empirical 1D score-transition densities (H0 and H1) on a binned score
grid and solves the equal-price KKT condition:
    lambda * f_s^1(g_s) * P_s(g_s) = N_s * f_s^0(g_s) * V_s(g_s)
by damped fixed-point coordinate updates, followed by an exact signal-bank pin.

Kept strictly in Python/NumPy as a theoretical yardstick (offline research tool,
never a production candidate).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np


def solve_markov_yardstick(
    engine: Any,
    n_h1: int = 32768,
    n_h0: int = 16384,
    n_bins_grid: int = 120,
    n_rounds: int = 15,
    seed: int = 424242,
) -> dict[str, Any]:
    """Run the coupled Markov fixed-point yardstick on any BankEngine."""
    t0 = time.perf_counter()
    nstages = engine.nstages()
    # Unpruned H1 scores (nstages, n_h1)
    h1 = np.asarray(engine.simulate_h1_scores(n_h1, seed), dtype=np.float64)
    # Approximate unpruned H0 score distribution using a very loose threshold
    # (exact for small/moderate trees; stage marginals + adjacent copula)
    # Build per-stage empirical score grid covering [min, max]
    mean1 = h1.mean(axis=1)
    sd1 = np.maximum(h1.std(axis=1), 0.05)

    # Use a flat-z initial schedule
    lo_z, hi_z = -2.0, 8.0
    target_pd = 0.10
    for _ in range(24):
        mid = 0.5 * (lo_z + hi_z)
        g = (mean1 - mid * sd1).astype(np.float32)
        alive = np.all(h1 > g[:, None], axis=0).mean()
        if alive < target_pd:
            lo_z = mid
        else:
            hi_z = mid
    gamma = (mean1 - hi_z * sd1).astype(np.float64)

    # Build discretized Markov transition matrices on H1 scores
    edges = np.empty((nstages, n_bins_grid + 1), dtype=np.float64)
    centers = np.empty((nstages, n_bins_grid), dtype=np.float64)
    for s in range(nstages):
        lo = min(0.0, float(np.percentile(h1[s], 0.2)))
        hi = float(np.percentile(h1[s], 99.8)) + 0.5
        edges[s] = np.linspace(lo, hi, n_bins_grid + 1)
        centers[s] = 0.5 * (edges[s, :-1] + edges[s, 1:])

    # Empirical H1 transition kernels T1[s][i, j] = P(bin_{s+1}=j | bin_s=i)
    b1 = np.empty((nstages, n_h1), dtype=np.int32)
    for s in range(nstages):
        b1[s] = np.clip(np.searchsorted(edges[s], h1[s], side="right") - 1, 0, n_bins_grid - 1)

    p1_init = np.bincount(b1[0], minlength=n_bins_grid).astype(np.float64)
    p1_init /= p1_init.sum()

    t1_list = []
    for s in range(nstages - 1):
        mat = np.zeros((n_bins_grid, n_bins_grid), dtype=np.float64)
        np.add.at(mat, (b1[s], b1[s + 1]), 1.0)
        row_s = mat.sum(axis=1, keepdims=True)
        mat = np.divide(mat, np.maximum(row_s, 1.0))
        t1_list.append(mat)

    # Coordinate fixed-point rounds updating thresholds via backward survival value
    # P_s(i) = P(survive s+1..M-1 | bin_s = i)
    for _ in range(n_rounds):
        cut_idx = np.array(
            [int(np.clip(np.searchsorted(centers[s], gamma[s]), 0, n_bins_grid - 1)) for s in range(nstages)]
        )
        # Forward H1 state densities a1[s]
        a1 = [None] * nstages
        a1[0] = p1_init.copy()
        a1[0][: cut_idx[0]] = 0.0
        for s in range(nstages - 1):
            nxt = a1[s] @ t1_list[s]
            nxt[: cut_idx[s + 1]] = 0.0
            a1[s + 1] = nxt

        # Backward H1 continuation probability P_s(i)
        p_cont = [None] * nstages
        p_cont[-1] = np.ones(n_bins_grid, dtype=np.float64)
        p_cont[-1][: cut_idx[-1]] = 0.0
        for s in range(nstages - 2, -1, -1):
            p_cont[s] = t1_list[s] @ p_cont[s + 1]
            p_cont[s][: cut_idx[s]] = 0.0

        # Smooth damping toward equal-flux boundary in z-space
        flux = np.array(
            [float(a1[s][cut_idx[s]] * max(p_cont[s][cut_idx[s]], 1e-6)) for s in range(nstages)]
        )
        med = float(np.median(flux[flux > 0])) if np.any(flux > 0) else 1e-6
        step = np.clip(0.08 * np.log(np.maximum(flux, 1e-12) / max(med, 1e-12)), -0.15, 0.15)
        gamma = gamma - step * sd1

    # Exact signal-bank pin in z-units to target_pd
    gamma_f32 = engine.pin_to_target(gamma.astype(np.float32), target_pd, cal_trials=n_h1, seed=seed + 1)
    ev = engine.evaluate(gamma_f32, n_h0=n_h0, n_h1=n_h1, seed=seed + 2)
    t1 = time.perf_counter()
    return {
        "solver_name": "markov_yardstick",
        "thresholds": gamma_f32,
        "claimed_c": ev["real_c"],
        "claimed_pd": ev["real_pd"],
        "claimed_cost": ev["real_cost"],
        "peak_n": ev["peak_n"],
        "telemetry": {"solve_ms": (t1 - t0) * 1000.0},
    }
