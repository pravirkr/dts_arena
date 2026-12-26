"""Rule-based threshold schemes: the baselines that no optimisation is behind.

- ``bound``: the noise-free growth of the signal, S/N^2 proportional to time.
- ``trials``: the lower of that and the score one noise trial in N exceeds,
  with N the number of nodes of the unpruned tree at that stage.
- ``constant_load``: full branching over the first stages, then a noise survival
  of 1 / B_s, which keeps the number of nodes constant.

The first two follow from the branching pattern and the design S/N alone and
take the Pd they get. The last one has one free number, the stages it leaves
open: it takes the fewest that reach the problem's ``min_pd``.
"""

from __future__ import annotations

import time
from statistics import NormalDist
from typing import Any

import numpy as np

OPEN = -1e6  # a threshold that every score passes


def bound_scheme(nstages: int, snr_final: float) -> np.ndarray:
    """Mean S/N of a known pulse after s + 2 of the nstages + 1 segments."""
    return snr_final * np.sqrt((np.arange(nstages) + 2.0) / (nstages + 1.0))


def trials_scheme(branching: np.ndarray, snr_final: float) -> np.ndarray:
    """The bound, capped at the normal quantile 1 - 1 / N_s."""
    log_nodes = np.cumsum(np.log(np.asarray(branching, dtype=np.float64)))
    normal = NormalDist()
    cap = []
    for x in log_nodes:
        if x <= 0.0:
            cap.append(OPEN)
        elif x <= 700.0:
            cap.append(-normal.inv_cdf(float(np.exp(-x))))
        else:
            # Asymptotic inverse normal tail: Phi^{-1}(1 - e^{-x}) ~ sqrt(2x - ln(4 pi x)).
            cap.append(float(np.sqrt(2.0 * x - np.log(4.0 * np.pi * x))))
    return np.minimum(bound_scheme(len(cap), snr_final), cap)


def constant_load_scheme(
    engine: Any,
    n_open: int,
    n_h0: int,
    seed: int,
    start: np.ndarray | None = None,
    tol: float = 0.005,
) -> np.ndarray:
    """Thresholds with noise survival 1 in the first ``n_open`` stages and
    1 / B_s in the others.

    The threshold of a stage is a quantile of the noise scores that the earlier
    thresholds leave. All stages are updated together on the same random
    numbers, until no threshold moves by more than ``tol``.
    """
    branching = np.asarray(engine.problem.branching_pattern, dtype=np.float64)
    m = branching.size
    keep = np.clip(np.rint(n_h0 / branching), 1, n_h0).astype(int)
    gated = (np.arange(m) >= n_open) & (keep < n_h0)
    gamma = np.full(m, OPEN) if start is None else np.where(gated, start, OPEN)
    for _ in range(m + 1):  # stage s is exact after s + 1 rounds
        scores = engine.simulate_h0_genealogy(gamma.astype(np.float32), n_h0, seed)["scores"]
        new = gamma.copy()
        for s in np.flatnonzero(gated):
            cut = n_h0 - keep[s] - 1
            new[s] = np.partition(scores[s], cut)[cut]
        change = np.abs(new - gamma).max()
        gamma = new
        if change <= tol:
            break
    return gamma


def _constant_load(engine: Any, n_h0: int, n_h1: int, seed: int) -> tuple[np.ndarray, int]:
    """The constant load with the fewest open stages that reaches min_pd."""
    h1 = engine.simulate_h1_scores(n_h1, seed)
    target = float(engine.problem.min_pd)

    def attempt(n_open: int, start: np.ndarray | None, tol: float) -> tuple[np.ndarray, float]:
        gamma = constant_load_scheme(engine, n_open, n_h0, seed + 1, start, tol)
        return gamma, float(np.mean(np.all(h1 > gamma[:, None], axis=0)))

    # Opening a stage without branching changes nothing. Pd grows along this
    # list, up to 1 with every stage open.
    branching = np.asarray(engine.problem.branching_pattern)
    choices = [0, *(int(s) + 1 for s in np.flatnonzero(branching > 1.0))]
    first, pd = attempt(0, None, 0.05)
    lo, hi = (-1, 0) if pd >= target else (0, len(choices) - 1)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if attempt(choices[mid], first, 0.05)[1] >= target:
            hi = mid
        else:
            lo = mid
    # The search is coarse: settle its result, and open one more if it falls short.
    while True:
        gamma, pd = attempt(choices[hi], first, 0.005)
        if pd >= target or hi == len(choices) - 1:
            return gamma, choices[hi]
        hi += 1


def solve_heuristic(
    engine: Any, name: str, n_h0: int = 8192, n_h1: int = 32768, seed: int = 616161
) -> dict[str, Any]:
    """Schedule ``bound``, ``trials`` or ``constant_load`` on any BankEngine,
    with C and Pd measured on fresh trials of the engine."""
    t0 = time.perf_counter()
    prob = engine.problem
    if prob.score_mode == "cw_2f":
        raise ValueError("The heuristic schemes assume an S/N that grows as sqrt(time)")
    diagnostics: dict[str, float] = {}
    if name == "bound":
        gamma = bound_scheme(engine.nstages(), float(prob.snr_final))
    elif name == "trials":
        gamma = trials_scheme(np.asarray(prob.branching_pattern), float(prob.snr_final))
    elif name == "constant_load":
        gamma, n_open = _constant_load(engine, n_h0, n_h1, seed)
        diagnostics["open_stages"] = float(n_open)
    else:
        raise ValueError(f"Unknown heuristic scheme: {name}")
    thresholds = gamma.astype(np.float32)
    ev = engine.evaluate(thresholds, n_h0=n_h0, n_h1=n_h1, seed=seed + 2)
    return {
        "solver_name": name,
        "thresholds": thresholds,
        "claimed_c": ev["real_c"],
        "claimed_pd": ev["real_pd"],
        "claimed_cost": ev["real_cost"],
        "peak_n": ev["peak_n"],
        "diagnostics": diagnostics,
        "telemetry": {"solve_ms": (time.perf_counter() - t0) * 1000.0},
    }
