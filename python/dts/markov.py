"""Coupled Markov fixed-point yardstick for threshold schedules.

Treats the stage score as a one-dimensional Markov chain, under noise and under
signal, and solves the first-order optimality condition of

    minimize C(gamma) subject to Pd(gamma) = min_pd,

which holds at every stage s and its threshold gamma_s:

    lambda f1_s(gamma_s) P_s(gamma_s) = N_s f0_s(gamma_s) V_s(gamma_s).

N_s f0_s is the density of noise leaves that reach stage s and f1_s that of the
signal; both chains are cut by the thresholds before s. V_s is the expected
later cost of a noise leaf that survives stage s, P_s the probability that a
signal trial survives the stages after s, and lambda the price of detection.

The real score of a stage depends on the whole fold, not only on the last
score, so the result is a yardstick and not a bound.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

_FINE = 1024


def _smooth_cdf(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Empirical CDF, smoothed by a Gaussian kernel, as (x, F(x))."""
    sd = max(float(samples.std()), 1e-3)
    h = 1.06 * sd * samples.size ** (-0.2)
    x = np.linspace(samples.min() - 4.0 * h, samples.max() + 4.0 * h, _FINE + 1)
    dx = x[1] - x[0]
    dens = np.histogram(samples, bins=x)[0].astype(np.float64)
    r = int(np.ceil(4.0 * h / dx))
    kernel = np.exp(-0.5 * (np.arange(-r, r + 1) * dx / h) ** 2)
    dens = np.convolve(dens, kernel, mode="full")[r : r + _FINE]
    cdf = np.concatenate([[0.0], np.cumsum(dens)])
    return x, cdf / cdf[-1]


def _first_density(samples: np.ndarray, edges: np.ndarray) -> np.ndarray:
    x, cdf = _smooth_cdf(samples)
    return np.diff(np.interp(edges, x, cdf))


def _transition(
    x_from: np.ndarray, x_to: np.ndarray, centers: np.ndarray, edges: np.ndarray, stage: int
) -> np.ndarray:
    """T[i, j]: probability to move from centers[i] at ``stage`` into bin j of
    the next. The mean is a quadratic in the last score, the scatter about it
    its empirical law."""
    c0 = float(x_from.mean())
    if np.unique(x_from).size >= 64:
        coef = np.polyfit(x_from - c0, x_to, 2)
        # No extrapolation of the quadratic past the data.
        at = np.clip(centers, x_from.min(), x_from.max()) - c0
    else:
        # Too few distinct parents to fit: the slope of a fixed template, whose
        # normalized score keeps sqrt(n / (n + 1)) after n segments.
        slope = np.sqrt((stage + 2.0) / (stage + 3.0))
        coef = np.array([slope, float(x_to.mean())])
        at = centers - c0
    x, cdf = _smooth_cdf(x_to - np.polyval(coef, x_from - c0))
    return np.diff(np.interp(edges[None, :] - np.polyval(coef, at)[:, None], x, cdf))


class _Chains:
    """Both score chains on one grid of ``nbins`` cells per stage. The noise
    chain counts leaves: its transitions include the branching."""

    def __init__(
        self,
        branching: np.ndarray,
        h1: np.ndarray,
        h0: np.ndarray,
        parent: np.ndarray,
        gamma: np.ndarray,
        sd: np.ndarray,
        nbins: int,
    ) -> None:
        m = branching.size
        lo = gamma - 2.0 * sd
        hi = np.maximum(np.maximum(h1.max(axis=1), h0.max(axis=1)), gamma + sd) + 0.1
        self.branching = branching
        self.edges = np.linspace(lo, hi, nbins + 1, axis=1)
        self.centers = 0.5 * (self.edges[:, 1:] + self.edges[:, :-1])
        self.width = self.edges[:, 1] - self.edges[:, 0]
        self.first0 = branching[0] * _first_density(h0[0], self.edges[0])
        self.first1 = _first_density(h1[0], self.edges[0])
        self.t0 = np.empty((m - 1, nbins, nbins))
        self.t1 = np.empty((m - 1, nbins, nbins))
        for s in range(m - 1):
            grid = (self.centers[s], self.edges[s + 1], s)
            self.t0[s] = branching[s + 1] * _transition(
                h0[s][parent[s]], h0[s + 1], *grid
            )
            alive = h1[s] > self.edges[s, 0]
            use = alive if np.count_nonzero(alive) >= 64 else slice(None)
            self.t1[s] = _transition(h1[s][use], h1[s + 1][use], *grid)

    def kept(self, gamma: np.ndarray) -> np.ndarray:
        """Fraction of every cell above the threshold of its stage."""
        return np.clip(
            (self.edges[:, 1:] - gamma[:, None]) / self.width[:, None], 0.0, 1.0
        )

    def forward(self, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Noise leaves and signal mass scored in every cell of every stage."""
        a0 = np.empty_like(self.centers)
        a1 = np.empty_like(self.centers)
        a0[0], a1[0] = self.first0, self.first1
        for s in range(a0.shape[0] - 1):
            a0[s + 1] = (a0[s] * keep[s]) @ self.t0[s]
            a1[s + 1] = (a1[s] * keep[s]) @ self.t1[s]
        return a0, a1


def _crossing(
    centers: np.ndarray,
    log_ratio: np.ndarray,
    near: float,
    supported: np.ndarray | None = None,
    free_stage: bool = False,
) -> float:
    """Score, closest to ``near``, where the log ratio turns positive."""
    if free_stage:
        return float(centers[0])
    finite = np.isfinite(log_ratio)
    ok = finite & supported if supported is not None else finite
    if np.count_nonzero(ok) < 2:
        ok = finite
    x, y = centers[ok], log_ratio[ok]
    if x.size < 2:
        # Completely disjoint supports: place the cut at the edge of the
        # +inf region closest to ``near``, rather than dropping to centers[0].
        pos = np.flatnonzero(log_ratio == np.inf)
        if pos.size > 0 and pos[0] > 0:
            return float(centers[pos[0]])
        return near
    up = np.flatnonzero((y[:-1] <= 0.0) & (y[1:] > 0.0))
    if up.size == 0:
        return float(x[0] if y[-1] > 0.0 else x[-1])
    root = x[up] - y[up] * (x[up + 1] - x[up]) / (y[up + 1] - y[up])
    return float(root[np.argmin(np.abs(root - near))])


def _sweep(
    chains: _Chains,
    gamma: np.ndarray,
    sd: np.ndarray,
    target_pd: float,
    w_terminal: float,
    n_sweeps: int,
) -> tuple[np.ndarray, float, float]:
    """Damped fixed point on fixed chains. Returns the schedule, lambda and the
    RMS of the log of the two sides' ratio over the stages with a cut, weighted
    by the signal the cut removes."""
    m = gamma.size
    gamma = gamma.copy()
    log_price = None
    residual = np.inf
    for it in range(n_sweeps):
        keep = chains.kept(gamma)
        a0, a1 = chains.forward(keep)
        pd = float((a1[-1] * keep[-1]).sum())
        # Backward: cost V and success P of a survivor in every cell.
        value = np.full(a0.shape[1], w_terminal, dtype=np.float64)
        cont = np.ones(a0.shape[1])
        log_ratio = np.empty_like(a0)
        lost = np.empty(m)
        with np.errstate(divide="ignore", invalid="ignore"):
            for s in range(m - 1, -1, -1):
                log_ratio[s] = np.log(a1[s]) + np.log(cont) - np.log(a0[s]) - np.log(value)
                lost[s] = np.interp(gamma[s], chains.centers[s], a1[s] * cont)
                if s > 0:
                    value = chains.branching[s] + chains.t0[s - 1] @ (keep[s] * value)
                    cont = chains.t1[s - 1] @ (keep[s] * cont)
        at_cut = np.array(
            [np.interp(gamma[s], chains.centers[s], log_ratio[s]) for s in range(m)]
        )
        cut = np.isfinite(at_cut) & (gamma > chains.centers[:, 0]) & (gamma < chains.centers[:, -1])
        if log_price is None:
            log_price = -float(np.median(at_cut[cut])) if cut.any() else 0.0
        log_price += 0.3 * np.log(target_pd / max(pd, 1e-6))
        weight = lost[cut] / chains.width[cut] * sd[cut]
        residual = (
            float(np.sqrt(np.sum(weight * (at_cut[cut] + log_price) ** 2) / weight.sum()))
            if weight.sum() > 0.0
            else 0.0
        )
        a0_sum = a0.sum(axis=1, keepdims=True)
        a1_sum = a1.sum(axis=1, keepdims=True)
        supported = (a0 >= 1e-4 * np.maximum(a0_sum, 1e-300)) & (
            a1 >= 1e-4 * np.maximum(a1_sum, 1e-300)
        )
        root = np.array(
            [
                _crossing(
                    chains.centers[s],
                    log_ratio[s] + log_price,
                    gamma[s],
                    supported=supported[s],
                    free_stage=(s == m - 1 and w_terminal == 0.0),
                )
                for s in range(m)
            ]
        )
        damp = 0.5 if it < n_sweeps // 2 else 0.25
        gamma += np.clip(damp * (root - gamma), -0.25 * sd, 0.25 * sd)
    return gamma, float(np.exp(log_price)), residual


def _pinned(gamma: np.ndarray, sd: np.ndarray, h1: np.ndarray, target_pd: float) -> np.ndarray:
    """Common shift, in signal standard deviations, to Pd = target_pd on h1."""
    need = np.max((gamma[:, None] - h1) / sd[:, None], axis=0)
    return gamma - np.quantile(need, target_pd) * sd


def solve_markov_yardstick(
    engine: Any,
    n_h1: int = 32768,
    n_h0: int = 16384,
    n_bins_grid: int = 64,
    n_rounds: int = 4,
    n_sweeps: int = 60,
    seed: int = 424242,
) -> dict[str, Any]:
    """Solve the coupled noise and signal fixed point on any BankEngine.

    Every round simulates the noise chain under the current schedule, loosened
    so that both sides of each threshold are populated, and sweeps the
    optimality condition to convergence. The final schedule is pinned to the
    problem's ``min_pd`` on signal trials of the engine and costed there.
    ``kkt_residual`` is the RMS log mismatch of the condition on the simulated
    chains, weighted by the signal lost at each threshold; 0 is exact.
    """
    t0 = time.perf_counter()
    prob = engine.problem
    if prob.pd_policy != "pin":
        raise ValueError("solve_markov_yardstick supports pd_policy 'pin' only")
    branching = np.asarray(prob.branching_pattern, dtype=np.float64)
    target_pd = float(prob.min_pd)
    w_terminal = float(prob.w_terminal)

    h1 = np.asarray(engine.simulate_h1_scores(n_h1, seed), dtype=np.float64)
    sd = np.maximum(h1.std(axis=1), 0.05)
    gamma = _pinned(h1.mean(axis=1), sd, h1, target_pd)

    init_cost = engine.evaluate(gamma.astype(np.float32), n_h0=n_h0, n_h1=1024, seed=seed + 3)
    best: tuple[float, np.ndarray, float, float] = (
        float(init_cost["real_c"]),
        gamma.copy(),
        0.0,
        np.inf,
    )
    for r in range(n_rounds):
        cur = best[1]
        loose = (cur - 0.5 * sd).astype(np.float32)
        gen = engine.simulate_h0_genealogy(loose, n_h0, seed + 10 + r)
        chains = _Chains(
            branching,
            h1,
            np.asarray(gen["scores"], dtype=np.float64),
            np.asarray(gen["parent"]),
            cur,
            sd,
            n_bins_grid,
        )
        cand, price, residual = _sweep(chains, cur, sd, target_pd, w_terminal, n_sweeps)
        cand = _pinned(cand, sd, h1, target_pd)
        # All rounds are costed on the same noise.
        cost = engine.evaluate(cand.astype(np.float32), n_h0=n_h0, n_h1=1024, seed=seed + 3)
        if float(cost["real_c"]) < best[0]:
            best = (float(cost["real_c"]), cand.copy(), price, residual)
    _, gamma, price, residual = best

    thresholds = engine.pin_to_target(
        gamma.astype(np.float32), target_pd, cal_trials=n_h1, seed=seed + 1
    )
    ev = engine.evaluate(thresholds, n_h0=n_h0, n_h1=n_h1, seed=seed + 2)
    return {
        "solver_name": "markov_yardstick",
        "thresholds": thresholds,
        "claimed_c": ev["real_c"],
        "claimed_pd": ev["real_pd"],
        "claimed_cost": ev["real_cost"],
        "peak_n": ev["peak_n"],
        "diagnostics": {"lambda": price, "kkt_residual": residual},
        "telemetry": {"solve_ms": (time.perf_counter() - t0) * 1000.0},
    }
