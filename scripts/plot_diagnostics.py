#!/usr/bin/env python3
"""Generate descent optimality diagnostics and compute-vs-sensitivity Pareto figures.

Usage:
  python3 scripts/plot_diagnostics.py             # plot from data/diagnostics_summary.json
  python3 scripts/plot_diagnostics.py --compute   # recompute JSON then plot

Produces four figures in ``docs/figures/``:

- ``descent_convergence.png``: (a) pass-by-pass convergence of bank descent from
  initial starts through coarse/medium/fine block moves and the +2 SE pin guard;
  (b) signal-bank scaling (nsignal = 2^12..2^17) on gaussian_1d against the exact
  global optimum C* and on boxcar_glrt against the coupled Markov yardstick.
- ``kkt_optimality.png``: (a) empirical block-wise KKT marginal price
  lambda_b = -dC / dPd across 16 stage blocks of prod_127; (b) KKT flatness
  (log10 IQR) versus equal-Pd cost C / C_descent.
- ``solver_efficiency_pareto.png``: (a) multi-regime solver-efficiency Pareto
  (solve time vs geometric-mean C / C_descent, keyed by target calibration);
  (b) per-family cost ratios across prod_127, chained regions, bursts, and short trees.
- ``sensitivity_pareto.png``: (a) detection probability Pd(S/N) at fixed compute
  budget C = 10^4 nodes per stage-0 candidate; (b) compute budget C versus minimum
  detectable S/N (for Pd = 0.50) across descent (GLRT & WLSE), Markov, improved,
  and simple rules.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, LogFormatterMathtext, LogLocator

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import dts
from dts import arena, branching, heuristics, markov, morphologies

DEFAULT_SUMMARY = ROOT / "data" / "diagnostics_summary.json"
DEFAULT_BENCH = ROOT / "data" / "bench_summary.json"
DEFAULT_FRONTIER = ROOT / "data" / "frontier_summary.json"
DEFAULT_OUTDIR = ROOT / "docs" / "figures"

SEED0 = 7139
PRESET = {
    "pattern": "prod_127",
    "nbins": 64,
    "snr_final": 10.0,
    "ref_ducy": 0.10,
    "ducy_max": 0.3,
    "wtsp": 1.5,
}

COLORS = {
    "descent": "#084A91",
    "descent_wlse": "#0072B2",
    "dp1d": "#009E73",
    "markov": "#CC79A7",
    "shared": "#E69F00",
    "robust": "#D55E00",
    "improved": "#C44E52",
    "legacy": "#7F7F7F",
    "constant_load": "#332288",
    "trials": "#88CCEE",
    "bound": "#AA4499",
    "determine": "#999933",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#CCCCCC",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.45,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9.0,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.8,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#DDDDDD",
        }
    )


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _set_plain_log_ticks(ax: plt.Axes, ticks: list[float], axis: str = "y") -> None:
    ax_obj = ax.yaxis if axis == "y" else ax.xaxis
    ax_obj.set_major_locator(FixedLocator(ticks))
    ax_obj.set_minor_locator(FixedLocator([]))
    ax_obj.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def _make_engine(
    *,
    score_mode: str = "boxcar_glrt",
    snr_final: float = 10.0,
    min_pd: float = 0.10,
    seed: int = SEED0,
    exec_mode: str = "cpu",
    nthreads: int = 2,
    arm: str | None = None,
) -> dts.BankEngine:
    prob = dts.ThresholdProblem()
    prob.branching_pattern = branching.get_pattern(PRESET["pattern"])
    prob.nbins = PRESET["nbins"]
    prob.snr_final = float(snr_final)
    prob.ref_ducy = PRESET["ref_ducy"]
    prob.ducy_max = PRESET["ducy_max"]
    prob.wtsp = PRESET["wtsp"]
    prob.min_pd = float(min_pd)
    prob.pd_policy = "pin"
    prob.seed = int(seed)
    if arm is not None:
        spec = arena.SCORE_ARMS[arm]
        prob.score_mode = spec.score_mode
        prob.wlse_tau_scale = spec.tau_scale
        if spec.weights is not None:
            prob.wlse_priors = morphologies.load_wlse_weights(
                PRESET["nbins"],
                float(snr_final),
                spec.weights,
                widths=list(dts.generate_box_widths(PRESET["nbins"], prob.ducy_max, prob.wtsp)),
            )
    else:
        prob.score_mode = score_mode
    cfg = dts.BankConfig()
    cfg.exec = exec_mode
    cfg.nthreads = 1 if exec_mode == "cuda" else nthreads
    return dts.BankEngine(prob, cfg)


def _eq_pd_cost(
    eval_eng: dts.BankEngine,
    h1_scores: np.ndarray,
    thresholds: np.ndarray,
    target_pd: float,
    n_h0: int,
    seed: int,
) -> dict[str, float]:
    """Raw fresh-bank (C, Pd) and common-shift equal-Pd cost C_eq."""
    thr = np.asarray(thresholds, dtype=np.float32)
    sd = np.maximum(h1_scores.std(axis=1), 0.05)
    ev = eval_eng.evaluate(thr, n_h0=n_h0, n_h1=1024, seed=seed)
    raw_pd = float(np.mean(np.all(h1_scores > thr[:, None], axis=0)))
    raw_c = float(ev["real_c"])
    # Exact common shift in signal SD units to target_pd on h1_scores
    need = np.max((thr[:, None] - h1_scores) / sd[:, None], axis=0)
    k = max(1, min(h1_scores.shape[1], int(np.ceil(target_pd * h1_scores.shape[1]))))
    shift = float(np.partition(need, k - 1)[k - 1])
    shifted = (thr - shift * sd).astype(np.float32)
    ev_eq = eval_eng.evaluate(shifted, n_h0=n_h0, n_h1=1024, seed=seed)
    return {
        "raw_c": raw_c,
        "raw_pd": raw_pd,
        "eq_c": float(ev_eq["real_c"]),
        "peak_n": float(ev["peak_n"]),
    }


def _shift_to_cost(
    eval_eng: dts.BankEngine,
    thresholds: np.ndarray,
    target_c: float,
    n_h0: int,
    seed: int,
) -> tuple[np.ndarray, float]:
    """Bisect a uniform additive shift delta so fresh-bank H0 cost C(thr + delta) == target_c."""
    thr = np.asarray(thresholds, dtype=np.float32)
    lo, hi = -4.0, 4.0
    n_fast = min(n_h0, 1 << 13)

    def cost_at(delta: float, trials: int) -> float:
        return float(
            eval_eng.evaluate((thr + delta).astype(np.float32), n_h0=trials, n_h1=1024, seed=seed)[
                "real_c"
            ]
        )

    # Higher threshold -> lower cost (monotonically decreasing).
    while cost_at(lo, n_fast) < target_c and lo > -15.0:
        lo -= 3.0
    while cost_at(hi, n_fast) > target_c and hi < 15.0:
        hi += 3.0
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        if cost_at(mid, n_fast) > target_c:
            lo = mid
        else:
            hi = mid
    # The small bank is noisy: bracket the target again on the full one.
    pad = 0.05
    while cost_at(lo, n_h0) < target_c and pad < 5.0:
        lo -= pad
        pad *= 2.0
    pad = 0.05
    while cost_at(hi, n_h0) > target_c and pad < 5.0:
        hi += pad
        pad *= 2.0
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        if cost_at(mid, n_h0) > target_c:
            lo = mid
        else:
            hi = mid
    delta = 0.5 * (lo + hi)
    shifted = (thr + delta).astype(np.float32)
    return shifted, cost_at(delta, n_h0)


def _compute_convergence_and_scaling(
    exec_mode: str, nthreads: int, nseeds: int, n_h0: int, n_h1: int
) -> dict[str, Any]:
    print("1/3 computing pass-by-pass convergence & nsignal scaling...", flush=True)
    eval_eng = _make_engine(exec_mode=exec_mode, nthreads=nthreads)
    h1_eval = np.asarray(eval_eng.simulate_h1_scores(n_h1, SEED0 + 501), dtype=np.float32)

    # Pass definitions matching solver_descent.cpp default 3-level plan
    p1 = dts.DescentPass()
    p1.ntrials, p1.margin, p1.step, p1.min_block, p1.max_block = 1 << 12, 0.4, 0.2, 1, 1 << 20
    p2 = dts.DescentPass()
    p2.ntrials, p2.margin, p2.step, p2.min_block, p2.max_block = 1 << 13, 0.3, 0.1, 1, 32
    p3 = dts.DescentPass()
    p3.ntrials, p3.margin, p3.step, p3.min_block, p3.max_block = 1 << 13, 0.2, 0.05, 1, 8

    seeds = [SEED0 + i for i in range(nseeds)]
    stages_order = [
        "bound",
        "constant_load",
        "flat_start",
        "analytical_start",
        "pass1_coarse",
        "pass2_medium",
        "pass3_fine",
        "full_no_guard",
        "full_guarded",
        "markov",
    ]
    stage_vals: dict[str, list[dict[str, float]]] = {k: [] for k in stages_order}

    bound_thr = heuristics.bound_scheme(eval_eng.nstages(), PRESET["snr_final"])
    for s in seeds:
        eng = _make_engine(seed=s, exec_mode=exec_mode, nthreads=nthreads)
        stage_vals["bound"].append(_eq_pd_cost(eval_eng, h1_eval, bound_thr, 0.10, n_h0, SEED0 + 600))

        cl = heuristics.solve_heuristic(eng, "constant_load", n_h0=8192, n_h1=32768, seed=1000 * s)
        stage_vals["constant_load"].append(
            _eq_pd_cost(eval_eng, h1_eval, cl["thresholds"], 0.10, n_h0, SEED0 + 600)
        )

        # Flat start: constant z-score pinned to 0.10
        h1_s = np.asarray(eng.simulate_h1_scores(1 << 15, s + 99), dtype=np.float32)
        flat_thr = h1_s.mean(axis=1)
        stage_vals["flat_start"].append(
            _eq_pd_cost(eval_eng, h1_eval, flat_thr, 0.10, n_h0, SEED0 + 600)
        )

        # Analytical start (= dp1d transferred)
        dp_cfg = dts.Dp1DConfig()
        dp_cfg.transfer_to_max = True
        ana = dts.solve_dp1d(eng, dp_cfg)
        stage_vals["analytical_start"].append(
            _eq_pd_cost(eval_eng, h1_eval, ana["thresholds"], 0.10, n_h0, SEED0 + 600)
        )

        # Prefix passes (unguarded so we see pure optimizer progress, then guarded)
        for name, plist, no_guard in [
            ("pass1_coarse", [p1], True),
            ("pass2_medium", [p1, p2], True),
            ("pass3_fine", [p1, p2, p3], True),
            ("full_no_guard", [], True),
            ("full_guarded", [], False),
        ]:
            cfg = dts.DescentConfig()
            cfg.nthreads = 1 if exec_mode == "cuda" else nthreads
            cfg.passes = plist
            cfg.disable_pin_guard = no_guard
            res = dts.solve_descent(eng, cfg)
            stage_vals[name].append(
                _eq_pd_cost(eval_eng, h1_eval, res["thresholds"], 0.10, n_h0, SEED0 + 600)
            )

        mk = markov.solve_markov_yardstick(eng, seed=1000 * s)
        stage_vals["markov"].append(
            _eq_pd_cost(eval_eng, h1_eval, mk["thresholds"], 0.10, n_h0, SEED0 + 600)
        )

    def _agg(rows: list[dict[str, float]]) -> dict[str, float]:
        eq = np.array([r["eq_c"] for r in rows])
        raw = np.array([r["raw_c"] for r in rows])
        pd = np.array([r["raw_pd"] for r in rows])
        return {
            "eq_c": float(np.exp(np.mean(np.log(eq)))),
            "eq_c_se": float(np.std(np.log(eq), ddof=1) / np.sqrt(len(eq))) if len(eq) > 1 else 0.0,
            "raw_c": float(np.exp(np.mean(np.log(raw)))),
            "raw_pd": float(np.mean(pd)),
        }

    progression = {k: _agg(v) for k, v in stage_vals.items()}

    # Signal-bank scaling: nsignal = 2^12 .. 2^17 on both gaussian_1d (exact C*) and boxcar_glrt
    nsignals = [1 << k for k in (12, 13, 14, 15, 16, 17)]
    g1d_eng = _make_engine(score_mode="gaussian_1d", exec_mode="cpu", nthreads=nthreads)
    g1d_h1 = np.asarray(g1d_eng.simulate_h1_scores(n_h1, SEED0 + 502), dtype=np.float32)
    c_exact_1d = float(dts.solve_dp1d(g1d_eng)["claimed_c"])

    scaling_glrt = []
    scaling_1d = []
    for nsig in nsignals:
        eq_g, eq_1, ms_g = [], [], []
        for s in seeds:
            cfg_g = dts.DescentConfig()
            cfg_g.nthreads = 1 if exec_mode == "cuda" else nthreads
            cfg_g.nsignal = nsig
            cfg_g.nbank = max(1 << 17, nsig)

            eg = _make_engine(seed=s, exec_mode=exec_mode, nthreads=nthreads)
            rg = dts.solve_descent(eg, cfg_g)
            eq_g.append(_eq_pd_cost(eval_eng, h1_eval, rg["thresholds"], 0.10, n_h0, SEED0 + 600)["eq_c"])
            ms_g.append(float(rg["telemetry"]["solve_ms"]))

            cfg_1 = dts.DescentConfig()
            cfg_1.nthreads = nthreads
            cfg_1.nsignal = nsig
            cfg_1.nbank = max(1 << 17, nsig)
            e1 = _make_engine(score_mode="gaussian_1d", seed=s, exec_mode="cpu", nthreads=nthreads)
            r1 = dts.solve_descent(e1, cfg_1)
            eq_1.append(_eq_pd_cost(g1d_eng, g1d_h1, r1["thresholds"], 0.10, n_h0, SEED0 + 601)["eq_c"])

        scaling_glrt.append(
            {
                "nsignal": nsig,
                "eq_c": float(np.exp(np.mean(np.log(eq_g)))),
                "eq_c_se": float(np.std(np.log(eq_g), ddof=1) / np.sqrt(len(eq_g))) if len(eq_g) > 1 else 0.0,
                "solve_ms": float(np.median(ms_g)),
            }
        )
        ratios_1d = np.array(eq_1) / c_exact_1d
        scaling_1d.append(
            {
                "nsignal": nsig,
                "c_over_exact": float(np.exp(np.mean(np.log(ratios_1d)))),
                "c_over_exact_se": float(np.std(np.log(ratios_1d), ddof=1) / np.sqrt(len(ratios_1d)))
                if len(ratios_1d) > 1
                else 0.0,
            }
        )

    return {
        "progression": progression,
        "c_exact_1d": c_exact_1d,
        "scaling_glrt": scaling_glrt,
        "scaling_1d": scaling_1d,
    }


def _compute_kkt_optimality(
    frontier_data: dict[str, Any], exec_mode: str, nthreads: int, n_h0: int, n_h1: int
) -> dict[str, Any]:
    print("2/3 computing block-wise KKT marginal prices...", flush=True)
    eval_eng = _make_engine(exec_mode=exec_mode, nthreads=nthreads)
    h1 = np.asarray(eval_eng.simulate_h1_scores(n_h1, SEED0 + 701), dtype=np.float32)
    sd = np.maximum(h1.std(axis=1), 0.05)

    # Collect 6 representative schedules on prod_127, 64 bins, S/N 10
    eng = _make_engine(seed=SEED0, exec_mode=exec_mode, nthreads=nthreads)
    dcfg = dts.DescentConfig()
    dcfg.nthreads = 1 if exec_mode == "cuda" else nthreads
    desc_thr = np.asarray(dts.solve_descent(eng, dcfg)["thresholds"], dtype=np.float32)

    dp_cfg = dts.Dp1DConfig()
    dp_cfg.transfer_to_max = True
    dp1d_thr = np.asarray(dts.solve_dp1d(eng, dp_cfg)["thresholds"], dtype=np.float32)

    mk_thr = np.asarray(markov.solve_markov_yardstick(eng, seed=1000 * SEED0)["thresholds"], dtype=np.float32)
    imp_thr = np.asarray(frontier_data["anatomy"]["improved_0.1"]["thresholds"], dtype=np.float32)
    cl_thr = np.asarray(frontier_data["anatomy"]["constant_load"]["thresholds"], dtype=np.float32)
    bnd_thr = np.asarray(frontier_data["anatomy"]["bound"]["thresholds"], dtype=np.float32)

    # Pin all schedules to exact Pd = 0.10 on h1 so lambda_b is evaluated at identical operating point!
    def pin_exact(thr: np.ndarray) -> np.ndarray:
        need = np.max((thr[:, None] - h1) / sd[:, None], axis=0)
        k = int(np.ceil(0.10 * h1.shape[1]))
        return (thr - float(np.partition(need, k - 1)[k - 1]) * sd).astype(np.float32)

    schedules = {
        "descent": pin_exact(desc_thr),
        "markov": pin_exact(mk_thr),
        "dp1d": pin_exact(dp1d_thr),
        "improved": pin_exact(imp_thr),
        "constant_load": pin_exact(cl_thr),
        "bound": pin_exact(bnd_thr),
    }

    # 16 contiguous stage blocks across 127 stages
    nstages = eval_eng.nstages()
    edges = np.linspace(0, nstages, 17, dtype=int)
    block_centers = [0.5 * (edges[b] + edges[b + 1]) for b in range(16)]

    # Pre-evaluate H0/H1 sensitivity per block via centered finite difference +/- 0.12 sigma
    out: dict[str, Any] = {"block_centers": block_centers, "solvers": {}}
    delta_z = 0.12
    h0_seed = SEED0 + 702

    base_c_descent = float(eval_eng.evaluate(schedules["descent"], n_h0=n_h0, n_h1=1024, seed=h0_seed)["real_c"])
    for name, thr in schedules.items():
        base_c = float(eval_eng.evaluate(thr, n_h0=n_h0, n_h1=1024, seed=h0_seed)["real_c"])
        lambdas: list[float | None] = []
        for b in range(16):
            lo, hi = int(edges[b]), int(edges[b + 1])
            t_up = thr.copy()
            t_dn = thr.copy()
            t_up[lo:hi] += delta_z * sd[lo:hi]
            t_dn[lo:hi] -= delta_z * sd[lo:hi]
            pd_up = float(np.mean(np.all(h1 > t_up[:, None], axis=0)))
            pd_dn = float(np.mean(np.all(h1 > t_dn[:, None], axis=0)))
            d_pd = pd_dn - pd_up  # positive: lowering threshold increases Pd
            if d_pd < 4e-4:
                lambdas.append(None)
                continue
            c_up = float(eval_eng.evaluate(t_up, n_h0=n_h0, n_h1=1024, seed=h0_seed)["real_c"])
            c_dn = float(eval_eng.evaluate(t_dn, n_h0=n_h0, n_h1=1024, seed=h0_seed)["real_c"])
            d_c = c_dn - c_up  # positive: lowering threshold increases C
            lambdas.append(d_c / d_pd if d_c > 0.0 else None)
        valid = np.array([v for v in lambdas if v is not None and v > 0.0], dtype=float)
        log_lam = np.log10(valid)
        out["solvers"][name] = {
            "eq_c_over_descent": base_c / base_c_descent,
            "lambdas": lambdas,
            "n_active_blocks": int(valid.size),
            "log10_iqr": float(np.percentile(log_lam, 75) - np.percentile(log_lam, 25)) if valid.size >= 4 else 0.0,
            "log10_std": float(np.std(log_lam)) if valid.size >= 2 else 0.0,
            "median_lambda": float(np.median(valid)) if valid.size else 0.0,
        }
    return out


def _compute_sensitivity_pareto(
    frontier_data: dict[str, Any], exec_mode: str, nthreads: int, n_h0: int, n_h1: int
) -> dict[str, Any]:
    print("3/3 computing compute-vs-sensitivity Pareto (Pd(S/N) & S/N_50(C))...", flush=True)
    h0_seed = SEED0 + 801
    snrs = [6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 10.5, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0]

    eval_glrt = _make_engine(exec_mode=exec_mode, nthreads=nthreads)
    eval_wlse = _make_engine(arm="tuned-0.78", exec_mode=exec_mode, nthreads=nthreads)
    profile = np.asarray(eval_glrt.profile(), dtype=np.float32)

    # Pre-simulate fresh H1 banks at every true pulsar S/N under FIXED search scorers
    # (design S/N = 10.0 for WLSE tau_s and weights, matching a real blind search).
    h1_glrt: dict[float, np.ndarray] = {}
    h1_wlse: dict[float, np.ndarray] = {}
    for snr in snrs:
        h1_glrt[snr] = np.asarray(
            eval_glrt.simulate_h1_scores_for_profile(profile, snr, n_h1, SEED0 + 810),
            dtype=np.float32,
        )
        h1_wlse[snr] = np.asarray(
            eval_wlse.simulate_h1_scores_for_profile(profile, snr, n_h1, SEED0 + 810),
            dtype=np.float32,
        )

    # (a) Fixed compute budget C_target = 10^4 nodes -> Pd(S/N) curve
    c_budget = 1e4
    dcfg = dts.DescentConfig()
    dcfg.nthreads = 1 if exec_mode == "cuda" else nthreads

    desc_glrt_base = np.asarray(
        dts.solve_descent(_make_engine(seed=SEED0, exec_mode=exec_mode, nthreads=nthreads), dcfg)["thresholds"],
        dtype=np.float32,
    )
    desc_wlse_base = np.asarray(
        dts.solve_descent(
            _make_engine(seed=SEED0, arm="tuned-0.78", exec_mode=exec_mode, nthreads=nthreads), dcfg
        )["thresholds"],
        dtype=np.float32,
    )
    mk_base = np.asarray(
        markov.solve_markov_yardstick(
            _make_engine(seed=SEED0, exec_mode=exec_mode, nthreads=nthreads), seed=1000 * SEED0
        )["thresholds"],
        dtype=np.float32,
    )
    imp_base = np.asarray(frontier_data["anatomy"]["improved_0.1"]["thresholds"], dtype=np.float32)
    cl_base = np.asarray(frontier_data["anatomy"]["constant_load"]["thresholds"], dtype=np.float32)
    tri_base = np.asarray(frontier_data["anatomy"]["trials"]["thresholds"], dtype=np.float32)
    bnd_base = np.asarray(frontier_data["anatomy"]["bound"]["thresholds"], dtype=np.float32)

    fixed_c_curves: dict[str, Any] = {}
    for name, base_thr, e_eval, h1_map in [
        ("descent_wlse", desc_wlse_base, eval_wlse, h1_wlse),
        ("descent", desc_glrt_base, eval_glrt, h1_glrt),
        ("markov", mk_base, eval_glrt, h1_glrt),
        ("improved", imp_base, eval_glrt, h1_glrt),
        ("constant_load", cl_base, eval_glrt, h1_glrt),
        ("trials", tri_base, eval_glrt, h1_glrt),
        ("bound", bnd_base, eval_glrt, h1_glrt),
    ]:
        thr_c, c_actual = _shift_to_cost(e_eval, base_thr, c_budget, n_h0, h0_seed)
        pds = [float(np.mean(np.all(h1_map[snr] > thr_c[:, None], axis=0))) for snr in snrs]
        snr50 = float(np.interp(0.50, pds, snrs)) if pds[0] <= 0.50 <= pds[-1] else float("nan")
        fixed_c_curves[name] = {"c_actual": c_actual, "pds": pds, "snr50": snr50}

    # (b) Compute budget C vs S/N_50 (minimum detectable S/N for Pd = 0.50) across 8 compute points
    c_grid = [5e2, 1.5e3, 5e3, 1.5e4, 5e4, 2e5, 1e6, 5e6]
    target_by_c = [0.03, 0.05, 0.08, 0.12, 0.20, 0.35, 0.50, 0.70]

    def snr50_of(thr: np.ndarray, h1_map: dict[float, np.ndarray]) -> float:
        pds = [float(np.mean(np.all(h1_map[snr] > thr[:, None], axis=0))) for snr in snrs]
        if pds[-1] < 0.50:
            return float("nan")
        if pds[0] >= 0.50:
            return snrs[0]
        return float(np.interp(0.50, pds, snrs))

    snr50_curves: dict[str, list[dict[str, float]]] = {
        k: [] for k in ("descent_wlse", "descent", "improved", "constant_load", "trials", "bound")
    }

    for c_tgt, pd_t in zip(c_grid, target_by_c, strict=True):
        t_glrt = np.asarray(
            dts.solve_descent(
                _make_engine(min_pd=pd_t, seed=SEED0, exec_mode=exec_mode, nthreads=nthreads), dcfg
            )["thresholds"],
            dtype=np.float32,
        )
        s_glrt, c_g = _shift_to_cost(eval_glrt, t_glrt, c_tgt, n_h0, h0_seed)
        snr50_curves["descent"].append({"c": c_g, "snr50": snr50_of(s_glrt, h1_glrt)})

        t_wlse = np.asarray(
            dts.solve_descent(
                _make_engine(
                    min_pd=pd_t, seed=SEED0, arm="tuned-0.78", exec_mode=exec_mode, nthreads=nthreads
                ),
                dcfg,
            )["thresholds"],
            dtype=np.float32,
        )
        s_wlse, c_w = _shift_to_cost(eval_wlse, t_wlse, c_tgt, n_h0, h0_seed)
        snr50_curves["descent_wlse"].append({"c": c_w, "snr50": snr50_of(s_wlse, h1_wlse)})

        s_imp, c_i = _shift_to_cost(eval_glrt, imp_base, c_tgt, n_h0, h0_seed)
        snr50_curves["improved"].append({"c": c_i, "snr50": snr50_of(s_imp, h1_glrt)})

        for rname, rbase in (("constant_load", cl_base), ("trials", tri_base), ("bound", bnd_base)):
            s_r, c_r = _shift_to_cost(eval_glrt, rbase, c_tgt, n_h0, h0_seed)
            snr50_curves[rname].append({"c": c_r, "snr50": snr50_of(s_r, h1_glrt)})

    # Unpruned ceiling: no intermediate pruning, final stage threshold at 1-in-N_tree FAP over all leaves, phases and widths
    bp = branching.get_pattern(PRESET["pattern"])
    n_templates_final = float(np.prod(bp)) * PRESET["nbins"] * len(eval_glrt.widths())
    fap_thr = float(dts.fap_threshold(1.0 / n_templates_final, 1.0))
    unpruned_pds = [float(np.mean(h1_glrt[snr][-1] > fap_thr)) for snr in snrs]
    unpruned_snr50 = (
        float(np.interp(0.50, unpruned_pds, snrs))
        if unpruned_pds[0] <= 0.50 <= unpruned_pds[-1]
        else float("nan")
    )

    return {
        "c_budget": c_budget,
        "snrs": snrs,
        "fixed_c_curves": fixed_c_curves,
        "snr50_curves": snr50_curves,
        "unpruned_fap_thr": fap_thr,
        "unpruned_snr50": unpruned_snr50,
        "unpruned_c": float(np.sum(np.cumprod(bp))),
    }


def plot_descent_convergence(diag: dict[str, Any], outdir: Path) -> Path:
    conv = diag["convergence"]
    prog = conv["progression"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.8))

    # Panel (a): Pass-by-pass progression
    order = [
        ("bound", "Bound"),
        ("constant_load", "Constant\nload"),
        ("flat_start", "Flat\nstart"),
        ("analytical_start", "Analytical\nstart"),
        ("pass1_coarse", "Pass 1\n(coarse)"),
        ("pass2_medium", "Pass 2\n(medium)"),
        ("pass3_fine", "Pass 3\n(fine)"),
        ("full_no_guard", "Descent\n(no guard)"),
        ("full_guarded", "Descent\n(+2 SE)"),
    ]
    ref_c = prog["full_guarded"]["eq_c"]
    xs = np.arange(len(order), dtype=float)
    ys = [prog[k]["eq_c"] / ref_c for k, _ in order]
    bar_cols = [
        COLORS["bound"],
        COLORS["constant_load"],
        "#888888",
        COLORS["dp1d"],
        "#6BAED6",
        "#4292C6",
        "#2171B5",
        "#08519C",
        COLORS["descent"],
    ]
    bars = ax1.bar(xs, ys, color=bar_cols, width=0.66, edgecolor="#222222", lw=0.5, zorder=3)
    for bar, y in zip(bars, ys, strict=True):
        lbl = f"{y:.2f}×" if y < 5 else f"{y:.1f}×"
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            y * 1.07,
            lbl,
            ha="center",
            va="bottom",
            fontsize=7.4,
            fontweight="bold" if bar is bars[-1] else "normal",
        )
    mk_ratio = prog["markov"]["eq_c"] / ref_c
    ax1.axhline(1.0, color=COLORS["descent"], ls="--", lw=1.0, alpha=0.7, zorder=2)
    ax1.axhline(
        mk_ratio,
        color=COLORS["markov"],
        ls=":",
        lw=1.6,
        zorder=4,
        label=f"Coupled Markov yardstick ({mk_ratio:.2f}×)",
    )
    ax1.set_yscale("log")
    ax1.set_ylim(0.75, max(ys) * 1.65)
    _set_plain_log_ticks(ax1, [1, 2, 5, 10, 20])
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl in order], fontsize=7.6)
    ax1.set_ylabel("Fresh-bank C / C_descent at equal Pd (0.10)")
    ax1.set_title("(a) Bank descent progression (prod_127, 64b, S/N 10)")
    ax1.legend(loc="upper right")

    # Panel (b): Sample-budget scaling vs exact optimum (1D) & Markov yardstick (GLRT)
    s1 = conv["scaling_1d"]
    sg = conv["scaling_glrt"]
    ns = np.array([r["nsignal"] for r in s1], dtype=float)
    y1 = np.array([r["c_over_exact"] for r in s1])
    e1 = y1 * np.array([r["c_over_exact_se"] for r in s1])

    c_hi = sg[-1]["eq_c"]
    yg = np.array([r["eq_c"] / c_hi for r in sg])
    eg = yg * np.array([r["eq_c_se"] for r in sg])

    ax2.axhline(1.0, color="#333333", ls="--", lw=1.1, label=r"Exact 1D $C^*$ / GLRT at nsignal $= 2^{17}$")
    ax2.axhline(
        prog["markov"]["eq_c"] / c_hi,
        color=COLORS["markov"],
        ls=":",
        lw=1.6,
        label=f"GLRT coupled Markov yardstick ({prog['markov']['eq_c'] / c_hi:.3f}×)",
    )
    ax2.errorbar(
        ns,
        y1,
        yerr=e1,
        fmt="o-",
        ms=5.8,
        lw=1.8,
        capsize=3,
        color=COLORS["dp1d"],
        label=r"gaussian_1d: $C / C^*$ (exact global optimum)",
    )
    ax2.errorbar(
        ns,
        yg,
        yerr=eg,
        fmt="s-",
        ms=5.8,
        lw=1.8,
        capsize=3,
        color=COLORS["descent"],
        label=r"boxcar_glrt: $C / C(2^{17})$",
    )
    ax2.axvline(1 << 15, color="0.55", ls="-.", lw=0.9, alpha=0.7)
    ax2.text(1 << 15, 0.966, " default $2^{15}$", fontsize=7.6, color="0.35", va="bottom")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(ns)
    ax2.set_xticklabels([f"$2^{{{int(np.log2(v))}}}$" for v in ns])
    ax2.set_ylim(0.96, 1.185)
    ax2.set_xlabel("Signal bank size (descent.nsignal)")
    ax2.set_ylabel("Equal-Pd cost ratio")
    ax2.set_title("(b) Convergence with signal-bank size")
    ax2.legend(loc="upper right")

    fig.tight_layout()
    out = outdir / "descent_convergence.png"
    _save(fig, out)
    return out


def plot_kkt_optimality(diag: dict[str, Any], outdir: Path) -> Path:
    kkt = diag["kkt"]
    centers = np.asarray(kkt["block_centers"], dtype=float)
    solvers = kkt["solvers"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.7), gridspec_kw={"width_ratios": [1.45, 0.95]})

    # Panel (a): Normalized marginal price lambda_b / median(lambda_descent) across stage blocks
    ref_med = solvers["descent"]["median_lambda"]
    styles = [
        ("bound", "Bound", COLORS["bound"], "--", ">", 1.5),
        ("constant_load", "Constant load", COLORS["constant_load"], "-.", "P", 1.5),
        ("improved", "Legacy improved", COLORS["improved"], ":", "D", 1.6),
        ("dp1d", "dp1d transferred", COLORS["dp1d"], "-", "^", 1.5),
        ("markov", "Coupled Markov", COLORS["markov"], "--", "s", 1.7),
        ("descent", "descent", COLORS["descent"], "-", "o", 2.2),
    ]
    ax1.axhline(1.0, color="#333333", ls="--", lw=0.9, alpha=0.6)
    for key, label, col, ls, mk, lw in styles:
        vals = solvers[key]["lambdas"]
        xs = centers
        ys = [np.nan if v is None else v / ref_med for v in vals]  # gaps stay open
        ax1.plot(xs, ys, ls=ls, marker=mk, ms=4.8, lw=lw, color=col, label=label, zorder=4 if key == "descent" else 3)

    ax1.set_yscale("log")
    ax1.set_xlim(0, 128)
    ax1.set_ylim(1e-4, 3e2)
    ax1.yaxis.set_major_locator(LogLocator(base=10))
    ax1.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ax1.set_xlabel("Stage block center, s (16 blocks across 127 stages)")
    ax1.set_ylabel(r"Normalized marginal price, $\hat{\lambda}_b / \tilde{\lambda}_{\mathrm{descent}}$")
    ax1.set_title(r"(a) Stage-wise KKT balance: $\lambda_s = -\partial C / \partial P_d$ (flat = optimal)")
    ax1.text(
        0.03,
        0.05,
        "Blocks that lose too little\nsignal to price are left out.\n"
        "Bound runs off the axis:\nits late cuts save no cost.",
        transform=ax1.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.6,
        color="0.35",
    )
    ax1.legend(loc="upper right", ncol=2)

    # Panel (b): KKT spread (log10 IQR) vs equal-Pd C / C_descent
    order = ["descent", "markov", "dp1d", "improved", "constant_load", "bound"]
    labels = {
        "descent": "descent",
        "markov": "Markov",
        "dp1d": "dp1d",
        "improved": "improved",
        "constant_load": "Constant load",
        "bound": "Bound",
    }
    offsets = {
        "descent": (0, 9),
        "markov": (7, -13),
        "dp1d": (0, 9),
        "improved": (8, -3),
        "constant_load": (8, -3),
        "bound": (-8, -3),
    }
    for k in order:
        d = solvers[k]
        x = d["log10_iqr"]
        y = d["eq_c_over_descent"]
        col = COLORS[k]
        ax2.scatter([x], [y], s=72, color=col, edgecolor="#222222", lw=0.6, zorder=4)
        dx, dy = offsets[k]
        ha = "center" if dx == 0 else "right" if dx < 0 else "left"
        ax2.annotate(labels[k], (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=8.0, color=col, fontweight="bold" if k == "descent" else "normal")
    ax2.axhline(1.0, color=COLORS["descent"], ls="--", lw=1.0, alpha=0.6)
    ax2.set_yscale("log")
    ax2.set_xscale("log")
    ax2.set_xlim(0.02, max(solvers[k]["log10_iqr"] for k in order) * 1.8)
    ax2.xaxis.set_major_locator(FixedLocator([0.03, 0.1, 0.3, 1, 3, 10]))
    ax2.xaxis.set_minor_locator(FixedLocator([]))
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax2.set_ylim(0.85, max(solvers[k]["eq_c_over_descent"] for k in order) * 1.45)
    _set_plain_log_ticks(ax2, [1, 2, 5, 10, 20])
    ax2.set_xlabel(r"KKT imbalance: $\mathrm{IQR}(\log_{10} \hat{\lambda}_b)$ across active blocks (dex)")
    ax2.set_ylabel("Fresh-bank C / C_descent at Pd = 0.10")
    ax2.set_title("(b) Price imbalance against search cost")

    fig.tight_layout()
    out = outdir / "kkt_optimality.png"
    _save(fig, out)
    return out


def plot_solver_efficiency_pareto(bench: dict[str, Any], outdir: Path) -> Path:
    rows = bench["suites"]["A"]["rows"]
    # Focus on all non-short patterns (prod_127 + chained + bursts) where solver differences matter
    long_rows = [r for r in rows if not r["pattern"].startswith("issue15")]

    def gmean(xs: list[float]) -> float:
        return float(np.exp(np.mean(np.log(np.asarray(xs, dtype=float)))))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.9), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): Multi-regime Solve Time vs Equal-Pd Cost Ratio, keyed by calibration
    solvers = [
        ("descent", "descent (pin)", True),
        ("dp1d", "dp1d transfer", True),
        ("markov", "Markov yardstick", True),
        ("shared", "shared", True),
        ("robust", "robust", True),
        ("improved", "improved (biased)", False),
        ("legacy", "legacy (biased)", False),
        ("constant_load", "Constant load", True),
        ("trials", "Trials-Aware", True),
        ("bound", "Bound", True),
        ("determine", "determine", True),
    ]
    label_pos = {
        "descent": (-6, -12, "right"),
        "dp1d": (6, 4, "left"),
        "markov": (-6, -12, "right"),
        "shared": (-22, 9, "right"),
        "robust": (0, -15, "center"),
        "improved": (-6, 10, "center"),
        "legacy": (8, -3, "left"),
        "constant_load": (0, 9, "center"),
        "trials": (0, -15, "center"),
        "bound": (0, 9, "center"),
        "determine": (6, -4, "left"),
    }
    ax1.axhline(1.0, color=COLORS["descent"], ls="--", lw=1.1, alpha=0.65)
    for s, label, calibrated in solvers:
        sub = [
            r
            for r in long_rows
            if r["solver"] == s and r.get("c_over_descent") is not None
        ]
        if not sub:
            continue
        c_ratio = gmean([r["c_over_descent"] for r in sub])
        cuda_vals = [r["cuda_ms"] for r in sub if r.get("cuda_ms")]
        cpu_vals = [r["cpu_ms"] for r in sub if r.get("cpu_ms")]
        c_ms = gmean(cuda_vals) if cuda_vals else None
        h_ms = gmean(cpu_vals) if cpu_vals else None
        col = COLORS[s]
        mk = "o" if calibrated else "X"
        x_anchor = c_ms if c_ms is not None else h_ms
        if c_ms is not None:
            ax1.scatter(
                [c_ms],
                [c_ratio],
                marker=mk,
                s=76 if s == "descent" else 62,
                color=col if calibrated else "white",
                edgecolor=col if not calibrated else "#222222",
                lw=1.4 if not calibrated else 0.7,
                zorder=5 if s == "descent" else 4,
            )
        if h_ms is not None:
            ax1.scatter(
                [h_ms],
                [c_ratio],
                marker=mk,
                facecolors="none",
                edgecolors=col,
                s=44,
                lw=1.1,
                zorder=3,
            )
            if c_ms is not None:
                ax1.plot([c_ms, h_ms], [c_ratio, c_ratio], color=col, ls=":", lw=0.8, alpha=0.5)
        if x_anchor is not None:
            dx, dy, ha = label_pos[s]
            ax1.annotate(
                label,
                (x_anchor, c_ratio),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                fontsize=7.6,
                color=col,
                fontweight="bold" if s == "descent" else "normal",
            )

    ax1.scatter([], [], marker="o", color="#444444", s=46, label="CUDA time (calibrated)")
    ax1.scatter([], [], marker="o", facecolors="none", edgecolors="#444444", lw=1.1, s=42, label="CPU 4-thr time")
    ax1.scatter([], [], marker="X", color="white", edgecolor=COLORS["improved"], lw=1.4, s=54, label="Fails Pd calibration")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(10.0, 2.0e6)
    ax1.set_ylim(0.66, 220.0)
    _set_plain_log_ticks(ax1, [1, 2, 5, 10, 20, 50, 100])
    ax1.set_xlabel("Geometric-mean solve time across long patterns (ms)")
    ax1.set_ylabel("Geometric-mean C / C_descent at equal Pd")
    ax1.set_title("(a) Solve time against cost on 14 long-pattern regimes")
    ax1.legend(loc="upper right")

    # Panel (b): Per-family geometric-mean C / C_descent comparison
    families = [
        ("prod_127", lambda n: n == "prod_127"),
        ("ep_chain", lambda n: n.startswith("ep_chain")),
        ("bursts", lambda n: "burst" in n),
        ("short", lambda n: n.startswith("issue15")),
    ]
    fam_solvers = ["descent", "dp1d", "shared", "robust", "improved", "constant_load", "trials", "bound"]
    x = np.arange(len(families), dtype=float)
    bw = 0.095
    ax2.axhline(1.0, color=COLORS["descent"], ls="--", lw=1.0, alpha=0.6)
    for idx, s in enumerate(fam_solvers):
        vals = []
        for _, pred in families:
            sub = [
                r["c_over_descent"]
                for r in rows
                if r["solver"] == s and pred(r["pattern"]) and r.get("c_over_descent") is not None
            ]
            vals.append(gmean(sub) if sub else np.nan)
        ax2.bar(
            x + (idx - (len(fam_solvers) - 1) / 2.0) * bw,
            vals,
            width=bw,
            color=COLORS[s],
            label=s.replace("_", " "),
            zorder=3,
        )
    ax2.set_yscale("log")
    ax2.set_ylim(0.85, 35.0)
    _set_plain_log_ticks(ax2, [1, 2, 5, 10, 20])
    ax2.set_xticks(x)
    ax2.set_xticklabels([f for f, _ in families])
    ax2.set_ylabel("Geometric-mean C / C_descent")
    ax2.set_title("(b) Cost by pattern family")
    ax2.legend(loc="upper right", ncol=2, columnspacing=0.8)

    fig.tight_layout()
    out = outdir / "solver_efficiency_pareto.png"
    _save(fig, out)
    return out


def plot_sensitivity_pareto(diag: dict[str, Any], outdir: Path) -> Path:
    sens = diag["sensitivity"]
    snrs = np.asarray(sens["snrs"], dtype=float)
    fixed = sens["fixed_c_curves"]
    c_curves = sens["snr50_curves"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.9))

    series = [
        ("descent_wlse", "descent (tuned-0.78 WLSE)", COLORS["descent_wlse"], "-", "o", 2.2),
        ("descent", "descent (boxcar_glrt)", COLORS["descent"], "-", "s", 2.0),
        ("markov", "Coupled Markov (glrt)", COLORS["markov"], "--", "^", 1.6),
        ("improved", "Legacy improved (fresh)", COLORS["improved"], ":", "D", 1.7),
        ("constant_load", "Constant load", COLORS["constant_load"], "-.", "P", 1.6),
        ("trials", "Trials-Aware", COLORS["trials"], "--", "<", 1.4),
        ("bound", "Bound", COLORS["bound"], ":", ">", 1.5),
    ]

    # Panel (a): Fixed compute budget C = 10^4 -> Pd(S/N)
    ax1.axhline(0.50, color="0.45", ls=":", lw=0.9, alpha=0.7)
    for key, label, col, ls, mk, lw in series:
        d = fixed[key]
        ax1.plot(snrs, d["pds"], ls=ls, marker=mk, ms=4.5, lw=lw, color=col, label=f"{label} ($\\mathrm{{S/N}}_{{50}}$ = {d['snr50']:.1f})")
    ax1.set_xlim(6.5, 18.0)
    ax1.set_ylim(-0.02, 1.03)
    ax1.set_xlabel("True pulsar S/N")
    ax1.set_ylabel(r"Detection probability, $P_d$")
    ax1.set_title(r"(a) Sensitivity curve at fixed compute ($C = 10^4$ nodes/trial)")
    ax1.legend(loc="upper left")

    # Panel (b): Compute budget C vs Minimum Detectable S/N (for Pd = 0.50)
    for key, label, col, ls, mk, lw in series:
        if key not in c_curves:
            continue
        pts = [r for r in c_curves[key] if np.isfinite(r["snr50"])]
        if not pts:
            continue
        ax2.plot(
            [r["c"] for r in pts],
            [r["snr50"] for r in pts],
            ls=ls,
            marker=mk,
            ms=4.8,
            lw=lw,
            color=col,
            label=label,
        )
    unp = sens["unpruned_snr50"]
    if np.isfinite(unp):
        ax2.axhline(unp, color="0.35", ls="--", lw=1.2, label=rf"Unpruned floor, $C \sim 10^{{{np.log10(sens['unpruned_c']):.0f}}}$ ($\mathrm{{S/N}}_{{50}}$ = {unp:.1f})")
    ax2.set_xscale("log")
    ax2.xaxis.set_major_locator(LogLocator(base=10))
    ax2.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ax2.set_xlim(4e2, 8e6)
    ax2.set_ylim(7.6, 18.4)
    ax2.set_xlabel("Search compute budget, C (nodes per stage-0 candidate)")
    ax2.set_ylabel(r"Minimum detectable S/N (for $P_d = 0.50$, lower is better)")
    ax2.set_title("(b) Compute–sensitivity Pareto (prod_127, 64 bins)")
    ax2.legend(loc="upper right")

    fig.tight_layout()
    out = outdir / "sensitivity_pareto.png"
    _save(fig, out)
    return out


def main() -> int:
    default_exec = "cuda" if dts.cuda_available() else "cpu"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--bench", type=Path, default=DEFAULT_BENCH)
    parser.add_argument("--frontier", type=Path, default=DEFAULT_FRONTIER)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--compute", action="store_true", help="recompute diagnostics JSON before plotting")
    parser.add_argument("--resume", action="store_true", help="keep already-completed sections in --summary")
    parser.add_argument("--exec", dest="exec_mode", choices=("cpu", "cuda"), default=default_exec)
    parser.add_argument("--nthreads", type=int, default=4 if default_exec == "cuda" else 2)
    parser.add_argument("--seeds", type=int, default=8 if default_exec == "cuda" else 4)
    parser.add_argument("--n-h0", type=int, default=1 << 18 if default_exec == "cuda" else 1 << 16)
    parser.add_argument("--n-h1", type=int, default=1 << 18 if default_exec == "cuda" else 1 << 17)
    args = parser.parse_args()

    bench = json.loads(args.bench.read_text(encoding="utf-8"))
    if args.compute or not args.summary.exists():
        frontier = json.loads(args.frontier.read_text(encoding="utf-8"))
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        diag: dict[str, Any] = (
            json.loads(args.summary.read_text(encoding="utf-8"))
            if (args.resume and args.summary.exists())
            else {}
        )
        diag["preset"] = PRESET | {
            "exec": args.exec_mode,
            "seeds": args.seeds,
            "eval_h0": args.n_h0,
            "eval_h1": args.n_h1,
        }
        sections = [
            (
                "convergence",
                lambda: _compute_convergence_and_scaling(
                    args.exec_mode, args.nthreads, args.seeds, args.n_h0, args.n_h1
                ),
            ),
            (
                "kkt",
                lambda: _compute_kkt_optimality(
                    frontier, args.exec_mode, args.nthreads, args.n_h0, args.n_h1
                ),
            ),
            (
                "sensitivity",
                lambda: _compute_sensitivity_pareto(
                    frontier, args.exec_mode, args.nthreads, args.n_h0, args.n_h1
                ),
            ),
        ]
        for key, fn in sections:
            if args.resume and key in diag:
                print(f"reusing saved section '{key}'", flush=True)
                continue
            diag[key] = fn()
            args.summary.write_text(json.dumps(diag, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {args.summary}")
    else:
        diag = json.loads(args.summary.read_text(encoding="utf-8"))

    _style()
    for p in (
        plot_descent_convergence(diag, args.outdir),
        plot_kkt_optimality(diag, args.outdir),
        plot_solver_efficiency_pareto(bench, args.outdir),
        plot_sensitivity_pareto(diag, args.outdir),
    ):
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
