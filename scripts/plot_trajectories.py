#!/usr/bin/env python3
"""Generate schedule-anatomy, legacy DP progression, and cost-frontier figures.

Usage:
  python3 scripts/plot_trajectories.py             # plot from data/frontier_summary.json
  python3 scripts/plot_trajectories.py --compute   # recompute JSON then plot

Produces three figures in ``docs/figures/`` for a preset 127-stage production tree
(default ``prod_127``, 64 bins, S/N 10):

- ``legacy_dp_paths.png``: every complete legacy Viterbi-DP path (``improved``),
  the beam around the Trials-Aware guess path, and the highlighted P_d = 0.1 path.
- ``schedule_anatomy.png``: fresh-bank per-stage thresholds (S/N^2), surviving H0
  nodes, and cumulative H1 detection probability for the simple rules, ``descent``
  at P_d = 0.5, 0.3, 0.1, and legacy ``improved`` at P_d = 0.1.
- ``cost_frontier.png``: log-log ensemble cost L = C / P_d against P_d comparing
  the raw DP cloud and claimed frontier against fresh-bank frontiers of ``improved``,
  ``descent`` (pin sweep + free-policy knee), ``dp1d`` transferred, and simple rules.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import (
    AutoMinorLocator,
    FixedLocator,
    FuncFormatter,
    LogFormatterMathtext,
    LogLocator,
    MaxNLocator,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import dts
from dts import branching, heuristics

DEFAULT_SUMMARY = ROOT / "data" / "frontier_summary.json"
DEFAULT_OUTDIR = ROOT / "docs" / "figures"

# Built-in presets (127-stage production branching pattern is the default).
PRESETS: dict[str, dict[str, Any]] = {
    "prod_127": {
        "pattern": "prod_127",
        "nbins": 64,
        "snr_final": 10.0,
        "ref_ducy": 0.10,
        "ducy_max": 0.3,
        "wtsp": 1.5,
    },
    "circ4p_127": {
        "pattern": "circ4p_seg128_nb64",
        "nbins": 64,
        "snr_final": 10.0,
        "ref_ducy": 0.10,
        "ducy_max": 0.3,
        "wtsp": 1.5,
    },
}

SEED = 42
EVAL_H0 = 1 << 17
EVAL_H1 = 1 << 17
ANATOMY_TARGETS = (0.5, 0.3, 0.1)
FRONTIER_TARGETS = (0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.45, 0.50, 0.60, 0.75, 0.85)
REF_PDS = (0.1, 0.05)

# Colorblind-friendly palette matching ep_thresholds_circular.py / Okabe-Ito
CONSTANT_COLOR = "#D55E00"  # Vermillion
BOUND_COLOR = "#009E73"  # Bluish green
TRIALS_COLOR = "#CC79A7"  # Purple
IMPROVED_COLOR = "#C44E52"  # Muted crimson
DP1D_COLOR = "#009E73"
DP_COLORS = {0.5: "#94C4DF", 0.3: "#3B8BC2", 0.1: "#084A91"}
CLOUD_COLOR = "0.62"
UNPRUNED_COLOR = "0.42"

OUTLINE = [pe.Stroke(linewidth=2.8, foreground="white"), pe.Normal()]
SOLID_OUTLINE = [
    pe.Stroke(linewidth=2.8, foreground="white", dashes={"dash_offset": 0, "dash_list": None}),
    pe.Normal(),
]


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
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


def _make_engine(
    preset: dict[str, Any],
    *,
    min_pd: float = 0.10,
    pd_policy: str = "pin",
    seed: int = SEED,
    exec_mode: str = "cpu",
    nthreads: int = 2,
) -> dts.BankEngine:
    prob = dts.ThresholdProblem()
    prob.branching_pattern = branching.get_pattern(preset["pattern"])
    prob.nbins = int(preset["nbins"])
    prob.snr_final = float(preset["snr_final"])
    prob.ref_ducy = float(preset["ref_ducy"])
    prob.ducy_max = float(preset["ducy_max"])
    prob.wtsp = float(preset["wtsp"])
    prob.min_pd = float(min_pd)
    prob.pd_policy = pd_policy
    prob.seed = int(seed)
    cfg = dts.BankConfig()
    cfg.exec = exec_mode
    cfg.nthreads = nthreads
    return dts.BankEngine(prob, cfg)


def _fresh_trajectory(
    eval_eng: dts.BankEngine,
    h1_scores: np.ndarray,
    thresholds: np.ndarray,
    n_h0: int,
    seed: int,
) -> dict[str, Any]:
    """Evaluate a schedule on the shared fresh H1 realization and fresh H0 bank."""
    thr = np.asarray(thresholds, dtype=np.float32)
    ev = eval_eng.evaluate(thr, n_h0=n_h0, n_h1=1024, seed=seed)
    alive = np.minimum.accumulate(h1_scores > thr[:, None], axis=0)
    stage_pd = alive.mean(axis=1)
    real_pd = float(stage_pd[-1])
    real_c = float(ev["real_c"])
    real_l = real_c / real_pd if real_pd > 0.0 else float("inf")
    return {
        "thresholds": [round(float(x), 4) for x in thr],
        "stage_n": [float(f"{x:.5g}") for x in ev["stage_n"]],
        "stage_pd": [float(f"{x:.5g}") for x in stage_pd],
        "real_c": real_c,
        "real_pd": real_pd,
        "real_l": real_l,
        "peak_n": float(ev["peak_n"]),
    }


def compute_summary(
    preset_name: str,
    *,
    exec_mode: str = "cpu",
    nthreads: int = 2,
    n_h0: int = EVAL_H0,
    n_h1: int = EVAL_H1,
) -> dict[str, Any]:
    preset = PRESETS[preset_name]
    bp = branching.get_pattern(preset["pattern"])
    eval_eng = _make_engine(preset, min_pd=0.10, seed=SEED, exec_mode=exec_mode, nthreads=nthreads)
    h1_scores = np.asarray(eval_eng.simulate_h1_scores(n_h1, SEED + 777), dtype=np.float32)

    # 1. Legacy Viterbi DP trace (improved)
    print("running legacy improved DP trace...", flush=True)
    gcfg = dts.GridConfig()
    gcfg.ntrials = 1024
    gcfg.nprobs = 30
    gcfg.nthresholds = 120
    gcfg.thres_neigh = 10
    gcfg.beam_width = 1.2
    gcfg.prob_min = 0.05
    gcfg.nthreads = nthreads
    dp_eng = _make_engine(preset, min_pd=0.10, seed=SEED, exec_mode="cpu", nthreads=nthreads)
    tr = dts.trace_improved(dp_eng, gcfg, min_prob=0.05)

    # Keep all cloud endpoints for frontier plot, plus up to 180 evenly spaced paths for mc plot.
    all_paths = tr["paths"]
    cloud_points = [
        [round(float(p["final_pd"]), 5), float(f"{p['final_cost']:.5g}")]
        for p in all_paths
        if np.isfinite(p["final_cost"]) and p["final_pd"] > 0.0
    ]
    step = max(1, len(all_paths) // 180)
    mc_paths = [
        {
            "thresholds": [round(float(x), 3) for x in p["thresholds"]],
            "stage_n": [float(f"{x:.4g}") for x in p["stage_n"]],
            "stage_pd": [float(f"{x:.4g}") for x in p["stage_pd"]],
        }
        for p in all_paths[::step]
    ]
    # Best DP path reaching Pd >= 0.10
    dp_01_cands = [p for p in all_paths if p["final_pd"] >= 0.10]
    dp_01 = min(dp_01_cands, key=lambda p: p["final_cost"])

    # Frontier paths of improved: claimed vs fresh-bank
    print(f"evaluating {len(tr['frontier_indices'])} legacy DP frontier paths...", flush=True)
    improved_claimed = []
    improved_fresh = []
    for idx in tr["frontier_indices"]:
        p = all_paths[idx]
        if not np.isfinite(p["final_cost"]) or p["final_pd"] <= 0.0:
            continue
        improved_claimed.append({"pd": float(p["final_pd"]), "l": float(p["final_cost"])})
        fr = _fresh_trajectory(eval_eng, h1_scores, p["thresholds"], n_h0, SEED + 100)
        if np.isfinite(fr["real_l"]) and fr["real_pd"] > 0.0:
            improved_fresh.append(
                {
                    "claimed_pd": float(p["final_pd"]),
                    "pd": fr["real_pd"],
                    "c": fr["real_c"],
                    "l": fr["real_l"],
                }
            )

    # 2. Schedule anatomy trajectories (all evaluated on the same fresh realization)
    print("evaluating schedule anatomy trajectories...", flush=True)
    anatomy: dict[str, Any] = {}
    # Heuristics
    bound_thr = heuristics.bound_scheme(len(bp), float(preset["snr_final"]))
    trials_thr = heuristics.trials_scheme(bp, float(preset["snr_final"]))
    const_res = heuristics.solve_heuristic(eval_eng, "constant_load", n_h0=8192, n_h1=32768, seed=SEED)
    anatomy["constant_load"] = _fresh_trajectory(
        eval_eng, h1_scores, const_res["thresholds"], n_h0, SEED + 100
    )
    anatomy["bound"] = _fresh_trajectory(eval_eng, h1_scores, bound_thr, n_h0, SEED + 100)
    anatomy["trials"] = _fresh_trajectory(eval_eng, h1_scores, trials_thr, n_h0, SEED + 100)
    anatomy["improved_0.1"] = _fresh_trajectory(
        eval_eng, h1_scores, dp_01["thresholds"], n_h0, SEED + 100
    )

    # 3. Descent & dp1d frontiers across P_d targets
    print("sweeping descent and dp1d frontiers...", flush=True)
    dcfg = dts.DescentConfig()
    dcfg.nthreads = nthreads
    dp1d_cfg = dts.Dp1DConfig()
    dp1d_cfg.transfer_to_max = True

    descent_frontier = []
    dp1d_frontier = []
    for target in FRONTIER_TARGETS:
        eng_t = _make_engine(preset, min_pd=target, seed=SEED, exec_mode=exec_mode, nthreads=nthreads)
        d_res = dts.solve_descent(eng_t, dcfg)
        d_fr = _fresh_trajectory(eval_eng, h1_scores, d_res["thresholds"], n_h0, SEED + 100)
        descent_frontier.append(
            {"target_pd": target, "pd": d_fr["real_pd"], "c": d_fr["real_c"], "l": d_fr["real_l"]}
        )
        if target in ANATOMY_TARGETS:
            anatomy[f"descent_{target:.1f}"] = d_fr

        p_res = dts.solve_dp1d(eng_t, dp1d_cfg)
        p_fr = _fresh_trajectory(eval_eng, h1_scores, p_res["thresholds"], n_h0, SEED + 100)
        dp1d_frontier.append(
            {"target_pd": target, "pd": p_fr["real_pd"], "c": p_fr["real_c"], "l": p_fr["real_l"]}
        )

    # Descent free-policy knee (minimizes L = C / Pd subject to Pd >= 0.05)
    eng_free = _make_engine(
        preset, min_pd=0.05, pd_policy="free", seed=SEED, exec_mode=exec_mode, nthreads=nthreads
    )
    free_res = dts.solve_descent(eng_free, dcfg)
    free_fr = _fresh_trajectory(eval_eng, h1_scores, free_res["thresholds"], n_h0, SEED + 100)
    descent_free = {"pd": free_fr["real_pd"], "c": free_fr["real_c"], "l": free_fr["real_l"]}

    # Constant-load sweep across open_stages (sweeps P_d naturally!)
    print("sweeping constant_load open stages...", flush=True)
    const_frontier = []
    for n_open in (0, 2, 4, 6, 8, 12, 16, 22, 30, 42):
        thr = heuristics.constant_load_scheme(eval_eng, n_open, 8192, SEED + 5)
        fr = _fresh_trajectory(eval_eng, h1_scores, thr, n_h0, SEED + 100)
        if fr["real_pd"] >= 0.015 and np.isfinite(fr["real_l"]):
            const_frontier.append(
                {"n_open": n_open, "pd": fr["real_pd"], "c": fr["real_c"], "l": fr["real_l"]}
            )

    return {
        "preset": preset_name,
        "config": preset | {"seed": SEED, "eval_h0": n_h0, "eval_h1": n_h1},
        "branching_pattern": [float(x) for x in bp],
        "legacy_mc": {
            "probs_grid": [round(float(x), 5) for x in tr["probs_grid"]],
            "guess_path": [round(float(x), 4) for x in tr["guess_path"]],
            "beam_lo": [round(float(x), 4) for x in tr["beam_lo"]],
            "beam_hi": [round(float(x), 4) for x in tr["beam_hi"]],
            "n_total_paths": len(all_paths),
            "paths": mc_paths,
            "best_0.1": {
                "thresholds": [round(float(x), 4) for x in dp_01["thresholds"]],
                "stage_n": [float(f"{x:.5g}") for x in dp_01["stage_n"]],
                "stage_pd": [float(f"{x:.5g}") for x in dp_01["stage_pd"]],
                "final_pd": float(dp_01["final_pd"]),
                "final_c": float(dp_01["final_c"]),
            },
        },
        "anatomy": anatomy,
        "frontier": {
            "dp_cloud": cloud_points,
            "improved_claimed": improved_claimed,
            "improved_fresh": improved_fresh,
            "descent": descent_frontier,
            "descent_free": descent_free,
            "dp1d": dp1d_frontier,
            "constant_load": const_frontier,
            "bound": {
                "pd": anatomy["bound"]["real_pd"],
                "c": anatomy["bound"]["real_c"],
                "l": anatomy["bound"]["real_l"],
            },
            "trials": {
                "pd": anatomy["trials"]["real_pd"],
                "c": anatomy["trials"]["real_c"],
                "l": anatomy["trials"]["real_l"],
            },
        },
    }


def _format_three_panels(
    ax_thr: plt.Axes,
    ax_n: plt.Axes,
    ax_pd: plt.Axes,
    nstages: int,
    probs_grid: list[float] | None = None,
) -> None:
    for ax in (ax_thr, ax_n, ax_pd):
        ax.set_xlabel("Pruning stage, s")
        ax.grid(axis="y", which="major", alpha=0.22, lw=0.6)
    ax_thr.set_xlim(0.5, nstages + 0.5)
    ax_thr.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax_thr.xaxis.set_minor_locator(AutoMinorLocator())
    ax_thr.yaxis.set_minor_locator(AutoMinorLocator())
    ax_thr.set_ylabel(r"Threshold, $\mathrm{(S/N)}^2$")
    ax_thr.set_title(r"(a) Threshold schedule $\mathrm{(S/N)}^2$")

    ax_n.set_yscale("log")
    ax_n.set_ylabel(r"Surviving noise nodes, $n_s$")
    ax_n.set_title(r"(b) False-alarm population ($\mathcal{H}_0$)")

    ax_pd.set_yscale("log")
    ax_pd.yaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.5, 1.0]))
    ax_pd.yaxis.set_minor_locator(FixedLocator([]))
    ax_pd.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax_pd.set_ylabel(r"Cumulative $P_d(s)$")
    ax_pd.set_title(r"(c) Cumulative detection ($\mathcal{H}_1$)")
    if probs_grid:
        for p in probs_grid[1:]:
            ax_pd.axhline(p, color="gray", alpha=0.14, lw=0.6, zorder=1, rasterized=True)


def plot_legacy_dp_paths(summary: dict[str, Any], outdir: Path) -> Path:
    bp = np.asarray(summary["branching_pattern"], dtype=np.float64)
    mc = summary["legacy_mc"]
    nstages = bp.size
    stages = np.arange(1, nstages + 1)

    fig, (ax_thr, ax_n, ax_pd) = plt.subplots(1, 3, figsize=(14.2, 4.1), sharex=True)
    cloud_kw = {"color": CLOUD_COLOR, "alpha": 0.16, "lw": 0.7, "zorder": 0, "rasterized": True}
    for p in mc["paths"]:
        thr = np.asarray(p["thresholds"], dtype=float)
        ax_thr.plot(stages, thr**2, **cloud_kw)
        ax_n.plot(stages, np.maximum(p["stage_n"], 1e-6), **cloud_kw)
        ax_pd.plot(stages, p["stage_pd"], **cloud_kw)

    lo = np.maximum(np.asarray(mc["beam_lo"], dtype=float), 0.0)
    hi = np.asarray(mc["beam_hi"], dtype=float)
    guess = np.asarray(mc["guess_path"], dtype=float)
    ax_thr.fill_between(
        stages, lo**2, hi**2, color=TRIALS_COLOR, alpha=0.15, lw=0, label="DP beam width", zorder=1
    )
    ax_thr.plot(
        stages,
        guess**2,
        color=TRIALS_COLOR,
        ls="-.",
        lw=1.5,
        path_effects=SOLID_OUTLINE,
        label="Guess path (Trials-Aware)",
        zorder=2,
    )

    best = mc["best_0.1"]
    best_thr = np.asarray(best["thresholds"], dtype=float)
    best_label = f"Best DP (target 0.10, claimed {best['final_pd']:.2f})"
    best_kw = {"color": DP_COLORS[0.1], "lw": 2.0, "path_effects": OUTLINE, "zorder": 3}
    ax_thr.plot([], [], color=CLOUD_COLOR, alpha=0.55, lw=1.0, label="Complete DP paths")
    ax_thr.plot(stages, best_thr**2, label=best_label, **best_kw)
    ax_n.plot(stages, np.cumprod(bp), color=UNPRUNED_COLOR, ls="--", lw=1.3, label="Unpruned", zorder=2)
    ax_n.plot(stages, best["stage_n"], label=best_label, **best_kw)
    ax_pd.plot(stages, best["stage_pd"], **best_kw)

    _format_three_panels(ax_thr, ax_n, ax_pd, nstages, mc["probs_grid"])
    ymin, ymax = ax_n.get_ylim()
    ax_n.set_ylim(max(ymin, 0.05), ymax)
    ax_pd.set_ylim(0.03, 1.15)
    ax_thr.legend(loc="upper left")
    ax_n.legend(loc="upper left")
    fig.suptitle(
        f"Legacy Viterbi-DP path space ({summary['preset']}, {summary['config']['nbins']} bins, "
        f"S/N {summary['config']['snr_final']:.0f}; {mc['n_total_paths']} complete paths)",
        fontsize=10.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out = outdir / "legacy_dp_paths.png"
    _save(fig, out)
    return out


def plot_schedule_anatomy(summary: dict[str, Any], outdir: Path) -> Path:
    bp = np.asarray(summary["branching_pattern"], dtype=np.float64)
    anat = summary["anatomy"]
    nstages = bp.size
    stages = np.arange(1, nstages + 1)

    fig, (ax_thr, ax_n, ax_pd) = plt.subplots(1, 3, figsize=(14.2, 4.2), sharex=True)

    series = [
        ("constant_load", "Constant load", CONSTANT_COLOR, "-", 1.6),
        ("bound", "Bound", BOUND_COLOR, "--", 1.5),
        ("trials", "Trials-Aware", TRIALS_COLOR, "-.", 1.4),
        ("improved_0.1", "Legacy improved (target 0.1)", IMPROVED_COLOR, ":", 1.8),
        ("descent_0.5", "descent (Pd = 0.5)", DP_COLORS[0.5], "-", 1.8),
        ("descent_0.3", "descent (Pd = 0.3)", DP_COLORS[0.3], "-", 1.9),
        ("descent_0.1", "descent (Pd = 0.1)", DP_COLORS[0.1], "-", 2.1),
    ]
    for key, label, col, ls, lw in series:
        d = anat[key]
        thr = np.maximum(np.asarray(d["thresholds"], dtype=float), 0.0)
        kw = {
            "label": label,
            "color": col,
            "ls": ls,
            "lw": lw,
            "path_effects": SOLID_OUTLINE if ls != "-" else OUTLINE,
            "zorder": 4 if key.startswith("descent") else 3,
        }
        ax_thr.plot(stages, thr**2, **kw)
        ax_n.plot(stages, np.maximum(d["stage_n"], 1e-6), **kw)
        ax_pd.plot(stages, d["stage_pd"], **kw)

    unpruned_line = ax_n.plot(
        stages,
        np.cumprod(bp),
        color=UNPRUNED_COLOR,
        ls="--",
        lw=1.3,
        label="Unpruned tree",
        zorder=2,
    )
    ax_pd.axhline(0.1, color="#555555", ls=":", lw=0.9, alpha=0.7, zorder=1)

    _format_three_panels(ax_thr, ax_n, ax_pd, nstages)
    ax_n.set_ylim(0.5, float(np.cumprod(bp)[-1]) * 3.0)
    ax_pd.set_ylim(0.05, 1.15)
    ax_n.legend(handles=unpruned_line, loc="upper left")

    handles, labels = ax_thr.get_legend_handles_labels()
    fig.suptitle(
        f"Fresh-bank schedule anatomy ({summary['preset']}, {summary['config']['nbins']} bins, "
        f"S/N {summary['config']['snr_final']:.0f})",
        fontsize=10.5,
        fontweight="bold",
        y=1.05,
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.00),
        ncol=4,
        frameon=True,
        columnspacing=1.1,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    out = outdir / "schedule_anatomy.png"
    _save(fig, out)
    return out


def plot_cost_frontier(summary: dict[str, Any], outdir: Path) -> Path:
    bp = np.asarray(summary["branching_pattern"], dtype=np.float64)
    fr = summary["frontier"]

    fig, ax = plt.subplots(figsize=(7.6, 5.2))

    # Faint cloud of all legacy DP complete paths (claimed)
    cloud = np.asarray(fr["dp_cloud"], dtype=float)
    if cloud.size:
        ax.scatter(
            cloud[:, 0],
            cloud[:, 1],
            color="0.80",
            s=14,
            alpha=0.55,
            edgecolor="none",
            zorder=1,
            rasterized=True,
            label="Legacy DP cloud (claimed)",
        )

    # Legacy improved: claimed frontier vs fresh-bank frontier (shows winner's curse!)
    ic = sorted(fr["improved_claimed"], key=lambda r: r["pd"])
    ax.plot(
        [r["pd"] for r in ic],
        [r["l"] for r in ic],
        color=IMPROVED_COLOR,
        ls=":",
        lw=1.5,
        alpha=0.8,
        zorder=2,
        label="Legacy improved (claimed)",
    )
    ifresh = sorted(fr["improved_fresh"], key=lambda r: r["pd"])
    ax.plot(
        [r["pd"] for r in ifresh],
        [r["l"] for r in ifresh],
        color=IMPROVED_COLOR,
        ls="--",
        lw=1.7,
        marker="x",
        ms=4.5,
        zorder=3,
        label="Legacy improved (fresh bank)",
    )

    # dp1d transferred fresh-bank frontier
    dp1d = sorted(fr["dp1d"], key=lambda r: r["pd"])
    ax.plot(
        [r["pd"] for r in dp1d],
        [r["l"] for r in dp1d],
        color=DP1D_COLOR,
        ls="-.",
        lw=1.6,
        marker="^",
        ms=4.5,
        zorder=4,
        label="dp1d transferred (fresh)",
    )

    # descent fresh-bank frontier + free-policy knee
    desc = sorted(fr["descent"], key=lambda r: r["pd"])
    ax.plot(
        [r["pd"] for r in desc],
        [r["l"] for r in desc],
        color=DP_COLORS[0.1],
        lw=2.2,
        marker="o",
        ms=5.8,
        mfc="white",
        mec=DP_COLORS[0.1],
        mew=1.2,
        zorder=5,
        label="descent pin frontier (fresh)",
    )
    dfree = fr["descent_free"]
    ax.scatter(
        [dfree["pd"]],
        [dfree["l"]],
        marker="*",
        s=160,
        color="#E69F00",
        edgecolor="#222222",
        lw=0.7,
        zorder=7,
        label=f"descent free (min Pd 0.05 → {dfree['pd']:.2f})",
    )

    # Highlight winner's-curse drift (claimed -> fresh) on two representative DP frontier points
    ic_by_pd = {round(r["pd"], 5): r["l"] for r in ic}
    for target_c in (0.15, 0.35):
        cand = min(ifresh, key=lambda r: abs(r["claimed_pd"] - target_c))
        l_claimed = ic_by_pd.get(round(cand["claimed_pd"], 5))
        if l_claimed is not None and cand["claimed_pd"] > cand["pd"] * 1.08:
            ax.annotate(
                "",
                xy=(cand["pd"], cand["l"]),
                xytext=(cand["claimed_pd"], l_claimed),
                arrowprops={"arrowstyle": "->", "color": IMPROVED_COLOR, "lw": 1.2, "shrinkA": 2, "shrinkB": 3},
                zorder=6,
            )
    ax.text(
        0.30,
        8.5e4,
        "Winner's curse\n(claimed → fresh)",
        fontsize=7.6,
        color=IMPROVED_COLOR,
        ha="left",
        va="top",
    )

    # Simple rules: Constant load sweep + Bound + Trials-Aware
    cl = sorted(fr["constant_load"], key=lambda r: r["pd"])
    if cl:
        ax.plot(
            [r["pd"] for r in cl],
            [r["l"] for r in cl],
            color=CONSTANT_COLOR,
            lw=1.5,
            marker="o",
            ms=4.5,
            zorder=4,
            label="Constant load (varying open stages)",
        )
    ax.scatter(
        [fr["bound"]["pd"]],
        [fr["bound"]["l"]],
        marker="s",
        s=58,
        color=BOUND_COLOR,
        edgecolor="#222222",
        lw=0.6,
        zorder=6,
        label=f"Bound (Pd={fr['bound']['pd']:.2f})",
    )
    ax.scatter(
        [fr["trials"]["pd"]],
        [fr["trials"]["l"]],
        marker="D",
        s=54,
        color=TRIALS_COLOR,
        edgecolor="#222222",
        lw=0.6,
        zorder=6,
        label=f"Trials-Aware (Pd={fr['trials']['pd']:.2f})",
    )

    # Reference Pd guide lines
    desc_p = np.array([r["pd"] for r in desc])
    desc_l = np.array([r["l"] for r in desc])
    for p_ref in REF_PDS:
        if desc_p.min() <= p_ref <= desc_p.max():
            l_ref = 10.0 ** np.interp(np.log10(p_ref), np.log10(desc_p), np.log10(desc_l))
            ax.axvline(p_ref, color="0.55", ls=":", lw=0.8, alpha=0.6, zorder=0)
            ax.axhline(l_ref, color="0.55", ls=":", lw=0.8, alpha=0.6, zorder=0)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(FixedLocator([0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=list(np.arange(2, 10) * 0.1)))
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ax.grid(axis="both", which="major", alpha=0.22, lw=0.6)
    ax.grid(axis="y", which="minor", alpha=0.10, lw=0.4)
    ax.set_xlim(0.025, 1.05)
    # Focus y-range on the Pareto frontier (constant_load at Pd -> 1 climbs above 10^10)
    ax.set_ylim(1.2e4, 6.0e8)
    ax.set_xlabel(r"Detection probability, $P_d$ (fresh bank, except claimed)")
    ax.set_ylabel(r"Ensemble cost per detection, $L = C / P_d$")
    ax.set_title(
        f"Cost–detection Pareto frontier ({summary['preset']}, "
        f"{summary['config']['nbins']} bins, S/N {summary['config']['snr_final']:.0f})"
    )

    unpruned = float(np.sum(np.cumprod(bp)))
    ax.annotate(
        rf"Unpruned ($P_d=1$): $L \sim 10^{{{np.log10(unpruned):.0f}}}$",
        xy=(0.985, 0.03),
        xycoords="axes fraction",
        ha="right",
        va="bottom",
        fontsize=8.2,
        color="#222222",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.9},
    )
    ax.legend(loc="upper left", ncol=1)

    fig.tight_layout()
    out = outdir / "cost_frontier.png"
    _save(fig, out)
    return out


def main() -> int:
    default_exec = "cuda" if dts.cuda_available() else "cpu"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="prod_127")
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--compute", action="store_true", help="recompute summary JSON before plotting")
    parser.add_argument("--exec", dest="exec_mode", choices=("cpu", "cuda"), default=default_exec)
    parser.add_argument("--nthreads", type=int, default=4 if default_exec == "cuda" else 2)
    parser.add_argument("--n-h0", type=int, default=1 << 19 if default_exec == "cuda" else EVAL_H0)
    parser.add_argument("--n-h1", type=int, default=1 << 18 if default_exec == "cuda" else EVAL_H1)
    args = parser.parse_args()

    if args.compute or not args.summary.exists():
        summary = compute_summary(
            args.preset,
            exec_mode=args.exec_mode,
            nthreads=args.nthreads,
            n_h0=args.n_h0,
            n_h1=args.n_h1,
        )
        summary["config"]["exec"] = args.exec_mode
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, separators=(",", ":")) + "\n", encoding="utf-8")
        print(f"wrote {args.summary}")
    else:
        summary = json.loads(args.summary.read_text(encoding="utf-8"))

    _style()
    for path in (
        plot_legacy_dp_paths(summary, args.outdir),
        plot_schedule_anatomy(summary, args.outdir),
        plot_cost_frontier(summary, args.outdir),
    ):
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
