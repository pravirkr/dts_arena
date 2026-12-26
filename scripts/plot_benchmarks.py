#!/usr/bin/env python3
"""Generate comparison figures for docs/benchmarks.md from bench_summary.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SUMMARY = ROOT / "data" / "bench_summary.json"
DEFAULT_OUTDIR = ROOT / "docs" / "figures"

# Colorblind-friendly palette (Okabe-Ito / Tol inspired)
PALETTE = {
    "descent": "#0072B2",
    "descent_free": "#56B4E9",
    "dp1d": "#009E73",
    "markov": "#CC79A7",
    "shared": "#E69F00",
    "robust": "#D55E00",
    "improved": "#C44E52",
    "improved_cal": "#8C564B",
    "legacy": "#7F7F7F",
    "constant_load": "#332288",
    "trials": "#88CCEE",
    "bound": "#AA4499",
    "determine": "#999933",
    "boxcar_glrt": "#222222",
    "double_boxcar_glrt": "#CC79A7",
    "boxcar_wlse_oup4": "#56B4E9",
    "oup4-0.78": "#009E73",
    "tuned-0.78": "#0072B2",
    "boxcar_wlse_ush6": "#D55E00",
}

SOLVER_LABELS = {
    "descent": "descent (pin)",
    "descent_free": "descent (free)",
    "dp1d": "dp1d transfer",
    "markov": "markov",
    "shared": "shared",
    "robust": "robust",
    "improved": "improved",
    "improved_cal": "improved + cal",
    "legacy": "legacy",
    "constant_load": "constant_load",
    "trials": "trials",
    "bound": "bound",
    "determine": "determine",
}

ARM_LABELS = {
    "boxcar_glrt": "boxcar_glrt",
    "double_boxcar_glrt": "double_boxcar",
    "boxcar_wlse_oup4": "oup4 (1.0τ)",
    "oup4-0.78": "oup4 (0.78τ)",
    "tuned-0.78": "tuned (0.78τ)",
    "boxcar_wlse_ush6": "ush6 (1.0τ)",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#CCCCCC",
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.45,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.8,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#DDDDDD",
        }
    )


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _log_yerr(val: float, se: float | None) -> tuple[float, float]:
    """Asymmetric error bars for geometric mean + log-SE (never crosses <= 0)."""
    if se is None or se <= 0.0:
        return (0.0, 0.0)
    return (val * (1.0 - float(np.exp(-se))), val * (float(np.exp(se)) - 1.0))


def _set_plain_log_ticks(ax: plt.Axes, ticks: list[float]) -> None:
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(FixedLocator([]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def plot_solvers_prod_127(summary: dict[str, Any], outdir: Path) -> Path:
    rows = [r for r in summary["suites"]["A"]["rows"] if r["pattern"] == "prod_127"]
    regimes = [
        (64, 10.0, "64b\nS/N 10"),
        (64, 7.5, "64b\nS/N 7.5"),
        (256, 10.0, "256b\nS/N 10"),
        (256, 7.5, "256b\nS/N 7.5"),
        (1024, 10.0, "1024b\nS/N 10"),
        (1024, 7.5, "1024b\nS/N 7.5"),
    ]
    by_key = {(r["nbins"], r["snr_final"], r["solver"]): r for r in rows}

    fig, axes = plt.subplots(
        1, 3, figsize=(15.8, 5.2), gridspec_kw={"width_ratios": [1.35, 0.92, 1.18]}
    )

    # Panel (a): Equal-Pd C / C_descent across regimes
    ax = axes[0]
    solvers_a = [
        ("dp1d", "o"),
        ("markov", "s"),
        ("shared", "^"),
        ("robust", "v"),
        ("improved", "D"),
        ("legacy", "X"),
        ("constant_load", "P"),
        ("trials", "<"),
        ("bound", ">"),
        ("determine", "*"),
    ]
    x_base = np.arange(len(regimes), dtype=float)
    offsets = np.linspace(-0.34, 0.34, len(solvers_a))
    ax.axhline(1.0, color=PALETTE["descent"], lw=1.4, ls="--", zorder=1, label="descent (pin) = 1")
    y_cap = 420.0
    for idx, (s, mk) in enumerate(solvers_a):
        xs, ys, lo_e, hi_e = [], [], [], []
        for i, (nb, snr, _) in enumerate(regimes):
            r = by_key.get((nb, snr, s))
            if not r or r.get("c_over_descent") is None:
                continue
            val = float(r["c_over_descent"])
            if val > y_cap:
                ax.annotate(
                    f"markov {val:.0f}×",
                    xy=(x_base[i] + offsets[idx], y_cap * 0.90),
                    xytext=(x_base[i] - 1.15, y_cap * 0.56),
                    fontsize=7.3,
                    color=PALETTE[s],
                    fontweight="bold",
                    arrowprops={"arrowstyle": "->", "color": PALETTE[s], "lw": 0.9},
                )
                continue
            lo, hi = _log_yerr(val, r.get("c_over_descent_se"))
            xs.append(x_base[i] + offsets[idx])
            ys.append(val)
            lo_e.append(lo)
            hi_e.append(hi)
        if xs:
            ax.errorbar(
                xs,
                ys,
                yerr=[lo_e, hi_e],
                fmt=mk,
                ms=5.2,
                lw=0.9,
                capsize=2.0,
                color=PALETTE[s],
                label=SOLVER_LABELS[s],
                zorder=3,
            )
    ax.set_yscale("log")
    ax.set_ylim(0.82, y_cap)
    _set_plain_log_ticks(ax, [1, 2, 5, 10, 20, 50, 100, 300])
    ax.set_xticks(x_base)
    ax.set_xticklabels([lbl for _, _, lbl in regimes])
    ax.set_ylabel("C / C_descent at equal Pd (0.1)")
    ax.set_title("(a) prod_127: equal-Pd work vs descent")

    # Panel (b): Winner's-curse bias (claimed / real Pd - 1) across prod_127
    ax = axes[1]
    bias_solvers = [
        "legacy",
        "improved",
        "robust",
        "shared",
        "markov",
        "dp1d",
        "constant_load",
        "descent",
    ]
    y_pos = np.arange(len(bias_solvers))
    ax.axvline(0.0, color="#333333", lw=1.0, ls="--")
    for i, s in enumerate(bias_solvers):
        vals = [
            100.0 * float(r["pd_bias"])
            for r in rows
            if r["solver"] == s and r.get("pd_bias") is not None
        ]
        if not vals:
            continue
        lo, hi, med = min(vals), max(vals), float(np.median(vals))
        ax.plot([lo, hi], [i, i], color=PALETTE[s], lw=2.4, alpha=0.75)
        ax.scatter(vals, [i] * len(vals), color=PALETTE[s], s=24, zorder=3)
        ax.scatter([med], [i], color="white", edgecolor=PALETTE[s], lw=1.4, s=36, zorder=4)
    ax.scatter([], [], color="#555555", s=24, label="Regimes")
    ax.scatter([], [], color="white", edgecolor="#555555", lw=1.4, s=34, label="Median")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([SOLVER_LABELS[s] for s in bias_solvers])
    ax.set_xlabel("Pd bias: claimed / real − 1 (%)")
    ax.set_title("(b) Winner's-curse Pd bias (prod_127)")
    ax.legend(loc="lower right")
    ax.invert_yaxis()

    # Panel (c): Pareto frontier at prod_127, 256 bins, S/N 10
    ax = axes[2]
    p_solvers = [
        "descent",
        "dp1d",
        "markov",
        "shared",
        "robust",
        "improved",
        "constant_load",
        "trials",
        "bound",
        "determine",
    ]
    # Carefully staggered offsets (dx, dy, ha) so zero labels collide or overflow
    label_specs = {
        "descent": (-6, -12, "right"),
        "dp1d": (6, 5, "left"),
        "markov": (-6, -10, "right"),
        "shared": (-6, -3, "right"),
        "robust": (6, -12, "left"),
        "improved": (-6, 11, "right"),
        "constant_load": (6, -3, "left"),
        "trials": (6, -3, "left"),
        "bound": (6, -3, "left"),
        "determine": (6, -4, "left"),
    }
    for s in p_solvers:
        r = by_key.get((256, 10.0, s))
        if not r or r.get("c_over_descent") is None:
            continue
        y = float(r["c_over_descent"])
        c_ms = r.get("cuda_ms")
        h_ms = r.get("cpu_ms")
        if c_ms:
            ax.scatter(
                [c_ms], [y], color=PALETTE[s], s=58, zorder=4, edgecolor="white", linewidth=0.6
            )
            dx, dy, ha = label_specs.get(s, (5, 3, "left"))
            anchor_x = min(c_ms, h_ms) if (s == "shared" and h_ms) else c_ms
            ax.annotate(
                SOLVER_LABELS[s],
                (anchor_x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                fontsize=7.5,
                color=PALETTE[s],
                fontweight="bold" if s == "descent" else "normal",
            )
        if h_ms:
            ax.scatter([h_ms], [y], facecolors="none", edgecolors=PALETTE[s], s=42, lw=1.2, zorder=3)
            if c_ms:
                ax.plot([c_ms, h_ms], [y, y], color=PALETTE[s], lw=0.75, alpha=0.45, ls=":")
    ax.scatter([], [], color="#444444", s=45, label="CUDA solve time")
    ax.scatter([], [], facecolors="none", edgecolors="#444444", s=40, lw=1.2, label="CPU (4-thr) time")
    ax.axhline(1.0, color=PALETTE["descent"], lw=1.0, ls="--", alpha=0.6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(18.0, 1.2e6)
    ax.set_ylim(0.62, 360.0)
    _set_plain_log_ticks(ax, [1, 2, 5, 10, 20, 50, 100, 300])
    ax.set_xlabel("Solve time (ms)")
    ax.set_ylabel("C / C_descent at equal Pd")
    ax.set_title("(c) Cost vs solve time (prod_127, 256b, S/N 10)")
    ax.legend(loc="upper right")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=6,
        frameon=True,
        columnspacing=1.0,
        handletextpad=0.35,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    out = outdir / "solvers_prod_127.png"
    _save(fig, out)
    return out


def plot_solvers_patterns(summary: dict[str, Any], outdir: Path) -> Path:
    rows = summary["suites"]["A"]["rows"]
    by_key = {(r["pattern"], r["nbins"], r["snr_final"], r["solver"]): r for r in rows}

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    solvers = [
        ("dp1d", "o"),
        ("markov", "s"),
        ("shared", "^"),
        ("robust", "v"),
        ("improved", "D"),
        ("constant_load", "P"),
        ("trials", "<"),
        ("bound", ">"),
    ]
    offsets = np.linspace(-0.30, 0.30, len(solvers))

    panels = [
        (
            axes[0],
            "(a) Adversarial bursts (64 bins)",
            [
                ("early_burst_127", 64, 6.0, "early\nS/N 6"),
                ("early_burst_127", 64, 10.0, "early\nS/N 10"),
                ("late_burst_127", 64, 6.0, "late\nS/N 6"),
                ("late_burst_127", 64, 10.0, "late\nS/N 10"),
            ],
            (0.85, 75.0),
            [1, 2, 5, 10, 20, 50],
        ),
        (
            axes[1],
            "(b) Chained EP regions (S/N 10)",
            [
                ("ep_chain_r00_nb256", 256, 10.0, "r00\n256b"),
                ("ep_chain_r01_nb128", 128, 10.0, "r01\n128b"),
                ("ep_chain_r02_nb64", 64, 10.0, "r02\n64b"),
                ("ep_chain_r03_nb32", 32, 10.0, "r03\n32b"),
            ],
            (0.88, 8.2),
            [1, 1.5, 2, 3, 5, 7],
        ),
        (
            axes[2],
            "(c) Short trees (64 bins)",
            [
                ("issue15_seg8", 64, 8.1, "seg8\nS/N 8.1"),
                ("issue15_seg8", 64, 10.0, "seg8\nS/N 10"),
                ("issue15_seg16", 64, 8.1, "seg16\nS/N 8.1"),
                ("issue15_seg16", 64, 10.0, "seg16\nS/N 10"),
                ("issue15_seg32", 64, 8.1, "seg32\nS/N 8.1"),
                ("issue15_seg32", 64, 10.0, "seg32\nS/N 10"),
            ],
            (0.95, 2.85),
            None,
        ),
    ]

    for ax, title, pts, ylim, log_ticks in panels:
        x_base = np.arange(len(pts), dtype=float)
        ax.axhline(1.0, color=PALETTE["descent"], lw=1.3, ls="--", zorder=1)
        for idx, (s, mk) in enumerate(solvers):
            xs, ys, lo_e, hi_e = [], [], [], []
            for i, (pat, nb, snr, _) in enumerate(pts):
                r = by_key.get((pat, nb, snr, s))
                if not r or r.get("c_over_descent") is None:
                    continue
                val = float(r["c_over_descent"])
                lo, hi = _log_yerr(val, r.get("c_over_descent_se"))
                xs.append(x_base[i] + offsets[idx])
                ys.append(val)
                lo_e.append(lo)
                hi_e.append(hi)
            if xs:
                ax.errorbar(
                    xs,
                    ys,
                    yerr=[lo_e, hi_e],
                    fmt=mk,
                    ms=5.0,
                    lw=0.85,
                    capsize=1.8,
                    color=PALETTE[s],
                    label=SOLVER_LABELS[s],
                    zorder=3,
                )
        if log_ticks is not None:
            ax.set_yscale("log")
            _set_plain_log_ticks(ax, log_ticks)
        ax.set_ylim(*ylim)
        ax.set_xticks(x_base)
        ax.set_xticklabels([lbl for _, _, _, lbl in pts])
        ax.set_title(title)
        ax.set_ylabel("C / C_descent at equal Pd (0.1)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=len(solvers),
        frameon=True,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = outdir / "solvers_patterns.png"
    _save(fig, out)
    return out


def plot_scorers_wlse(summary: dict[str, Any], outdir: Path) -> Path:
    rows = summary["suites"]["B"]["rows"]
    white = [r for r in rows if r["alpha"] == 0.0]
    red = [r for r in rows if r["alpha"] > 0.0]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8))

    # Panel (a): C/C0 vs Call7/C0 across all 14 white-noise regimes
    ax = axes[0, 0]
    ax.axvline(1.0, color="#555555", lw=1.0, ls="--")
    ax.axhline(1.0, color="#555555", lw=1.0, ls="--")
    ax.fill_between([0.62, 1.0], 0.72, 1.0, color="#E8F5E9", alpha=0.55, zorder=0)
    ax.text(0.985, 0.745, "Wins on both\nC/C0 and Call7", ha="right", fontsize=7.8, color="#1B5E20")
    arms_order = [
        ("tuned-0.78", "o"),
        ("oup4-0.78", "s"),
        ("boxcar_wlse_oup4", "^"),
        ("boxcar_wlse_ush6", "D"),
        ("double_boxcar_glrt", "v"),
    ]
    for arm, mk in arms_order:
        sub64 = [r for r in white if r["arm"] == arm and r["nbins"] == 64]
        sub256 = [r for r in white if r["arm"] == arm and r["nbins"] == 256]
        ax.scatter(
            [r["c_ratio"] for r in sub64],
            [r["call7_ratio"] for r in sub64],
            marker=mk,
            facecolors="none",
            edgecolors=PALETTE[arm],
            lw=1.3,
            s=42,
            zorder=3,
        )
        ax.scatter(
            [r["c_ratio"] for r in sub256],
            [r["call7_ratio"] for r in sub256],
            marker=mk,
            color=PALETTE[arm],
            s=46,
            label=ARM_LABELS[arm],
            zorder=4,
        )
    ax.scatter([], [], marker="o", color="#444444", s=38, label="filled: 256 bins")
    ax.scatter([], [], marker="o", facecolors="none", edgecolors="#444444", lw=1.2, s=38, label="open: 64 bins")
    ax.set_xlim(0.62, 1.72)
    ax.set_ylim(0.72, 1.92)
    ax.set_xlabel("C / C0 on design pulse (ref10)")
    ax.set_ylabel("Call7 / C0 (all 7 shapes ≥ ref Pd)")
    ax.set_title("(a) Design-pulse work vs 7-shape Call7 (14 white-noise regimes)")
    ax.legend(loc="lower right", ncol=2, columnspacing=0.8)

    # Panel (b): Node count (C/C0) vs EP GPU / EP CPU wall-clock model prediction
    ax = axes[0, 1]
    reg_b = [
        (64, 10.0, "64b\nS/N 10"),
        (64, 7.5, "64b\nS/N 7.5"),
        (256, 10.0, "256b\nS/N 10"),
        (256, 7.5, "256b\nS/N 7.5"),
    ]
    sub_b = {
        (r["nbins"], r["snr_final"], r["arm"]): r
        for r in white
        if r["wtsp"] == 1.5 and r["ref_ducy"] == 0.10 and r["ducy_max"] == 0.3
    }
    x = np.arange(len(reg_b), dtype=float)
    w = 0.24
    # Compare tuned-0.78: C/C0 vs EP GPU vs EP CPU (plus oup4-0.78 markers)
    c_vals = [sub_b[(nb, snr, "tuned-0.78")]["c_ratio"] for nb, snr, _ in reg_b]
    gpu_vals = [sub_b[(nb, snr, "tuned-0.78")]["ep_gpu"] for nb, snr, _ in reg_b]
    cpu_vals = [sub_b[(nb, snr, "tuned-0.78")]["ep_cpu"] for nb, snr, _ in reg_b]
    b1 = ax.bar(x - w, c_vals, width=w, color="#0072B2", label="tuned-0.78: C / C0 (nodes)")
    b2 = ax.bar(x, gpu_vals, width=w, color="#E69F00", label="tuned-0.78: EP GPU (model)")
    b3 = ax.bar(x + w, cpu_vals, width=w, color="#009E73", label="tuned-0.78: EP CPU (model)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.012,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )
    ax.axhline(1.0, color="#333333", lw=1.0, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, _, lbl in reg_b])
    ax.set_ylim(0.55, 1.20)
    ax.set_ylabel("Ratio vs boxcar_glrt")
    ax.set_title("(b) Node count vs predicted EP wall-clock (wtsp 1.5, model)")
    ax.legend(loc="upper right")

    # Panel (c): 7-shape Pd profile at N=256, S/N=10, wtsp=1.5
    ax = axes[1, 0]
    shapes = ["ref10", "nar02", "del1", "wid28", "wid45", "dblS", "dblA"]
    xs = np.arange(len(shapes))
    for arm, mk in [
        ("boxcar_glrt", "o"),
        ("tuned-0.78", "s"),
        ("boxcar_wlse_ush6", "D"),
        ("double_boxcar_glrt", "^"),
    ]:
        r = sub_b[(256, 10.0, arm)]
        ys = [r["shape_pds"][sh] for sh in shapes]
        ax.plot(xs, ys, marker=mk, ms=5.5, lw=1.8, color=PALETTE[arm], label=ARM_LABELS[arm])
    ax.set_xticks(xs)
    ax.set_xticklabels(shapes)
    ax.set_ylabel("Delivered Pd (before Call7 shift)")
    ax.set_ylim(0.0, 0.48)
    ax.set_title("(c) Seven-morphology Pd profile (256 bins, S/N 10, wtsp 1.5)")
    ax.legend(loc="upper left", ncol=2)

    # Panel (d): Residual red noise (alpha = 1, 2)
    ax = axes[1, 1]
    red_regs = [(64, 1.0, "64b\nα = 1"), (256, 1.0, "256b\nα = 1"), (64, 2.0, "64b\nα = 2"), (256, 2.0, "256b\nα = 2")]
    red_map = {(r["nbins"], r["alpha"], r["arm"]): r["call7_ratio"] for r in red}
    red_arms = ["boxcar_glrt", "tuned-0.78", "boxcar_wlse_oup4", "boxcar_wlse_ush6", "double_boxcar_glrt"]
    xr = np.arange(len(red_regs), dtype=float)
    bw = 0.15
    for idx, arm in enumerate(red_arms):
        vals = [red_map[(nb, al, arm)] for nb, al, _ in red_regs]
        ax.bar(
            xr + (idx - 2) * bw,
            vals,
            width=bw,
            color=PALETTE[arm],
            label=ARM_LABELS[arm],
        )
    ax.set_yscale("log")
    ax.set_xticks(xr)
    ax.set_xticklabels([lbl for _, _, lbl in red_regs])
    ax.set_ylabel("Call7 / white-noise boxcar_glrt C")
    ax.set_title("(d) Residual red-noise penalty (S/N 10)")
    ax.legend(loc="upper left", ncol=2)

    fig.tight_layout()
    out = outdir / "scorers_wlse.png"
    _save(fig, out)
    return out


def plot_domains_and_parity(summary: dict[str, Any], outdir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # Panel (a): Gaussian 1D against exact optimum C*
    ax = axes[0]
    g1d = summary["suites"]["C"]["gaussian_1d"]
    short_names = {
        ("prod_127", 10.0): "prod\n10",
        ("prod_127", 7.5): "prod\n7.5",
        ("issue15_seg32", 8.1): "seg32\n8.1",
        ("early_burst_127", 6.0): "early\n6",
        ("early_burst_127", 10.0): "early\n10",
        ("late_burst_127", 6.0): "late\n6",
        ("late_burst_127", 10.0): "late\n10",
    }
    x = np.arange(len(g1d), dtype=float)
    d_y = [r["descent_ratio"] for r in g1d]
    d_e = [r["descent_ratio"] * r["descent_ratio_se"] for r in g1d]
    p_y = [r["dp1d_ratio"] for r in g1d]
    p_e = [r["dp1d_ratio"] * r["dp1d_ratio_se"] for r in g1d]
    ax.axhline(1.0, color="#333333", lw=1.0, ls="--", label="Exact 1D optimum C*")
    ax.errorbar(x - 0.14, p_y, yerr=p_e, fmt="o", ms=5.5, capsize=2.5, color=PALETTE["dp1d"], label="dp1d (exact)")
    ax.errorbar(x + 0.14, d_y, yerr=d_e, fmt="s", ms=5.5, capsize=2.5, color=PALETTE["descent"], label="descent")
    ax.set_xticks(x)
    ax.set_xticklabels([short_names.get((r["pattern"], r["snr_final"]), r["pattern"]) for r in g1d])
    ax.set_xlabel("Pattern & S/N")
    ax.set_ylim(0.985, 1.11)
    ax.set_ylabel("C / C* at equal Pd (0.1)")
    ax.set_title("(a) Gaussian 1D vs exact optimum")
    ax.legend(loc="upper right")

    # Panel (b): CW 2F grid-DP vs descent (C/C_descent vs Pd bias)
    ax = axes[1]
    cw = summary["suites"]["C"]["cw_2f"]
    cw_colors = {
        "descent": PALETTE["descent"],
        "shared": PALETTE["shared"],
        "improved 1024/30": "#C44E52",
        "improved 4096/40": "#D55E00",
        "improved 4096/44": "#CC79A7",
        "improved 16384/40": "#8C564B",
    }
    cw_offsets = {
        "descent": (6, 6, "left"),
        "shared": (6, 3, "left"),
        "improved 16384/40": (6, -3, "left"),
        "improved 4096/40": (6, -11, "left"),
        "improved 4096/44": (6, 6, "left"),
        "improved 1024/30": (-6, 7, "right"),
    }
    for snr, mk, fill in [(10.0, "o", True), (7.5, "s", False)]:
        for r in [row for row in cw if row["snr_final"] == snr]:
            col = cw_colors.get(r["solver"], "#444444")
            bx = 100.0 * float(r["pd_bias"])
            cy = float(r["c_over_descent"])
            ax.scatter(
                [bx],
                [cy],
                marker=mk,
                s=58,
                color=col if fill else "white",
                edgecolor=col,
                lw=1.5,
                zorder=4,
            )
            if snr == 7.5:
                lbl = r["solver"].replace("improved ", "imp ")
                dx, dy, ha = cw_offsets.get(r["solver"], (5, 4, "left"))
                ax.annotate(
                    lbl,
                    (bx, cy),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    fontsize=7.6,
                    color=col,
                )
    ax.scatter([], [], marker="o", color="#444444", s=42, label="S/N 10 (filled)")
    ax.scatter([], [], marker="s", color="white", edgecolor="#444444", lw=1.4, s=42, label="S/N 7.5 (open)")
    ax.axhline(1.0, color=PALETTE["descent"], lw=1.0, ls="--", alpha=0.6)
    ax.axvline(0.0, color="#444444", lw=0.9, ls=":")
    ax.set_xlim(-2.0, 25.0)
    ax.set_ylim(0.96, 1.52)
    ax.set_xlabel("Pd bias: claimed / real − 1 (%)")
    ax.set_ylabel("C / C_descent at equal Pd")
    ax.set_title("(b) Continuous waves 2F (89 stages)")
    ax.legend(loc="lower right")

    # Panel (c): loki parity (Suite D: solve time ratio + C/Pd spread)
    ax = axes[2]
    d_rows = [r for r in summary["suites"]["D"]["rows"] if r["check"] == "descent"]
    cases = [
        ("prod_127 glrt", "prod127\nglrt 64b"),
        ("prod_127 double", "prod127\ndbl 64b"),
        ("prod_127 oup4", "prod127\noup4 64b"),
        ("prod_127 tuned-0.78", "prod127\ntuned 64b"),
        ("prod_127 glrt nb256", "prod127\nglrt 256b"),
        ("seg16 glrt free", "seg16\nfree"),
    ]
    d_map = {(r["exec"], r["rng"], r["case"]): r for r in d_rows}
    xd = np.arange(len(cases), dtype=float)
    bw = 0.25
    series = [
        ("cpu", "keyed_lut", "CPU (exact match)", "#009E73"),
        ("cuda", "philox", "CUDA philox (|ΔC/Pd|≤1.4%)", "#0072B2"),
        ("cuda", "keyed_lut", "CUDA keyed_lut (|ΔC/Pd|≤3.5%)", "#E69F00"),
    ]
    for idx, (ex, rng_mode, label, col) in enumerate(series):
        vals = [
            d_map[(ex, rng_mode, c)]["solve_ms"] / d_map[(ex, rng_mode, c)]["solve_ms_loki"]
            for c, _ in cases
        ]
        ax.bar(xd + (idx - 1) * bw, vals, width=bw, color=col, label=label)
    ax.axhline(1.0, color="#333333", lw=1.1, ls="--")
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl in cases])
    ax.set_ylim(0.0, 2.25)
    ax.set_ylabel("Solve time: dts_arena / loki")
    ax.set_title("(c) Parity with loki (solve speed & schedule match)")
    ax.legend(loc="upper right")

    fig.tight_layout()
    out = outdir / "domains_and_parity.png"
    _save(fig, out)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    args = parser.parse_args()

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    _style()
    written = [
        plot_solvers_prod_127(summary, args.outdir),
        plot_solvers_patterns(summary, args.outdir),
        plot_scorers_wlse(summary, args.outdir),
        plot_domains_and_parity(summary, args.outdir),
    ]
    for p in written:
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
