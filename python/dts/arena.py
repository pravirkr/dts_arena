"""DTS Benchmark Arena CLI & Paper 2 Comparison Harness.

Runs solvers across catalog & synthetic branching patterns, score modes
(boxcar_glrt, wlse_oup4, wlse_ush6, T78, gaussian_1d, cw_2f), 7 morphologies,
OOD, and red noise; writes JSON/CSV summaries and comparison plots.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import (
    BankConfig,
    BankEngine,
    CalibrationConfig,
    DescentConfig,
    Dp1DConfig,
    GridConfig,
    ThresholdProblem,
    branching,
    ep_wallclock,
    markov,
    solve_descent,
    solve_determine,
    solve_dp1d,
    solve_improved,
    solve_legacy,
    solve_robust,
    solve_shared,
)


def run_single_solver(
    solver: str,
    engine: BankEngine,
    nthreads: int = 2,
    quick: bool = False,
) -> dict[str, Any]:
    """Dispatch any solver name on a shared BankEngine."""
    if solver == "descent":
        cfg = DescentConfig()
        cfg.nthreads = nthreads
        if quick:
            cfg.nsignal = 8192
            cfg.nbank = 16384
            cfg.nnoise = 4096
        return solve_descent(engine, cfg)

    if solver in ("shared", "robust", "improved", "improved_cal", "legacy"):
        cfg = GridConfig()
        cfg.nthreads = nthreads
        if quick:
            cfg.ntrials = 256
            cfg.nprobs = 10
            cfg.nthresholds = 40
            cfg.thres_neigh = 6
            cfg.solve_nbank = 16384
            cfg.solve_nnoise = 4096
        if solver == "shared":
            return solve_shared(engine, cfg)
        if solver == "robust":
            return solve_robust(engine, cfg)
        if solver == "improved":
            return solve_improved(engine, cfg, False)
        if solver == "improved_cal":
            cal = CalibrationConfig()
            cal.top_k = 6 if quick else 10
            cal.ntrials = 4096 if quick else 16384
            return solve_improved(engine, cfg, True, cal)
        if quick:
            cfg.ntrials = 128
            cfg.nprobs = 6
            cfg.nthresholds = 25
            cfg.thres_neigh = 3
        return solve_legacy(engine, cfg)

    if solver == "determine":
        nstages = engine.nstages()
        p_step = float(0.10 ** (1.0 / nstages))
        sp = np.full(nstages, p_step, dtype=np.float32)
        return solve_determine(engine, sp, ntrials=1024 if quick else 4096)

    if solver == "dp1d":
        return solve_dp1d(engine, Dp1DConfig())

    if solver == "markov":
        return markov.solve_markov_yardstick(
            engine,
            n_h1=8192 if quick else 32768,
            n_h0=4096 if quick else 16384,
        )

    raise ValueError(f"Unknown solver: {solver}")


def run_solver_comparison(
    pattern_id: str = "issue15_seg16",
    solvers: list[str] | None = None,
    nbins: int = 64,
    snr_final: float = 10.0,
    min_pd: float = 0.10,
    score_mode: str = "boxcar_glrt",
    exec_mode: str = "cpu",
    nthreads: int = 2,
    n_h0: int = 1 << 16,
    n_h1: int = 1 << 16,
    seed: int = 7139,
    quick: bool = False,
) -> list[dict[str, Any]]:
    """Grade multiple solvers on the exact same problem & fresh-bank ruler."""
    if solvers is None:
        solvers = ["descent", "shared", "robust", "improved", "improved_cal"]

    if pattern_id == "cw_89":
        bp = branching.cw_89_stage()
    elif pattern_id in branching.dts_report_10_tree_suite():
        suite_entry = branching.dts_report_10_tree_suite()[pattern_id]
        bp = suite_entry["branching"]
        snr_final = suite_entry["snr_final"]
    else:
        bp = branching.get_pattern(pattern_id)

    prob = ThresholdProblem()
    prob.branching_pattern = bp
    prob.nbins = nbins
    prob.snr_final = snr_final
    prob.min_pd = min_pd
    prob.w_terminal = 1.0
    prob.score_mode = score_mode
    prob.seed = seed

    bcfg = BankConfig()
    bcfg.exec = exec_mode
    bcfg.nthreads = nthreads
    eng = BankEngine(prob, bcfg)

    rows: list[dict[str, Any]] = []
    ref_stage_scored = None
    ref_c = None
    widths = list(eng.widths()) if eng.nbins() >= 4 else [1]

    for s_name in solvers:
        res = run_single_solver(s_name, eng, nthreads=nthreads, quick=quick)
        thr = np.asarray(res["thresholds"], dtype=np.float32)
        if thr.size == 0:
            rows.append({"solver": s_name, "pattern": pattern_id, "status": "no_path"})
            continue

        ev = eng.evaluate(
            thr,
            n_h0=n_h0,
            n_h1=n_h1,
            seed=0xA4E0A001,
            claimed_c=float(res["claimed_c"]),
            claimed_pd=float(res["claimed_pd"]),
        )
        # Pinned matched-Pd cost for apples-to-apples C/C0
        thr_pin = eng.pin_to_target(
            thr, min_pd, cal_trials=min(n_h1, 32768), seed=0xA4E0A002
        )
        ev_pin = eng.evaluate(thr_pin, n_h0=n_h0, n_h1=n_h1, seed=0xA4E0A003)

        if ref_c is None:
            ref_c = ev_pin["real_c"]
            ref_stage_scored = ev_pin["stage_scored"]

        ep_pred = ep_wallclock.predict_ep_wallclock_ratio(
            ev_pin["stage_scored"],
            ref_stage_scored,
            nbins=nbins,
            nwidths=len(widths),
            cand_score_mode=score_mode,
            ref_score_mode=score_mode,
        )

        rows.append(
            {
                "pattern": pattern_id,
                "solver": s_name,
                "exec": exec_mode,
                "score_mode": score_mode,
                "nbins": nbins,
                "snr_final": snr_final,
                "claimed_c": float(res["claimed_c"]),
                "claimed_pd": float(res["claimed_pd"]),
                "real_c": float(ev["real_c"]),
                "real_pd": float(ev["real_pd"]),
                "real_pd_se": float(ev["real_pd_se"]),
                "wc_c_error": float(ev["wc_c_error"]),
                "wc_pd_error": float(ev["wc_pd_error"]),
                "pinned_c": float(ev_pin["real_c"]),
                "c_over_c0": float(ev_pin["real_c"] / max(ref_c, 1e-9)),
                "peak_n": float(ev["peak_n"]),
                "solve_ms": float(res["telemetry"]["solve_ms"]),
                "host_gpu_syncs": int(res["telemetry"].get("host_gpu_syncs", 0)),
                "peak_vram_mb": float(res["telemetry"].get("peak_vram_bytes", 0)) / (1024**2),
                "ep_gpu_rel": ep_pred.gpu_total_rel_vs_ref,
                "ep_cpu_rel": ep_pred.cpu_total_rel_vs_ref,
            }
        )
    return rows


def save_results_and_plot(rows: list[dict[str, Any]], outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    json_path = outdir / "arena_results.json"
    csv_path = outdir / "arena_results.csv"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    valid = [r for r in rows if "real_c" in r]
    if valid:
        fieldnames = list(valid[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(valid)

        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            names = [r["solver"] for r in valid]
            c_ratio = [r["c_over_c0"] for r in valid]
            wc_pd = [r["wc_pd_error"] * 100.0 for r in valid]
            solve_ms = [r["solve_ms"] for r in valid]

            fig, axes = plt.subplots(1, 3, figsize=(13, 4))
            axes[0].bar(names, c_ratio, color="#00766E")
            axes[0].axhline(1.0, ls="--", color="#496077", lw=1)
            axes[0].set_ylabel("Pinned C / C0 (lower is better)")
            axes[0].set_title("Matched-Pd Work Ratio")
            axes[0].tick_params(axis="x", rotation=25)

            axes[1].bar(names, wc_pd, color="#B24C22")
            axes[1].axhline(0.0, ls="--", color="#496077", lw=1)
            axes[1].set_ylabel("Winner's-Curse Pd Error (%)")
            axes[1].set_title("Calibration Bias (claimed / real - 1)")
            axes[1].tick_params(axis="x", rotation=25)

            axes[2].bar(names, solve_ms, color="#142E44")
            axes[2].set_ylabel("solve() Wall-Clock (ms)")
            axes[2].set_title("Planning Speed")
            axes[2].tick_params(axis="x", rotation=25)

            fig.tight_layout()
            fig.savefig(outdir / "arena_comparison.png", dpi=150)
            plt.close(fig)
        except (ImportError, OSError, RuntimeError) as exc:
            print(f"[warn] Could not write arena plot: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default="issue15_seg16")
    parser.add_argument(
        "--solvers",
        nargs="+",
        default=["descent", "shared", "robust", "improved", "improved_cal"],
    )
    parser.add_argument("--nbins", type=int, default=64)
    parser.add_argument("--snr-final", type=float, default=10.0)
    parser.add_argument("--min-pd", type=float, default=0.10)
    parser.add_argument("--score-mode", default="boxcar_glrt")
    parser.add_argument("--exec", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--nthreads", type=int, default=2)
    parser.add_argument("--n-h0", type=int, default=1 << 16)
    parser.add_argument("--n-h1", type=int, default=1 << 16)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--outdir", type=Path, default=Path("results/arena"))
    args = parser.parse_args()

    rows = run_solver_comparison(
        pattern_id=args.pattern,
        solvers=args.solvers,
        nbins=args.nbins,
        snr_final=args.snr_final,
        min_pd=args.min_pd,
        score_mode=args.score_mode,
        exec_mode=args.exec,
        nthreads=args.nthreads,
        n_h0=args.n_h0,
        n_h1=args.n_h1,
        quick=args.quick,
    )
    save_results_and_plot(rows, args.outdir)
    print(f"Wrote {len(rows)} rows to {args.outdir}")
    for r in rows:
        if "real_c" in r:
            print(
                f"  {r['solver']:14s} C_pin={r['pinned_c']:9.1f} (C/C0={r['c_over_c0']:.3f}) "
                f"Pd={r['real_pd']:.4f} (wc={r['wc_pd_error']*100:+5.1f}%) "
                f"peak_n={r['peak_n']:8.1f} solve={r['solve_ms']:7.1f}ms "
                f"EP_gpu={r['ep_gpu_rel']:.3f}"
            )


if __name__ == "__main__":
    main()
