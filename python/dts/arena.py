"""Benchmark arena CLI: compares solvers and score modes on one problem.

Every arm is a (score mode, solver) pair, pinned to the same Pd on the
reference pulse and graded on fresh trials. The first arm is the reference of
all ratios. Writes JSON and CSV summaries and a comparison plot.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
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
    generate_box_widths,
    heuristics,
    markov,
    morphologies,
    solve_descent,
    solve_determine,
    solve_dp1d,
    solve_dp_fstat,
    solve_improved,
    solve_legacy,
    solve_robust,
    solve_shared,
)


@dataclass(frozen=True)
class ScoreArm:
    """A score mode with its WLSE settings."""

    score_mode: str
    tau_scale: float = 1.0
    weights: str | None = None  # column of data/wlse_weights.json


SCORE_ARMS: dict[str, ScoreArm] = {
    "boxcar_glrt": ScoreArm("boxcar_glrt"),
    "double_boxcar_glrt": ScoreArm("double_boxcar_glrt"),
    "boxcar_wlse_oup4": ScoreArm("boxcar_wlse_oup4"),
    "boxcar_wlse_ush6": ScoreArm("boxcar_wlse_ush6"),
    "oup4-0.78": ScoreArm("boxcar_wlse_oup4", tau_scale=0.78),
    "tuned-0.78": ScoreArm("boxcar_wlse_oup4", tau_scale=0.78, weights="C"),
    "gaussian_1d": ScoreArm("gaussian_1d"),
    "fstat": ScoreArm("fstat"),
}
# Noise trials of every pinned cost.
PIN_SEED = 0xA4E0A003
_SCALAR_MODES = ("gaussian_1d", "fstat")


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
        p_step = float(engine.problem.min_pd ** (1.0 / nstages))
        sp = np.full(nstages, p_step, dtype=np.float32)
        return solve_determine(engine, sp, ntrials=1024 if quick else 4096)

    if solver in ("bound", "trials", "constant_load"):
        return heuristics.solve_heuristic(
            engine,
            solver,
            n_h0=2048 if quick else 8192,
            n_h1=8192 if quick else 32768,
            seed=1000 * int(engine.problem.seed),
        )

    if solver == "dp1d":
        return solve_dp1d(engine, Dp1DConfig())

    if solver == "dp_fstat":
        return solve_dp_fstat(engine)

    if solver == "markov":
        return markov.solve_markov_yardstick(
            engine,
            n_h1=8192 if quick else 32768,
            n_h0=4096 if quick else 16384,
            seed=1000 * int(engine.problem.seed),  # apart: it uses seed + 0..13
        )

    raise ValueError(f"Unknown solver: {solver}")


def _load_pattern(pattern_id: str, snr_final: float) -> tuple[np.ndarray, float]:
    """Branching pattern of an id, and the S/N the 10-tree suite fixes for it."""
    suite = branching.dts_report_10_tree_suite()
    if pattern_id in suite:
        return suite[pattern_id]["branching"], suite[pattern_id]["snr_final"]
    return branching.get_pattern(pattern_id), snr_final


def _ep_ratio(
    stage_scored: Any, ref: dict[str, Any], nbins: int, nwidths: int, score_mode: str
) -> tuple[float | None, float | None]:
    """(GPU, CPU) EP wall-clock ratio, None for scores without a benchmark."""
    try:
        pred = ep_wallclock.predict_ep_wallclock_ratio(
            stage_scored,
            ref["stage_scored"],
            nbins=nbins,
            nwidths=nwidths,
            cand_score_mode=score_mode,
            ref_score_mode=ref["score_mode"],
            ref_nwidths=ref["nwidths"],
        )
    except ValueError:
        return None, None
    return pred.gpu_total_rel_vs_ref, pred.cpu_total_rel_vs_ref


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
    score_modes: list[str] | None = None,
    wtsp: float = 1.5,
    ducy_max: float = 0.3,
) -> list[dict[str, Any]]:
    """Grade solvers, and score modes, on one problem and one set of trials.

    ``score_modes`` (names of :data:`SCORE_ARMS`) overrides ``score_mode``. The
    first mode with the first solver that returns a schedule is the reference:

    - ``c_over_c0``: noise cost at equal Pd on the reference pulse;
    - ``call7_over_c0``: noise cost once all 7 shapes are detected at least as
      often as by the reference, and ``call7_binder``, the shape that sets it;
    - ``max_l_over_l0``: worst ratio of C / Pd over the 7 shapes;
    - ``ep_gpu_rel``, ``ep_cpu_rel``: predicted EP search wall-clock ratio.

    The shape columns are None for the score modes without a pulse.
    """
    if solvers is None:
        solvers = ["descent", "shared", "robust", "improved", "improved_cal"]
    modes = [score_mode] if score_modes is None else list(score_modes)
    unknown = [m for m in modes if m not in SCORE_ARMS]
    if unknown:
        raise ValueError(f"Unknown score modes {unknown}. Available: {list(SCORE_ARMS)}")
    if len(modes) > 1 and any(m in _SCALAR_MODES for m in modes):
        raise ValueError("Score modes without a pulse have another signal: run them alone")

    bp, snr_final = _load_pattern(pattern_id, snr_final)
    rows: list[dict[str, Any]] = []
    ref: dict[str, Any] | None = None

    for mode in modes:
        arm = SCORE_ARMS[mode]
        prob = ThresholdProblem()
        prob.branching_pattern = bp
        prob.nbins = nbins
        prob.snr_final = snr_final
        prob.min_pd = min_pd
        prob.w_terminal = 1.0
        prob.wtsp = wtsp
        prob.ducy_max = ducy_max
        prob.score_mode = arm.score_mode
        prob.wlse_tau_scale = arm.tau_scale
        if arm.weights is not None:
            prob.wlse_priors = morphologies.load_wlse_weights(
                nbins,
                snr_final,
                arm.weights,
                widths=list(generate_box_widths(nbins, ducy_max, wtsp)),
            )
        prob.seed = seed

        bcfg = BankConfig()
        bcfg.exec = exec_mode
        bcfg.nthreads = nthreads
        eng = BankEngine(prob, bcfg)
        pulsar = arm.score_mode not in _SCALAR_MODES
        shapes = morphologies.standard_7_morphologies(nbins, snr_final) if pulsar else []
        nwidths = len(eng.widths())

        for s_name in solvers:
            row: dict[str, Any] = {
                "pattern": pattern_id,
                "solver": s_name,
                "exec": exec_mode,
                "score_mode": mode,
                "nbins": eng.nbins(),
                "snr_final": snr_final,
                "min_pd": min_pd,
            }
            res = run_single_solver(s_name, eng, nthreads=nthreads, quick=quick)
            thr = np.asarray(res["thresholds"], dtype=np.float32)
            if thr.size == 0:
                rows.append(row | {"status": "no_path"})
                continue

            ev = eng.evaluate(
                thr,
                n_h0=n_h0,
                n_h1=n_h1,
                seed=0xA4E0A001,
                claimed_c=float(res["claimed_c"]),
                claimed_pd=float(res["claimed_pd"]),
            )
            # Costs are compared at equal Pd on the reference pulse.
            thr_pin = eng.pin_to_target(
                thr, min_pd, cal_trials=min(n_h1, 32768), seed=0xA4E0A002
            )
            ev_pin = eng.evaluate(thr_pin, n_h0=n_h0, n_h1=n_h1, seed=PIN_SEED)
            pinned_c = float(ev_pin["real_c"])
            if ref is None:
                ref = {
                    "c": pinned_c,
                    "stage_scored": ev_pin["stage_scored"],
                    "score_mode": arm.score_mode,
                    "nwidths": nwidths,
                    "pds": morphologies.shape_pds(eng, thr_pin, shapes, n_h1),
                }

            shape_cols: dict[str, Any] = {
                "call7_over_c0": None,
                "call7_binder": None,
                "max_l_over_l0": None,
                "max_l_shape": None,
            }
            if shapes:
                call7 = morphologies.compute_call7_and_binder(
                    eng,
                    thr_pin,
                    ref["pds"],
                    shapes,
                    n_h0=n_h0,
                    n_h1=n_h1,
                    ref_c=ref["c"],
                    noise_seed=PIN_SEED,
                )
                max_l, worst = morphologies.max_l_ratio(
                    pinned_c, call7["unshifted_pds"], ref["c"], ref["pds"]
                )
                shape_cols = {
                    "call7_over_c0": call7["call7_over_c0"],
                    "call7_binder": call7["binder"],
                    "max_l_over_l0": max_l,
                    "max_l_shape": shapes[worst].name,
                }
            ep_gpu, ep_cpu = _ep_ratio(
                ev_pin["stage_scored"], ref, nbins, nwidths, arm.score_mode
            )
            telemetry = res["telemetry"]
            rows.append(
                row
                | {
                    "status": "ok",
                    "claimed_c": float(res["claimed_c"]),
                    "claimed_pd": float(res["claimed_pd"]),
                    "real_c": float(ev["real_c"]),
                    "real_pd": float(ev["real_pd"]),
                    "real_pd_se": float(ev["real_pd_se"]),
                    "wc_c_error": float(ev["wc_c_error"]),
                    "wc_pd_error": float(ev["wc_pd_error"]),
                    "pinned_c": pinned_c,
                    "c_over_c0": pinned_c / ref["c"],
                    **shape_cols,
                    "peak_n": float(ev["peak_n"]),
                    "solve_ms": float(telemetry["solve_ms"]),
                    "host_gpu_syncs": int(telemetry.get("host_gpu_syncs", 0)),
                    "peak_vram_mb": float(telemetry.get("peak_vram_bytes", 0)) / (1024**2),
                    "ep_gpu_rel": ep_gpu,
                    "ep_cpu_rel": ep_cpu,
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

            multi = len({r["score_mode"] for r in valid}) > 1
            names = [
                f"{r['solver']}\n{r['score_mode']}" if multi else r["solver"] for r in valid
            ]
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
    parser.add_argument(
        "--score-modes",
        "--score-mode",
        nargs="+",
        choices=list(SCORE_ARMS),
        default=["boxcar_glrt"],
        help="The first one, with the first solver, is the reference.",
    )
    parser.add_argument("--wtsp", type=float, default=1.5)
    parser.add_argument("--ducy-max", type=float, default=0.3)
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
        score_modes=args.score_modes,
        wtsp=args.wtsp,
        ducy_max=args.ducy_max,
        exec_mode=args.exec,
        nthreads=args.nthreads,
        n_h0=args.n_h0,
        n_h1=args.n_h1,
        quick=args.quick,
    )
    save_results_and_plot(rows, args.outdir)
    print(f"Wrote {len(rows)} rows to {args.outdir}")
    for r in rows:
        name = f"{r['score_mode']:18s} {r['solver']:12s}"
        if r["status"] != "ok":
            print(f"  {name} {r['status']}")
            continue
        shape = (
            f"Call7={r['call7_over_c0']:.3f} ({r['call7_binder']}) "
            f"maxL/L0={r['max_l_over_l0']:.3f} "
            if r["call7_over_c0"] is not None
            else ""
        )
        ep = f"EP_gpu={r['ep_gpu_rel']:.3f}" if r["ep_gpu_rel"] is not None else "EP_gpu=n/a"
        print(
            f"  {name} C/C0={r['c_over_c0']:.3f} {shape}"
            f"Pd={r['real_pd']:.4f} (wc={r['wc_pd_error'] * 100:+5.1f}%) "
            f"peak_n={r['peak_n']:.1f} solve={r['solve_ms']:.1f}ms {ep}"
        )


if __name__ == "__main__":
    main()
