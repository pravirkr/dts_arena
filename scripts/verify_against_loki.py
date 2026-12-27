#!/usr/bin/env python3
"""Parity gate against a local loki build, on the CPU and on CUDA.

  (a) Width grids, reference profiles, the double-boxcar penalty and the scores
      of the same folds. Simulated signal scores of every score mode against
      loki's CPU engine, which shares the random streams of both engines here.
  (b) Fresh-trial cost C and Pd of fixed schedules at nbins 64, 256 and 1024.
  (c) descent: identical schedules on the CPU, equal cost at equal Pd on CUDA,
      and solve_ms on both.

loki is a reference only; dts_arena has no build or runtime dependency on it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import _loki
import numpy as np

sys.path.insert(0, str(_loki.DTS_ROOT / "python"))

import dts
from dts import branching, morphologies

SCORE_MODES = ("boxcar_glrt", "double_boxcar_glrt", "boxcar_wlse_oup4", "boxcar_wlse_ush6")
# Scores are float32 sums over up to 1024 bins.
SCORE_TOL = 2e-5
# solve_ms may exceed loki's by this factor: the spread of repeated solves.
SOLVE_MS_RATIO = 1.35
# Rows of --json.
RECORDS: list[dict[str, Any]] = []


def make_engine(exec_mode: str, nthreads: int, cuda_rng: str = "keyed_lut", **kw: Any) -> Any:
    prob = dts.ThresholdProblem()
    prob.ref_ducy = 0.1
    prob.ducy_max = 0.3
    prob.wtsp = 1.5
    prob.w_terminal = 1.0
    for key, value in kw.items():
        setattr(prob, key, value)
    cfg = dts.BankConfig()
    cfg.exec = exec_mode
    cfg.nthreads = nthreads
    cfg.cuda_rng = cuda_rng
    return dts.BankEngine(prob, cfg)


def make_loki(thr: Any, exec_mode: str, nthreads: int, bp: np.ndarray, **kw: Any) -> Any:
    args = {"ducy_max": 0.3, "wtsp": 1.5, "w_terminal": 1.0} | kw
    return thr.DynamicThresholdScheme(bp, 0.1, backend=exec_mode, nthreads=nthreads, **args)


def max_diff(a: Any, b: Any) -> float:
    return float(np.max(np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32))))


def check_scores(loki: Any, exec_mode: str, nthreads: int) -> None:
    scores = loki.scores
    rng = np.random.default_rng(2026)
    bp = np.array([2.0, 1.0, 3.0, 1.0, 2.0, 1.0, 1.0], dtype=np.float32)
    double = {"sep": 0.35, "amp_ratio": 0.7, "ducy1": 0.06, "ducy2": 0.1}
    for nbins in (32, 64, 121, 256, 1024):
        for ducy_max, wtsp in ((0.3, 1.5), (0.3, 1.2), (0.8, 1.5)):
            ours = list(dts.generate_box_widths(nbins, ducy_max, wtsp))
            ref = list(scores.generate_box_width_trials(nbins, ducy_max, wtsp))
            assert ours == ref, f"widths differ at nbins={nbins}: {ours} != {ref}"

        widths = dts.generate_box_widths(nbins, 0.3, 1.5)
        folds = rng.standard_normal((512, nbins)).astype(np.float32)
        folds[::2, 3 : 3 + nbins // 10] += 2.0
        folds[::4, nbins // 2 : nbins // 2 + nbins // 10] += 1.5
        widths_arr = np.asarray(widths, dtype=np.uint64)
        ref = scores.snr_boxcar_2d_max(
            folds, widths_arr, 2.5, nthreads=nthreads, backend=exec_mode
        )
        ours = dts.score_profiles(
            folds, widths, mode="boxcar_glrt", stdnoise=2.5, exec=exec_mode, nthreads=nthreads
        )
        diff_glrt = max_diff(ours, ref)

        c2 = dts.lookup_double_c2(nbins, widths)
        pairs = np.stack([folds, np.ones_like(folds)], axis=1)
        ref = scores.snr_boxcar_3d_max(
            pairs,
            widths_arr,
            nthreads=nthreads,
            backend=exec_mode,
            score_mode="double_boxcar_glrt",
            double_c2=c2,
        )
        ours = dts.score_profiles(
            folds, widths, mode="double_boxcar_glrt", exec=exec_mode, nthreads=nthreads
        )
        diff_double = max_diff(ours, ref)
        assert max(diff_glrt, diff_double) < SCORE_TOL, (
            f"scores differ at nbins={nbins}: glrt {diff_glrt:.2e}, double {diff_double:.2e}"
        )

        # The whole engine: profile, amplitude, widths, priors, tau, c2, noise
        # and scores.
        worst = 0.0
        for mode in SCORE_MODES:
            for spec in (None, double):
                kw = {"nbins": nbins, "snr_final": 9.0, "score_mode": mode}
                ref_eng = make_loki(
                    loki.thresholds, "cpu", nthreads, bp, double_profile=spec, **kw
                )
                eng = make_engine(
                    exec_mode,
                    nthreads,
                    branching_pattern=bp,
                    double_profile=None if spec is None else dts.DoubleProfileSpec(**spec),
                    **kw,
                )
                ref_prof = np.asarray(ref_eng.profile)[:nbins]
                assert max_diff(eng.profile(), ref_prof) < 1e-6, f"profile, nbins={nbins}"
                diff = max_diff(
                    eng.simulate_h1_scores(2048, 77), ref_eng.simulate_h1_scores(2048, 77)
                )
                assert diff < SCORE_TOL, f"simulated {mode} scores, nbins={nbins}: {diff:.2e}"
                worst = max(worst, diff)
        RECORDS.append(
            {
                "check": "scores",
                "exec": exec_mode,
                "nbins": nbins,
                "max_diff_glrt": diff_glrt,
                "max_diff_double": diff_double,
                "max_diff_simulated": worst,
            }
        )
        print(
            f"  [PASS] (a) nb={nbins:4d}: widths equal, glrt {diff_glrt:.1e}, "
            f"double {diff_double:.1e}, simulated scores of 4 modes {worst:.1e}",
            flush=True,
        )


def check_evaluate(loki: Any, exec_mode: str, nthreads: int, ntrials: int) -> None:
    bp = branching.get_pattern("issue15_seg16")
    nrep = 6
    for nbins in (64, 256, 1024):
        for snr_final in (7.5, 10.0):
            for mode in SCORE_MODES:
                # A ramp with nontrivial noise survival and Pd.
                thr = np.linspace(1.8, snr_final * 0.72, len(bp), dtype=np.float32)
                kw = {"nbins": nbins, "snr_final": snr_final, "score_mode": mode}
                ref_eng = make_loki(loki.thresholds, exec_mode, nthreads, bp, **kw)
                eng = make_engine(exec_mode, nthreads, branching_pattern=bp, **kw)
                ours = np.empty((nrep, 2))
                ref = np.empty((nrep, 2))
                for r in range(nrep):
                    last = ref_eng.evaluate(thr, ntrials, 9001 + r)[-1]
                    ref[r] = (
                        float(last["complexity_cumul"]) + float(last["complexity"]),
                        float(last["success_h1_cumul"]),
                    )
                    rep = eng.evaluate(thr, n_h0=ntrials, n_h1=ntrials, seed=501 + r)
                    ours[r] = (rep["real_c"], rep["real_pd"])
                c, pd = ours.mean(axis=0)
                c0, pd0 = ref.mean(axis=0)
                # Scatter of the repeats; at least the binomial error for Pd.
                var = (ours.var(axis=0, ddof=1) + ref.var(axis=0, ddof=1)) / nrep
                var[1] = max(var[1], 2.0 * max(pd0 * (1.0 - pd0), 1e-4) / (nrep * ntrials))
                z_c, z_pd = np.abs([c - c0, pd - pd0]) / np.sqrt(np.maximum(var, 1e-12))
                rel = abs(c / c0 - 1.0)
                label = f"nb={nbins:4d} snr={snr_final:4.1f} {mode:18s}"
                assert z_pd < 5.0, f"{label}: Pd {pd:.4f} vs {pd0:.4f} (z={z_pd:.1f})"
                assert rel < 0.02 or z_c < 6.0, f"{label}: C {c:.2f} vs {c0:.2f} (z={z_c:.1f})"
                assert rel < 0.08, f"{label}: C {c:.2f} vs {c0:.2f}"
                RECORDS.append(
                    {
                        "check": "evaluate",
                        "exec": exec_mode,
                        "nbins": nbins,
                        "snr_final": snr_final,
                        "score_mode": mode,
                        "c": c,
                        "c_loki": c0,
                        "z_c": z_c,
                        "pd": pd,
                        "pd_loki": pd0,
                        "z_pd": z_pd,
                    }
                )
                print(
                    f"  [PASS] (b) {label}: C {c:9.3f} vs {c0:9.3f} ({100 * rel:4.2f}%), "
                    f"Pd {pd:.4f} vs {pd0:.4f} (z={z_pd:.1f})",
                    flush=True,
                )


def check_descent(loki: Any, exec_mode: str, nthreads: int) -> None:
    prod = branching.get_pattern("prod_127")
    seg16 = branching.get_pattern("issue15_seg16")
    tuned = {"wlse_tau_scale": 0.78, "wlse_priors": morphologies.load_wlse_weights(64, 10.0)}
    cases: list[tuple[str, np.ndarray, dict[str, Any]]] = [
        ("prod_127 glrt", prod, {"score_mode": "boxcar_glrt"}),
        ("prod_127 double", prod, {"score_mode": "double_boxcar_glrt"}),
        ("prod_127 oup4", prod, {"score_mode": "boxcar_wlse_oup4"}),
        ("prod_127 tuned-0.78", prod, {"score_mode": "boxcar_wlse_oup4"} | tuned),
        ("prod_127 glrt nb256", prod, {"score_mode": "boxcar_glrt", "nbins": 256}),
        ("seg16 glrt free", seg16, {"nbins": 32, "snr_final": 8.1, "pd_policy": "free"}),
    ]
    # CUDA solves are fast and follow other random numbers than loki's: average
    # their cost, which scatters by about 4% from seed to seed. One seed is an
    # exact test on the CPU.
    seeds = range(7139, 7149) if exec_mode == "cuda" else (7139,)
    dcfg = dts.DescentConfig()
    dcfg.nthreads = nthreads
    dcfg.audit = True  # loki always audits
    ratios: dict[str, list[float]] = {}
    for label, bp, extra in cases:
        kw = {"nbins": 64, "snr_final": 10.0, "min_pd": 0.1} | extra
        policy = kw.pop("pd_policy", "pin")
        rngs = ("philox", "keyed_lut") if exec_mode == "cuda" else ("keyed_lut",)
        judge = make_engine(exec_mode, nthreads, branching_pattern=bp, **kw)

        def grade(gamma: Any, judge: Any = judge, policy: str = policy) -> tuple[float, ...]:
            gamma = np.asarray(gamma, dtype=np.float32)
            if policy == "pin":
                gamma = judge.pin_to_target(gamma, 0.1, cal_trials=1 << 16, seed=4242)
            rep = judge.evaluate(gamma, n_h0=1 << 16, n_h1=1 << 16, seed=77777)
            return float(rep["real_cost"]), float(rep["real_c"]), float(rep["real_pd"])

        ref_ms, ref_cost, ref_thr = [], [], []
        ms: dict[str, list[float]] = {r: [] for r in rngs}
        cost: dict[str, list[tuple[float, ...]]] = {r: [] for r in rngs}
        thr: dict[str, list[np.ndarray]] = {r: [] for r in rngs}
        for seed in seeds:
            t0 = time.perf_counter()
            sol = make_loki(
                loki.thresholds,
                exec_mode,
                nthreads,
                bp,
                seed=seed,
                options=loki.thresholds.DescentOptions(pd_policy=policy),
                **kw,
            ).solve()
            ref_ms.append(1e3 * (time.perf_counter() - t0))
            ref_thr.append(np.asarray(sol["thresholds"]))
            ref_cost.append(grade(sol["thresholds"]))
            for r in rngs:
                t0 = time.perf_counter()
                eng = make_engine(
                    exec_mode,
                    nthreads,
                    r,
                    branching_pattern=bp,
                    seed=seed,
                    pd_policy=policy,
                    **kw,
                )
                res = dts.solve_descent(eng, dcfg)
                ms[r].append(1e3 * (time.perf_counter() - t0))
                thr[r].append(np.asarray(res["thresholds"]))
                cost[r].append(grade(res["thresholds"]))
        line = f"  [PASS] (c) {label:20s}: loki {np.median(ref_ms):6.0f} ms"
        for r in rngs:
            ours, ref = np.mean(cost[r], axis=0), np.mean(ref_cost, axis=0)
            quality = float(ours[0] / ref[0])
            speed = float(np.median(ms[r]) / np.median(ref_ms))
            ratios.setdefault(r, []).append(speed)
            line += (
                f" | {r}: {np.median(ms[r]):6.0f} ms ({speed:.2f}x), C/Pd ratio {quality:.3f}"
            )
            RECORDS.append(
                {
                    "check": "descent",
                    "exec": exec_mode,
                    "case": label,
                    "rng": r,
                    "nseeds": len(seeds),
                    "c": float(ours[1]),
                    "c_loki": float(ref[1]),
                    "pd": float(ours[2]),
                    "pd_loki": float(ref[2]),
                    "cost_ratio": quality,
                    "solve_ms": float(np.median(ms[r])),
                    "solve_ms_loki": float(np.median(ref_ms)),
                    "max_threshold_diff": max(map(max_diff, thr[r], ref_thr)),
                }
            )
            tol = 0.05 if len(bp) > 64 else 0.02
            assert abs(quality - 1.0) < tol, f"{label} {r}: C/Pd ratio {quality:.3f}"
        if exec_mode == "cpu":
            diff = max_diff(thr["keyed_lut"][0], ref_thr[0])
            assert diff == 0.0, f"{label}: schedules differ by {diff:.2e}"
            line += ", thresholds identical"
        print(line, flush=True)

    # philox is the generator family of loki's GPU engine; keyed_lut repeats
    # the CPU's random numbers, at a price.
    speed = float(np.exp(np.mean(np.log(ratios["philox" if exec_mode == "cuda" else "keyed_lut"]))))
    assert speed < SOLVE_MS_RATIO, f"solve_ms is {speed:.2f}x loki's"
    print(f"  [PASS] (c) solve_ms: {speed:.2f}x loki's over the cases (geometric mean)")

    # False-alarm floor at an nbins that is not a multiple of four.
    kw = {"nbins": 121, "snr_final": 8.0, "min_pd": 0.2, "seed": 7}
    dcfg.fap = 1e-12
    dcfg.nsignal = 8192
    ours = dts.solve_descent(
        make_engine(exec_mode, nthreads, branching_pattern=seg16, **kw), dcfg
    )["thresholds"][-1]
    ref = make_loki(
        loki.thresholds,
        exec_mode,
        nthreads,
        seg16,
        options=loki.thresholds.DescentOptions(fap=1e-12, nsignal=8192),
        **kw,
    ).solve()["thresholds"][-1]
    assert abs(float(ours) - float(ref)) < 1e-4, f"fap floor: {ours} vs {ref}"
    print(f"  [PASS] (c) fap=1e-12 floor at nb=121: {ours:.4f} vs {ref:.4f}", flush=True)


CHECKS = ("scores", "evaluate", "descent")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loki-root", type=Path, default=_loki.default_root())
    parser.add_argument("--exec", choices=["cpu", "cuda", "both"], default="both")
    parser.add_argument("--nthreads", type=int, default=4)
    parser.add_argument("--ntrials-eval", type=int, default=8192)
    parser.add_argument("--checks", nargs="+", choices=CHECKS, default=list(CHECKS))
    parser.add_argument("--json", type=Path, help="Also write the compared numbers here.")
    args = parser.parse_args()

    loki = _loki.load(args.loki_root)
    execs = ["cpu", "cuda"] if args.exec == "both" else [args.exec]
    if "cuda" in execs and not dts.cuda_available():
        raise SystemExit("dts_arena was built without CUDA: use --exec cpu")
    for exec_mode in execs:
        print(f"=== dts_arena vs loki {str(loki.git_commit)[:7]} [{exec_mode}] ===", flush=True)
        if "scores" in args.checks:
            check_scores(loki, exec_mode, args.nthreads)
        if "evaluate" in args.checks:
            check_evaluate(loki, exec_mode, args.nthreads, args.ntrials_eval)
        if "descent" in args.checks:
            check_descent(loki, exec_mode, args.nthreads)
    if args.json is not None:
        args.json.write_text(
            json.dumps({"loki_commit": str(loki.git_commit)[:7], "rows": RECORDS}, indent=1)
        )
    print("=== ALL VERIFICATION GATES PASSED ===")


if __name__ == "__main__":
    main()
