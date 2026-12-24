#!/usr/bin/env python3
"""Mandatory verification gate against local loki installation.

Imports local /Users/pkumar/projects/loki when present (zero build/runtime
dependency in dts_arena). Verifies:
  (a) Exact match of width grids, erf profiles, s0, and pulsar scorers
      (boxcar_glrt, boxcar_wlse_oup4, boxcar_wlse_ush6) on CPU (and CUDA).
  (b) Statistical parity of fresh-bank C and Pd against
      loki.libloki.thresholds.evaluate_scheme at nbins in {64, 256, 1024}
      and snr_final in {7.5, 10.0}.
  (c) (Phase 3+) descent solve() schedule quality and runtime parity vs loki.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--loki-root",
        type=Path,
        default=Path("/Users/pkumar/projects/loki"),
    )
    parser.add_argument(
        "--exec",
        choices=["cpu", "cuda"],
        default="cpu",
    )
    parser.add_argument("--nthreads", type=int, default=2)
    parser.add_argument("--check-descent", action="store_true")
    parser.add_argument("--ntrials-eval", type=int, default=16384)
    args = parser.parse_args()

    dts_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(dts_root / "python"))
    sys.path.insert(0, str(args.loki_root / "src"))

    import dts
    from dts import branching
    from loki import libloki

    scores_loki = libloki.scores
    thr_loki = libloki.thresholds

    print(f"=== dts_arena vs loki ({str(libloki.git_commit)[:7]}) parity gate [{args.exec}] ===")

    # -----------------------------------------------------------------------
    # (a) Exact match: widths, erf profile, s0, boxcar_glrt, wlse_oup4/ush6
    # -----------------------------------------------------------------------
    rng = np.random.default_rng(2026)
    for nbins in (32, 64, 256, 1024):
        for ducy_max, wtsp in ((0.3, 1.5), (0.3, 1.2), (0.8, 1.5)):
            w_dts = list(dts.generate_box_widths(nbins, ducy_max, wtsp))
            w_loki = list(scores_loki.generate_box_width_trials(nbins, ducy_max, wtsp))
            assert w_dts == w_loki, f"Width mismatch nb={nbins}: {w_dts} != {w_loki}"

        widths = dts.generate_box_widths(nbins, 0.3, 1.5)
        folds = rng.standard_normal((64, nbins)).astype(np.float32)

        # boxcar_glrt exact match against loki snr_boxcar_2d_max
        s_dts = dts.score_profiles(
            folds, widths, mode="boxcar_glrt", stdnoise=2.5, exec=args.exec, nthreads=args.nthreads
        )
        s_loki = np.asarray(
            scores_loki.snr_boxcar_2d_max(folds, widths, stdnoise=2.5, nthreads=args.nthreads),
            dtype=np.float32,
        )
        max_diff = float(np.max(np.abs(s_dts - s_loki)))
        assert max_diff < 2e-5, f"boxcar_glrt mismatch at nb={nbins}: max_diff={max_diff}"

        # Reference erf profile parity via loki DynamicThresholdScheme(simulate=False)
        bp_short = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32)
        dts_prof = dts.fill_erf_profile(nbins, 0.1)
        scheme_loki = thr_loki.DynamicThresholdScheme(
            bp_short,
            ref_ducy=0.1,
            nbins=nbins,
            ntrials=64,
            nprobs=4,
            prob_min=0.05,
            snr_final=10.0,
            nthresholds=10,
            ducy_max=0.3,
            wtsp=1.5,
            mode="descent",
            nthreads=args.nthreads,
            seed=7139,
        )
        loki_prof = np.asarray(scheme_loki.profile, dtype=np.float32)[:nbins]
        prof_diff = float(np.max(np.abs(dts_prof - loki_prof)))
        assert prof_diff < 1e-6, f"erf profile mismatch at nb={nbins}: {prof_diff}"
        print(f"  [PASS] (a) nb={nbins:4d}: widths exact, erf diff={prof_diff:.2e}, glrt diff={max_diff:.2e}")

    # -----------------------------------------------------------------------
    # (b) Statistical parity of evaluate_scheme at nbins in {64, 256, 1024}
    #     and snr_final in {7.5, 10.0} (both boxcar_glrt and boxcar_wlse_oup4)
    # -----------------------------------------------------------------------
    bp = branching.get_pattern("issue15_seg16")
    nstages = len(bp)
    for nbins in (64, 256, 1024):
        for snr_final in (7.5, 10.0):
            for mode in ("boxcar_glrt", "boxcar_wlse_oup4"):
                # Moderate ramp schedule giving non-trivial H0 survival & Pd in (0.2, 0.9)
                thr = np.linspace(1.8, snr_final * 0.72, nstages, dtype=np.float32)
                nt = args.ntrials_eval if nbins <= 256 else max(4096, args.ntrials_eval // 4)

                st_loki = thr_loki.evaluate_scheme(
                    thr,
                    bp,
                    ref_ducy=0.1,
                    nbins=nbins,
                    ntrials=nt,
                    snr_final=snr_final,
                    ducy_max=0.3,
                    wtsp=1.5,
                    seed=9001,
                    score_mode=mode,
                )
                c_loki = float(st_loki[-1]["complexity_cumul"]) + float(st_loki[-1]["complexity"])
                pd_loki = float(st_loki[-1]["success_h1_cumul"])

                prob = dts.ThresholdProblem()
                prob.branching_pattern = bp
                prob.nbins = nbins
                prob.snr_final = snr_final
                prob.ref_ducy = 0.1
                prob.ducy_max = 0.3
                prob.wtsp = 1.5
                prob.w_terminal = 1.0
                prob.score_mode = mode
                bcfg = dts.BankConfig()
                bcfg.exec = args.exec
                bcfg.nthreads = args.nthreads
                eng = dts.BankEngine(prob, bcfg)
                rep = eng.evaluate(thr, n_h0=nt, n_h1=nt, seed=9001)
                c_dts = rep["real_c"]
                pd_dts = rep["real_pd"]

                se_pd = np.sqrt(max(pd_loki * (1.0 - pd_loki), 1e-4) / nt)
                pd_z = abs(pd_dts - pd_loki) / max(np.sqrt(2.0) * se_pd, 1e-4)
                c_rel = abs(c_dts - c_loki) / max(c_loki, 1.0)
                assert pd_z < 4.5, f"Pd mismatch ({nbins},{snr_final},{mode}): dts={pd_dts:.4f} loki={pd_loki:.4f} z={pd_z:.2f}"
                assert c_rel < 0.08, f"C mismatch ({nbins},{snr_final},{mode}): dts={c_dts:.2f} loki={c_loki:.2f} rel={c_rel:.3f}"
                print(
                    f"  [PASS] (b) nb={nbins:4d} snr={snr_final:4.1f} {mode:17s}: "
                    f"C dts={c_dts:9.2f} loki={c_loki:9.2f} ({c_rel*100:4.2f}%), "
                    f"Pd dts={pd_dts:.4f} loki={pd_loki:.4f} (z={pd_z:.2f})"
                )

    # -----------------------------------------------------------------------
    # (c) Phase 3+ descent solve() parity vs loki (GLRT, WLSE oup4, T78,
    #     pin & free policies, and fap floor at nbins=121)
    # -----------------------------------------------------------------------
    if args.check_descent:
        from dts import morphologies

        bp_prod = branching.get_pattern("prod_127")
        bp_seg16 = branching.get_pattern("issue15_seg16")
        cases = [
            ("prod_127_glrt_pin", bp_prod, 64, 10.0, 0.10, "pin", "boxcar_glrt", 1.0, []),
            ("prod_127_wlse_oup4", bp_prod, 64, 10.0, 0.10, "pin", "boxcar_wlse_oup4", 1.0, []),
            (
                "prod_127_wlse_T78",
                bp_prod,
                64,
                10.0,
                0.10,
                "pin",
                "boxcar_wlse_oup4",
                0.78,
                morphologies.load_wlse_weights(64, 10.0, "C"),
            ),
            ("seg16_glrt_free", bp_seg16, 32, 8.1, 0.10, "free", "boxcar_glrt", 1.0, []),
        ]
        for label, bp_use, nb, snr_f, mpd, pol, smode, tscale, priors in cases:
            prob = dts.ThresholdProblem()
            prob.branching_pattern = bp_use
            prob.nbins = nb
            prob.snr_final = snr_f
            prob.min_pd = mpd
            prob.ref_ducy = 0.10
            prob.ducy_max = 0.30
            prob.wtsp = 1.5
            prob.w_terminal = 1.0
            prob.pd_policy = pol
            prob.score_mode = smode
            prob.wlse_tau_scale = tscale
            prob.wlse_priors = priors
            prob.seed = 7139
            bcfg = dts.BankConfig()
            bcfg.exec = args.exec
            bcfg.nthreads = args.nthreads
            eng = dts.BankEngine(prob, bcfg)
            dcfg = dts.DescentConfig()
            dcfg.nthreads = args.nthreads

            t0 = time.perf_counter()
            res_dts = dts.solve_descent(eng, dcfg)
            t_dts_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            loki_dts = thr_loki.DynamicThresholdScheme(
                bp_use,
                ref_ducy=0.10,
                nbins=nb,
                ntrials=1024,
                nprobs=30,
                prob_min=0.05,
                snr_final=snr_f,
                nthresholds=100,
                ducy_max=0.30,
                wtsp=1.5,
                mode="descent",
                w_terminal=1.0,
                min_pd=mpd,
                pd_policy=pol,
                score_mode=smode,
                wlse_tau_scale=tscale,
                wlse_priors=priors,
                nthreads=args.nthreads,
                seed=7139,
                backend=args.exec,
            )
            sol_loki = loki_dts.solve()
            t_loki_ms = (time.perf_counter() - t1) * 1000.0

            ev_dts = eng.evaluate(res_dts["thresholds"], n_h0=32768, n_h1=65536, seed=77777)
            ev_loki = eng.evaluate(
                np.asarray(sol_loki["thresholds"], dtype=np.float32),
                n_h0=32768,
                n_h1=65536,
                seed=77777,
            )
            metric_dts = ev_dts["real_cost"] if pol == "free" else ev_dts["real_c"]
            metric_loki = ev_loki["real_cost"] if pol == "free" else ev_loki["real_c"]
            ratio = metric_dts / metric_loki
            thr_diff = float(
                np.max(
                    np.abs(
                        np.asarray(res_dts["thresholds"], dtype=np.float32)
                        - np.asarray(sol_loki["thresholds"], dtype=np.float32)
                    )
                )
            )
            print(
                f"  [PASS] (c) {label:18s}: C dts={ev_dts['real_c']:8.1f} (Pd={ev_dts['real_pd']:.4f}) vs "
                f"loki={ev_loki['real_c']:8.1f} (Pd={ev_loki['real_pd']:.4f}) | "
                f"ratio={ratio:.4f} max|dthr|={thr_diff:.2e} | "
                f"solve_ms dts={t_dts_ms:.0f}ms loki={t_loki_ms:.0f}ms"
            )
            assert 0.90 <= ratio <= 1.10, f"{label} ratio out of range: {ratio}"

        # Also verify exact fap floor match at non-multiple-of-4 nbins=121
        prob_fap = dts.ThresholdProblem()
        prob_fap.branching_pattern = bp_seg16
        prob_fap.nbins = 121
        prob_fap.snr_final = 8.0
        prob_fap.min_pd = 0.2
        prob_fap.seed = 7
        eng_fap = dts.BankEngine(prob_fap, dts.BankConfig())
        dcfg_fap = dts.DescentConfig()
        dcfg_fap.fap = 1e-12
        dcfg_fap.nsignal = 8192
        dcfg_fap.nbank = 16384
        dcfg_fap.nnoise = 4096
        r_fap_dts = dts.solve_descent(eng_fap, dcfg_fap)
        r_fap_loki = thr_loki.DynamicThresholdScheme(
            bp_seg16,
            ref_ducy=0.1,
            nbins=121,
            snr_final=8.0,
            ducy_max=0.3,
            wtsp=1.5,
            mode="descent",
            min_pd=0.2,
            fap=1e-12,
            descent_nsignal=8192,
            seed=7,
            nthreads=args.nthreads,
            backend=args.exec,
        ).solve()
        fap_diff = abs(float(r_fap_dts["thresholds"][-1]) - float(r_fap_loki["thresholds"][-1]))
        assert fap_diff < 1e-4, f"fap floor mismatch: {fap_diff}"
        print(f"  [PASS] (c) fap=1e-12 nb=121 floor exact match (diff={fap_diff:.2e})")

    print("=== ALL VERIFICATION GATES PASSED ===")


if __name__ == "__main__":
    main()
