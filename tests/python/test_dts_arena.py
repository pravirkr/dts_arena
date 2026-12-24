"""End-to-end pytest suite for dts_arena (run with pytest -n 1)."""

from __future__ import annotations

from pathlib import Path

import dts
import numpy as np
import pytest
from dts import arena, branching, ep_wallclock, morphologies


def test_catalog_and_synthetic_branching():
    cat = branching.load_catalog()
    assert len(cat) >= 20
    assert "prod_127" in cat
    assert len(branching.get_pattern("prod_127")) == 127
    for nseg in (4, 8, 16, 32):
        assert len(branching.get_pattern(f"issue15_seg{nseg}")) == nseg - 1

    chain = branching.get_chained_sequence("ep_3p_chain")
    assert len(chain) >= 4

    suite = branching.dts_report_10_tree_suite()
    assert len(suite) == 10
    assert len(branching.cw_89_stage()) == 89


def test_improved_reproduces_winners_curse_while_descent_is_calibrated():
    """Verify improved overestimates Pd (winner's curse) on a branching tree
    while descent lands cleanly at or above min_pd on fresh banks."""
    bp = branching.get_pattern("issue15_seg16")
    prob = dts.ThresholdProblem()
    prob.branching_pattern = bp
    prob.nbins = 32
    prob.snr_final = 8.1
    prob.min_pd = 0.10
    prob.ref_ducy = 0.10
    prob.ducy_max = 0.20
    prob.wtsp = 1.5
    prob.w_terminal = 1.0
    prob.seed = 7139

    bcfg = dts.BankConfig()
    bcfg.exec = "cpu"
    bcfg.nthreads = 2
    eng = dts.BankEngine(prob, bcfg)

    # Improved with small trial count exhibits optimistic claimed_pd vs real_pd
    gcfg = dts.GridConfig()
    gcfg.ntrials = 256
    gcfg.nprobs = 20
    gcfg.prob_min = 0.05
    gcfg.nthresholds = 60
    gcfg.beam_width = 1.0
    gcfg.thres_neigh = 8
    gcfg.nthreads = 2
    res_imp = dts.solve_improved(eng, gcfg, False)
    assert len(res_imp["thresholds"]) == len(bp)
    ev_imp = eng.evaluate(
        res_imp["thresholds"],
        n_h0=8192,
        n_h1=16384,
        seed=919191,
        claimed_c=res_imp["claimed_c"],
        claimed_pd=res_imp["claimed_pd"],
    )
    # Winner's curse: claimed Pd exceeds real Pd
    assert ev_imp["claimed_pd"] > ev_imp["real_pd"]

    # Descent stays well-calibrated on fresh bank
    dcfg = dts.DescentConfig()
    dcfg.nsignal = 8192
    dcfg.nbank = 16384
    dcfg.nnoise = 4096
    dcfg.nthreads = 2
    res_desc = dts.solve_descent(eng, dcfg)
    ev_desc = eng.evaluate(
        res_desc["thresholds"],
        n_h0=8192,
        n_h1=16384,
        seed=919191,
        claimed_c=res_desc["claimed_c"],
        claimed_pd=res_desc["claimed_pd"],
    )
    assert ev_desc["real_pd"] >= 0.09
    assert abs(ev_desc["wc_pd_error"]) < 0.12


def test_dp1d_matches_and_bounds_descent_on_gaussian_1d():
    bp = np.array([2.0, 2.5, 1.5, 2.0, 1.5, 1.0, 2.0, 1.0], dtype=np.float32)
    prob = dts.ThresholdProblem()
    prob.branching_pattern = bp
    prob.snr_final = 7.0
    prob.min_pd = 0.20
    prob.w_terminal = 1.0
    prob.score_mode = "gaussian_1d"
    prob.seed = 31415

    eng = dts.BankEngine(prob, dts.BankConfig())
    r_dp = dts.solve_dp1d(eng, dts.Dp1DConfig())
    dcfg = dts.DescentConfig()
    dcfg.nsignal = 8192
    dcfg.nbank = 16384
    dcfg.nnoise = 4096
    dcfg.nthreads = 2
    r_desc = dts.solve_descent(eng, dcfg)

    ev_dp = eng.evaluate(r_dp["thresholds"], n_h0=16384, n_h1=32768, seed=111)
    ev_desc = eng.evaluate(r_desc["thresholds"], n_h0=16384, n_h1=32768, seed=111)
    # dp1d is globally optimal on 1D Gaussian; descent should be close (not dramatically below)
    assert ev_desc["real_c"] >= 0.90 * ev_dp["real_c"]
    assert ev_dp["real_pd"] == pytest.approx(0.20, abs=0.015)


def test_morphologies_t78_red_noise_and_ep_wallclock():
    # T78 weights (exact + OOD log-odds interpolation)
    w64 = morphologies.load_wlse_weights(64, 10.0, "C")
    assert len(w64) == 10
    assert sum(w64) == pytest.approx(1.0, rel=1e-6)
    w_ood = morphologies.load_wlse_weights(
        64, 10.0, "C", widths=list(dts.generate_box_widths(64, 0.8, 1.5))
    )
    assert sum(w_ood) == pytest.approx(1.0, rel=1e-6)

    # Red noise calibration
    presets = morphologies.red_noise_presets(64)
    assert presets["red_a1_sd125"][1] > 0.0
    assert presets["red_a2_sd175"][1] > 0.0

    # 10:190 skewed-V null p99 invariance check
    skew = morphologies.skewed_v_null_invariance_check(nbins=64, nprofiles=4096)
    assert skew["delta_p99"] < 0.15

    # EP wall-clock model reflects Probe 4 exact-expf penalty at N=64 vs N=256
    scored = [100.0] * 10
    p64 = ep_wallclock.predict_ep_wallclock_ratio(
        scored, scored, 64, 10, "boxcar_wlse_oup4", "boxcar_glrt", False
    )
    p64_sfu = ep_wallclock.predict_ep_wallclock_ratio(
        scored, scored, 64, 10, "boxcar_wlse_oup4", "boxcar_glrt", True
    )
    assert p64.gpu_total_rel_vs_ref > 1.05
    assert p64_sfu.gpu_total_rel_vs_ref < p64.gpu_total_rel_vs_ref


def test_arena_runner_and_outputs(tmp_path: Path):
    rows = arena.run_solver_comparison(
        pattern_id="issue15_seg8",
        solvers=["descent", "shared", "improved"],
        nbins=32,
        snr_final=8.1,
        exec_mode="cpu",
        nthreads=2,
        n_h0=4096,
        n_h1=8192,
        quick=True,
    )
    assert len(rows) == 3
    arena.save_results_and_plot(rows, tmp_path)
    assert (tmp_path / "arena_results.json").exists()
    assert (tmp_path / "arena_results.csv").exists()


def test_descent_docs_contracts_determinism_floors_policies_and_zscores():
    """Verify every behavioral contract documented in loki/docs/dts.md on CPU."""
    bp = np.array([2, 3, 1, 2, 1, 1, 2, 1, 3, 1, 1, 2], dtype=np.float32)

    def _make_prob(branching_arr=bp, **kw):
        p = dts.ThresholdProblem()
        p.branching_pattern = branching_arr
        p.nbins = kw.get("nbins", 32)
        p.snr_final = kw.get("snr_final", 8.0)
        p.min_pd = kw.get("min_pd", 0.30)
        p.ref_ducy = kw.get("ref_ducy", 0.10)
        p.ducy_max = kw.get("ducy_max", 0.30)
        p.wtsp = kw.get("wtsp", 1.5)
        p.w_terminal = kw.get("w_terminal", 1.0)
        p.pd_policy = kw.get("pd_policy", "pin")
        p.seed = kw.get("seed", 7)
        return p

    def _dcfg(nthreads=2, **kw):
        c = dts.DescentConfig()
        c.nsignal = kw.get("nsignal", 8192)
        c.nbank = kw.get("nbank", 16384)
        c.nnoise = kw.get("nnoise", 4096)
        c.nthreads = nthreads
        c.fap = kw.get("fap", 0.0)
        c.final_threshold = kw.get("final_threshold", 0.0)
        if "start" in kw:
            c.start = kw["start"]
            c.start_zscores = kw.get("start_zscores", False)
        return c

    # 1. Bit-identical determinism across thread counts (docs/dts.md:488)
    eng1 = dts.BankEngine(_make_prob(), dts.BankConfig())
    bcfg2 = dts.BankConfig()
    bcfg2.nthreads = 2
    eng2 = dts.BankEngine(_make_prob(), bcfg2)
    r1 = dts.solve_descent(eng1, _dcfg(nthreads=1))
    r2 = dts.solve_descent(eng2, _dcfg(nthreads=2))
    np.testing.assert_array_equal(r1["thresholds"], r2["thresholds"])
    assert r1["claimed_pd"] == r2["claimed_pd"]
    assert r1["claimed_c"] == r2["claimed_c"]
    assert r1["pd_trials"] == 16384
    assert r1["diagnostics"]["start_cost_ratio"] > 0.0

    # 2. One-stage, high S/N (400), non-multiple-of-4 nbins (121), w_terminal=0
    one = dts.solve_descent(
        dts.BankEngine(_make_prob(np.array([2.0], dtype=np.float32)), bcfg2),
        _dcfg(),
    )
    assert one["thresholds"].shape == (1,)
    assert one["delivery"] in ("met", "within_tolerance")

    bright = dts.solve_descent(
        dts.BankEngine(_make_prob(snr_final=400.0), bcfg2), _dcfg()
    )
    assert bright["delivery"] in ("met", "within_tolerance")

    zero_w = dts.solve_descent(
        dts.BankEngine(_make_prob(w_terminal=0.0), bcfg2), _dcfg()
    )
    assert zero_w["delivery"] in ("met", "within_tolerance")

    # 3. fap floor (counting true nbins=121), final_threshold floor, unreachable target
    by_fap = dts.solve_descent(
        dts.BankEngine(_make_prob(nbins=121), bcfg2), _dcfg(fap=1e-10)
    )
    assert by_fap["thresholds"][-1] > 6.5

    floor = float(r2["thresholds"][-1]) + 0.5
    floored = dts.solve_descent(eng2, _dcfg(final_threshold=floor))
    assert floored["thresholds"][-1] == pytest.approx(floor, abs=1e-4)
    assert 0.0 < floored["diagnostics"]["pd_ceiling"] < 1.0

    unreach = dts.solve_descent(eng2, _dcfg(final_threshold=9.5))
    assert unreach["delivery"] == "short"
    assert len(unreach["thresholds"]) == 0
    assert unreach["claimed_pd"] < 0.30

    # 4. pd_policy="free" vs "pin" on short low-cost tree (docs/dts.md:198)
    short_bp = np.array([1, 2, 1, 2, 1, 2, 1, 2], dtype=np.float32)
    pin_r = dts.solve_descent(
        dts.BankEngine(_make_prob(short_bp, snr_final=8.5, min_pd=0.2, ducy_max=0.2, pd_policy="pin"), bcfg2),
        _dcfg(),
    )
    free_r = dts.solve_descent(
        dts.BankEngine(_make_prob(short_bp, snr_final=8.5, min_pd=0.2, ducy_max=0.2, pd_policy="free"), bcfg2),
        _dcfg(),
    )
    assert free_r["claimed_pd"] > 0.35
    assert free_r["claimed_cost"] < pin_r["claimed_cost"]

    # 5. z-score warm-start transfer across bin counts (32 -> 64)
    eng64 = dts.BankEngine(_make_prob(nbins=64), bcfg2)
    warm = dts.solve_descent(
        eng64, _dcfg(start=list(r2["zscores"]), start_zscores=True)
    )
    assert warm["delivery"] in ("met", "within_tolerance")
    assert 0.27 <= warm["claimed_pd"] <= 0.33

    # 6. Validation errors
    with pytest.raises(ValueError, match="fap"):
        dts.solve_descent(eng2, _dcfg(fap=1.0))
    with pytest.raises(ValueError, match="start"):
        dts.solve_descent(eng2, _dcfg(start=[1.0, 2.0]))

