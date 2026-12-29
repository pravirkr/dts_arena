"""End-to-end pytest suite for dts_arena."""

from __future__ import annotations

from pathlib import Path

import dts
import numpy as np
import pytest
from dts import arena, branching, ep_wallclock, heuristics, markov, morphologies


def test_catalog_and_synthetic_branching():
    cat = branching.load_catalog()
    assert len(cat) >= 20
    assert "prod_127" in cat
    assert len(branching.get_pattern("prod_127")) == 127
    for nseg in (4, 8, 16, 32):
        assert len(branching.get_pattern(f"issue15_seg{nseg}")) == nseg - 1

    chain = branching.get_chained_sequence("ep_3p_chain")
    assert [r["nbins"] for r in chain] == [256, 128, 64, 32]
    assert len({tuple(r["branching"]) for r in chain}) == 4

    suite = branching.dts_report_10_tree_suite()
    assert len(suite) == 10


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


def test_morphologies_weights_red_noise_and_ep_wallclock():
    # Tuned weights (exact + OOD log-odds interpolation)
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

    # EP wall-clock model reflects the exact-expf penalty at N=64 vs N=256
    scored = [100.0] * 10
    p64 = ep_wallclock.predict_ep_wallclock_ratio(
        scored, scored, 64, 10, "boxcar_wlse_oup4", "boxcar_glrt", False
    )
    p64_sfu = ep_wallclock.predict_ep_wallclock_ratio(
        scored, scored, 64, 10, "boxcar_wlse_oup4", "boxcar_glrt", True
    )
    assert p64.gpu_total_rel_vs_ref > 1.05
    assert p64_sfu.gpu_total_rel_vs_ref < p64.gpu_total_rel_vs_ref
    # The WLSE overhead grows with the number of widths
    assert ep_wallclock.wlse_overhead_ns(64, 10) == pytest.approx(0.426)
    assert ep_wallclock.wlse_overhead_ns(256, 14) == pytest.approx(0.4932)
    assert ep_wallclock.wlse_overhead_ns(64, 20, True) > 1.8 * (
        ep_wallclock.wlse_overhead_ns(64, 10, True)
    )
    # Swapping candidate and reference inverts the ALU factor
    back = ep_wallclock.predict_ep_wallclock_ratio(
        scored, scored, 64, 10, "boxcar_glrt", "boxcar_wlse_oup4",
        gpu_score_share=1.0, cpu_boxcar_share=1.0,
    )
    there = ep_wallclock.predict_ep_wallclock_ratio(
        scored, scored, 64, 10, "boxcar_wlse_oup4", "boxcar_glrt",
        gpu_score_share=1.0, cpu_boxcar_share=1.0,
    )
    assert back.cpu_total_rel_vs_ref < 1.0
    assert back.cpu_total_rel_vs_ref * there.cpu_total_rel_vs_ref == pytest.approx(1.0)
    assert back.gpu_total_rel_vs_ref * there.gpu_total_rel_vs_ref == pytest.approx(1.0)
    with pytest.raises(ValueError, match="benchmark"):
        ep_wallclock.gpu_ns_per_leaf(64, 10, "double_boxcar_glrt")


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
    """Verify every behavioral contract on CPU."""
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

    # 1. Bit-identical determinism across thread counts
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

    # 4. pd_policy="free" vs "pin" on short low-cost tree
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
    # The false-alarm floor is that of the single boxcar GLRT
    wlse = _make_prob()
    wlse.score_mode = "boxcar_wlse_oup4"
    with pytest.raises(ValueError, match="fap"):
        dts.solve_descent(dts.BankEngine(wlse, bcfg2), _dcfg(fap=1e-6))


def _engine(bp, nthreads=1, exec_mode="cpu", **kw):
    prob = dts.ThresholdProblem()
    prob.branching_pattern = np.asarray(bp, dtype=np.float32)
    prob.nbins = 32
    prob.snr_final = 8.0
    prob.min_pd = 0.2
    prob.wtsp = 1.5
    for key, value in kw.items():
        setattr(prob, key, value)
    cfg = dts.BankConfig()
    cfg.exec = exec_mode
    cfg.nthreads = nthreads
    return dts.BankEngine(prob, cfg)


def test_call7_is_the_smallest_shift_that_matches_every_shape():
    eng = _engine([2, 3, 1, 2, 1, 1, 2, 1])
    shapes = dts.standard_7_morphologies(32, 8.0)
    n_h1, seed = 8192, 11
    gamma = np.linspace(1.5, 6.0, 8, dtype=np.float32)
    pds = morphologies.shape_pds(eng, gamma, shapes, n_h1, seed)
    ref_c = eng.evaluate(gamma, n_h0=16384, n_h1=1024, seed=5)["real_c"]

    # Against itself: no shift, no change of cost
    same = morphologies.compute_call7_and_binder(
        eng, gamma, pds, shapes, 16384, n_h1, seed, ref_c=ref_c, noise_seed=5
    )
    assert abs(same["shift_z"]) < 2e-3
    np.testing.assert_array_equal(same["unshifted_pds"], pds)
    assert same["call7_over_c0"] == pytest.approx(1.0, abs=0.01)

    # Far beyond a shift of 2 either way, and tight at the binder
    sd = eng.simulate_h1_scores_for_profile(shapes[0].profile, 8.0, n_h1, seed + 100).std(axis=1)
    for offset in (5.0, -5.0):
        moved = (gamma + offset * sd).astype(np.float32)
        res = morphologies.compute_call7_and_binder(
            eng, moved, pds, shapes, 4096, n_h1, seed
        )
        assert res["shift_z"] == pytest.approx(offset, abs=0.01)
        assert np.all(res["shape_pds"] >= pds)
        binder = res["shape_names"].index(res["binder"])
        assert res["shape_pds"][binder] == pytest.approx(pds[binder], abs=2.5 / n_h1)
        np.testing.assert_allclose(
            morphologies.shape_pds(eng, res["thresholds"], shapes, n_h1, seed),
            res["shape_pds"],
            atol=1.5 / n_h1,
        )

    # maxL/L0 is normalized shape by shape
    ratio, worst = morphologies.max_l_ratio(2.0, [0.1, 0.4], 1.0, [0.1, 0.1])
    assert (ratio, worst) == (pytest.approx(2.0), 0)


def test_arena_compares_score_modes():
    rows = arena.run_solver_comparison(
        pattern_id="issue15_seg8",
        solvers=["descent", "determine"],
        score_modes=["boxcar_glrt", "boxcar_wlse_oup4", "tuned-0.78", "double_boxcar_glrt"],
        nbins=32,
        snr_final=8.1,
        min_pd=0.25,
        nthreads=1,
        n_h0=4096,
        n_h1=4096,
        quick=True,
    )
    assert len(rows) == 8
    ref = rows[0]
    assert ref["c_over_c0"] == 1.0
    assert ref["max_l_over_l0"] == pytest.approx(1.0)
    assert ref["call7_over_c0"] == pytest.approx(1.0, abs=0.05)
    names = {m.name for m in dts.standard_7_morphologies(32, 8.1)}
    for row in rows:
        assert row["status"] == "ok"
        assert row["call7_over_c0"] > 0.0
        assert row["max_l_over_l0"] > 0.0
        assert row["call7_binder"] in names
        assert row["peak_n"] > 0.0
        assert row["solve_ms"] > 0.0
        assert (row["ep_gpu_rel"] is None) == (row["score_mode"] == "double_boxcar_glrt")
    # determine follows min_pd
    assert rows[1]["real_pd"] == pytest.approx(0.25, abs=0.08)
    with pytest.raises(ValueError, match="without a pulse"):
        arena.run_solver_comparison(score_modes=["boxcar_glrt", "gaussian_1d"])
    with pytest.raises(ValueError, match="without a pulse"):
        arena.run_solver_comparison(score_modes=["boxcar_glrt", "fstat"])


def test_double_profile_and_custom_shapes():
    spec = dts.DoubleProfileSpec(sep=0.5, amp_ratio=1.0, ducy1=0.08, ducy2=0.08)
    bp = [2, 1, 2, 1, 1]
    single = _engine(bp, nbins=64, double_profile=spec)
    double = _engine(bp, nbins=64, double_profile=spec, score_mode="double_boxcar_glrt")
    # Two peaks need less signal for the same double-boxcar S/N
    assert double.bias_snr() < single.bias_snr()
    # Noise raises a maximum over two equal peaks above the noise-free 8
    for eng in (single, double):
        assert 8.0 < eng.simulate_h1_scores(8192, 3)[-1].mean() < 9.2
    # A shape under test is the same pulse in every score mode
    pulse = dts.fill_double_profile(64, 0.08, 0.08, 0.5, 1.0)
    s1 = single.simulate_h1_scores_for_profile(pulse, 8.0, 8192, 4)[-1]
    s2 = double.simulate_h1_scores_for_profile(pulse, 8.0, 8192, 4)[-1]
    assert s2.mean() > s1.mean() + 1.0
    with pytest.raises(ValueError):
        dts.DoubleProfileSpec(sep=1.5)


def test_markov_yardstick_solves_the_coupled_condition():
    bp = np.array([2.0, 2.5, 1.5, 2.0, 1.5, 1.0, 2.0, 1.0], dtype=np.float32)
    eng = _engine(bp, score_mode="gaussian_1d", snr_final=7.0, min_pd=0.35)
    res = markov.solve_markov_yardstick(eng, n_h1=16384, n_h0=8192)
    assert res["diagnostics"]["kkt_residual"] < 0.1
    # The score of this mode is a Markov chain: dp1d is its exact optimum
    best = dts.solve_dp1d(eng)
    ours, ref = (
        eng.evaluate(
            eng.pin_to_target(np.asarray(g, np.float32), 0.35, cal_trials=65536, seed=8),
            n_h0=65536,
            n_h1=65536,
            seed=9,
        )
        for g in (res["thresholds"], best["thresholds"])
    )
    assert ours["real_pd"] == pytest.approx(0.35, abs=0.01)
    assert ours["real_c"] == pytest.approx(ref["real_c"], rel=0.03)


def test_dp1d_transfer_and_free_terminal_stage():
    eng = _engine([2, 3, 1, 2, 1, 1, 2, 1], nbins=64)
    cfg = dts.Dp1DConfig()
    cfg.transfer_to_max = True
    res = dts.solve_dp1d(eng, cfg)
    plain = dts.solve_dp1d(eng)
    real = eng.evaluate(res["thresholds"], n_h0=16384, n_h1=65536, seed=21)["real_pd"]
    miss = eng.evaluate(plain["thresholds"], n_h0=16384, n_h1=65536, seed=21)["real_pd"]
    assert real == pytest.approx(0.2, abs=0.012)
    assert abs(miss - 0.2) > 2.0 * abs(real - 0.2)
    # Nothing to cut in one stage whose survivors cost nothing
    one = dts.solve_dp1d(_engine([3.0], score_mode="gaussian_1d", w_terminal=0.0))
    assert one["claimed_pd"] == 1.0
    assert np.isfinite(one["thresholds"]).all()


def test_heuristic_schemes():
    # One known template: the bound is a random walk that must stay positive
    two = _engine([2.0, 2.0], score_mode="gaussian_1d", snr_final=8.0)
    res = heuristics.solve_heuristic(two, "bound", n_h1=1 << 17)
    exact = 0.25 + np.arcsin(np.sqrt(2.0 / 3.0)) / (2.0 * np.pi)
    assert res["claimed_pd"] == pytest.approx(exact, abs=0.006)

    bp = np.array([1.0, 3.0, 2.0, 1.0, 4.0, 2.0, 1.0, 3.0], dtype=np.float32)
    eng = _engine(bp, nbins=32, snr_final=4.0, min_pd=0.8)
    bound = heuristics.bound_scheme(8, 6.0)
    trials = heuristics.trials_scheme(bp, 6.0)
    assert bound[-1] == pytest.approx(6.0)
    assert trials[0] == heuristics.OPEN  # one node: nothing to cut
    assert trials[1] == pytest.approx(0.4307, abs=1e-3)  # normal quantile 2/3
    assert np.all(trials <= bound)

    # Constant load: survival 1 / B after the open stages, on fresh noise too
    res = heuristics.solve_heuristic(eng, "constant_load")
    n_open = int(res["diagnostics"]["open_stages"])
    assert res["claimed_pd"] >= 0.8 - 0.01
    rate = np.asarray(eng.simulate_h0_genealogy(res["thresholds"], 65536, 5)["pass_rate"])
    assert np.all(rate[:n_open] == 1.0)
    np.testing.assert_allclose(rate[n_open:], 1.0 / bp[n_open:], rtol=0.06)
    # It opens no more stages than it needs
    assert n_open > 0
    before = max((s + 1 for s in range(n_open - 1) if bp[s] > 1.0), default=0)
    fewer = heuristics.constant_load_scheme(eng, before, 8192, 7)
    h1 = eng.simulate_h1_scores(32768, 8)
    assert np.mean(np.all(h1 > fewer[:, None], axis=0)) < 0.8 + 0.01

    with pytest.raises(ValueError, match="Unknown"):
        heuristics.solve_heuristic(eng, "nope")


def test_markov_tail_support_and_boxcar_glrt():
    # Spurious sparse-tail negative dip should not override an all-positive bulk.
    centers = np.linspace(2.5, 6.0, 64)
    log_ratio = np.full(64, 0.8)
    log_ratio[-4] = -2.5
    log_ratio[-3:] = 0.2
    supported = np.ones(64, dtype=bool)
    supported[-6:] = False
    assert markov._crossing(centers, log_ratio, near=3.2, supported=supported) == pytest.approx(
        centers[0]
    )
    assert markov._crossing(centers, np.full(64, np.inf), near=3.2, free_stage=True) == pytest.approx(
        centers[0]
    )

    bp = np.array([2.0, 2.5, 1.5, 2.0, 1.5, 1.0, 2.0, 1.0], dtype=np.float32)
    eng = _engine(bp, nbins=32, snr_final=8.0, min_pd=0.2)
    res = markov.solve_markov_yardstick(eng, n_h1=4096, n_h0=2048, n_rounds=2, n_sweeps=25, seed=99)
    assert np.isfinite(res["claimed_c"]) and res["claimed_c"] > 0.0
    assert res["claimed_pd"] == pytest.approx(0.2, abs=0.04)

    with pytest.raises(ValueError, match="pin"):
        markov.solve_markov_yardstick(_engine(bp, pd_policy="free"))


def test_red_noise_and_empty_h0_floor():
    bp = np.array([2.0, 2.0, 1.5, 2.0, 1.5, 1.0], dtype=np.float32)
    q = dts.calibrate_red_noise_q(32, 9, 1.0, 1.5)
    red_eng = _engine(bp, nbins=32, snr_final=9.0, min_pd=0.2, red_noise_q=q)
    red_res = dts.solve_descent(red_eng)
    assert red_res["delivery"] == "met"
    assert red_res["peak_n"] > 0.0

    # Empty-H0 argmax floor from Python: pass_rate == 1/ntrials and nonzero real_c.
    eng = _engine(bp, nbins=32, snr_final=8.0, min_pd=0.2)
    high = np.full(len(bp), 1e4, dtype=np.float32)
    gen = eng.simulate_h0_genealogy(high, 1024, 17)
    np.testing.assert_allclose(gen["pass_rate"], 1.0 / 1024.0, rtol=1e-6)
    ev = eng.evaluate(high, n_h0=1024, n_h1=256, seed=18)
    assert ev["real_c"] > 1.0

    # Raw (run_solve=False) shared/robust populate peak_n.
    grid_cfg = dts.GridConfig()
    grid_cfg.ntrials = 256
    grid_cfg.nthresholds = 12
    grid_cfg.nprobs = 8
    grid_cfg.run_solve = False
    assert dts.solve_shared(eng, grid_cfg)["peak_n"] > 0.0
    assert dts.solve_robust(eng, grid_cfg)["peak_n"] > 0.0


def test_run_benchmarks_pm_formatting():
    import importlib.util
    import sys
    from pathlib import Path

    scripts_dir = Path(__file__).resolve().parents[2] / "scripts"
    sys.path.insert(0, str(scripts_dir))
    try:
        spec = importlib.util.spec_from_file_location(
            "run_benchmarks", scripts_dir / "run_benchmarks.py"
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop("run_benchmarks", None)
        sys.path.remove(str(scripts_dir))
    assert mod.pm(1.0, 0.0, is_ref=True) == "1"
    assert mod.pm(2.5, 0.0, is_ref=False) == "2.500 ± 0.000"
    assert mod.pm(None, None) == "–"


def test_trace_improved_returns_paths_beam_and_frontier():
    bp = np.array([2.0, 2.5, 1.5, 2.0, 1.5, 1.0, 2.0, 1.0], dtype=np.float32)
    eng = _engine(bp, nbins=32, snr_final=8.0, min_pd=0.1)
    cfg = dts.GridConfig()
    cfg.ntrials = 256
    cfg.nprobs = 12
    cfg.nthresholds = 30
    cfg.thres_neigh = 6
    cfg.nthreads = 1
    tr = dts.trace_improved(eng, cfg, min_prob=0.01)
    assert len(tr["guess_path"]) == len(bp)
    assert len(tr["beam_lo"]) == len(bp)
    assert len(tr["beam_hi"]) == len(bp)
    assert np.all(tr["beam_lo"] <= tr["beam_hi"])
    assert len(tr["paths"]) > 0
    assert len(tr["frontier_indices"]) > 0
    for idx in tr["frontier_indices"]:
        p = tr["paths"][idx]
        assert len(p["thresholds"]) == len(bp)
        assert len(p["stage_n"]) == len(bp)
        assert len(p["stage_pd"]) == len(bp)
        assert p["final_pd"] >= 0.01
        assert p["final_cost"] > 0.0


def test_descent_report_only_measures_and_audit_is_optional():
    """Without the report the schedule is the same; the audit is off by default."""
    prob = dts.ThresholdProblem()
    prob.branching_pattern = np.array([2, 3, 1, 2, 1, 1, 2, 1], dtype=np.float32)
    prob.nbins = 32
    prob.snr_final = 8.0
    prob.min_pd = 0.3
    eng = dts.BankEngine(prob, dts.BankConfig())

    def solve(**kw):
        cfg = dts.DescentConfig()
        cfg.nsignal, cfg.nbank, cfg.nnoise = 8192, 16384, 4096
        for key, value in kw.items():
            setattr(cfg, key, value)
        return dts.solve_descent(eng, cfg)

    full = solve()
    assert full["diagnostics"]["audit_ran"] == 0.0
    assert full["claimed_c"] > 0.0

    bare = solve(report=False)
    np.testing.assert_array_equal(bare["thresholds"], full["thresholds"])
    assert bare["claimed_c"] == bare["claimed_cost"] == bare["peak_n"] == 0.0
    # Pinned at two standard errors above the target.
    assert bare["claimed_pd"] >= 0.3
    assert bare["claimed_pd"] == pytest.approx(full["claimed_pd"], abs=0.02)
    assert bare["delivery"] == "met"

    audited = solve(audit=True)
    if audited["diagnostics"]["audit_accepted"] == 0.0:
        np.testing.assert_array_equal(audited["thresholds"], full["thresholds"])


def test_dp_fstat_is_the_exact_optimum_of_fstat():
    bp = np.array([2.0, 2.5, 1.5, 2.0, 1.5, 1.0, 2.0, 1.0], dtype=np.float32)
    eng = _engine(bp, score_mode="fstat", snr_final=7.0, min_pd=0.35)
    # 2F has mean 4 in noise and snr_final^2 + 4 for the signal
    two_f = np.square(eng.simulate_h1_scores(65536, 3)[-1])
    assert two_f.mean() == pytest.approx(53.0, abs=0.3)
    best = dts.solve_dp_fstat(eng)
    real = eng.evaluate(best["thresholds"], n_h0=1 << 18, n_h1=1 << 18, seed=5)
    # The computed C and Pd are those of fresh trials
    assert best["claimed_pd"] == pytest.approx(0.35, abs=1e-5)
    assert real["real_pd"] == pytest.approx(0.35, abs=0.004)
    assert real["real_c"] == pytest.approx(best["claimed_c"], rel=0.02)
    # No other solver is cheaper at equal Pd
    for solver in ("descent", "markov"):
        res = arena.run_single_solver(solver, eng)
        pin = eng.pin_to_target(res["thresholds"], 0.35, cal_trials=1 << 18, seed=8)
        other = eng.evaluate(pin, n_h0=1 << 18, n_h1=1 << 16, seed=5)
        assert other["real_c"] >= 0.99 * real["real_c"]


def test_dp_fstat_edges():
    # A loud signal in few segments, low and moderate Pd, and a free last stage
    for snr, target in ((15.0, 0.5), (15.0, 0.1), (20.0, 0.1)):
        loud = _engine([3.0, 3.0, 3.0], score_mode="fstat", snr_final=snr, min_pd=target)
        res = dts.solve_dp_fstat(loud)
        assert res["claimed_pd"] == pytest.approx(target, abs=1e-5)
        real = loud.evaluate(res["thresholds"], n_h0=1024, n_h1=1 << 17, seed=2)
        assert real["real_pd"] == pytest.approx(target, abs=0.006)
    # Deep tree at the snr_final = 22 ceiling (tests normalized backward worth)
    prod_bp = dts.branching.get_pattern("prod_127")
    for target in (0.1, 0.9):
        deep = _engine(prod_bp, score_mode="fstat", snr_final=22.0, min_pd=target)
        res = dts.solve_dp_fstat(deep)
        assert res["claimed_pd"] == pytest.approx(target, abs=1e-5)
        assert np.all(np.isfinite(res["thresholds"]))
    open_end = _engine([3.0], score_mode="fstat", w_terminal=0.0)
    assert dts.solve_dp_fstat(open_end)["claimed_pd"] == pytest.approx(1.0, abs=1e-5)
    # Policy "free": no schedule with another Pd has a lower C / Pd
    bp = [2.0, 1.0, 1.5, 1.0, 1.2, 1.0, 1.0, 1.5]
    free = _engine(bp, score_mode="fstat", snr_final=6.0, pd_policy="free")
    ratio = dts.solve_dp_fstat(free)["claimed_cost"]
    for pd in (0.2, 0.4, 0.6, 0.8, 0.95):
        pinned = _engine(bp, score_mode="fstat", snr_final=6.0, min_pd=pd)
        assert dts.solve_dp_fstat(pinned)["claimed_cost"] >= ratio * (1.0 - 1e-6)

    with pytest.raises(ValueError, match="fstat"):
        dts.solve_dp_fstat(_engine(bp, score_mode="gaussian_1d"))
    with pytest.raises(ValueError, match="22"):
        dts.solve_dp_fstat(_engine(bp, score_mode="fstat", snr_final=23.0))
    rows = arena.run_solver_comparison(
        "issue15_seg8", ["dp_fstat", "descent"], score_mode="fstat", quick=True
    )
    assert [r["status"] for r in rows] == ["ok", "ok"]
