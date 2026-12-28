#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <vector>

#include "dts/bank.hpp"
#include "dts/evaluator.hpp"
#include "dts/problem.hpp"
#include "dts/solver.hpp"

using Catch::Approx;

TEST_CASE("dp1d exact 1D backward distributional DP matches MC and respects lower bound",
          "[solvers][dp1d]") {
    dts::ThresholdProblem prob;
    prob.branching_pattern = {2.0F, 3.0F, 1.5F, 2.0F, 1.0F, 1.0F, 2.5F, 1.0F};
    prob.snr_final         = 7.0F;
    prob.min_pd            = 0.25F;
    prob.w_terminal        = 1.0F;
    prob.score_mode        = dts::ScoreMode::kGaussian1D;
    prob.pd_policy         = dts::PdPolicy::kPin;
    prob.seed              = 1234ULL;

    auto bank = dts::make_bank_cpu(prob, {.exec = dts::Exec::kCpu, .nthreads = 2});
    const auto dp_res = dts::solve_dp1d(*bank);
    REQUIRE(dp_res.thresholds.size() == prob.nstages());
    REQUIRE(dp_res.claimed_pd == Approx(0.25).margin(5e-3));

    const double delta = static_cast<double>(prob.snr_final) /
                         std::sqrt(static_cast<double>(prob.nstages() + 1));
    const double lb = dts::gaussian_lower_bound(prob, delta);
    REQUIRE(dp_res.claimed_c >= lb - 1e-3);

    // Fresh MC evaluation of dp1d's schedule must match its analytic C and Pd!
    dts::FreshBankEvaluator ev(*bank, {.n_h0 = 32768, .n_h1 = 65536, .seed = 9999ULL});
    const auto rep = ev.evaluate(dp_res.thresholds, dp_res.claimed_c, dp_res.claimed_pd);
    REQUIRE(rep.real_pd == Approx(dp_res.claimed_pd).margin(0.01));
    REQUIRE(rep.real_c == Approx(dp_res.claimed_c).epsilon(0.05));
}

TEST_CASE("dp_fstat computes the C and Pd of fresh trials", "[solvers][fstat]") {
    dts::ThresholdProblem prob;
    prob.branching_pattern = {2.0F, 3.0F, 1.5F, 2.0F, 1.0F, 1.0F, 2.5F, 1.0F};
    prob.snr_final         = 7.0F;
    prob.min_pd            = 0.25F;
    prob.score_mode        = dts::ScoreMode::kFstat;

    auto bank      = dts::make_bank_cpu(prob, {.exec = dts::Exec::kCpu, .nthreads = 2});
    const auto res = dts::solve_dp_fstat(*bank);
    REQUIRE(res.thresholds.size() == prob.nstages());
    REQUIRE(res.claimed_pd == Approx(0.25).margin(1e-5));

    dts::FreshBankEvaluator ev(*bank, {.n_h0 = 65536, .n_h1 = 65536, .seed = 9999ULL});
    const auto rep = ev.evaluate(res.thresholds, res.claimed_c, res.claimed_pd);
    REQUIRE(rep.real_pd == Approx(res.claimed_pd).margin(0.008));
    REQUIRE(rep.real_c == Approx(res.claimed_c).epsilon(0.03));

    prob.score_mode = dts::ScoreMode::kGaussian1D;
    const auto one  = dts::make_bank_cpu(prob);
    REQUIRE_THROWS_AS(dts::solve_dp_fstat(*one), std::invalid_argument);
}

TEST_CASE("All solvers (descent, shared, robust, improved, legacy, determine) run cleanly on seg8",
          "[solvers]") {
    dts::ThresholdProblem prob;
    prob.branching_pattern = {1.0F, 3.0F, 3.143F, 1.0F, 1.606F, 5.604F, 1.0F};
    prob.snr_final         = 8.1F;
    prob.min_pd            = 0.10F;
    prob.w_terminal        = 1.0F;
    prob.nbins             = 32;
    prob.ref_ducy          = 0.10F;
    prob.ducy_max          = 0.20F;
    prob.wtsp              = 1.5F;
    prob.seed              = 7139ULL;

    auto bank = dts::make_bank_cpu(prob, {.exec = dts::Exec::kCpu, .nthreads = 2});
    dts::FreshBankEvaluator ev(*bank, {.n_h0 = 8192, .n_h1 = 16384, .seed = 555ULL});

    // 1. descent (pin)
    dts::DescentConfig dcfg;
    dcfg.nsignal  = 8192;
    dcfg.nbank    = 16384;
    dcfg.nnoise   = 4096;
    dcfg.nthreads = 2;
    const auto r_desc = dts::solve_descent(*bank, dcfg);
    REQUIRE(r_desc.thresholds.size() == 7);
    const auto ev_desc = ev.evaluate(r_desc.thresholds, r_desc.claimed_c, r_desc.claimed_pd);
    REQUIRE(ev_desc.real_pd >= 0.085);
    REQUIRE(std::abs(ev_desc.wc_pd_error) < 0.15);

    // 2. shared
    dts::GridConfig gcfg;
    gcfg.ntrials      = 256;
    gcfg.nprobs       = 10;
    gcfg.nthresholds  = 40;
    gcfg.beam_width   = 1.2F;
    gcfg.thres_neigh  = 5;
    gcfg.solve_nbank  = 16384;
    gcfg.solve_nnoise = 4096;
    gcfg.nthreads     = 2;
    const auto r_sh = dts::solve_shared(*bank, gcfg);
    REQUIRE(r_sh.thresholds.size() == 7);
    const auto ev_sh = ev.evaluate(r_sh.thresholds, r_sh.claimed_c, r_sh.claimed_pd);
    REQUIRE(ev_sh.real_pd >= 0.085);

    // 3. robust
    const auto r_rob = dts::solve_robust(*bank, gcfg);
    REQUIRE(r_rob.thresholds.size() == 7);

    // 4. improved
    const auto r_imp = dts::solve_improved(*bank, gcfg, false);
    REQUIRE(r_imp.thresholds.size() == 7);

    // 5. legacy (small grid for fast unit test)
    dts::GridConfig lcfg = gcfg;
    lcfg.ntrials         = 128;
    lcfg.nprobs          = 6;
    lcfg.nthresholds     = 25;
    lcfg.thres_neigh     = 3;
    const auto r_leg = dts::solve_legacy(*bank, lcfg);
    REQUIRE(r_leg.thresholds.size() == 7);

    // 6. determine_scheme
    std::vector<float> sp(7, 0.72F);
    const auto r_det = dts::solve_determine(*bank, sp, 1024);
    REQUIRE(r_det.thresholds.size() == 7);
}

TEST_CASE("descent works on Gaussian1D and free Pd policy", "[solvers][free]") {
    dts::ThresholdProblem prob;
    prob.branching_pattern = {2.0F, 2.0F, 2.0F, 2.0F, 1.5F, 1.5F};
    prob.snr_final         = 7.5F;
    prob.min_pd            = 0.15F;
    prob.pd_policy         = dts::PdPolicy::kFree;
    prob.score_mode        = dts::ScoreMode::kGaussian1D;
    prob.seed              = 4242ULL;

    auto bank = dts::make_bank_cpu(prob, {.exec = dts::Exec::kCpu, .nthreads = 2});
    dts::DescentConfig dcfg;
    dcfg.nsignal  = 4096;
    dcfg.nbank    = 8192;
    dcfg.nnoise   = 2048;
    dcfg.nthreads = 2;
    const auto res = dts::solve_descent(*bank, dcfg);
    REQUIRE(res.thresholds.size() == 6);
    REQUIRE(res.claimed_pd >= 0.13);
}

TEST_CASE("Solver options and empty results", "[solvers][options]") {
    dts::ThresholdProblem prob;
    prob.branching_pattern = {2.0F, 3.0F, 1.0F, 2.0F, 1.0F, 2.0F};
    prob.nbins             = 32;
    prob.snr_final         = 8.0F;
    prob.min_pd            = 0.2F;
    const auto eng         = dts::make_bank_engine(prob, {.nthreads = 1});

    dts::GridConfig cfg;
    cfg.ntrials      = 256;
    cfg.nprobs       = 8;
    cfg.nthresholds  = 30;
    cfg.thres_neigh  = 5;
    cfg.solve_nbank  = 8192;
    cfg.solve_nnoise = 2048;
    cfg.nthreads     = 1;
    const auto full  = dts::solve_robust(*eng, cfg);
    cfg.run_solve    = false;
    const auto raw   = dts::solve_robust(*eng, cfg);
    REQUIRE(full.solver_name != raw.solver_name);
    REQUIRE(raw.thresholds == raw.search_thresholds);
    REQUIRE(raw.claimed_pd > 0.0);

    // Every solver reports its largest noise population.
    REQUIRE(full.peak_n > 0.0);
    REQUIRE(dts::solve_legacy(*eng, cfg).peak_n > 0.0);
    REQUIRE(dts::solve_improved(*eng, cfg).peak_n > 0.0);
    REQUIRE(dts::solve_dp1d(*eng).peak_n > 0.0);
    const std::vector<float> keep(6, 0.8F);
    REQUIRE(dts::solve_determine(*eng, keep, 1024).peak_n > 0.0);

    // No signal trial left: no schedule.
    const std::vector<float> none(6, 1e-3F);
    const auto empty = dts::solve_determine(*eng, none, 64);
    REQUIRE(empty.delivery == dts::Delivery::kNoPath);
    REQUIRE(empty.thresholds.empty());

    // The false-alarm floor is defined for the single boxcar only.
    prob.score_mode = dts::ScoreMode::kDoubleBoxcarGlrt;
    const auto twin = dts::make_bank_engine(prob, {.nthreads = 1});
    dts::DescentConfig fap;
    fap.fap = 1e-6;
    REQUIRE_THROWS_AS(dts::solve_descent(*twin, fap), std::invalid_argument);
}
