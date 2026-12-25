#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <vector>

#include "dts/bank.hpp"
#include "dts/evaluator.hpp"
#include "dts/keyed_rng.hpp"
#include "dts/problem.hpp"
#include "dts/scorer.hpp"

using Catch::Approx;

TEST_CASE("Boxcar GLRT and WLSE CPU scorers sanity and normalization", "[scorer]") {
    const dts::SizeType nbins = 64;
    const auto widths         = dts::generate_box_widths(nbins, 0.3, 1.5);
    std::vector<float> prof(nbins, 0.0F);
    dts::fill_erf_profile(prof, nbins, 0.1F);
    const float s0 = dts::compute_profile_s0(prof, widths);

    // Pure noiseless scaled profile should recover exact S/N = 10.0.
    std::vector<float> scaled(nbins);
    for (dts::SizeType i = 0; i < nbins; ++i) {
        scaled[i] = prof[i] * (10.0F / s0);
    }
    const auto glrt =
        dts::score_profiles_cpu(scaled, 1, nbins, widths,
                                dts::ScoreMode::kBoxcarGlrt, 1.0F);
    REQUIRE(glrt[0] == Approx(10.0F).margin(1e-4F));

    // WLSE <= GLRT (log-sum-exp with normalized priors <= max).
    const auto wlse_o = dts::score_profiles_cpu(
        scaled, 1, nbins, widths, dts::ScoreMode::kBoxcarWlseOup4, 1.0F, 5.0F);
    const auto wlse_u = dts::score_profiles_cpu(
        scaled, 1, nbins, widths, dts::ScoreMode::kBoxcarWlseUsh6, 1.0F, 5.0F);
    REQUIRE(wlse_o[0] <= glrt[0] + 1e-5F);
    REQUIRE(wlse_u[0] <= glrt[0] + 1e-5F);
    REQUIRE(wlse_o[0] > 9.0F);
}

TEST_CASE("CPU BankEngine H0/H1 evaluation and PairedAuditAccumulator", "[bank]") {
    dts::ThresholdProblem prob;
    prob.branching_pattern = {2.0F, 2.0F, 2.0F, 2.0F};
    prob.snr_final         = 8.0F;
    prob.min_pd            = 0.5F;
    prob.nbins             = 32;
    prob.ducy_max          = 0.3F;
    prob.wtsp              = 1.5F;
    prob.w_terminal        = 1.0F;

    dts::BankConfig cfg;
    cfg.exec     = dts::Exec::kCpu;
    cfg.nthreads = 2;
    auto bank    = dts::make_bank_engine(prob, cfg);

    // Very loose thresholds -> Pd ~ 1, H0 pass ~ 1 -> C = 1 + 2 + 4 + 8 + 16 + 16 = 47.
    std::vector<float> loose(4, -10.0F);
    const auto states = bank->evaluate_schedule(loose, 2048, 12345ULL, false);
    REQUIRE(states.size() == 4);
    REQUIRE(states.back().success_h1_cumul == Approx(1.0F).margin(1e-4F));
    REQUIRE(dts::total_cost(states.back(), 1.0) == Approx(47.0).margin(1e-2));

    // Paired audit of identical schedule with r=1 gives delta == 0, v_hat == 0.
    std::vector<float> mid = {1.5F, 2.0F, 2.5F, 3.0F};
    const auto aud =
        bank->paired_union_audit(mid, mid, 1.0, 1.0, 1024, 54321ULL);
    REQUIRE(aud.delta == Approx(0.0).margin(1e-9));
    REQUIRE(aud.v_hat == Approx(0.0).margin(1e-9));
}

TEST_CASE("Non-pulsar Gaussian1D and CW 2F bank modes produce calibrated S/N",
          "[bank][domains]") {
    for (dts::ScoreMode mode :
         {dts::ScoreMode::kGaussian1D, dts::ScoreMode::kCw2F}) {
        dts::ThresholdProblem prob;
        prob.branching_pattern = {1.5F, 1.5F, 1.5F, 1.5F, 1.5F, 1.5F};
        prob.snr_final         = 8.0F;
        prob.score_mode        = mode;

        auto bank     = dts::make_bank_cpu(prob);
        const auto h1 = bank->simulate_h1_scores(4096, 999ULL);
        const auto m  = prob.nstages();
        double mean_last = 0.0;
        for (dts::SizeType t = 0; t < 4096; ++t) {
            mean_last += h1[((m - 1) * 4096) + t];
        }
        mean_last /= 4096.0;
        REQUIRE(mean_last == Approx(8.0).margin(0.25));
    }
}

TEST_CASE("Double-boxcar score is the single one without a second peak",
          "[scorer][double]") {
    constexpr dts::SizeType kBins = 64;
    const auto widths = dts::generate_box_widths(kBins, 0.3, 1.5);
    std::vector<float> folds(2 * kBins, 0.0F);
    folds[10] = 9.0F;                   // one peak
    folds[kBins + 10] = 9.0F;           // two peaks
    folds[kBins + 42] = 9.0F;
    const auto one = dts::score_profiles_cpu(folds, 2, kBins, widths,
                                             dts::ScoreMode::kBoxcarGlrt);
    const auto two = dts::score_profiles_cpu(folds, 2, kBins, widths,
                                             dts::ScoreMode::kDoubleBoxcarGlrt);
    REQUIRE(two[0] == Catch::Approx(one[0]));
    REQUIRE(two[1] > one[1] + 1.0F);
    // The two 1-bin boxes explain the whole profile: S^2 = 2 a^2 (1 - 2 / N).
    const float s2 = 2.0F * 81.0F * (1.0F - (2.0F / kBins));
    REQUIRE(two[1] == Catch::Approx(std::sqrt(
                          s2 - dts::lookup_double_c2(kBins, widths))));
}

TEST_CASE("CPU noise genealogy keeps the best trial of an empty stage",
          "[bank][floor]") {
    constexpr dts::SizeType kTrials = 256;
    dts::ThresholdProblem prob;
    prob.branching_pattern = {2.0F, 2.0F, 2.0F};
    prob.nbins             = 32;
    const auto eng         = dts::make_bank_engine(prob, {.nthreads = 1});
    const std::vector<float> thr = {-5.0F, 100.0F, 100.0F};
    const auto gen = eng->simulate_h0_genealogy(thr, kTrials, 3);
    REQUIRE(gen.pass_rate[0] == 1.0);
    // Also in the last stage, which has no later trials.
    REQUIRE(gen.pass_rate[1] == 1.0 / kTrials);
    REQUIRE(gen.pass_rate[2] == 1.0 / kTrials);
    const auto states = eng->evaluate_schedule(thr, kTrials, 3, true);
    REQUIRE(states[2].success_h0 == Catch::Approx(1.0F / kTrials));
    REQUIRE(states[2].complexity > 0.0F);
}
