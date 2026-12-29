#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>

#include "dts/bank.hpp"
#include "dts/keyed_rng.hpp"
#include "dts/problem.hpp"
#include "dts/scorer.hpp"
#include "dts/solver.hpp"

using Catch::Approx;

TEST_CASE("CUDA scorers match CPU across nbins=32,64,256,1024",
          "[cuda][scorer]") {
    if (!dts::cuda_available()) {
        SKIP("CUDA not enabled");
    }
    for (dts::SizeType nbins : {dts::SizeType{32}, dts::SizeType{64},
                                dts::SizeType{256}, dts::SizeType{1024}}) {
        const auto widths = dts::generate_box_widths(nbins, 0.3, 1.5);
        std::vector<float> folds(64 * nbins);
        auto rng = dts::rng::make_keyed_pcg32(42ULL, 0U, 0U, 0U, 0U, 0U);
        dts::rng::NormalSampler::generate(rng, folds, 0.0F, 1.0F);

        for (dts::ScoreMode mode :
             {dts::ScoreMode::kBoxcarGlrt, dts::ScoreMode::kBoxcarWlseOup4,
              dts::ScoreMode::kBoxcarWlseUsh6}) {
            const auto cpu = dts::score_profiles_cpu(folds, 64, nbins, widths,
                                                     mode, 2.0F, 4.0F);
            const auto gpu = dts::score_profiles_cuda(folds, 64, nbins, widths,
                                                      mode, 2.0F, 4.0F);
            for (dts::SizeType i = 0; i < 64; ++i) {
                REQUIRE(gpu[i] == Approx(cpu[i]).margin(1e-4F));
            }
        }
    }
}

TEST_CASE("CUDA BankEngine bit-parity with CPU BankEngine under keyed_lut",
          "[cuda][bank]") {
    if (!dts::cuda_available()) {
        SKIP("CUDA not enabled");
    }
    for (dts::SizeType nbins : {dts::SizeType{64}, dts::SizeType{256}}) {
        dts::ThresholdProblem prob;
        prob.branching_pattern = {2.0F, 3.0F, 2.0F, 1.5F, 1.5F, 1.5F};
        prob.snr_final         = 8.5F;
        prob.nbins             = nbins;
        prob.score_mode        = dts::ScoreMode::kBoxcarGlrt;

        dts::BankConfig c_cpu{.exec = dts::Exec::kCpu, .nthreads = 2};
        dts::BankConfig c_gpu{.exec     = dts::Exec::kCuda,
                              .cuda_rng = dts::CudaRngMode::kKeyedLut};
        auto b_cpu = dts::make_bank_engine(prob, c_cpu);
        auto b_gpu = dts::make_bank_engine(prob, c_gpu);

        const auto h1_cpu = b_cpu->simulate_h1_scores(256, 777ULL);
        const auto h1_gpu = b_gpu->simulate_h1_scores(256, 777ULL);
        REQUIRE(h1_cpu.size() == h1_gpu.size());
        for (dts::SizeType i = 0; i < h1_cpu.size(); ++i) {
            REQUIRE(h1_gpu[i] == Approx(h1_cpu[i]).margin(1e-4F));
        }

        std::vector<float> thr = {1.5F, 2.0F, 2.5F, 3.0F, 3.5F, 4.0F};
        const auto st_cpu = b_cpu->evaluate_schedule(thr, 1024, 888ULL, false);
        const auto st_gpu = b_gpu->evaluate_schedule(thr, 1024, 888ULL, false);
        REQUIRE(dts::total_cost(st_gpu.back(), 1.0) ==
                Approx(dts::total_cost(st_cpu.back(), 1.0)).epsilon(1e-3));
    }
}

namespace {

dts::ThresholdProblem make_problem(dts::ScoreMode mode, dts::SizeType nbins) {
    dts::ThresholdProblem prob;
    prob.branching_pattern = {2.0F, 3.0F, 2.0F, 1.5F, 1.5F,
                              1.5F, 1.0F, 2.0F, 1.0F, 1.0F};
    prob.snr_final         = 8.5F;
    prob.nbins             = nbins;
    prob.score_mode        = mode;
    return prob;
}

std::unique_ptr<dts::BankEngine> make_engine(const dts::ThresholdProblem& prob,
                                             dts::Exec exec) {
    return dts::make_bank_engine(prob, {.exec = exec, .nthreads = 1});
}

void require_close(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    float worst = 0.0F;
    for (dts::SizeType i = 0; i < a.size(); ++i) {
        worst = std::max(worst, std::abs(a[i] - b[i]));
    }
    REQUIRE(worst < 1e-4F);
}

std::vector<float> ramp(dts::SizeType n, float lo, float hi) {
    std::vector<float> out(n);
    for (dts::SizeType i = 0; i < n; ++i) {
        out[i] = lo + ((hi - lo) * static_cast<float>(i) /
                       static_cast<float>(n - 1));
    }
    return out;
}

} // namespace

TEST_CASE("CUDA double-boxcar scores match CPU", "[cuda][double]") {
    if (!dts::cuda_available()) {
        SKIP("CUDA not enabled");
    }
    constexpr auto kMode = dts::ScoreMode::kDoubleBoxcarGlrt;
    for (dts::SizeType nbins : {32, 64, 121, 256, 1024}) {
        const auto widths = dts::generate_box_widths(nbins, 0.3, 1.5);
        std::vector<float> folds(64 * nbins);
        auto rng = dts::rng::make_keyed_pcg32(43ULL, 0U, 0U, 0U, 0U, 0U);
        dts::rng::NormalSampler::generate(rng, folds, 0.0F, 1.0F);
        for (dts::SizeType i = 0; i < 64; i += 2) {
            folds[(i * nbins) + 3] += 8.0F;
            folds[(i * nbins) + 3 + (nbins / 2)] += 7.0F;
        }
        require_close(
            dts::score_profiles_cpu(folds, 64, nbins, widths, kMode),
            dts::score_profiles_cuda(folds, 64, nbins, widths, kMode));
        auto prob           = make_problem(kMode, nbins);
        prob.double_profile = dts::DoubleProfileSpec{};
        require_close(
            make_engine(prob, dts::Exec::kCpu)->simulate_h1_scores(256, 5),
            make_engine(prob, dts::Exec::kCuda)->simulate_h1_scores(256, 5));
    }
}

TEST_CASE("CUDA research modes match CPU", "[cuda][research]") {
    if (!dts::cuda_available()) {
        SKIP("CUDA not enabled");
    }
    std::vector<dts::ThresholdProblem> problems = {
        make_problem(dts::ScoreMode::kGaussian1D, 64),
        make_problem(dts::ScoreMode::kFstat, 64)};
    for (dts::SizeType nbins : {64, 121, 256}) {
        for (const auto mode :
             {dts::ScoreMode::kBoxcarGlrt, dts::ScoreMode::kDoubleBoxcarGlrt,
              dts::ScoreMode::kBoxcarWlseOup4}) {
            auto prob            = make_problem(mode, nbins);
            prob.red_noise_alpha = 2.0F;
            prob.red_noise_q     = 3.0F;
            problems.push_back(prob);
        }
    }
    const auto ip    = GENERATE_COPY(range(dts::SizeType{0}, problems.size()));
    const auto& prob = problems[ip];
    // One section per problem, so that a slow checker can run them side by
    // side.
    DYNAMIC_SECTION("problem " << ip << ": "
                               << dts::score_mode_to_string(prob.score_mode)
                               << ", nbins " << prob.nbins) {
        const auto cpu = make_engine(prob, dts::Exec::kCpu);
        const auto gpu = make_engine(prob, dts::Exec::kCuda);
        require_close(cpu->simulate_h1_scores(300, 9),
                      gpu->simulate_h1_scores(300, 9));
        const auto thr = ramp(cpu->nstages(), 0.5F, 4.0F);
        const auto a   = cpu->evaluate_schedule(thr, 2000, 11, false);
        const auto b   = gpu->evaluate_schedule(thr, 2000, 11, false);
        for (dts::SizeType s = 0; s < a.size(); ++s) {
            // A score at the threshold may round to either side.
            REQUIRE(b[s].success_h0 == Approx(a[s].success_h0).margin(2e-3));
            REQUIRE(b[s].success_h1 == Approx(a[s].success_h1).margin(2e-3));
        }
        REQUIRE(
            static_cast<double>(gpu->count_h1_survivors(thr, 2000, 3)) ==
            Approx(static_cast<double>(cpu->count_h1_survivors(thr, 2000, 3)))
                .margin(3.0));
    }
}

TEST_CASE("Empty noise stages keep the best trial on CPU and CUDA",
          "[cuda][floor]") {
    if (!dts::cuda_available()) {
        SKIP("CUDA not enabled");
    }
    constexpr dts::SizeType kTrials = 512;
    for (dts::SizeType nbins : {64, 256}) {
        const auto prob = make_problem(dts::ScoreMode::kBoxcarGlrt, nbins);
        const auto cpu  = make_engine(prob, dts::Exec::kCpu);
        const auto gpu  = make_engine(prob, dts::Exec::kCuda);
        // No noise passes stages 3 and 9.
        auto thr = ramp(cpu->nstages(), -5.0F, -5.0F);
        thr[3] = thr[9] = 100.0F;
        const auto a    = cpu->simulate_h0_genealogy(thr, kTrials, 17);
        const auto b    = gpu->simulate_h0_genealogy(thr, kTrials, 17);
        require_close(a.scores, b.scores);
        for (const auto* g : {&a, &b}) {
            REQUIRE(g->pass_rate[2] == 1.0);
            REQUIRE(g->pass_rate[3] == 1.0 / kTrials);
            REQUIRE(g->pass_rate[9] == 1.0 / kTrials);
        }
        const auto states_a = cpu->evaluate_schedule(thr, kTrials, 17, true);
        const auto states_b = gpu->evaluate_schedule(thr, kTrials, 17, true);
        for (dts::SizeType s = 0; s < thr.size(); ++s) {
            REQUIRE(states_a[s].success_h0 == states_b[s].success_h0);
            REQUIRE(states_a[s].success_h0 > 0.0F);
        }
        // Every trial after the empty stage continues its best one.
        const auto* row = a.scores.data() + (3 * kTrials);
        const auto best =
            static_cast<uint32_t>(std::max_element(row, row + kTrials) - row);
        for (dts::SizeType i = 0; i < kTrials; ++i) {
            REQUIRE(a.parent[(3 * kTrials) + i] == best);
            REQUIRE(b.parent[(3 * kTrials) + i] == best);
        }
    }
}

TEST_CASE("CUDA pruned signal trials match the whole bank", "[cuda][pruned]") {
    if (!dts::cuda_available()) {
        SKIP("CUDA not enabled");
    }
    constexpr dts::SizeType kTrials = 700;
    const dts::SizeType nbins       = GENERATE(256, 1024);
    const auto mode =
        GENERATE(dts::ScoreMode::kBoxcarGlrt, dts::ScoreMode::kDoubleBoxcarGlrt,
                 dts::ScoreMode::kBoxcarWlseOup4);
    DYNAMIC_SECTION(dts::score_mode_to_string(mode) << " " << nbins) {
        const auto gpu =
            make_engine(make_problem(mode, nbins), dts::Exec::kCuda);
        const auto thr      = ramp(gpu->nstages(), 1.5F, 7.0F);
        const auto whole    = gpu->make_signal_bank(kTrials, 31)->margins(thr);
        const auto pruned   = gpu->h1_margins_above(thr, 0.0F, kTrials, 31);
        dts::SizeType alive = 0;
        for (dts::SizeType i = 0; i < kTrials; ++i) {
            REQUIRE((whole[i] > 0.0F) == (pruned[i] > 0.0F));
            if (whole[i] > 0.0F) {
                ++alive;
                REQUIRE(whole[i] == pruned[i]);
            }
        }
        REQUIRE(alive > 0);
        REQUIRE(alive < kTrials);
    }
}

TEST_CASE("CUDA signal banks with 100000 trials", "[cuda][large]") {
    if (!dts::cuda_available()) {
        SKIP("CUDA not enabled");
    }
    constexpr dts::SizeType kTrials = 100000;
    const dts::SizeType nbins       = GENERATE(64, 256, 1024);
    // One section per size, so that a slow checker can run them side by side.
    DYNAMIC_SECTION("nbins " << nbins) {
        const auto prob = make_problem(dts::ScoreMode::kBoxcarGlrt, nbins);
        const auto gpu  = make_engine(prob, dts::Exec::kCuda);
        const auto thr  = ramp(gpu->nstages(), 1.5F, 7.0F);
        // Chunked, pruned and compacted, or as one bank: the same trials.
        const auto bank    = gpu->make_signal_bank(kTrials, 23);
        const auto margins = bank->margins(thr);
        const auto pruned  = gpu->h1_margins_above(thr, 0.0F, kTrials, 23);
        REQUIRE(margins.size() == kTrials);
        REQUIRE(pruned.size() == kTrials);
        dts::SizeType alive = 0;
        for (dts::SizeType i = 0; i < kTrials; ++i) {
            REQUIRE((margins[i] > 0.0F) == (pruned[i] > 0.0F));
            if (margins[i] > 0.0F) {
                ++alive;
                REQUIRE(margins[i] == pruned[i]);
            }
        }
        REQUIRE(alive > kTrials / 10);
        REQUIRE(alive < kTrials);
        REQUIRE(gpu->count_h1_survivors(thr, kTrials, 23) == alive);
        const auto states = gpu->evaluate_schedule(thr, kTrials, 29, false);
        REQUIRE(static_cast<double>(states.back().success_h1_cumul) ==
                Approx(static_cast<double>(alive) / kTrials).margin(0.01));
        if (nbins == 64) {
            const auto cpu = make_engine(prob, dts::Exec::kCpu);
            require_close(cpu->make_signal_bank(kTrials, 23)->margins(thr),
                          margins);
        }
    }
}

TEST_CASE("descent and its paired audit run on CUDA", "[cuda][descent]") {
    if (!dts::cuda_available()) {
        SKIP("CUDA not enabled");
    }
    for (dts::SizeType nbins : {64, 256, 1024}) {
        for (const auto rng :
             {dts::CudaRngMode::kKeyedLut, dts::CudaRngMode::kPhilox}) {
            auto prob      = make_problem(dts::ScoreMode::kBoxcarGlrt, nbins);
            prob.min_pd    = 0.3F;
            const auto gpu = dts::make_bank_engine(
                prob,
                {.exec = dts::Exec::kCuda, .nthreads = 1, .cuda_rng = rng});
            const auto cpu = make_engine(prob, dts::Exec::kCpu);
            dts::DescentConfig cfg;
            cfg.nsignal    = 8192;
            cfg.nbank      = 16384;
            cfg.nnoise     = 4096;
            cfg.nthreads   = 1;
            cfg.audit      = true;
            const auto sol = dts::solve_descent(*gpu, cfg);
            REQUIRE(sol.thresholds.size() == gpu->nstages());
            REQUIRE(sol.claimed_pd == Approx(0.3).margin(0.02));

            auto moved = sol.thresholds;
            for (auto& t : moved) {
                t += 0.2F;
            }
            const double r = sol.claimed_c / sol.claimed_pd;
            const auto a =
                gpu->paired_union_audit(sol.thresholds, moved, r, 1.0, 4096, 5);
            const auto b =
                cpu->paired_union_audit(sol.thresholds, moved, r, 1.0, 4096, 5);
            // The same estimate, from other trials under philox.
            const double se = std::sqrt(a.v_hat + b.v_hat);
            REQUIRE(std::abs(a.delta - b.delta) < (6.0 * se) + 1e-9);
        }
    }
}

TEST_CASE("Kept scratch buffers do not change any result", "[cuda][scratch]") {
    if (!dts::cuda_available()) {
        SKIP("CUDA not enabled");
    }
    for (dts::SizeType nbins : {64, 256}) {
        const auto prob = make_problem(dts::ScoreMode::kBoxcarGlrt, nbins);
        const auto gpu  = make_engine(prob, dts::Exec::kCuda);
        const std::vector<float> thr(gpu->nstages(), 0.5F);

        // Sizes go up and down, so that kept blocks serve smaller requests.
        const auto run = [&] {
            std::vector<float> out;
            for (const dts::SizeType n : {4096, 3000, 8192, 1024}) {
                const auto h1 = gpu->simulate_h1_scores(n, 7);
                const auto m  = gpu->h1_margins_above(thr, -0.5F, n, 8);
                const auto g  = gpu->simulate_h0_genealogy(thr, n, 9);
                out.insert(out.end(), h1.begin(), h1.end());
                out.insert(out.end(), m.begin(), m.end());
                out.insert(out.end(), g.scores.begin(), g.scores.end());
                out.push_back(
                    static_cast<float>(gpu->count_h1_survivors(thr, n, 10)));
                out.push_back(static_cast<float>(
                    gpu->evaluate_schedule(thr, n, 11, true).back().complexity));
            }
            return out;
        };
        const auto fresh = run();
        std::unique_ptr<dts::SignalBank> bank;
        {
            const auto outer = gpu->keep_scratch();
            REQUIRE(run() == fresh);
            const auto inner = gpu->keep_scratch();
            REQUIRE(run() == fresh);
            bank = gpu->make_signal_bank(2048, 12);
        }
        REQUIRE(run() == fresh);
        REQUIRE(bank->margins(thr) ==
                gpu->make_signal_bank(2048, 12)->margins(thr));
    }
}
