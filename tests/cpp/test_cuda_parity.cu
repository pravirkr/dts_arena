#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <vector>

#include "dts/bank.hpp"
#include "dts/keyed_rng.hpp"
#include "dts/problem.hpp"
#include "dts/scorer.hpp"

using Catch::Approx;

TEST_CASE("CUDA scorers match CPU across nbins=32,64,256,1024", "[cuda][scorer]") {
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
            const auto cpu = dts::score_profiles_cpu(
                folds, 64, nbins, widths, mode, 2.0F, 4.0F);
            const auto gpu = dts::score_profiles_cuda(
                folds, 64, nbins, widths, mode, 2.0F, 4.0F);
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
        const auto st_cpu      = b_cpu->evaluate_schedule(thr, 1024, 888ULL, false);
        const auto st_gpu      = b_gpu->evaluate_schedule(thr, 1024, 888ULL, false);
        REQUIRE(dts::total_cost(st_gpu.back(), 1.0) ==
                Approx(dts::total_cost(st_cpu.back(), 1.0)).epsilon(1e-3));
    }
}
